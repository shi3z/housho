// Agent runtime: agents are threads of the same process that share one Scheduler (and so one model instance),
// one MemoryStore, one workspace and one task board. An agent owns a logical context, never a model.
//
// Context discipline. Everything an agent sees or writes is archived in the MemoryStore as it happens. The active
// context is bounded: when it passes `context_budget` tokens the agent starts a new context that holds the shared
// system prefix (served from a parked snapshot), a working-memory block (objective, notes, pins, the files it
// changed, the task board) and a digest of the most recent turns. Older turns stay reachable by address.
//
// Division of labour. The model decides what to build and how to split it. Everything that a program can do
// deterministically is done by the runtime and never costs a generated token: agent state, task ids and
// dependencies, the order in which ready tasks start, delivery of results, file ownership and locks, budgets.
//
// Every agent has a control block (AgentControlBlock), the counterpart of a process control block: identity, state,
// the task it works on and what that task waits for, the pages of its physical context, where its KV stream and
// recurrent state live, its memory references, the files it owns, its budgets and what is waiting to be delivered
// to it. The block lives in the runtime; context compaction rebuilds the model's view from it, not the reverse.
//
// States: READY (wants the GPU), RUNNING (in the decode batch), WAIT_IO (a tool runs), WAIT_CHILD (blocked on
// tasks or messages), WAIT_MEMORY (a memory operation runs), SUSPENDED (no request), COMPLETED, FAILED. Only READY
// and RUNNING agents have a job in the scheduler, so a waiting agent never occupies a place in the batch.
//
// System calls are short structured commands in the model's own tool-call syntax: spawn, fork, join, yield,
// cancel, send, receive, file_lock, file_unlock and the mem_* family. spawn starts a worker from the shared system
// prefix; fork starts one as a copy of the caller's context (KV stream and recurrent state copied on the device,
// history shared by reference), so the child already knows the job and needs one sentence of instruction.
#pragma once

#include "housho/experience.h"
#include "housho/memory.h"
#include "housho/scheduler.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace housho {

using AgentId = int32_t;
using ToolArgs = std::map<std::string, std::string>;

class Runtime;
class Agent;

struct ToolParam {
    std::string name, type, description;
    bool required = true;
};

struct Tool {
    std::string name, description;
    std::vector<ToolParam> params;
    std::function<std::string(const ToolArgs &, Agent &)> fn;
    int scope = 0;                       // 0: the runtime's tools; 1: declared to research agents only (AgentConfig::research);
                                         // 2: declared only to a research lead with AgentConfig::research_area_tools (replaces a scope-1 tool of the same name);
                                         // 3: declared only to research agents with AgentConfig::research_branch
};

struct AgentConfig {
    std::string role;                    // appended to the shared system prompt (keep it identical across agents
                                         // that should share a prefix snapshot)
    int   context_budget = 12000;        // tokens; 0 = never compact (conventional long-context agent)
    int   keep_recent    = 3000;         // tokens of recent-turn digest carried over at compaction
    bool  file_pages     = false;        // working set of files: unchanged files the agent read stay in view across a
                                         // compaction as far as the budget allows, the rest is shown as an outline
    bool  working_memory = false;        // the runtime keeps a structured record (files with versions, changes, test
                                         // results, failed attempts) and renders it into every rebuilt context
    bool  file_prefetch  = false;        // which files stay in view is predicted from the access history, not recency
    bool  stall_append   = false;        // a stall (see stall_turns) appends its notice to the context instead of rebuilding it;
                                         // the context is rebuilt only when it passes the budget (docs/compaction-without-rebuild.md)
    int   stall_turns    = 0;            // > 0: after this many turns without a file change or a new test outcome the
                                         // context is rebuilt from the runtime's state with a notice (0: off)
    // Thought fork. When the agent is about to change a file for the first time in a request, the runtime drops
    // that turn, forks the inference state from before it (KV pages, recurrent state, indexer keys: a context
    // fork) into this many branches, lets each finish the request in its own copy of the workspace, checks the
    // results with RuntimeConfig::verify_command and adopts the best. 0 or 1: off.
    int   thought_branches = 0;
    bool  experience_tools = false;      // exp_search / exp_read over the runtime's experience store
    bool  experience_lesson = false;     // after the last request: one short turn in which the model states what it
                                         // learned (kept in the result; its tokens are counted separately)
    // ---- Thinking controls and the model family. The options below were made for a model whose reasoning is a
    // <think> block the runtime can count and close (ChatFormat::has_think_block()). With a format that has none
    // (Muse Glimmer: reasoning is messages addressed to `self`, its amount set by the template's Reasoning strength):
    //   reasoning             low | medium | high | xhigh -> Reasoning strength 8 | 32 | 256 | 512 in the system turn;
    //                         "off" has no equivalent in the template and is rendered as low
    //   think_budget, think_adaptive, think_budget_max, answer_budget_max, think_dynamic, think_loop_detect,
    //   think_raise, think_answer_reserve, think_probe*, think_action_long, btf_think_budget
    //                         no effect: the runtime never counts, closes or probes the reasoning inside a turn; a turn
    //                         is bounded by max_tokens alone
    //   think_action          its paragraph of the system prompt (work in small checkable steps) stays; its budgets do not apply
    //   adaptive_runtime      its escalation steps other than thinking tiers stay (experience archive, thought fork)
    //   strip_thinking        no effect: reasoning messages stay in the context as generated
    //   branch_temperature    no effect: every branch is sampled with the model's own settings (seeds differ)
    //   the runtime's own short questions (fork plans, evaluations, reports, the lesson), which the old model answers
    //   with an empty think block: the reply is started as a message to the user (generation_prompt_direct())
    // Counters: think_tokens is the parsed reasoning of each turn; think_closes, think_strips and probes stay 0.
    int   think_budget = 0;              // > 0: a turn's thinking is ended by the runtime after this many tokens. The
                                         // closing of the think block is appended to the context (not generated), and
                                         // the same turn goes on to its action with the thinking so far intact. Without
                                         // it a turn whose thinking runs into max_tokens is lost as a whole.
    // Thought fork, adaptive form.
    //   thought_branches < 0: the number of branches is decided at the fork from what the scheduler has free
    //   (sequence places below branch_target_batch, positions left in the KV pool), at most thought_branches_max;
    //   fewer than two free places means no fork and the turn is executed as it is.
    int   thought_branches_max = 8;
    int   branch_target_batch = 24;      // contexts the scheduler should have alive when branches are added
    bool  branch_diversify = false;      // before the fork the model names as many different lines of attack as there
                                         // are branches (from the state at the fork point); each branch is given one
    bool  branch_adopt_state = false;    // the agent goes on in the adopted branch's own context (attention cache and
                                         // recurrent state as that branch left them) instead of the state before the fork
    bool  keep_ctx = false;              // internal: a branch leaves its context to the runtime when it ends
    // Prefill amplification.
    float compact_target = 1.0f;         // compaction rebuilds the context to this share of the budget (1: fill it, the
                                         // old behaviour; 0.5: half, so that the next compaction is further away)
    bool  stable_prefix = false;         // the rebuilt context starts with a part that only ever grows at its end
                                         // (request, activity log); the scheduler keeps a snapshot at its end and the
                                         // next compaction evaluates only what follows it
    bool  strip_thinking = false;        // a turn's deliberation does not stay in the context (checkpoint before the
                                         // turn, answer re-evaluated from it)
    // Action-guided reasoning: deliberation is kept short on ordinary turns (think_budget) so that the agent tests
    // an idea with a small action instead of reasoning about it; the first turn (planning) and turns where the work
    // is stuck (no file change or new test outcome for three turns, or two failed test runs in a row) get
    // think_action_long. Closing is the same in-context closing as with a fixed budget: nothing is discarded.
    // Adaptive intelligence runtime: think_action for ordinary turns, and when the work stops moving (turns without
    // a file change or a new test outcome, or failing test runs in a row) the runtime escalates, one step per
    // turn as long as nothing moves: (1) points the agent to the experience archive, (2) gives the long thinking
    // budget, (3) forks the thought into as many branches as batch slots and attention memory allow, each with
    // its own line of attack and copy of the workspace, and continues in the adopted branch's state. Any progress
    // returns it to ordinary turns.
    // Dynamic thinking budget (needs think_adaptive): the budget of a turn is an upper bound chosen from what the
    // runtime observed, not an amount to spend. Tiers: simple (the last step was a routine success) 1,024; normal
    // 4,096; planning and cause analysis (first turn, or the last command or test failed) 8,192; design decision
    // (the work is stuck) 16,384; hard problem (still stuck after escalation) 32,768. Thinking is checked every
    // think_budget tokens: while it brings new content it goes on, and at the bound it is raised to the next tier;
    // it is closed when two checks in a row find it repeating itself (or one finds almost nothing new).
    bool  think_dynamic = false;
    // Ablation switches of the dynamic budget (both on: the registered DYN condition).
    bool  think_loop_detect = true;      // close thinking that repeats itself
    bool  think_raise = true;            // raise the bound to the next tier while thinking is productive
    // Room kept free in the context for the answer and the tool call after the thinking: the bound of a turn is
    // never more than (context room - this). 0: no reserve (the first DYN runs).
    int   think_answer_reserve = 0;
    // Productivity probe: at a check the paused context is forked (shared attention pages, a copy of the
    // recurrent state), the fork is asked for four status lines and released; the agent's own context never
    // sees the question. With it, low n-gram novelty alone no longer closes thinking: it is closed when the
    // fork reports no new idea and an action ready, a return to a rejected idea, or no new idea on two checks
    // while the open questions did not go down. An unreadable answer never closes anything.
    bool  think_probe = false;
    int   think_probe_interval = 0;      // > 0: at most one probe per this many thinking tokens (0: at every check)
    bool  think_probe_on_stall = false;  // event-driven: probe only at a check whose n-gram measure says repetition
    int   think_tier_simple = 1024, think_tier_normal = 4096, think_tier_plan = 8192, think_tier_design = 16384, think_tier_hard = 32768;
    bool  adaptive_runtime = false;
    int   air_stall = 3;                 // turns without progress at which escalation starts
    bool  think_action = false;
    int   think_action_long = 4096;
    bool  think_adaptive = false;        // pause at think_budget, then extend or close by what the thinking added
    int   think_budget_max = 16000;      // adaptive: most thinking tokens of one turn (half of it unless the work is stuck)
    float think_novelty_min = 0.35f;     // adaptive: a stretch of thinking with a smaller share of new 8-token sequences
                                         // than this repeats itself and is closed
    int   answer_budget_max = 12000;     // adaptive: the answer after the thinking starts with max_tokens and is
                                         // extended (resumed, not regenerated) up to this when it is cut off
    bool  verifier_search = false;       // thought fork: branches that stop making progress (no file change and no new
                                         // test outcome for branch_stall_turns turns) are ended early and replaced by a
                                         // new branch from the fork point that is told what failed; at most as many
                                         // replacements as branches
    int   branch_stall_turns = 8;
    // Budgeted thought fork (BTF; docs/budgeted-thought-fork.md). Off by default; a separate condition from the
    // thought fork above, which it leaves unchanged. The lead names btf_branches hypotheses, each with a way to check
    // it; every branch gets one. Branches run in rungs (successive halving): after btf_rung_tokens generated tokens
    // a branch waits at its turn boundary with its state intact, the runtime ranks the branches by evidence (own
    // checks, file changes, new files read; never by the amount of text), the better half goes on with twice the
    // allotment. All tokens of all forks of the session are bounded by btf_share of the task's token budget.
    bool  btf = false;
    int   btf_branches = 3;              // 2 to 4
    double btf_share = 0.2;              // share of the task's generated-token budget all forks together may spend
    long  btf_task_tokens = 0;           // the task's budget when the session has no token_budget of its own
    long  btf_rung_tokens = 3000;        // first rung: generated tokens per branch (independent of the lead's thinking budget)
    int   btf_think_budget = 0;          // 0: a branch thinks under the lead's own configuration (DYN, DYNP, ...); > 0: fixed bound per turn
    int   btf_report_max = 1200;         // a stopped branch's structured findings: no fixed small limit, bounded by this and by what the fork has left
    int   btf_report_reserve = 400;      // tokens kept back per branch so that every branch can still report
    std::string btf_eval = "rule";       // how branches are ranked at a checkpoint: "rule" (fixed rule over own checks and changes) or
                                         // "semantic" (an evaluation generated from the branch's own state; file and command counts are auxiliary)
    int   btf_eval_tokens = 240;         // semantic: generated tokens per evaluation (counted in the fork's budget, with its prompt tokens)
    // Forks (thought fork and budgeted fork): every branch runs in a sandbox of its own (mount, PID, IPC and network
    // namespace, OverlayFS root, the task's cgroup). With this set there is no fork when a sandbox cannot be had or
    // when the environment has running processes a branch could not get a copy of.
    bool  branch_isolate = false;
    long  btf_hard0 = 0, btf_rung0 = 0;  // set by the runtime for a branch: its share and its first checkpoint
    int   sandbox = 0;                   // set by the runtime: this agent's commands run in that sandbox (0: the environment itself)
    int   branch_same_error = 4;         // ... or that meets the same error this many times in a row
    bool  branch_share_state = true;     // false: branches start from an empty context with the request (control:
                                         // independent agents, no inherited inference state)
    float branch_temperature = 0.7f;     // sampling of branches 1..N-1; branch 0 continues as the agent would have
    std::string root;                    // set by the runtime: the branch's copy of the workspace
    AgentId branch_of = 0;               // set by the runtime: the agent this is a branch of
    int   context_budget_max = 0;        // > context_budget: the budget grows (x1.5) when compactions make the agent
                                         // read the same unchanged files again (thrashing); 0 = fixed budget
    int   max_turns      = 80;           // per request; a safety stop, the real limits are the runtime's budgets
    int   max_tokens     = 3000;         // per turn
    // Sampling of the agent's turns. Negative temperature, top_p <= 0 or top_k <= 0: the model family's default
    // (Engine::default_sampling: the old model greedy with top_p 1 and top_k 64, as always; Muse Glimmer the values of
    // its file, 1.0 / 0.95 / 64). temperature 0 is greedy for any model.
    float temperature    = -1.0f;
    float top_p          = -1.0f;
    int   top_k          = -1;
    uint64_t seed        = 0;            // 0: the turn's seed is derived from the agent's number and the turn (as before);
                                         // otherwise seed + turn, so that a run can be repeated whatever number the agent got
    std::string reasoning = "low";       // "off", "low", "medium", "xhigh" (the model's reasoning effort)
    bool  memory_tools   = true;         // mem_* tools and archive hints
    bool  engramer       = false;        // address prediction from access history
    bool  can_spawn      = true;         // may post task plans (lead)
    int   max_workers    = 0;            // workers a plan of this agent may run at once; 0 = decided by the runtime
    bool  fork_parent    = false;        // subagent starts as a fork of the parent's context, not from the prefix
    int   tool_output_chars = 6000;      // longer tool output is cut in context; the full text stays in memory
    bool  output_ref     = false;        // output by reference (docs/tool-dedup-study.md, default off): a result longer than
                                         // output_ref_chars is shown as head, tail, error lines and a handle (#N); the tools
                                         // out_read / out_grep page and search the stored output of this session
    uint64_t share_scope = 0;            // sharing scope of this agent's contexts (Scheduler::set_scope); 0: the common scope
    int   output_ref_chars = 3000;       // bytes; only read when output_ref is set
    bool  output_ref_files = false;      // also for read_file results (which can already be paged with offset / limit)
    int   priority       = 0;
    bool  persistent     = false;        // after its final answer the agent waits for Runtime::ask instead of ending
    long  token_budget   = 0;            // generated tokens this agent may spend (0: only the runtime's budget applies)
    long  tool_budget    = 0;            // tool calls this agent may make (0: likewise)
    CtxId start_ctx      = -1;           // set by the runtime: a context forked for this agent, ready to continue
    std::string fork_sep;                // set by the runtime: what closes the forked history before the next message
    Addr  parent_request = 0;            // set by the runtime: the request the forking parent was working on
    // ---- Parallel Web Research (housho/research.h, docs/parallel-research.md). Off by default; with `research` unset
    // nothing below is read and no prompt, tool list or code path of the other modes changes.
    bool  research        = false;       // a research agent: research instructions and tools, no shell, no file tools, tasks own no files
    // The lead's plan given by the caller (JSON array of {"id", "instructions", "fork"}), posted through Runtime::plan
    // without a generated token: the lead evaluates its request once (research_share 0), posts the plan, sleeps until
    // the workers are done, lets the runtime re-assign failed or insufficient sub-questions (research_followups rounds)
    // and then writes the report. Empty: the lead plans itself with fork / spawn calls.
    std::string research_plan;
    // How workers get the common part (system turn + the lead's request):
    //   0 fork         explicit fork of the lead's context (tasks posted with "fork": true)
    //   1 auto         workers submit the common part themselves and declare it as their prefix (single flight with HOUSHO_PREFIX_WAIT=1)
    //   2 independent  workers submit it themselves, declare nothing and have a sharing scope of their own
    int   research_share  = 0;
    int   research_followups = 1;        // rounds of automatic re-assignment (0: none)
    bool  research_verify = false;       // set by the runtime: this worker is a deliberate independent verification
    // Hierarchical prefix sharing (default off; docs/parallel-research.md section 8). The goal is the root (the lead's
    // context), research areas are intermediate nodes, workers are leaves: an area's common documents are evaluated
    // ONCE in a context forked from the lead (Scheduler::create(parent), the existing copy-on-write fork), and the
    // area's workers are forks of that node. Only with research_share 0. With this unset a plan that names areas is
    // run flat: every worker is a fork of the lead and evaluates its area's documents itself (the same token sequence).
    // K/V is shared only by inheritance: same tokens, same positions, same preceding context, same model settings.
    bool  research_hier   = false;
    // Declares `area` and the `fork` with an `area` parameter to the lead, for a lead that plans the areas itself.
    // Separate from research_hier because a declaration changes the system turn: with a plan given by the caller the
    // hierarchical and the flat arrangement keep the SAME system turn, so their workers hold the same tokens.
    bool  research_area_tools = false;
    // Automatic hierarchy (default off; docs/parallel-research.md section 10). Only with research_share 1 (workers are
    // independent contexts that DECLARE a prefix). With this set a worker lays its prompt out as
    //     system turn | lead's request | area message || brief
    // and declares the one boundary `||`. Nothing else is told to the scheduler: with HOUSHO_PREFIX_AUTO_LCP=1 it finds
    // by itself that the prefixes of different areas begin with the same tokens and evaluates that beginning once too.
    // Layout rule: most widely shared part first, the worker's private part last.
    bool  research_area_prefix = false;
    // Dynamic knowledge branching (default off; docs/parallel-research.md section 9). A research WORKER may start a
    // group of specialists from its own state with the `branch` tool: each specialist is a fork of the worker's
    // context as it stands at that turn (everything the worker has read by then is inherited, nothing is evaluated
    // again). The specialists are tasks of the worker's lead, so they outlive the worker; the pages they share with
    // it are freed with the last of them. Again only the existing fork: same tokens, positions, preceding context.
    bool  research_branch = false;
    std::string area_material;           // set by the runtime: the area's common message, which a worker that did NOT inherit it evaluates before its brief
    std::string preamble;                // set by the runtime: the lead's request, which a worker that is not a fork is given before its brief
    // set by the runtime for workers
    int   task            = -1;          // the task this agent works on
    std::vector<std::string> own_files;  // the only paths it may write (a trailing '/' means a directory)
};

struct AgentResult {
    std::string text;                    // final answer
    std::string status;                  // "done", "max_turns", "budget", "cancelled", "error: ..."
    int turns = 0, tool_calls = 0, compactions = 0, mem_calls = 0, subagents = 0;
    int cutoffs = 0, cutoffs_in_a_row = 0;   // turns that hit max_tokens without a complete tool call
    int repeat_calls = 0;                // tool calls refused because the same call had just been made
    int rereads = 0;                     // read_file of an unchanged file whose content a compaction had dropped
    int budget_grows = 0;                // times the context budget was raised after thrashing
    int context_budget = 0;              // budget at the end
    int files_kept = 0;                  // file pages carried across compactions (sum over compactions)
    int pages_used = 0, pages_unused = 0;    // of those: touched again before the next compaction, or not
    std::string lesson;                                          // experience_lesson
    long lesson_tokens = 0;
    int exp_searches = 0;
    std::vector<long> exp_reads;                                 // experience records this agent opened, in order
    int think_checkpoints = 0, think_extends = 0, think_loops = 0, answer_extends = 0;
    long think_tokens = 0;
    // From the parsed stream of every turn (ParsedTurn): text for the user and tool calls. Muse Glimmer: exact, with
    // think_tokens (its reasoning messages) they add up to the generated tokens. Old model: think_tokens is counted
    // only while a thinking budget is on (as before), and these two split the rest of a turn by characters.
    long visible_tokens = 0, call_tokens = 0;
    long think_discarded = 0;                                    // of think_tokens: in turns that were then discarded whole (also in tok_discard)
    double tok_answer = 0;                                       // of tok_plan: prose outside the thinking block, in turns that were kept
    long reread_chars = 0;                                       // tool output of reads that brought back unchanged content
    int air_hints = 0, air_long = 0, air_forks = 0, air_fork_no_room = 0;   // escalation steps taken
    int think_tier_turns[5] = {0, 0, 0, 0, 0};                   // dynamic: turns by tier (simple, normal, plan, design, hard)
    int probes = 0, probes_unreadable = 0, probe_closes_ready = 0, probe_closes_regress = 0, probe_closes_stale = 0, probe_kept = 0;
    int probe_continues = 0, probe_raises = 0, probe_skipped = 0;   // probed checks that let thinking go on / raised the bound; checks without a probe
    double probe_fork_s = 0, probe_gen_s = 0;                    // state copy (fork and release of the context); question evaluated and answer generated
    long probe_tokens = 0, probe_prompt_tokens = 0;              // spent on probes: counted in the budgets, never as useful generation
    int think_raises = 0;                                        // dynamic: bound raised to the next tier because thinking was still productive
    int think_long_turns = 0;                                    // action-guided: turns that were given the long budget
    int think_closes = 0;                                        // turns whose thinking the runtime ended
    std::vector<std::string> errors;                             // first lines of the errors met (at most the last 40)
    long think_stripped = 0;                                     // context positions freed by going back to the turn's checkpoint (estimate)
    int think_strips = 0;
    // Prompt tokens evaluated, by what they were. New information: initial (system prompt and task), tool (output of
    // tools), mem (results of memory and experience lookups). Recomputation of what the model had already seen:
    // compact_evaluated (rebuild after compaction), strip (a turn's answer evaluated again after its deliberation was
    // dropped), fork (branch notes, fork outcomes, and everything a branch without inherited state evaluates again).
    long branch_prompt = 0;                                      // prompt tokens evaluated by branches
    long pf_initial = 0, pf_tool = 0, pf_mem = 0, pf_strip = 0, pf_fork = 0, pf_other = 0;
    // of the above and of compact_*: taken over from finished branches (the ledger counts those under the branch)
    long fold_pf_tool = 0, fold_pf_mem = 0, fold_pf_strip = 0, fold_pf_fork = 0, fold_pf_other = 0, fold_compact_evaluated = 0, fold_compact_reused = 0;
    int branch_plans = 0;                                        // forks whose branches got distinct lines of attack
    int branch_state_adopted = 0;                                // forks after which the agent continued in a branch's context
    // of compact_evaluated and compactions: those triggered by the stall verdict (the rest: by the context budget)
    long compact_evaluated_stall = 0, compactions_stall = 0;
    long compact_reused = 0, compact_evaluated = 0;              // prompt tokens served from a snapshot / evaluated at compactions
    int branches_pruned = 0, branches_restarted = 0;             // verifier search: ended for lack of progress, started in their place
    // budgeted thought fork
    struct BtfEval { int fork = 0, rung = 0, branch = 0; long generated = 0; int checks = 0, checks_passed = 0, last_check_exit = -1, changes = 0, files_seen = 0, same_error = 0;
                     double score = 0, rule_score = 0; std::string decision;
                     // semantic evaluation (empty / -1 when the rule was used or the evaluation could not be read)
                     std::string method = "rule", status, evidence, remaining, text; int facts = -1, refuted = -1, more = -1; long eval_generated = 0, eval_prefill = 0;
                     // measured only, never used for a decision: submit -> first token (queue + prompt evaluation), first token -> end, and
                     // what the fixed rule alone would have done with this branch at this checkpoint (-1: not a checkpoint decision)
                     double eval_first_token_s = 0, eval_decode_s = 0, eval_queue_s = 0; int kept = -1, rule_kept = -1; };
    struct BtfBranch { int fork = 0, branch = 0, sandbox = 0; std::string hypothesis, check, status, verdict, report; long generated = 0, prompt_evaluated = 0, inherited = 0; int rungs = 0;
                       std::string outcome;
                       // structured findings, kept separately whether or not the branch was adopted
                       std::vector<std::string> facts, refuted, failed, reproduce, next;
                       std::string changes_json, checks_json, artifact_dir; long patch_bytes = 0; long report_addr = 0, diff_addr = 0, checks_addr = 0; };
    std::vector<BtfEval> btf_evals;
    std::vector<BtfBranch> btf_branch_log;
    int btf_forks = 0, btf_skipped_no_budget = 0, btf_skipped_no_plan = 0, btf_branches = 0, btf_rungs = 0, btf_eliminated = 0;
    int btf_skipped_no_room = 0;
    int btf_skipped_live_state = 0, btf_skipped_no_isolation = 0, btf_hard_stops = 0, btf_isolated_branches = 0;
    int fork_skipped_live_state = 0, fork_skipped_no_isolation = 0;   // thought fork with branch_isolate
    int btf_eval_checkpoints = 0, btf_eval_changed = 0;   // checkpoints decided with at least one read evaluation; of which the set kept differs from the fixed rule's
    double btf_eval_s = 0;               // wall time of the evaluations (queue, prompt evaluation, generation)
    long btf_eval_generated = 0, btf_eval_prefill = 0, btf_plan_prefill = 0;   // prompt tokens of plans and evaluations: counted, not charged to the bound
    int btf_knowledge_facts = 0, btf_knowledge_refuted = 0;
    int btf_adopt_solved = 0, btf_adopt_partial = 0, btf_findings_only = 0;
    long btf_generated = 0, btf_plan_tokens = 0, btf_report_tokens = 0, btf_cap = 0, btf_prompt_evaluated = 0, btf_inherited = 0;
    double btf_s = 0;
    std::string btf_report;              // a branch's own findings when the runtime stopped it
    int thought_forks = 0, branches = 0, branches_stopped = 0;   // forks made, branches run, branches ended early
    long branch_generated = 0;           // tokens generated by branches
    long branch_inherited = 0;           // context tokens the branches received by fork, without prefill
    double branch_s = 0;                 // wall time spent in branch exploration (agent waiting)
    int branch_adopted = -1;             // index of the branch adopted by the last fork
    int stalls = 0;                      // rebuilds after a stretch without progress
    int stall_appends = 0;               // stalls answered by an appended notice (stall_append), no rebuild
    long avoided_read_chars = 0;         // text of file pages that were used without a read_file call
    int  out_refs = 0;                   // output_ref: results shown as a stub with a handle
    long out_ref_hidden_chars = 0;       //   bytes of them that were not shown
    int  out_ref_reads = 0;              //   out_read / out_grep calls that returned text
    double page_build_s = 0;             // time spent building file pages and the working memory at compactions
    long generated_tokens = 0, prompt_tokens = 0, cached_tokens = 0;
    double wall_s = 0, tool_s = 0, mem_s = 0, llm_s = 0;
    double first_ttft_s = -1;            // first model call of the agent: submit -> first generated token (waits for a shared prefix included)
    double wait_s = 0;                   // blocked waiting for tasks of other agents
    double rebuild_s = 0;                // rebuilding the context after compaction
    std::vector<std::string> files_changed;
    std::string last_test;               // tail of the last test run, with its exit status
    // Generated tokens by what they were spent on (a turn's tokens are apportioned by characters):
    //   code     content written to files          plan     reasoning and prose
    //   tool     other tool calls (read, run)      coord    spawn, fork, join, yield, send, receive, cancel, locks
    //   mem      memory operations                 discard  turns cut off or stopped, calls refused as repeats
    // rewrite is the part of `code` that replaced a file the same agent had already written in full.
    double tok_code = 0, tok_plan = 0, tok_tool = 0, tok_coord = 0, tok_mem = 0, tok_discard = 0, tok_rewrite = 0;
    int syscalls = 0, syscall_errors = 0;    // coordination calls made, and of those rejected as malformed
    double state_s[8] = {};              // seconds spent in each AgentState
};

// One agent of a runtime in the ledger: what the scheduler measured for its contexts, and its own counters as of
// its last finished turn. Entries are kept after the agent has ended. Measurement only.
struct LedgerEntry {
    AgentId id = 0, parent = 0, branch_of = 0;
    int task = -1;
    std::string role;                                // "lead", "branch", "worker", "subagent"
    std::shared_ptr<Account> main = std::make_shared<Account>();        // its conversation
    std::shared_ptr<Account> probe = std::make_shared<Account>();       // forks that answered a thinking-productivity probe
    std::shared_ptr<Account> fork_plan = std::make_shared<Account>();   // forks that named the lines of attack of a thought fork
    double t_start = 0, t_end = -1;                  // seconds on the runtime's clock; t_end < 0 while it runs
    std::mutex mu;                                   // guards the rest
    bool has_counters = false;                       // false until the agent has published once: its counters are unknown, not zero
    bool ended = false;
    AgentResult counters;
};

enum class Policy { CriticalPath, Fifo };

struct RuntimeConfig {
    std::string workspace;               // directory the file tools and the sandbox work in
    std::string sandbox_image;           // docker image for the `run` tool; empty disables `run`
    int run_timeout_s = 120;
    // Thought fork: command that judges a branch's workspace (run in it; exit status 0 = good). Must only use what
    // the agent may see (compiler, the project's own tests). Empty: the branch's own last test run counts.
    std::string verify_command;
    // Branch sandboxes, provided by the harness (benchmarks/harness/branch_sandbox.py): op is one of probe, create,
    // exec, diff, adopt, drop. probe: exit code = number of running processes a branch could not get a copy of
    // (< 0: no sandboxes available). Unset: the harness cannot isolate branches.
    std::function<std::pair<int, std::string>(const std::string & op, int sandbox, const std::string & command, int timeout_s)> remote_sandbox;
    std::string artifact_dir;            // where structured findings of branches are written ("": not written to disk)
    // Remote workspace: when set, every command and every file operation of the agents goes through this function
    // (command line, timeout in seconds) -> (exit status, output), and nothing touches the host's file system. The
    // other side is typically one task container of an evaluation harness; `workspace` is then its working
    // directory and paths are not confined to it (the container is the boundary).
    std::function<std::pair<int, std::string>(const std::string &, int)> remote_exec;
    // Which ready task starts first when there are more ready tasks than places, and which agent the scheduler
    // serves first: CriticalPath orders by the predicted generation still depending on a task (its own plus the
    // longest chain behind it); Fifo starts tasks in the order they were posted and gives all agents equal priority.
    ExperienceStore * experience = nullptr;      // shared by all runtimes of a server; nullptr: no experience memory
    std::string experience_kind;         // "" for all records, or only "episode" / "strategy" (comparison conditions)
    std::string experience_exclude;      // records of this source are never shown (a task does not see its own record)
    Policy policy = Policy::CriticalPath;
    int project = 0;                     // label only: which project this runtime belongs to (benchmarks)
    // Measurement only: called on the agent's thread when a turn's generation has ended and been counted, before
    // its tool calls run. (agent, its turn number, tokens generated in the turn, of which thinking, prompt tokens
    // of the turn, of which served by a snapshot, why the generation stopped)
    std::function<void(AgentId, int, long, long, long, long, const char *)> on_turn;
    // Measurement only: stalls, progress and compactions as they happen, on the agent's thread. (agent, its turn
    // number, event name, further members of the event as a JSON fragment `"key":value,...`). Nothing reads it back.
    std::function<void(AgentId, int, const char *, const std::string &)> on_event;
};

// ---- agent control block ----------------------------------------------------------------------------------------

enum class AgentState { Ready, Running, WaitIo, WaitChild, WaitMemory, Suspended, Completed, Failed };
const char * to_string(AgentState s);

struct ContextPage {                     // one stretch of an agent's physical context
    std::string kind;                    // "prefix", "inherited", "working_memory", "digest", "turns"
    int  tokens = 0;
    Addr first = 0, last = 0;            // the archived segments it renders (0: not from the archive)
    bool shared = false;                 // held by other contexts or a parked snapshot as well
};

struct AgentControlBlock {
    AgentId id = 0, parent = 0;
    int task = -1;                       // task id on the board, -1 for an agent that was not started for a task
    std::string task_key;
    AgentState state = AgentState::Ready;
    std::vector<int> deps;               // tasks its task waited for
    std::vector<int> children;           // tasks it posted that are not finished
    // context
    std::vector<ContextPage> pages;      // page table of the physical context
    CtxId ctx = -1;
    int seq = -1;                        // backend sequence: KV stream and recurrent-state slot
    int ctx_tokens = 0, ctx_shared_tokens = 0, context_budget = 0;
    size_t state_bytes = 0;              // serialized KV + recurrent state of the sequence
    bool forked = false;                 // started as a copy of its parent's context
    int compactions = 0;
    // memory
    std::vector<Addr> pins, requests;
    Addr first_turn = 0, last_turn = 0;
    // files
    std::vector<std::string> owned, locks, changed;
    // budgets
    long tokens_used = 0, token_budget = 0, tools_used = 0, tool_budget = 0;
    int priority = 0;
    // delivery
    int pending_tool_results = 0, pending_child_results = 0, pending_messages = 0;
    double state_s[8] = {};
    std::string notes;
};

struct StateEvent {
    double t;                            // seconds since the runtime started
    AgentId agent;
    AgentState state;
};

// ---- task board -------------------------------------------------------------------------------------------------

enum class TaskState { Pending, Running, Done, Failed, Cancelled };
const char * to_string(TaskState s);

struct Task {
    int id = 0;
    std::string key;                     // the name the lead gave it
    std::string title, instructions;
    std::vector<std::string> files;      // owned while the task is pending or running
    std::vector<int> deps;               // task ids, including the ones added for overlapping files
    AgentId lead = 0, worker = 0;
    TaskState state = TaskState::Pending;
    bool delivered = false;              // result already shown to the lead
    double t_created = 0, t_start = 0, t_end = 0;
    AgentResult result;                  // of the worker
    Addr addr_first = 0, addr_last = 0;  // the worker's timeline in memory
    std::vector<std::string> after;      // ids it was posted to run after
    bool staged = false;                 // posted in the lead's current turn, not committed yet
    bool fork = false;                   // the worker is a copy of the lead's context
    bool followed_up = false;            // research: the runtime has posted a follow-up for it (or decided not to)
    bool followup = false;               // research: this task is such a follow-up
    std::string area;                    // research: the area it belongs to ("": none)
    bool area_inherited = false;         // research: its forked context already holds the area's common message (fork of the area node)
    AgentId branch_of = 0;               // research: the worker from whose state this specialist was forked (Runtime::branch); 0: none
    CtxId held_ctx = -1;                 // the forked context while the task waits for its dependencies
    std::string fork_sep;
    long est_tokens = 0;                 // predicted generation
    long cp_tokens = 0;                  // predicted generation on the longest chain from this task to the end
};

// What the runtime measured about coordination, summed since the last reset_metrics().
struct RuntimeMetrics {
    long lead_generated = 0, worker_generated = 0;
    long comm_tokens = 0;                // briefs given to workers plus results handed back
    int plans = 0, plans_declined = 0, tasks = 0, tasks_done = 0, tasks_failed = 0;
    int workers_peak = 0;
    double lead_wait_s = 0, worker_s = 0, rebuild_s = 0, tool_s = 0, mem_s = 0;
    int repeat_calls = 0, ownership_refusals = 0, lock_waits = 0;
    double lock_wait_s = 0;
    double tok_code = 0, tok_plan = 0, tok_tool = 0, tok_coord = 0, tok_mem = 0, tok_discard = 0, tok_rewrite = 0;
    long failed_task_tokens = 0;         // generated by workers whose task failed or was cancelled
    int syscalls = 0, syscall_errors = 0, forks = 0, spawns = 0;
    long fork_inherited_tokens = 0;      // context tokens children received by fork, without prefill
    // research areas (AgentConfig::research_hier): nodes built, prompt tokens the runtime submitted for them (each
    // area's common message once), time to fetch the documents and to evaluate the nodes
    int areas = 0, area_leaves = 0;
    int branches = 0;                    // specialists forked from a worker's state during execution (Runtime::branch)
    long branch_inherited_tokens = 0;    // context tokens they received by that fork
    long area_node_tokens = 0, area_node_cached = 0;
    double area_load_s = 0, area_prefill_s = 0;
    long worker_prefill = 0;             // prompt tokens workers evaluated themselves
    double state_s[8] = {};              // agent-seconds by state, agents that have ended or reported
    int files_touched_by_several = 0;    // files written by more than one agent (duplicated or conflicting work)
};

// Learns which archived addresses get read after which queries, and proposes addresses for a new query.
// A proposal is a hint to look at an address, never evidence about its content.
class AddressPredictor {
public:
    void observe(const std::string & query, Addr addr);
    std::vector<std::pair<Addr, float>> predict(const std::string & query, int k) const;
    size_t keys() const;
    size_t bytes() const;                // rough size of the table in RAM
    uint64_t proposals = 0, proposals_used = 0;   // bookkeeping for the ablation: proposed vs. then read
private:
    mutable std::mutex mu_;
    std::map<std::string, std::map<Addr, float>> table_;       // term or bigram -> address -> weight
};

class Agent {
public:
    AgentId id() const { return id_; }
    AgentId parent() const { return parent_; }
    Runtime & runtime() { return rt_; }
    const AgentConfig & config() const { return cfg_; }
    std::set<Addr> & pins() { return pins_; }
    std::string & notes() { return notes_; }
    AgentResult & result() { return res_; }
    std::map<std::string, Addr> & files() { return files_; }
    bool cancelled() const { return cancel_.load(); }
    AgentState state() const { return state_.load(); }
    const std::set<std::string> & locks() const { return locks_; }   // own thread only
    void set_state(AgentState s);        // any thread
    std::string last_query;              // for the address predictor
    std::set<Addr> proposed;

private:
    friend class Runtime;
    Agent(Runtime & rt, AgentId id, AgentId parent, const AgentConfig & cfg) : rt_(rt), id_(id), parent_(parent), cfg_(cfg) {}
    void run(const std::string & task, CtxId fork_from);
    void compact(const std::string & task, const std::string & notice = "");
    std::string digest(Addr addr, size_t budget_chars) const;
    void account_states();               // add the time in the current state to the result
    void publish(int ctx_tokens);        // own thread: refresh the control block


    Runtime & rt_;
    AgentId id_, parent_;
    AgentConfig cfg_;
    CtxId ctx_ = -1;
    std::set<Addr> pins_;
    std::string notes_;
    std::vector<Addr> turns_;            // archived segments of this agent's conversation, oldest first
    std::vector<Addr> requests_;         // the requests it was given (persistent agents)
    std::map<std::string, Addr> files_;  // files it changed -> address of the last change
    std::map<std::string, Addr> recent_calls_;   // tool calls made since the last change of anything
    AgentResult res_;
    std::shared_ptr<LedgerEntry> led_;       // set by the runtime at spawn
    void ledger_publish(bool ended = false); // own thread: copy the counters to the ledger entry
    std::atomic<bool> cancel_{false};
    std::atomic<long> rung_limit_{0};        // budgeted fork: generated tokens after which this branch waits at its turn boundary (0: no limit)
    std::atomic<bool> paused_{false}, wrap_up_{false};   // waiting there; told to state its findings and end
    std::atomic<long> hard_limit_{0};        // budgeted fork: generated tokens this branch may reach at all (its share of the fork's budget)
    std::atomic<long> report_limit_{0};      // tokens its findings may take
    std::string gate_tail_;                  // what is not yet evaluated in its context while it waits (for an evaluation from its state)
    std::thread th_;
    std::string inbox_;
    std::mutex inbox_mu_;
    std::promise<AgentResult> done_;
    std::shared_future<AgentResult> fut_;
    std::condition_variable cv_;         // with inbox_mu_: the next request of a persistent agent
    std::string next_task_;
    bool has_next_ = false, closing_ = false;
    std::atomic<AgentState> state_{AgentState::Ready};
    std::mutex state_mu_;
    Clock::time_point state_since_ = Clock::now();
    std::vector<ContextPage> pages_;
    std::string sep_;                    // what closes the previous assistant turn before the next message
    std::string current_request_;
    Addr parent_request_ = 0;
    std::set<std::string> written_whole_;    // files this agent wrote with write_file
    struct FileView {                    // what the runtime knows about one file the agent read or wrote
        std::string text;                // content at the last whole read or after the agent's last change
        uint64_t hash = 0;               // version: hash of that content
        long stamp = 0;                  // size and modification time then
        int  lines = 0, reads = 0, writes = 0;
        int  interval = 0;               // compaction interval of the last access
        int  seq = 0;                    // order of the last access
        bool in_view = false;            // its text is in the physical context
        bool used = false;               // touched since it was put in view by a compaction
        bool whole = false;              // text is the whole file
        std::string note;                // "changed on disk since you read it (+a -b lines)"
    };
    struct TestRun { std::string command, summary; int exit = 0; Addr addr = 0; };
    struct Attempt { std::string what, error; Addr addr = 0; };
    std::map<std::string, FileView> views_;
    std::map<Addr, std::string> view_addr_;  // archived read result -> path (digest shows a reference, not the text)
    std::vector<std::string> changes_;       // file operations of this agent, oldest first
    std::vector<TestRun> tests_;
    std::vector<Attempt> failed_;
    std::map<std::string, int> window_calls_;    // tool calls since the last progress, by target
    std::string last_file_;                  // previous file accessed (for the successor statistics)
    int access_seq_ = 0, turns_since_progress_ = 0;
    bool branched_ = false;
    int air_stage_ = 0;
    bool last_fail_ = false, last_simple_ = false;               // what the previous turn's tool calls were like
    Token think_end_ = -1;
    long pc_tool_ = 0, pc_mem_ = 0, pc_fork_ = 0, pc_init_ = 0;   // characters of the pending prompt by kind
    CtxId kept_ctx_ = -1;                    // keep_ctx: the context at the end of the run
    std::string kept_sep_;
    std::string log_, log_new_;              // stable_prefix: activity log (append-only) and lines not yet in it
    std::unordered_set<uint64_t> think_seen_;    // 8-token sequences of earlier thinking (repetition check)
    long think_forced_ = 0;
    std::atomic<int> live_stall_{0};
    std::atomic<int> live_same_error_{0};         // turns since the last progress, readable by the runtime's threads                  // a thought fork was made for the current request
    void touch_file(const std::string & rel, bool whole_read, bool wrote, Addr a_res);
    void note_progress(const char * kind = nullptr);            // kind: what the progress was (logged); nullptr: a reset, not progress
    void emit_event(const char * event, const std::string & members);   // measurement only (RuntimeConfig::on_event)
    int ev_len_ = 0, ev_len_max_ = 0;                            // measurement only: context length last seen at a turn boundary, and its largest value
    std::string working_memory(std::string * pages, long room_chars);
    int interval_ = 0, reads_interval_ = 0, rereads_interval_ = 0;
    std::set<std::string> locks_;
    std::atomic<int> pending_tools_{0};
    AgentControlBlock acb_;              // guarded by state_mu_
    int staged_ = 0;
};

class Runtime {
public:
    Runtime(Scheduler & sched, MemoryStore & mem, const RuntimeConfig & cfg);
    ~Runtime();

    // Starts an agent on its own thread and returns at once. parent = 0 for a top-level agent.
    AgentId spawn(AgentId parent, const std::string & task, const AgentConfig & cfg);
    std::shared_future<AgentResult> future(AgentId id);                // result of the request in progress
    AgentResult join(AgentId id) { return future(id).get(); }
    // Persistent agents: give the next request in the same conversation and wait for its answer. Counters in the
    // result are cumulative over the agent's life.
    AgentResult ask(AgentId id, const std::string & text);
    void close(AgentId id);
    void cancel(AgentId id);
    void send(AgentId to, AgentId from, const std::string & text);     // delivered at the recipient's next turn

    // ---- control blocks ----
    AgentControlBlock acb(AgentId id, bool with_state_bytes = false);
    std::vector<AgentId> agent_ids();
    std::string ps();                                                  // one line per agent, like ps(1)
    std::vector<StateEvent> events();                                  // every state transition so far
    double now() const { return seconds_since(t0_); }

    // ---- task board ----
    // Native entry: registers a whole plan (JSON array of tasks) for `lead` and starts what can start. Used by
    // programs that already have a task graph; the model posts tasks one by one with spawn and fork instead.
    std::string plan(Agent & lead, const std::string & tasks_json);
    std::string plan(AgentId lead, const std::string & tasks_json);
    // One task posted by the lead in its current turn; nothing starts until commit().
    std::string stage(Agent & lead, const std::string & key, const std::string & instructions, const std::string & files,
                      const std::string & after, const std::string & size, bool fork, const std::string & area = "");
    // Research areas. An area is a group of sub-questions that need the same documents. open_areas() obtains the
    // documents of every area through the loader (once per area), and, when the lead has research_hier and shares by
    // fork, builds one context per area: a fork of the lead's context that evaluates the area's common message (all
    // areas in one scheduler pass). Tasks staged with that area are forks of the node. The nodes are released when
    // the lead's turn is committed: their pages live on in the leaves (copy on write) and are freed with the last leaf.
    // Returns "ok" or an error text. No new manager: Scheduler::create(parent) and a job with max_tokens 0.
    struct AreaSpec { std::string key, title; std::vector<std::string> urls; std::string text; };
    std::string open_areas(Agent & lead, const std::vector<AreaSpec> & specs);
    // urls of each area -> the quoted text of each area (untrusted external data, already delimited); *error on failure
    // Dynamic knowledge branching: a specialist forked from the state of the research worker `from` as it stands now.
    // The task belongs to the worker's lead (results go there; the specialist outlives the worker). "ok" or an error.
    std::string branch(Agent & from, const std::string & key, const std::string & instructions);
    // Ends the group of specialists forked from `parent`: every active one is cancelled and its context released.
    // Returns how many were ended.
    int end_group(AgentId lead, AgentId parent);
    using AreaLoader = std::function<std::vector<std::string>(const std::vector<std::vector<std::string>> & urls, std::string * error)>;
    void set_area_loader(AreaLoader f) { area_loader_ = std::move(f); }
    // End of the lead's turn: checks the staged tasks as a graph, decides places, starts what is ready.
    std::string commit(Agent & lead);
    // File locks: blocks while another agent holds the path. Returns "" or an error text.
    std::string lock_file(Agent & ag, const std::string & rel_path);
    std::string unlock_file(Agent & ag, const std::string & rel_path);
    // Blocks until a message for `ag` or a result of one of its tasks is waiting, or nobody is left who could send one.
    void wait_event(Agent & ag);
    std::string take_inbox(Agent & ag);
    AgentId find_agent(Agent & from, const std::string & name);        // "lead", "parent" or a task key
    std::string board(AgentId lead, bool only_active = false);
    std::string collect_finished(AgentId lead);                        // results not yet shown to the lead
    bool has_active_tasks(AgentId lead);
    void wait_tasks(Agent & lead, bool all);                           // blocks the lead's thread, not the GPU
    std::string cancel_task(AgentId lead, const std::string & key);
    // Research: posts a follow-up task for every finished task of `lead` that failed or reported insufficient
    // information and has none yet. Returns how many were started.
    int research_followups(Agent & lead);
    // who may write `path` right now: 0 if nobody owns it, else the owning task's id (and its worker)
    int owner_of(const std::string & path, AgentId * worker = nullptr);
    std::vector<Task> tasks();
    int workers_running() { std::lock_guard<std::recursive_mutex> lk(mu_); return workers_running_; }

    // ---- budgets: shared by every agent of this runtime ----
    void set_budget(long generated_tokens, double seconds, long tool_calls = 0);   // 0 = unlimited; restarts the clock and the counts
    bool over_budget() const;
    long budget_tokens_left() const;
    void add_generated(long n, bool is_worker);
    void add_tool_call() { tools_used_++; }
    long generated_used() const { return gen_used_.load(); }
    long tool_calls_used() const { return tools_used_.load(); }

    RuntimeMetrics metrics();
    std::vector<std::shared_ptr<LedgerEntry>> ledger();                // every agent this runtime has started, in order
    std::shared_ptr<Account> session_account() { return session_acct_; }   // GPU passes any of its agents took part in, each once
    void reset_metrics();

    void add_tool(Tool t);
    std::string system_prompt(const AgentConfig & cfg) const;          // the shared prefix text

    Scheduler & sched() { return sched_; }
    MemoryStore & mem() { return mem_; }
    AddressPredictor & predictor() { return predictor_; }
    const RuntimeConfig & config() const { return cfg_; }

    // sandboxed shell in the workspace; returns exit status and combined output
    std::pair<int, std::string> shell(const std::string & command, int timeout_s);
    std::string resolve(const std::string & path) const;               // workspace-confined absolute path, or ""
    std::string relative(const std::string & abs) const;
    void note_write(const std::string & rel_path, AgentId who);
    // access statistics shared by the agents of a runtime: which file is accessed after which
    void note_file_order(const std::string & from, const std::string & to);
    // Runs `n` branches from context `from` (or from scratch when !share) and applies the best one's workspace.
    // Returns what the agent is told about the outcome. Blocks the calling agent's thread.
    Experience experience_record(AgentId id);    // what the runtime observed of this agent's work, as a record
    std::string thought_fork(Agent & lead, CtxId from, const std::string & history_tail, const std::string & request, int n, bool share,
                             CtxId * adopted_ctx = nullptr, std::string * adopted_sep = nullptr);
    std::string budgeted_fork(Agent & lead, CtxId from, const std::string & history_tail, int n, CtxId * adopted_ctx, std::string * adopted_sep);
    long btf_cap(const AgentConfig & c) const;   // generated tokens all budgeted forks of this runtime may spend (0: no budget known, no fork)
    std::atomic<long> btf_used_{0};
    std::atomic<int> next_sandbox_{1};
    // Knowledge of this task only (verified facts and refuted hypotheses found by branches). It lives and dies with
    // the runtime of one session and is never written to the experience store.
    struct Knowledge { std::string kind, text, evidence; bool checked = false; int fork = 0, branch = 0; };
    std::vector<Knowledge> knowledge_;
    std::string knowledge_text(size_t max_chars) const;
    void add_knowledge(const Knowledge & k);
    int fork_isolation(const AgentConfig & c);
    int free_contexts(const AgentConfig & c);
    std::pair<int, std::string> rexec(const std::string & command, int timeout_s);   // in the calling agent's sandbox, if it has one
    static thread_local int tl_sandbox;
    int branch_count(const Agent & lead, CtxId from);    // adaptive number of branches for a fork now (< 2: do not fork)
    std::string branch_dir(int k) const;         // as the tools address it
    static thread_local std::string tl_root;     // workspace root of the agent running on this thread ("": the workspace)
    int  file_successor(const std::string & from, const std::string & to);

private:
    friend class Agent;
    void builtin_tools();
    const Tool * find_tool(const std::string & name, const AgentConfig & cfg) const;
    void dispatch();                                                   // start workers for ready tasks (mu_ held)
    void compute_paths();                                              // est_tokens -> cp_tokens over the task graph
    void record_state(AgentId id, AgentState s);
    void on_worker_done(Agent & worker);
    int places(const Agent & lead, int plan_width);
    std::string result_block(const Task & t) const;

    Scheduler & sched_;
    MemoryStore & mem_;
    RuntimeConfig cfg_;
    AddressPredictor predictor_;
    std::vector<Tool> tools_;
    std::recursive_mutex mu_;
    std::condition_variable_any task_cv_;
    std::map<AgentId, std::unique_ptr<Agent>> agents_;
    std::map<AgentId, int> lead_places_;
    std::vector<Task> tasks_;
    struct Area { AgentId lead = 0; std::string key, message; CtxId node = -1; int node_tokens = 0; };
    std::vector<Area> areas_;            // research areas of the leads (open_areas)
    AreaLoader area_loader_;
    void close_areas(AgentId lead);      // releases the area nodes of `lead` (called with mu_ held)
    std::map<std::string, std::set<AgentId>> writers_;                 // file -> agents that wrote it
    std::map<std::string, AgentId> locks_;                             // explicit file locks
    std::map<AgentId, std::string> lock_wait_;                         // agent -> path it is blocked on
    std::vector<StateEvent> events_;
    std::mutex ev_mu_;
    Clock::time_point t0_ = Clock::now();
    double est_ratio_ = 1.0;                                           // actual / predicted generation of finished tasks
    RuntimeMetrics met_;
    std::vector<std::shared_ptr<LedgerEntry>> ledger_;                 // guarded by mu_
    std::shared_ptr<Account> session_acct_ = std::make_shared<Account>();
    int workers_running_ = 0;
    std::atomic<AgentId> next_id_{1};
    std::atomic<long> gen_used_{0};
    std::atomic<long> tools_used_{0};
    long gen_budget_ = 0, tool_budget_ = 0;
    double time_budget_ = 0;
    Clock::time_point budget_t0_ = Clock::now();
    std::string container_;              // sandbox container name, started lazily
    std::mutex sandbox_mu_;
    // file access of the tools: local file system, or shell commands on the remote side
    bool fs_read(const std::string & abs, std::string * out);
    bool fs_write(const std::string & abs, const std::string & content);
    bool fs_remove(const std::string & abs);
    std::string fs_list(const std::string & abs);
    std::atomic<int> bg_seq_{0};
    std::map<std::string, std::map<std::string, int>> file_next_;
public:
    long fs_stamp(const std::string & abs);  // size and modification time in one number; 0: no such file
    bool remote() const { return (bool) cfg_.remote_exec; }
    bool fs_read_text(const std::string & abs, std::string * out) { return fs_read(abs, out); }
private:
};

}  // namespace housho
