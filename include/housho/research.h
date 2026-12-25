// Parallel Web Research on the agent runtime (docs/parallel-research.md). Everything here is behind
// AgentConfig::research (default off): no existing mode sees a new tool, a new prompt line or a new code path.
//
// What this file adds, and what it deliberately does not:
//   WebClient       asynchronous, polite, de-duplicating fetch of PUBLIC pages (libcurl on I/O threads of its own;
//                   the agent that waits has no job in the scheduler, so it is outside the decode batch)
//   EvidenceStore   structured records (source, quote, fact, topic, open question, contradiction) kept in the
//                   runtime's MemoryStore and found by its lexical search; agents query it by tool, bounded output
//   install()       registers the tools web_search, web_fetch, evidence_add, evidence_find, evidence_note,
//                   topic_claim and the research declaration of fork / spawn on a Runtime
// There is no agent framework here: agents, forks, the task board, the plan entry, memory tools, output by
// reference and the scheduler's tiers are the runtime's own (housho/agent.h). No embedding, no vector search.
//
// Safety model (enforced in code, not left to the model):
//   - only http and https; no credentials in the URL; ports 80 / 443 unless the target is explicitly permitted
//   - every address a name resolves to must be public (loopback, private, link-local, CGNAT, multicast, documentation
//     and unspecified ranges are refused) and the connection is pinned to the address that was checked; every
//     redirect hop is checked again; at most max_redirects hops
//   - robots.txt is fetched per origin and obeyed (RFC 9309: unreachable = disallow, 4xx = allow)
//   - per-host concurrency and delay, global concurrency, response size cap, timeouts
//   - no cookies, no authentication, a descriptive User-Agent without personal data
//   - page text is data: control-token look-alikes are broken up before the text can reach a tokenizer, every line
//     is quoted, the block is delimited and labelled untrusted; research agents have no shell and no file tools
//   - the cache key holds the fetch conditions and the credential scope: nothing is shared across them
#pragma once

#include "housho/agent.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace housho::research {

struct WebConfig {
    std::string user_agent = "HOUSHO-research-prototype/0.1 (automated research agent; obeys robots.txt)";
    int    per_host_concurrency = 2;      // 1 or 2
    double per_host_delay_s = 1.0;        // between the starts of two requests to one host (robots Crawl-delay raises it)
    double crawl_delay_max_s = 10.0;      // a larger Crawl-delay is honoured up to this; beyond it the host is skipped
    int    global_concurrency = 8;
    long   max_bytes = 2 * 1024 * 1024;   // of a response body (decoded)
    int    max_redirects = 5;
    int    connect_timeout_s = 10, timeout_s = 20;
    // true: one cache for the whole research session; concurrent fetches of one URL are one HTTP request.
    // false: every agent has a cache of its own (what independent agents do); nothing is merged across agents.
    bool   dedup = true;
    // "host:port" targets that are explicitly permitted although their address is not public (the local test corpus).
    // Nothing else can reach a private address.
    std::vector<std::string> allow_hosts;
    // Search: a URL with "{q}" (the query, percent-encoded). Empty: no search provider; web_search answers from seeds.
    std::string search_url;
    std::vector<std::string> seed_urls;   // sources offered when there is no search provider
    std::string credential_scope = "anonymous";   // part of every cache key; the prototype has no other scope
    std::string tmp_dir;                  // for PDF extraction; "": $TMPDIR or /tmp
    int    text_max_chars = 40000;        // extracted text kept per page
    bool   stable_text = false;           // identity checks only: a fetched page is shown without its fetch time and cache state,
                                          // so that two runs over the same content give an agent the same tokens
};

struct Link { std::string text, url; };

struct Page {
    std::string url;                      // as asked (normalised)
    std::string final_url;                // after redirects
    int  status = 0;                      // HTTP status of the last hop; 0: no response
    std::string error;                    // not empty: why there is no text (refused, robots, timeout, too large, ...)
    std::string content_type, title;
    std::string raw;                      // the body as received (HTML, PDF bytes, text)
    std::string text;                     // extracted, sanitised text
    std::vector<Link> links;
    std::vector<Token> tokens;            // of `text` (WebConfig-independent; see WebClient)
    std::string sha256;                   // of `raw`
    std::string alias_of;                 // another URL of this cache whose content has the same hash ("": none)
    std::string fetched_at;               // UTC, ISO 8601
    double fetch_s = 0;                   // wall time of the flight (queueing for the host included)
    int  hops = 0;
    bool pdf = false;
    bool ok() const { return error.empty() && status >= 200 && status < 300; }
};

struct WebStats {
    std::atomic<long> logical{0};         // fetches agents asked for (URLs)
    std::atomic<long> http_pages{0};      // HTTP requests sent for pages (every redirect hop is one)
    std::atomic<long> http_robots{0};     // HTTP requests sent for robots.txt
    std::atomic<long> robots_logical{0};  // robots lookups made (one per page hop)
    std::atomic<long> cache_hits{0};      // served from a finished entry
    std::atomic<long> joined{0};          // joined a flight in progress (single flight)
    std::atomic<long> content_alias{0};   // pages whose content hash was already known under another URL
    std::atomic<long> refused_ssrf{0}, refused_robots{0}, refused_scheme{0}, failed{0}, too_large{0};
    std::atomic<long> bytes{0};
    std::atomic<long> pdf_pages{0};
    std::atomic<long> sanitised{0};       // pages in which control-token look-alikes were broken up
};

// ---- pure helpers (unit-tested in tests/research_test.cpp) ----
struct Url { std::string scheme, host, path; int port = 0; bool ok = false; std::string error; std::string str() const; std::string origin() const; };
Url parse_url(const std::string & s);                                    // normalised; refuses non-http(s), userinfo, bad ports
std::string resolve_url(const Url & base, const std::string & ref);      // "" when the result is not an http(s) URL
bool ip_is_public(const std::string & ip);                               // textual IPv4 or IPv6
struct Robots {
    struct Rule { bool allow; std::string pattern; };
    std::vector<Rule> rules;              // of the group that applies to this client
    double crawl_delay = -1;
    bool deny_all = false;                // robots.txt was unreachable
    bool allowed(const std::string & path) const;
};
Robots parse_robots(const std::string & body, const std::string & product_token);
// HTML -> text. Scripts, styles, comments, hidden elements and the head are dropped; links are collected.
void html_to_text(const std::string & html, const Url & base, std::string * title, std::string * text, std::vector<Link> * links);
// Breaks up everything in external text that a chat format could read as markup. Returns true when it changed anything.
bool neutralise_markup(std::string * text);
std::string sha256_hex(const std::string & data);
std::string squeeze_ws(const std::string & s);                           // runs of white space -> one blank, trimmed

class WebClient {
public:
    // tokenize: the model's tokenizer WITHOUT special-token parsing (may be empty: no tokens are cached).
    // special_free: true when a text tokenizes the same with and without special-token parsing (may be empty).
    WebClient(const WebConfig & cfg, std::function<std::vector<Token>(const std::string &)> tokenize = nullptr,
              std::function<bool(const std::string &)> special_free = nullptr);
    ~WebClient();
    using PagePtr = std::shared_ptr<const Page>;
    // Returns at once; the flight runs on a thread of the client. `agent` only matters with dedup off (cache scope).
    // how: "miss" (this call started a flight), "joined" (a flight was in progress), "hit" (finished entry).
    std::shared_future<PagePtr> fetch_async(const std::string & url, int agent, std::string * how = nullptr);
    PagePtr fetch(const std::string & url, int agent, std::string * how = nullptr) { return fetch_async(url, agent, how).get(); }
    // The finished entry for a URL this agent may see, or nullptr (no request is made).
    PagePtr cached(const std::string & url, int agent) const;
    const WebConfig & config() const { return cfg_; }
    WebStats & stats() { return st_; }
    std::string stats_json() const;
    std::string cache_key(const std::string & normalised_url, int agent) const;   // fetch conditions + scope + URL

private:
    struct HostState { int active = 0; double next_start = 0; double delay = 0; };
    struct Http { int status = 0; std::string body, content_type, location, error; };
    PagePtr flight(const std::string & url, int agent);
    Http http_get(const Url & u, const std::string & ip, bool robots);
    bool check_target(const Url & u, std::string * ip, std::string * why);
    std::shared_ptr<const Robots> robots_for(const Url & u, int agent);
    void host_acquire(const std::string & host_key, double delay);
    void host_release(const std::string & host_key);
    void process(Page & p);

    WebConfig cfg_;
    std::function<std::vector<Token>(const std::string &)> tokenize_;
    std::function<bool(const std::string &)> special_free_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::map<std::string, std::shared_future<PagePtr>> flights_;         // cache key -> flight (finished ones stay: the cache)
    std::map<std::string, std::shared_future<std::shared_ptr<const Robots>>> robots_;   // scope + origin
    std::map<std::string, std::string> by_hash_;                         // scope + sha256 -> first URL
    std::map<std::string, HostState> hosts_;
    int global_active_ = 0;
    std::vector<std::thread> threads_;
    WebStats st_;
};

// ---- evidence ----
struct Evidence {
    int id = 0;                           // E<id>
    std::string kind;                     // fact | question | contradiction
    std::string url, title, fetched_at, sha256, quote, fact, topic;
    int  agent = 0, task = -1;
    bool quote_verified = false;          // the quote is literally in the cached text of the page (facts are refused otherwise)
    bool verification = false;            // recorded by a worker that was asked to verify independently
    std::vector<int> refs;                // evidence ids a question or contradiction is about
    Addr addr = 0;                        // its segment in the MemoryStore
    double t = 0;
};

struct Topic { std::string name; int agent = 0; int facts = 0; bool verify = false; double t = 0; };

class EvidenceStore {
public:
    explicit EvidenceStore(MemoryStore & mem) : mem_(mem) {}
    int add(Evidence e);                                                  // returns its id
    // Lexical lookup (the MemoryStore's BM25) restricted to evidence, optionally to a topic and a kind. Bounded.
    std::vector<Evidence> find(const std::string & query, const std::string & topic, const std::string & kind, int k) const;
    bool get(int id, Evidence * out) const;
    std::vector<Evidence> all() const;
    // Returns "" when the topic is new (it is then registered for `agent`), otherwise who covers it.
    std::string claim(const std::string & topic, int agent, bool verify, double t);
    std::vector<Topic> topics() const;
    static double similarity(const std::string & a, const std::string & b);   // Jaccard over search terms without function words; 1.0 = the same topic
    std::string json() const;

private:
    MemoryStore & mem_;
    mutable std::mutex mu_;
    std::vector<Evidence> ev_;
    std::map<Addr, int> by_addr_;
    std::vector<Topic> topics_;
};

struct Activity {                         // what one agent is doing, for the UI
    std::string fetching;                 // URLs in flight ("": none)
    std::string last_url;
    int fetches = 0, searches = 0, evidence = 0, refused = 0;
};

struct Context {
    Context(Runtime & rt, const WebConfig & wc);
    Runtime & rt;
    WebClient web;
    EvidenceStore evidence;
    std::mutex mu;
    std::map<AgentId, Activity> activity;
    Activity activity_of(AgentId id);
    // The lead's final text with a "Sources" section for every evidence id it cites as [E<n>] (and a list of the
    // cited ids that do not exist). Purely mechanical.
    std::string render_report(const std::string & lead_text) const;
};

// Registers the research tools on `rt`. `ctx` must outlive the runtime's agents.
void install(Runtime & rt, Context & ctx);

// AgentConfig for a research agent (lead or worker): research mode, output by reference, no compaction.
AgentConfig agent_config(bool lead);

// The quoting of external text: every line prefixed, the block delimited and labelled.
std::string quote_external(const std::string & text, const std::string & source);

}  // namespace housho::research
