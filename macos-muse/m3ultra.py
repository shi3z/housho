#!/usr/bin/env python3
"""m3ultra.py — M3 Ultra 512GB 向けマルチエージェント拡張

M4 Max 向けの agent.py を継承し、512GB Unified Memory を活かした機能を追加:
- 複数エージェントの並列実行 (AgentPool)
- 思考フォーク (ThoughtFork) - 推論の途中で分岐して並列探索
- セッションプール - 多数のセッションを効率的に管理
- 継続的バッチング - GPU 使用率を最大化

agent.py との互換性:
- 単一エージェントモードは agent.py と完全互換
- Server クラスは agent.py のものをそのまま使用
- ツール定義も共通

使い方:
  ./m3ultra.py -C ~/work/project -p "タスク"      # 単一エージェント (agent.py 互換)
  ./m3ultra.py -C ~/work/project --multi 4       # 4 エージェント並列で対話
  ./m3ultra.py -C ~/work/project --fork -p "複雑なタスク"  # 思考フォーク有効
"""

import argparse
import atexit
import copy
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

# agent.py から必要なクラスをインポート
from agent import (
    Agent, Server, Permissions, Tools,
    TOOL_SPECS, SYSTEM_PROMPT, STATE_DIR,
    c, estimate_tokens, ContextFull, RepetitionLoop, Cancelled,
    MAX_ROUNDS_NONINTERACTIVE
)

# ---------------------------------------------------------------- 設定

M3_ULTRA_MEMORY_GB = 512
# 512GB あれば 131072 コンテキストのセッションを多数保持できる
# 1 セッションあたり約 1-2GB (131K コンテキスト、float16 KV キャッシュ)
# 保守的に 50 セッションまで
MAX_CONCURRENT_SESSIONS = 50
# デフォルトの並列エージェント数
DEFAULT_MULTI_AGENTS = 4
# 思考フォークの最大分岐数
MAX_FORK_BRANCHES = 4


# ---------------------------------------------------------------- セッションプール

@dataclass
class SessionInfo:
    """セッション管理情報"""
    session_id: str
    agent_id: str
    created_at: float
    last_used: float
    total_tokens: int = 0
    is_active: bool = True


class SessionPool:
    """複数セッションを効率的に管理するプール

    512GB メモリを活かして多数のセッションを保持しつつ、
    アイドル時間の長いセッションを優先的に解放する
    """

    def __init__(self, server: Server, max_sessions: int = MAX_CONCURRENT_SESSIONS):
        self.server = server
        self.max_sessions = max_sessions
        self.sessions: dict[str, SessionInfo] = {}
        self.lock = threading.Lock()

    def acquire(self, agent_id: str) -> str:
        """エージェント用の新しいセッションを取得"""
        with self.lock:
            if len(self.sessions) >= self.max_sessions:
                self._evict_oldest()

            session_id = f"m3u-{agent_id}-{uuid.uuid4().hex[:8]}"
            now = time.time()
            self.sessions[session_id] = SessionInfo(
                session_id=session_id,
                agent_id=agent_id,
                created_at=now,
                last_used=now
            )
            return session_id

    def release(self, session_id: str):
        """セッションを解放"""
        with self.lock:
            if session_id in self.sessions:
                self.server.close_session(session_id)
                del self.sessions[session_id]

    def touch(self, session_id: str, total_tokens: int = 0):
        """セッションの使用時刻を更新"""
        with self.lock:
            if session_id in self.sessions:
                self.sessions[session_id].last_used = time.time()
                if total_tokens:
                    self.sessions[session_id].total_tokens = total_tokens

    def fork(self, source_session_id: str, agent_id: str) -> str:
        """セッションをフォークして新しいセッションを作成

        注: muse-inference は session_id でサーバー側の KV キャッシュを管理するが、
        フォーク機能は標準 API にはない。ここでは同じ履歴を持つ新セッションを作成し、
        初回リクエストで全履歴を再プリフィルする (コンテキスト継承ではない)。
        """
        with self.lock:
            if source_session_id not in self.sessions:
                raise ValueError(f"Source session {source_session_id} not found")

            if len(self.sessions) >= self.max_sessions:
                self._evict_oldest()

            new_session_id = f"m3u-fork-{agent_id}-{uuid.uuid4().hex[:8]}"
            now = time.time()
            source = self.sessions[source_session_id]
            self.sessions[new_session_id] = SessionInfo(
                session_id=new_session_id,
                agent_id=agent_id,
                created_at=now,
                last_used=now,
                total_tokens=source.total_tokens  # 推定
            )
            return new_session_id

    def _evict_oldest(self):
        """最も古いアイドルセッションを解放"""
        if not self.sessions:
            return
        oldest = min(self.sessions.values(), key=lambda s: s.last_used)
        if oldest:
            self.server.close_session(oldest.session_id)
            del self.sessions[oldest.session_id]

    def stats(self) -> dict:
        """プールの統計情報"""
        with self.lock:
            return {
                "active_sessions": len(self.sessions),
                "max_sessions": self.max_sessions,
                "total_tokens": sum(s.total_tokens for s in self.sessions.values())
            }

    def cleanup(self):
        """全セッションを解放"""
        with self.lock:
            for session_id in list(self.sessions.keys()):
                self.server.close_session(session_id)
            self.sessions.clear()


# ---------------------------------------------------------------- マルチエージェント

@dataclass
class AgentTask:
    """エージェントに割り当てるタスク"""
    task_id: str
    prompt: str
    cwd: str
    priority: int = 0
    timeout: float = 3600  # 1 時間


@dataclass
class AgentResult:
    """エージェントの実行結果"""
    task_id: str
    agent_id: str
    success: bool
    report: str
    rounds: int
    tokens_used: int
    elapsed_sec: float
    error: Optional[str] = None


class MultiAgent(Agent):
    """マルチエージェント対応の Agent 拡張

    agent.py の Agent を継承し、セッションプール経由のセッション管理に変更
    """

    def __init__(self, server: Server, pool: SessionPool, perms: Permissions,
                 effort: str, agent_id: str):
        self.agent_id = agent_id
        self.pool = pool
        # Agent.__init__ の呼び出しを避けて必要な初期化だけ行う
        self.server = server
        self.effort = effort
        self.context = server.context
        self.tools = Tools(perms, 12000 if self.context >= 65536 else 6000)
        self.system = {"role": "system", "content": SYSTEM_PROMPT.format(
            cwd=os.getcwd(), today=datetime.now().strftime("%Y-%m-%d"))}
        os.makedirs(STATE_DIR, exist_ok=True)
        self.log_path = os.path.join(STATE_DIR, f"session-{agent_id}.jsonl")
        self.session_id = None
        self.history = []
        self._new_session()

    def _new_session(self):
        """セッションプール経由でセッションを取得"""
        if self.session_id:
            self.pool.release(self.session_id)
        self.session_id = self.pool.acquire(self.agent_id)
        self.used = 0
        self.counted = 0

    def reset(self):
        self.history = []
        self._new_session()

    def cleanup(self):
        """リソースを解放"""
        if self.session_id:
            self.pool.release(self.session_id)
            self.session_id = None


class AgentPool:
    """複数エージェントを管理するプール

    タスクキューから取り出して並列実行し、GPU 使用率を最大化する
    """

    def __init__(self, server: Server, session_pool: SessionPool,
                 num_agents: int = DEFAULT_MULTI_AGENTS,
                 effort: str = "medium"):
        self.server = server
        self.session_pool = session_pool
        self.num_agents = num_agents
        self.effort = effort
        self.perms = Permissions("auto")  # マルチエージェントは自動モード
        self.task_queue: queue.Queue[AgentTask] = queue.Queue()
        self.results: dict[str, AgentResult] = {}
        self.lock = threading.Lock()
        self.running = False
        self.agents: list[MultiAgent] = []
        self.executor: Optional[ThreadPoolExecutor] = None

    def submit(self, task: AgentTask):
        """タスクをキューに追加"""
        self.task_queue.put(task)

    def _worker(self, agent: MultiAgent):
        """ワーカースレッド: キューからタスクを取り出して実行"""
        while self.running:
            try:
                task = self.task_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            t0 = time.time()
            try:
                os.chdir(task.cwd)
                agent.reset()
                success = agent.run_task(task.prompt)
                result = AgentResult(
                    task_id=task.task_id,
                    agent_id=agent.agent_id,
                    success=success,
                    report="Completed" if success else "Failed",
                    rounds=0,  # TODO: track rounds
                    tokens_used=agent.used,
                    elapsed_sec=time.time() - t0
                )
            except Exception as e:
                result = AgentResult(
                    task_id=task.task_id,
                    agent_id=agent.agent_id,
                    success=False,
                    report="",
                    rounds=0,
                    tokens_used=agent.used,
                    elapsed_sec=time.time() - t0,
                    error=str(e)
                )

            with self.lock:
                self.results[task.task_id] = result
            self.task_queue.task_done()

    def start(self):
        """ワーカープールを開始"""
        self.running = True
        self.agents = [
            MultiAgent(self.server, self.session_pool, self.perms,
                      self.effort, f"agent-{i}")
            for i in range(self.num_agents)
        ]
        self.executor = ThreadPoolExecutor(max_workers=self.num_agents)
        for agent in self.agents:
            self.executor.submit(self._worker, agent)

    def stop(self):
        """ワーカープールを停止"""
        self.running = False
        if self.executor:
            self.executor.shutdown(wait=True)
        for agent in self.agents:
            agent.cleanup()

    def wait_all(self) -> list[AgentResult]:
        """全タスクの完了を待つ"""
        self.task_queue.join()
        with self.lock:
            return list(self.results.values())


# ---------------------------------------------------------------- 思考フォーク

@dataclass
class ForkBranch:
    """フォークした分岐の状態"""
    branch_id: str
    agent: MultiAgent
    history_snapshot: list
    is_winner: bool = False
    score: float = 0.0


class ThoughtFork:
    """思考フォーク: 推論の途中で分岐して並列探索

    1. 思考 (reasoning_content) の途中で複数の方針が考えられる場合に分岐
    2. 各分岐で並列に推論を続行
    3. 最初に成功した分岐、または最も有望な分岐を採用

    512GB メモリがあるため、複数の KV キャッシュを保持しながら探索可能
    """

    def __init__(self, server: Server, session_pool: SessionPool,
                 perms: Permissions, effort: str,
                 max_branches: int = MAX_FORK_BRANCHES):
        self.server = server
        self.session_pool = session_pool
        self.perms = perms
        self.effort = effort
        self.max_branches = max_branches
        self.branches: list[ForkBranch] = []

    def fork_at(self, source_agent: MultiAgent, continuations: list[str]) -> list[ForkBranch]:
        """ソースエージェントの状態から複数の分岐を作成

        Args:
            source_agent: フォーク元のエージェント
            continuations: 各分岐で試す追加の指示

        Returns:
            作成された分岐のリスト
        """
        branches = []
        for i, cont in enumerate(continuations[:self.max_branches]):
            branch_id = f"fork-{uuid.uuid4().hex[:8]}"
            # 新しいエージェントを作成 (セッションプール経由)
            agent = MultiAgent(
                self.server, self.session_pool, self.perms,
                self.effort, branch_id
            )
            # 履歴をコピー
            agent.history = copy.deepcopy(source_agent.history)
            # 追加の指示を履歴に追加
            if cont:
                agent.note(f"[分岐指示] {cont}")

            branches.append(ForkBranch(
                branch_id=branch_id,
                agent=agent,
                history_snapshot=copy.deepcopy(source_agent.history)
            ))
        self.branches = branches
        return branches

    def run_parallel(self, task: str, timeout: float = 300) -> Optional[ForkBranch]:
        """全分岐を並列に実行し、最初の成功または最良の結果を返す"""
        if not self.branches:
            return None

        results: dict[str, tuple[bool, float]] = {}
        lock = threading.Lock()
        done_event = threading.Event()

        def run_branch(branch: ForkBranch):
            t0 = time.time()
            try:
                success = branch.agent.run_task(task)
                with lock:
                    if not done_event.is_set():
                        results[branch.branch_id] = (success, time.time() - t0)
                        branch.score = 1.0 if success else 0.5
                        if success:
                            branch.is_winner = True
                            done_event.set()
            except Exception as e:
                with lock:
                    results[branch.branch_id] = (False, time.time() - t0)
                    branch.score = 0.0

        with ThreadPoolExecutor(max_workers=len(self.branches)) as executor:
            futures = [executor.submit(run_branch, b) for b in self.branches]
            # タイムアウトまたは成功を待つ
            done_event.wait(timeout=timeout)

        # 結果を集約
        winner = None
        best_score = -1
        for branch in self.branches:
            if branch.is_winner:
                winner = branch
                break
            if branch.score > best_score:
                best_score = branch.score
                winner = branch

        return winner

    def cleanup(self):
        """全分岐のリソースを解放"""
        for branch in self.branches:
            branch.agent.cleanup()
        self.branches = []


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(
        description="M3 Ultra 512GB 向け Muse Glimmer マルチエージェント"
    )
    # agent.py 互換オプション
    ap.add_argument("-p", "--prompt", help="ワンショット実行")
    ap.add_argument("--auto", action="store_true", help="確認を省略")
    ap.add_argument("--dangerously-skip-permissions", action="store_true")
    ap.add_argument("--effort", default="medium",
                    choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", help="ローカルの .pte")
    ap.add_argument("-C", "--cwd", help="作業ディレクトリ")

    # M3 Ultra 専用オプション
    ap.add_argument("--multi", type=int, metavar="N",
                    help=f"N 個のエージェントを並列実行 (最大 {MAX_CONCURRENT_SESSIONS})")
    ap.add_argument("--fork", action="store_true",
                    help="思考フォークを有効化 (複雑なタスクで分岐探索)")
    ap.add_argument("--max-fork", type=int, default=MAX_FORK_BRANCHES,
                    help=f"フォークの最大分岐数 (既定 {MAX_FORK_BRANCHES})")
    ap.add_argument("--stats", action="store_true",
                    help="セッションプールの統計を表示して終了")

    args = ap.parse_args()

    if args.cwd:
        os.chdir(args.cwd)

    # サーバーを起動
    server = Server(args.port, args.ctx, args.model)
    server.start()

    # セッションプールを作成
    session_pool = SessionPool(server)
    atexit.register(session_pool.cleanup)

    # シグナルハンドラ
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(143))

    # 統計表示モード
    if args.stats:
        stats = session_pool.stats()
        print(json.dumps(stats, indent=2))
        return

    # パーミッション設定
    mode = ("skip" if args.dangerously_skip_permissions
            else "auto" if args.auto or args.prompt else "default")
    perms = Permissions(mode)

    if mode == "skip":
        print(c("41;97", " ⚠ 全ての確認を省略して実行します "))

    # 実行モード選択
    if args.multi:
        # マルチエージェントモード
        print(c("1", f"M3 Ultra マルチエージェントモード ({args.multi} agents)"))
        agent_pool = AgentPool(server, session_pool, args.multi, args.effort)
        agent_pool.start()

        # TODO: 対話的なタスク投入 UI
        # 今はワンショットのみ対応
        if args.prompt:
            task = AgentTask(
                task_id="task-0",
                prompt=args.prompt,
                cwd=os.getcwd()
            )
            agent_pool.submit(task)
            results = agent_pool.wait_all()
            for r in results:
                print(c("1", f"\n結果 [{r.agent_id}]:"))
                print(f"  成功: {r.success}")
                print(f"  トークン: {r.tokens_used}")
                print(f"  時間: {r.elapsed_sec:.1f}s")
                if r.error:
                    print(c("31", f"  エラー: {r.error}"))
        agent_pool.stop()

    elif args.fork:
        # 思考フォークモード
        print(c("1", "M3 Ultra 思考フォークモード"))

        # ベースエージェントを作成
        base_agent = MultiAgent(server, session_pool, perms, args.effort, "base")
        atexit.register(base_agent.cleanup)

        if args.prompt:
            # 分岐の候補を生成 (モデルに提案させることも可能だが、ここでは固定)
            continuations = [
                "最もシンプルな方法で実装してください",
                "パフォーマンスを重視して実装してください",
                "保守性とテスト可能性を重視して実装してください",
            ]
            fork = ThoughtFork(server, session_pool, perms, args.effort, args.max_fork)
            branches = fork.fork_at(base_agent, continuations)

            print(c("90", f"  {len(branches)} 個の分岐で並列探索..."))
            winner = fork.run_parallel(args.prompt)

            if winner:
                print(c("32", f"\n採用された分岐: {winner.branch_id}"))
                print(f"  スコア: {winner.score:.2f}")
            else:
                print(c("31", "全分岐が失敗しました"))

            fork.cleanup()
            base_agent.cleanup()
            sys.exit(0 if winner and winner.is_winner else 1)
        else:
            # 対話モードはまだ未実装
            print(c("33", "対話モードでの思考フォークは未実装です"))
            print("ワンショット: ./m3ultra.py --fork -p \"タスク\"")
            base_agent.cleanup()
    else:
        # 単一エージェントモード (agent.py 互換)
        print(c("1", "M3 Ultra シングルエージェントモード"))
        agent = MultiAgent(server, session_pool, perms, args.effort, "single")
        atexit.register(agent.cleanup)

        if args.prompt:
            try:
                sys.exit(0 if agent.run_task(args.prompt) else 1)
            except KeyboardInterrupt:
                sys.exit(130)
        else:
            agent.repl()


if __name__ == "__main__":
    main()
