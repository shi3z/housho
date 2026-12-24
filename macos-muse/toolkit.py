"""Tool Registry。ツールの定義・検索・実行 (時間切れと中止) を1か所にまとめる。

初期のリクエストに載せるのは core のツールだけ。ほかは tool_search でスキーマを取得し、use_tool で呼ぶ。
リクエストの tools 配列を会話の途中で変えると先頭から作り直しになり KV が効かないので、配列は固定する
(muse-inference は配列に無いツール名の呼び出しを拒否するため、直接は呼べない)。
"""
import base64
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

import apps
import browser
import extras
import memory_tools
import schedule
import subagent
import web_tools

MEDIA_DIR = os.path.expanduser("~/.museagent/media")
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
IMAGE_TOKENS = 1000  # 画像1枚の見積もり (圧縮の判断と進捗表示に使う)
MAX_IMAGES = 8  # 推論エンジンが1つの会話で受け付ける画像の上限 (C++ 側の固定値)
MAX_FRAMES = MAX_IMAGES


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: object            # handler(tools, **引数) -> str または Media
    permission: str = "read"   # read | write | exec | network。書き込みと実行の承認は handler が Permissions に問う
    timeout: float = 120       # 秒。超えると結果を捨てて戻る (bash は自分でプロセスを終了させる)
    concurrency: str = "parallel"  # parallel | exclusive (現状の実行は逐次)
    side_effects: bool = False
    category: str = "files"
    core: bool = False

    def spec(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.input_schema}}


class Media(str):
    """文字列の結果に、モデルへ直接見せる画像 (MEDIA_DIR のパス) を添えたもの"""

    def __new__(cls, text, images, labels=None):
        self = super().__new__(cls, text)
        self.images = images
        self.labels = labels or [""] * len(images)
        return self


def schema(required=(), **props):
    return {"type": "object", "properties": props, "required": list(required)}


S, I, B = {"type": "string"}, {"type": "integer"}, {"type": "boolean"}
N = {"type": "number"}


class Cancelled(BaseException):
    pass


class Registry:
    def __init__(self):
        self.tools = {}

    def register(self, tool):
        if tool.name in self.tools:
            raise ValueError(f"登録済みのツールです: {tool.name}")
        self.tools[tool.name] = tool
        return tool

    def get(self, name):
        return self.tools.get(name)

    def core_specs(self):
        return [t.spec() for t in self.tools.values() if t.core]

    def deferred(self):
        return [t for t in self.tools.values() if not t.core]

    def search(self, query, limit=5):
        """'select:a,b' か名前の完全一致、カテゴリ名、キーワードの順で探す"""
        q = query.strip()
        names = [x.strip() for x in q.removeprefix("select:").split(",")]
        exact = [self.tools[n] for n in names if n in self.tools]
        if exact:
            return exact
        low = q.lower()
        category = [t for t in self.tools.values() if t.category == low and not t.core]
        if category:
            return category
        words = low.split()
        scored = []
        for t in self.deferred():
            text = f"{t.name} {t.category} {t.description}".lower()
            score = sum((3 if w in t.name else 1) for w in words if w in text)
            if score:
                scored.append((-score, t.name, t))
        return [t for *_, t in sorted(scored)[:limit]]

    def execute(self, tools, name, args, cancel=None):
        """ツールを1回実行する。中止されたら Cancelled、時間切れはエラー文字列"""
        tool = self.get(name)
        if tool is None:
            return f"エラー: 不明なツール {name}"
        if not isinstance(args, dict):
            return "引数エラー: arguments はオブジェクトで指定する"
        unknown = set(args) - set(tool.input_schema["properties"])
        missing = [k for k in tool.input_schema["required"] if k not in args]
        if unknown or missing:
            return (f"引数エラー: {name} に不明な引数 {sorted(unknown)} / 不足 {missing}。"
                    f"スキーマ: {json.dumps(tool.input_schema, ensure_ascii=False)}")
        box = {}

        def run():
            try:
                box["result"] = tool.handler(tools, **args)
            except BaseException as e:  # 中止の例外も呼び出し元のスレッドへ渡す
                box["error"] = e

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        # 承認を待っている時間も含むので、実行系と書き込み系には時間切れを掛けない (bash は自分で管理する)
        deadline = None if tool.permission in ("exec", "write") else time.monotonic() + tool.timeout
        while thread.is_alive():
            thread.join(0.1)
            if cancel is not None and cancel.is_set() and tool.permission not in ("exec",):
                raise Cancelled()
            if deadline and time.monotonic() > deadline and thread.is_alive():
                return f"エラー: {name} が {tool.timeout:.0f} 秒以内に終わらなかった"
        error = box.get("error")
        if isinstance(error, TypeError):
            return f"引数エラー: {error}"
        if isinstance(error, Exception):
            return f"エラー: {error}"
        if error:
            raise error
        return box["result"]


# ---------------------------------------------------------------- 画像と動画

def _ffmpeg(*args, timeout=90):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg がありません (brew install ffmpeg)")
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], capture_output=True, text=True,
                       timeout=timeout)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-500:] or "ffmpeg が失敗しました")


def _store(source_args, side):
    """ffmpeg で長辺 side 以下の JPEG にして、内容のハッシュ名で保存する (後で元が変わっても会話は変わらない)"""
    os.makedirs(MEDIA_DIR, mode=0o700, exist_ok=True)
    tmp = os.path.join(MEDIA_DIR, f".tmp-{os.getpid()}-{threading.get_ident()}.jpg")
    _ffmpeg(*source_args, "-frames:v", "1", "-vf",
            f"scale='min({side},iw)':'min({side},ih)':force_original_aspect_ratio=decrease", "-q:v", "3", tmp)
    if not os.path.exists(tmp):
        raise RuntimeError("画像を取り出せませんでした")
    with open(tmp, "rb") as f:
        path = os.path.join(MEDIA_DIR, hashlib.sha256(f.read()).hexdigest()[:24] + ".jpg")
    os.replace(tmp, path)
    return path


def duration_of(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, timeout=30)
    return float(r.stdout.strip())


def view_media(tools, path, start=0, end=None, frames=8):
    if tools.vision is False:
        return "エラー: いま使っているモデルは画像を入力できない (文章専用)"
    real = tools._local(os.path.expanduser(path))
    if not os.path.isfile(real):
        return f"エラー: ファイルがありません: {path}"
    ext = os.path.splitext(real)[1].lower()
    if ext in IMAGE_EXT:
        return Media(f"画像 {path}", [_store(["-i", real], 1568)], [path])
    if ext not in VIDEO_EXT:
        return f"エラー: 画像か動画を指定する (対応: {' '.join(sorted(IMAGE_EXT | VIDEO_EXT))})"
    total = duration_of(real)
    start = max(0.0, float(start))
    end = total if end is None else min(float(end), total)
    if not start < end:
        return f"エラー: 範囲が不正 (動画は {total:.2f} 秒)"
    room = getattr(tools, "image_room", MAX_IMAGES)
    if room <= 0:
        return f"エラー: 画像は1回の応答で{MAX_IMAGES}枚まで。先に読んだ分を確認してから、次の応答で読み直すこと"
    count = max(1, min(int(frames), MAX_FRAMES, room))
    times = [start + (end - start) * (i + 0.5) / count for i in range(count)]
    images = [_store(["-ss", f"{t:.3f}", "-i", real], 768) for t in times]
    stamps = ", ".join(f"{t:.2f}s" for t in times)
    return Media(f"動画 {path} ({total:.2f} 秒) の {start:.2f}-{end:.2f} 秒から {count} フレーム。"
                 f"以下の画像は順に {stamps}。音声は含まない。細部は start/end を狭めて見直せる。", images,
                 [f"{path} {t:.2f}s" for t in times])


def data_url(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def wire(messages):
    """会話に持つ画像の参照 ({"type": "image", "path": ...}) を、送信する形にする"""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") != "image":
                    parts.append(p)
                elif os.path.exists(p["path"]):
                    parts.append({"type": "image_url", "image_url": {"url": data_url(p["path"])}})
                else:
                    parts.append({"type": "text", "text": "(画像は削除されている)"})
            m = {**m, "content": parts}
        out.append(m)
    return out


def content_text(content):
    """メッセージ本文の文字部分 (画像は [画像] と書く)"""
    if isinstance(content, list):
        return "".join(p.get("text", "") if p.get("type") == "text" else "[画像]" for p in content)
    return content or ""


def image_count(messages):
    return sum(1 for m in messages if isinstance(m.get("content"), list)
               for p in m["content"] if p.get("type") == "image")


# ---------------------------------------------------------------- 追加のツール

SKIP_DIRS = {".git", "node_modules", ".venv", "__pycache__", "target"}


def glob_files(tools, pattern, path="."):
    from pathlib import Path
    base = Path(tools._local(os.path.expanduser(path)))
    if not base.is_dir():
        return f"エラー: ディレクトリがありません: {path}"
    found = []
    for p in base.glob(pattern):
        if not SKIP_DIRS & set(p.relative_to(base).parts) and p.is_file():
            found.append((p.stat().st_mtime, str(p.relative_to(base))))
        if len(found) >= 5000:
            break
    names = [name for _, name in sorted(found, reverse=True)]
    more = f"\n... ほか {len(names) - 200} 件" if len(names) > 200 else ""
    return ("\n".join(names[:200]) + more) if names else "一致なし"


def tool_search(tools, query):
    found = REGISTRY.search(query)
    if not found:
        return "該当なし。読み込めるツール: " + ", ".join(t.name for t in REGISTRY.deferred())
    body = "\n".join(json.dumps(t.spec()["function"], ensure_ascii=False, separators=(",", ":")) for t in found)
    return body + "\n呼び方: use_tool(name, arguments)。core のツールはそのまま呼ぶ。"


def _method(name):
    return lambda tools, **args: getattr(tools, name)(**args)


REGISTRY = Registry()


def _add(name, description, required, props, **extra):
    handler = extra.pop("handler", None) or _method(name)
    REGISTRY.register(Tool(name, description, schema(required, **props), handler, **extra))


_add("bash", "シェルコマンドを実行して出力を返す。常駐プロセスは process か serve を使う。", ["command"],
     {"command": S, "timeout": {**I, "description": "秒 (既定60、最大600)"}},
     permission="exec", concurrency="exclusive", side_effects=True, category="system", core=True)
_add("read_file", "ファイルを行番号付きで読む。長いファイルは offset/limit で必要な範囲だけ読む。", ["path"],
     {"path": S, "offset": {**I, "description": "開始行 (1始まり)"}, "limit": I}, core=True)
_add("write_file", "ファイルを新規作成または全上書きする。", ["path", "content"], {"path": S, "content": S},
     permission="write", concurrency="exclusive", side_effects=True, core=True)
_add("edit_file", "old_string を new_string に置換する。old_string は一意になるよう前後の行を含める。",
     ["path", "old_string", "new_string"], {"path": S, "old_string": S, "new_string": S, "replace_all": B},
     permission="write", concurrency="exclusive", side_effects=True, core=True)
_add("glob", "パターンに合うファイルを新しい順に返す。", ["pattern"],
     {"pattern": {**S, "description": "例: **/*.py"}, "path": S}, handler=glob_files, core=True)
_add("grep", "拡張正規表現でファイル内容を再帰検索する。", ["pattern"],
     {"pattern": S, "path": S, "glob": {**S, "description": "例: *.py"}}, core=True)
_add("list_dir", "ディレクトリの中身を一覧する。", [], {"path": S})
_add("web_search", "Webを検索して上位結果を返す。手元に無い情報の調査に使う。", ["query"],
     {"query": S, "limit": I}, handler=web_tools.web_search, permission="network", timeout=60, category="web")
_add("web_fetch", "URLの本文、タイトル、取得日時を返す。長いページは offset で続きを読む。", ["url"],
     {"url": S, "offset": I, "limit": I, "render": {**B, "description": "JavaScriptを実行してから読む"}},
     handler=web_tools.web_fetch, permission="network", timeout=90, category="web")
_add("browser", "ブラウザを操作する。画面の内容は snapshot (文字) を優先し、見た目の確認だけ screenshot。", ["action"],
     {"action": {**S, "description": "open/snapshot/screenshot/click/type/evaluate/wait/close"}, "url": S,
      "selector": {**S, "description": 'CSS、text=送信、role=button[name="送信"] など'}, "text": S,
      "script": {**S, "description": "evaluate で実行する JavaScript の式"}, "ms": I},
     handler=browser.browser_tool, permission="network", timeout=90, concurrency="exclusive", side_effects=True,
     category="web")
_add("view_media", "画像か動画を直接見る (スクリーンショット、図、UIの確認など)。動画は指定範囲からフレームを抜く。",
     ["path"], {"path": S, "start": {**N, "description": "動画の開始秒"}, "end": {**N, "description": "動画の終了秒"},
                "frames": {**I, "description": f"動画のフレーム数 (既定8、最大{MAX_FRAMES})"}},
     handler=view_media, timeout=300, category="media", core=True)
_add("process", "会話と切り離して動く長時間のコマンド (サーバー、ビルド) を管理する。", ["action"],
     {"action": {**S, "description": "start/list/status/logs/wait/stop"}, "id": S, "command": S, "cwd": S,
      "stream": {**S, "description": "out か err"}, "tail": {**I, "description": "返す行数"},
      "offset": {**I, "description": "開始行"}, "grep": S, "timeout": {**I, "description": "wait の秒数"}},
     handler=apps.process_tool, permission="exec", side_effects=True, category="system")
_add("serve", "Webアプリを作成・起動して Tailnet から使えるようにする。create の後、public/ (静的) か src/ にファイルを置いて start。",
     ["action"], {"action": {**S, "description": "create/start/stop/restart/list/status/logs/delete"},
                  "name": {**S, "description": "アプリ名 (英小文字・数字・-)"},
                  "command": {**S, "description": "バックエンドの起動コマンド。静的配信なら省略"},
                  "stream": S, "tail": I, "grep": S},
     handler=apps.serve_tool, permission="exec", side_effects=True, category="web")
HINTS = {"list_dir": "ディレクトリ一覧", "web_search": "Web検索", "web_fetch": "URLの本文を読む",
         "browser": "ブラウザでページを開いて操作・確認",
         "memory_search": "過去の作業や会話を探す", "memory_write": "知識を保存", "schedule": "定期・日時指定の実行",
         "notify": "通知を出す", "agent": "サブエージェントを並列実行", "mcp": "外部の MCP ツール",
         "skill": "手順書を読む", "task": "作業一覧",
         "view_media": "画像・動画を直接見る", "process": "常駐コマンドの起動・停止・ログ",
         "serve": "Webアプリの作成・起動・一覧・停止"}
_add("memory_search", "過去の会話、作業履歴 (Claude Code を含む)、保存した記憶を検索する。", ["query"],
     {"query": S, "limit": I}, handler=memory_tools.memory_search, timeout=180, category="memory")
_add("memory_write", "後の会話でも使う知識を保存する。", ["text"],
     {"text": S, "source": {**S, "description": "出典"},
      "confidence": {**S, "description": "stated(利用者が述べた) / observed(確かめた) / inferred(推測)"}},
     handler=memory_tools.memory_write, permission="write", side_effects=True, category="memory")
_add("schedule", "指定日時や定期の実行を登録する。結果は通知される。", ["action"],
     {"action": {**S, "description": "add/list/history/pause/resume/delete"}, "id": S,
      "prompt": {**S, "description": "新しい会話で単独で実行できる依頼文"}, "cron": {**S, "description": "例: 0 9 * * * は毎朝9時"},
      "at": {**S, "description": "例: 2027-01-05T09:00"}, "every": {**I, "description": "何分ごと"}},
     handler=schedule.schedule_tool, permission="exec", side_effects=True, category="automation")
_add("notify", "このMacに通知を出す。", ["message"], {"message": S, "title": S},
     handler=schedule.notify, side_effects=True, category="automation")
_add("agent", "独立した作業をサブエージェントに並列でやらせ、報告をまとめて受け取る。各依頼文は単独で分かるように書く。",
     ["tasks"], {"tasks": {"type": "array", "items": S, "description": "依頼文の配列 (最大6)"}},
     handler=subagent.agent_tool, permission="exec", side_effects=True, category="agent")
_add("mcp", "登録済みの MCP サーバーのツールを一覧・呼び出しする。", ["action"],
     {"action": {**S, "description": "servers/tools/call"}, "server": S, "tool": S, "arguments": {"type": "object"}},
     handler=extras.mcp, permission="exec", timeout=300, side_effects=True, category="extension")
_add("skill", "手順書 (スキル) の一覧と読み込み。", ["action"], {"action": {**S, "description": "list/read"}, "name": S},
     handler=extras.skill, category="extension")
_add("task", "この会話の作業一覧を管理する。", ["action"],
     {"action": {**S, "description": "add/update/list"}, "title": S, "id": I,
      "status": {**S, "description": "pending/in_progress/done"}}, handler=extras.task, category="extension")
_add("tool_search", "追加のツールを読み込む (スキーマが返る)。該当する用途ならまずこれを呼ぶ: "
     + "、".join(f"{t.name}={HINTS[t.name]}" for t in REGISTRY.deferred()), ["query"],
     {"query": {**S, "description": "ツール名、select:a,b、カテゴリ (files/web/media)、キーワード"}},
     handler=tool_search, category="tools", core=True)
_add("use_tool", "tool_search で読み込んだツールを呼ぶ。", ["name", "arguments"],
     {"name": S, "arguments": {"type": "object", "description": "そのツールのスキーマに合う引数"}},
     handler=lambda tools, name, arguments: "エラー: use_tool は直接実行できない", category="tools", core=True)
