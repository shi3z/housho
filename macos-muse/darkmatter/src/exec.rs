//! 決定的な実行。読み取りだけで、root の外には出ない。出力の形は agent.py のツールに合わせる。

use crate::ir::{reject, Op, Program, Reject, Step, Value};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn sha(s: &str) -> String {
    Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Serialize, Clone)]
pub struct StepTrace {
    pub op: Op,
    pub args: Vec<(String, String)>,
    pub output_sha256: String,
}

#[derive(Serialize)]
pub struct VerifiedTrace {
    pub status: &'static str, // ok | clarify | unsupported | reject
    pub code: String,
    pub message: String,
    pub source: &'static str, // compiled | cache
    pub request_sha256: String,
    pub tool_spec_sha256: String,
    pub root: String,
    pub steps: Vec<StepTrace>,
    pub emit: Vec<String>,
    /// source と所要時間を除く内容のハッシュ。同じ入力なら同じ値になる
    pub trace_sha256: String,
}

struct Output {
    text: String,
    count: Option<i64>, // 打ち切られた場合は None
    first_path: Option<String>,
}

fn resolve(root: &Path, p: &str) -> Result<PathBuf, Reject> {
    let full = match root.join(p).canonicalize() {
        Ok(f) => f,
        Err(_) => return reject("NOT_FOUND", format!("存在しない: {p}")),
    };
    if !full.starts_with(root) {
        return reject("OUT_OF_ROOT", format!("作業ディレクトリの外: {p}"));
    }
    Ok(full)
}

const MAX_BYTES: u64 = 8 << 20;

fn read(root: &Path, path: &str, offset: i64, limit: i64) -> Result<Output, Reject> {
    let full = resolve(root, path)?;
    if !full.is_file() {
        return reject("NOT_A_FILE", path);
    }
    if full.metadata().map(|m| m.len() > MAX_BYTES).unwrap_or(true) {
        return reject("TOO_LARGE", path);
    }
    let bytes = std::fs::read(&full).or_else(|e| reject("IO", e.to_string()))?;
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let total = lines.len() as i64;
    let start = (offset - 1).min(total) as usize;
    let end = (offset - 1 + limit).min(total) as usize;
    let mut body: String = lines[start..end]
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:6}\t{l}", start + i + 1))
        .collect();
    if start == end {
        body = format!("(範囲外: ファイルは {total} 行)");
    } else if end < lines.len() {
        body.push_str(&format!("\n... (全 {total} 行中 {end} 行目まで。続きは offset を指定)"));
    }
    Ok(Output { text: body, count: Some(total), first_path: None })
}

fn grep(root: &Path, pattern: &str, path: &str, glob: Option<&str>) -> Result<Output, Reject> {
    resolve(root, path)?;
    let mut cmd = Command::new("grep");
    cmd.args(["-rnIE", "--max-count=20"]);
    for d in [".git", "node_modules", "__pycache__", ".venv"] {
        cmd.arg(format!("--exclude-dir={d}"));
    }
    if let Some(g) = glob {
        cmd.arg(format!("--include={g}"));
    }
    let out = cmd
        .args(["-e", pattern, "--", path])
        .current_dir(root)
        .output()
        .or_else(|e| reject("IO", e.to_string()))?;
    if out.status.code().map_or(true, |c| c > 1) {
        return reject("GREP_ERROR", String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    // grep の走査順はファイルシステム次第なので、(パス, 行番号) で並べ直す
    let mut hits: Vec<(&str, u64, &str)> = stdout
        .lines()
        .filter_map(|l| {
            let mut it = l.splitn(3, ':');
            let file = it.next()?;
            Some((file, it.next()?.parse().ok()?, l))
        })
        .collect();
    hits.sort();
    let mut per_file = std::collections::HashMap::new();
    for h in &hits {
        *per_file.entry(h.0).or_insert(0) += 1;
    }
    let truncated = per_file.values().any(|n| *n >= 20);
    let count = hits.len();
    let first_path = hits.first().map(|h| h.0.to_string());
    let mut lines: Vec<String> = hits.iter().take(100).map(|h| h.2.to_string()).collect();
    if count > 100 {
        lines.push(format!("... (残り {} 件省略)", count - 100));
    }
    let text = if lines.is_empty() { "マッチなし".into() } else { lines.join("\n") };
    Ok(Output { text, count: (!truncated).then_some(count as i64), first_path })
}

fn list(root: &Path, path: &str) -> Result<Output, Reject> {
    let full = resolve(root, path)?;
    if !full.is_dir() {
        return reject("NOT_A_DIRECTORY", path);
    }
    let mut names: Vec<String> = std::fs::read_dir(&full)
        .or_else(|e| reject("IO", e.to_string()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let hidden = name.starts_with('.') && name != ".env" && name != ".gitignore";
            (!hidden).then(|| if e.path().is_dir() { name + "/" } else { name })
        })
        .collect();
    names.sort();
    let text = if names.is_empty() { "(空のディレクトリ)".into() } else { names.join("\n") };
    Ok(Output { text, count: Some(names.len() as i64), first_path: None })
}

fn field(outputs: &[Output], n: usize, f: &Option<String>) -> Result<String, Reject> {
    let o = &outputs[n];
    match f.as_deref() {
        None => Ok(o.text.clone()),
        Some("first_path") => o.first_path.clone().map_or_else(|| reject("NO_MATCH", "一致が無い"), Ok),
        _ => o.count.map_or_else(|| reject("TRUNCATED", "打ち切られたので件数は分からない"), |c| Ok(c.to_string())),
    }
}

fn run_step(root: &Path, step: &Step, outputs: &[Output]) -> Result<(Output, Vec<(String, String)>), Reject> {
    let mut args = Vec::new();
    for (key, v) in &step.args {
        let resolved = match v {
            Value::Str(s) => s.clone(),
            Value::Int(n) => n.to_string(),
            Value::Ref(n, f) => field(outputs, *n, f)?,
            Value::Param(_) => return reject("TYPE", "未束縛の引数"),
        };
        args.push((key.clone(), resolved));
    }
    let get = |k: &str| args.iter().find(|(a, _)| a == k).map(|(_, v)| v.as_str());
    let num = |k: &str, d: i64| get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let out = match step.op {
        Op::Read => read(root, get("path").unwrap_or(""), num("offset", 1), num("limit", 400))?,
        Op::Grep => grep(root, get("pattern").unwrap_or(""), get("path").unwrap_or("."), get("glob"))?,
        Op::List => list(root, get("path").unwrap_or("."))?,
    };
    Ok((out, args))
}

/// 型検査と由来確認を通った Program を実行する
pub fn run(root: &Path, program: &Program) -> (Vec<StepTrace>, Result<Vec<String>, Reject>) {
    let Program::Run { steps, emit } = program else { return (vec![], Ok(vec![])) };
    let (mut outputs, mut trace) = (Vec::new(), Vec::new());
    for step in steps {
        match run_step(root, step, &outputs) {
            Ok((out, args)) => {
                trace.push(StepTrace { op: step.op, args, output_sha256: sha(&out.text) });
                outputs.push(out);
            }
            Err(e) => return (trace, Err(e)),
        }
    }
    let emitted = emit
        .iter()
        .map(|v| match v {
            Value::Ref(n, f) => field(&outputs, *n, f),
            _ => reject("TYPE", "EMIT"),
        })
        .collect();
    (trace, emitted)
}
