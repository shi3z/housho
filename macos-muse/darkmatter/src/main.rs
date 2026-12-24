//! dmir spec
//! dmir run   --root DIR [--store DIR]   stdin: {"request": "...", "ir": "..."}
//! dmir reuse --root DIR --store DIR     stdin: {"request": "..."}
//! run と reuse は VerifiedTrace (JSON) を出力する。reuse が当たらないときは {"status":"miss"}。

mod exec;
mod ir;
mod store;

use exec::{sha, VerifiedTrace};
use serde::Deserialize;
use std::io::Read;
use std::path::PathBuf;

const ENGINE: &str = "dmir-0.1";

#[derive(Deserialize)]
struct Input {
    request: String,
    #[serde(default)]
    ir: String,
}

fn spec_hash() -> String {
    sha(&format!("{ENGINE}\n{}", ir::SPEC))
}

/// 検査して実行する。コンパイル直後もキャッシュからの再実行も同じ道を通る
fn execute(root: &PathBuf, request: &str, program: Result<ir::Program, ir::Reject>, source: &'static str) -> VerifiedTrace {
    let checked = program.and_then(|p| {
        ir::typecheck(&p)?;
        ir::provenance(&p, request)?;
        Ok(p)
    });
    let (mut status, mut code, mut message) = ("ok", String::new(), String::new());
    let (mut steps, mut emit) = (vec![], vec![]);
    match checked {
        Err(e) => (status, code, message) = ("reject", e.code.into(), e.message),
        Ok(ir::Program::Clarify(m)) => (status, message) = ("clarify", m),
        Ok(ir::Program::Unsupported(s)) => (status, message) = ("unsupported", s),
        Ok(p) => {
            let (trace, result) = exec::run(root, &p);
            steps = trace;
            match result {
                Ok(out) => emit = out,
                Err(e) => (status, code, message) = ("reject", e.code.into(), e.message),
            }
        }
    }
    let mut trace = VerifiedTrace {
        status,
        code,
        message,
        source,
        request_sha256: sha(request),
        tool_spec_sha256: spec_hash(),
        root: root.display().to_string(),
        steps,
        emit,
        trace_sha256: String::new(),
    };
    let mut content = serde_json::to_value(&trace).unwrap();
    content.as_object_mut().unwrap().remove("source");
    trace.trace_sha256 = sha(&content.to_string());
    trace
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(PathBuf::from);
    let command = args.first().map(String::as_str).unwrap_or("");
    if command == "spec" {
        print!("{}", ir::SPEC);
        return;
    }
    let die = |m: &str| -> ! {
        eprintln!("dmir: {m}");
        std::process::exit(2)
    };
    let root = match flag("--root").and_then(|p| p.canonicalize().ok()) {
        Some(r) => r,
        None => die("--root が必要"),
    };
    let mut raw = String::new();
    std::io::stdin().read_to_string(&mut raw).unwrap_or_else(|e| die(&e.to_string()));
    let input: Input = serde_json::from_str(&raw).unwrap_or_else(|e| die(&e.to_string()));
    let request = input.request.trim();
    let (spec, root_text, store_dir) = (spec_hash(), root.display().to_string(), flag("--store"));

    let trace = match command {
        "run" => {
            let program = ir::parse(&input.ir);
            let trace = execute(&root, request, program.clone(), "compiled");
            let mut out = serde_json::to_value(&trace).unwrap();
            if let (Some(dir), "ok", Ok(p)) = (&store_dir, trace.status, &program) {
                let saved = store::save(dir, request, &root_text, &spec, p);
                out["saved"] = saved.is_ok().into();
                out["not_saved_reason"] = saved.err().into();
            }
            println!("{out}");
            return;
        }
        "reuse" => {
            let Some(dir) = store_dir else { die("--store が必要") };
            match store::lookup(&dir, request, &root_text, &spec) {
                Ok(p) => execute(&root, request, Ok(p), "cache"),
                Err(reason) => {
                    println!("{}", serde_json::json!({"status": "miss", "message": reason}));
                    return;
                }
            }
        }
        _ => die("spec | run | reuse"),
    };
    println!("{}", serde_json::to_string(&trace).unwrap());
}

#[cfg(test)]
mod tests;
