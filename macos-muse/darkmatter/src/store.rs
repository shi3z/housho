//! Compile once, run forever: 実行できたプログラムを引数化して保存し、LLM なしで再実行する。
//!
//! 照合は意図的に狭い。要求文は引数以外が一字一句同じであること。引数にできるのは
//! ASCII の 1 語 (パス、識別子、数) だけなので、「app 以外」のような条件は引数に紛れ込めない。
//! 言い換えには当たらない (その場合は LLM に戻る)。

use crate::exec::sha;
use crate::ir::{Program, Value};
use serde::{Deserialize, Serialize};
use std::path::Path;

fn slot_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || "_.-/*".contains(c)
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq)]
enum Kind {
    Str,
    Int,
}

#[derive(Serialize, Deserialize)]
pub struct Stored {
    tool_spec_sha256: String,
    root: String,
    /// parts[0] slot0 parts[1] slot1 ... parts[n]
    parts: Vec<String>,
    kinds: Vec<Kind>,
    program: Program,
}

/// 要求文の中で、値が「1語」としてちょうど1回現れる位置
fn locate(request: &str, value: &str) -> Option<usize> {
    if value.is_empty() || !value.chars().all(slot_char) {
        return None;
    }
    let mut found = None;
    for (i, _) in request.char_indices().filter(|(i, _)| request[*i..].starts_with(value)) {
        let before = request[..i].chars().next_back().is_some_and(slot_char);
        let after = request[i + value.len()..].chars().next().is_some_and(slot_char);
        if !before && !after {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

/// 引数化できなければ理由を返す (実行結果はそのまま使えるが、保存しない)
pub fn save(dir: &Path, request: &str, root: &str, spec: &str, program: &Program) -> Result<(), String> {
    let Program::Run { steps, emit } = program else { return Err("停止は保存しない".into()) };
    let mut steps = steps.clone();
    let mut slots: Vec<(usize, String, Kind)> = Vec::new();
    for step in &mut steps {
        for (key, v) in &mut step.args {
            let (text, kind) = match v {
                Value::Str(s) if !(key == "path" && s == ".") => (s.clone(), Kind::Str),
                Value::Int(n) if !(key == "offset" && *n == 1 && locate(request, "1").is_none()) => {
                    (n.to_string(), Kind::Int)
                }
                _ => continue,
            };
            let at = locate(request, &text).ok_or_else(|| format!("{key}={text} を引数の位置に特定できない"))?;
            let index = match slots.iter().position(|s| s.0 == at) {
                Some(i) => i,
                None => {
                    slots.push((at, text, kind));
                    slots.len() - 1
                }
            };
            *v = Value::Param(index);
        }
    }
    // 出現順に並べ替えて、引数番号を付け直す
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|&i| slots[i].0);
    for step in &mut steps {
        for (_, v) in &mut step.args {
            if let Value::Param(i) = v {
                *i = order.iter().position(|o| o == i).unwrap();
            }
        }
    }
    let (mut parts, mut kinds, mut end) = (Vec::new(), Vec::new(), 0);
    for &i in &order {
        let (at, text, kind) = &slots[i];
        parts.push(request[end..*at].to_string());
        kinds.push(*kind);
        end = at + text.len();
    }
    parts.push(request[end..].to_string());
    let stored = Stored {
        tool_spec_sha256: spec.into(),
        root: root.into(),
        parts,
        kinds,
        program: Program::Run { steps, emit: emit.clone() },
    };
    let name = sha(&format!("{spec}\0{root}\0{}", stored.parts.join("\0")));
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let tmp = dir.join(format!("{name}.tmp{}", std::process::id()));
    std::fs::write(&tmp, serde_json::to_string_pretty(&stored).unwrap()).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, dir.join(format!("{name}.json"))).map_err(|e| e.to_string())
}

fn capture(stored: &Stored, request: &str) -> Option<Vec<String>> {
    let mut rest = request.strip_prefix(stored.parts[0].as_str())?;
    let mut values = Vec::new();
    for part in &stored.parts[1..] {
        let len = rest.find(|c| !slot_char(c)).unwrap_or(rest.len());
        if len == 0 {
            return None;
        }
        values.push(rest[..len].to_string());
        rest = rest[len..].strip_prefix(part.as_str())?;
    }
    rest.is_empty().then_some(values)
}

fn bind(stored: &Stored, values: &[String]) -> Option<Program> {
    let Program::Run { steps, emit } = &stored.program else { return None };
    let mut steps = steps.clone();
    for step in &mut steps {
        for (_, v) in &mut step.args {
            if let Value::Param(i) = *v {
                *v = match stored.kinds.get(i)? {
                    Kind::Str => Value::Str(values.get(i)?.clone()),
                    Kind::Int => Value::Int(values.get(i)?.parse().ok()?),
                };
            }
        }
    }
    Some(Program::Run { steps, emit: emit.clone() })
}

/// ちょうど1つのプログラムに当たるときだけ返す
pub fn lookup(dir: &Path, request: &str, root: &str, spec: &str) -> Result<Program, &'static str> {
    let mut found: Option<Program> = None;
    let mut entries: Vec<_> = std::fs::read_dir(dir).map_err(|_| "保存が無い")?.filter_map(|e| e.ok()).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        if entry.path().extension().is_none_or(|x| x != "json") {
            continue;
        }
        let Some(stored) = std::fs::read(entry.path()).ok().and_then(|b| serde_json::from_slice::<Stored>(&b).ok())
        else {
            continue;
        };
        if stored.tool_spec_sha256 != spec || stored.root != root || stored.parts.len() != stored.kinds.len() + 1 {
            continue;
        }
        if let Some(program) = capture(&stored, request).and_then(|v| bind(&stored, &v)) {
            if found.as_ref().is_some_and(|p| *p != program) {
                return Err("複数のプログラムに当たる");
            }
            found = Some(program);
        }
    }
    found.ok_or("一致する保存が無い")
}
