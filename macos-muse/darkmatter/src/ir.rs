//! Flat-SSA IR: 解析、型検査、引数の由来確認。どれも直さずに拒否する。
//!
//!   r0 = GREP(pattern="load_config", path="app")
//!   r1 = READ(path=r0.first_path, limit=20)
//!   EMIT(r1)
//!
//! 停止は単独の1行: HALT_CLARIFY(missing="...") / HALT_UNSUPPORTED(span="...")

use serde::{Deserialize, Serialize};

pub const SPEC: &str = r#"READ(path: Path, offset: Int = 1, limit: Int = 400) -> File{text, lines: Int}
GREP(pattern: Str, path: Path = ".", glob: Str?) -> Matches{text, count: Int, first_path: Path}
LIST(path: Path = ".") -> Entries{text, count: Int}
"#;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Value {
    Str(String),
    Int(i64),
    Ref(usize, Option<String>),
    /// 保存したプログラムの引数
    Param(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Op {
    Read,
    Grep,
    List,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub op: Op,
    pub args: Vec<(String, Value)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Program {
    Run { steps: Vec<Step>, emit: Vec<Value> },
    Clarify(String),
    Unsupported(String),
}

#[derive(Debug, Clone)]
pub struct Reject {
    pub code: &'static str,
    pub message: String,
}

pub fn reject<T>(code: &'static str, message: impl Into<String>) -> Result<T, Reject> {
    Err(Reject { code, message: message.into() })
}

impl Step {
    pub fn arg(&self, name: &str) -> Option<&Value> {
        self.args.iter().find(|(k, _)| k == name).map(|(_, v)| v)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Type {
    Str,
    Path,
    Int,
    Text,
}

fn params(op: Op) -> &'static [(&'static str, Type, bool)] {
    match op {
        Op::Read => &[("path", Type::Path, true), ("offset", Type::Int, false), ("limit", Type::Int, false)],
        Op::Grep => &[("pattern", Type::Str, true), ("path", Type::Path, false), ("glob", Type::Str, false)],
        Op::List => &[("path", Type::Path, false)],
    }
}

/// レジスタの型。field なしは出力テキスト全体
fn field_type(op: Op, field: Option<&str>) -> Option<Type> {
    match (op, field) {
        (_, None) => Some(Type::Text),
        (Op::Read, Some("lines")) => Some(Type::Int),
        (Op::Grep | Op::List, Some("count")) => Some(Type::Int),
        (Op::Grep, Some("first_path")) => Some(Type::Path),
        _ => None,
    }
}

// ---------------------------------------------------------------- 解析

/// 引用符の中を考慮して、最上位のカンマで区切る
fn split_top(s: &str) -> Result<Vec<&str>, Reject> {
    let (mut out, mut start, mut quoted, mut escaped) = (Vec::new(), 0, false, false);
    for (i, ch) in s.char_indices() {
        if escaped {
            escaped = false;
        } else if quoted && ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            quoted = !quoted;
        } else if ch == ',' && !quoted {
            out.push(s[start..i].trim());
            start = i + 1;
        }
    }
    if quoted {
        return reject("SYNTAX", "閉じていない文字列");
    }
    out.push(s[start..].trim());
    if out.len() == 1 && out[0].is_empty() {
        out.clear();
    } else if out.iter().any(|p| p.is_empty()) {
        return reject("SYNTAX", "余分なカンマ");
    }
    Ok(out)
}

fn register(s: &str) -> Option<usize> {
    let d = s.strip_prefix('r')?;
    if d.is_empty() || !d.bytes().all(|b| b.is_ascii_digit()) || (d.len() > 1 && d.starts_with('0')) {
        return None;
    }
    d.parse().ok()
}

fn value(s: &str) -> Result<Value, Reject> {
    if s.starts_with('"') {
        return serde_json::from_str::<String>(s)
            .map(Value::Str)
            .or_else(|_| reject("SYNTAX", format!("不正な文字列: {s}")));
    }
    if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
        return s.parse().map(Value::Int).or_else(|_| reject("SYNTAX", format!("大きすぎる整数: {s}")));
    }
    let (reg, field) = match s.split_once('.') {
        Some((r, f)) => (r, Some(f.to_string())),
        None => (s, None),
    };
    match register(reg) {
        Some(n) => Ok(Value::Ref(n, field)),
        None => reject("SYNTAX", format!("不明な値: {s}")),
    }
}

/// `NAME(...)` を名前と中身に分ける
fn call(s: &str) -> Result<(&str, &str), Reject> {
    match s.split_once('(') {
        Some((name, rest)) if rest.ends_with(')') => Ok((name, &rest[..rest.len() - 1])),
        _ => reject("SYNTAX", format!("解釈できない行: {s}")),
    }
}

fn keyword_args(body: &str) -> Result<Vec<(String, Value)>, Reject> {
    let mut args: Vec<(String, Value)> = Vec::new();
    for part in split_top(body)? {
        let Some((key, v)) = part.split_once('=') else {
            return reject("SYNTAX", format!("引数は name=value: {part}"));
        };
        if args.iter().any(|(k, _)| k == key.trim()) {
            return reject("DUPLICATE_ARG", key.trim());
        }
        args.push((key.trim().to_string(), value(v.trim())?));
    }
    Ok(args)
}

fn halt_text(body: &str, key: &str) -> Result<String, Reject> {
    match keyword_args(body)?.as_slice() {
        [(k, Value::Str(s))] if k == key && !s.trim().is_empty() => Ok(s.clone()),
        _ => reject("SYNTAX", format!("停止には {key}=\"...\" だけを指定する")),
    }
}

pub fn parse(src: &str) -> Result<Program, Reject> {
    let lines: Vec<&str> = src.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() {
        return reject("EMPTY", "IR が空");
    }
    if lines.len() > 9 {
        return reject("TOO_LONG", "IR が長すぎる");
    }
    if lines.len() == 1 {
        if let Ok((name, body)) = call(lines[0]) {
            match name {
                "HALT_CLARIFY" => return Ok(Program::Clarify(halt_text(body, "missing")?)),
                "HALT_UNSUPPORTED" => return Ok(Program::Unsupported(halt_text(body, "span")?)),
                _ => {}
            }
        }
    }
    let (last, body) = lines.split_last().unwrap();
    let mut steps = Vec::new();
    for (i, line) in body.iter().enumerate() {
        let Some((lhs, rhs)) = line.split_once('=') else {
            return reject("SYNTAX", format!("解釈できない行: {line}"));
        };
        if register(lhs.trim()) != Some(i) {
            return reject("BAD_REGISTER", format!("r{i} が必要: {line}"));
        }
        let (name, args) = call(rhs.trim())?;
        let op = match name {
            "READ" => Op::Read,
            "GREP" => Op::Grep,
            "LIST" => Op::List,
            _ => return reject("UNKNOWN_OP", name),
        };
        steps.push(Step { op, args: keyword_args(args)? });
    }
    let (name, emit) = call(last)?;
    if name != "EMIT" || steps.is_empty() {
        return reject("NO_EMIT", "最後の行は EMIT、その前に1つ以上の命令が必要");
    }
    let emit = split_top(emit)?.into_iter().map(value).collect::<Result<Vec<_>, _>>()?;
    Ok(Program::Run { steps, emit })
}

// ---------------------------------------------------------------- 型検査

pub fn typecheck(program: &Program) -> Result<(), Reject> {
    let Program::Run { steps, emit } = program else { return Ok(()) };
    let ref_type = |limit: usize, n: usize, f: &Option<String>| -> Result<Type, Reject> {
        if n >= limit {
            return reject("UNDEFINED_REGISTER", format!("r{n}"));
        }
        field_type(steps[n].op, f.as_deref())
            .map_or_else(|| reject("BAD_FIELD", format!("r{n}.{}", f.as_deref().unwrap_or(""))), Ok)
    };
    for (i, step) in steps.iter().enumerate() {
        let spec = params(step.op);
        for (key, v) in &step.args {
            let Some((_, want, _)) = spec.iter().find(|(k, _, _)| k == key) else {
                return reject("UNKNOWN_ARG", format!("{:?} に {key} はない", step.op));
            };
            let ok = match v {
                Value::Str(s) => matches!(want, Type::Str | Type::Path) && !s.is_empty() && !s.contains('\0'),
                Value::Int(n) => *want == Type::Int && (1..=100_000).contains(n),
                Value::Ref(n, f) => ref_type(i, *n, f)? == *want,
                Value::Param(_) => false,
            };
            if !ok {
                return reject("TYPE", format!("{key} は {want:?}"));
            }
        }
        if let Some((k, _, _)) = spec.iter().find(|(k, _, req)| *req && step.arg(k).is_none()) {
            return reject("MISSING_ARG", *k);
        }
    }
    if emit.is_empty() {
        return reject("NO_EMIT", "EMIT が空");
    }
    for v in emit {
        match v {
            Value::Ref(n, f) => {
                ref_type(steps.len(), *n, f)?;
            }
            _ => return reject("TYPE", "EMIT にはレジスタだけを指定する"),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- 由来確認

/// 整数は、要求文の中の数字の並びとまるごと一致すること
fn has_number(text: &str, n: i64) -> bool {
    text.split(|c: char| !c.is_ascii_digit()).any(|d| d.parse() == Ok(n))
}

/// IR のリテラルが要求文にそのまま現れるか。モデルが作った値は通さない。
pub fn provenance(program: &Program, request: &str) -> Result<(), Reject> {
    match program {
        Program::Clarify(_) => Ok(()),
        Program::Unsupported(span) if request.contains(span.as_str()) => Ok(()),
        Program::Unsupported(span) => reject("FABRICATED", format!("要求に無い span: {span}")),
        Program::Run { steps, .. } => {
            for step in steps {
                for (key, v) in &step.args {
                    let ok = match v {
                        Value::Str(s) => (key == "path" && s == ".") || request.contains(s.as_str()),
                        Value::Int(n) => (key == "offset" && *n == 1) || has_number(request, *n),
                        _ => true,
                    };
                    if !ok {
                        return reject("FABRICATED", format!("要求に無い値 {key}={v:?}"));
                    }
                }
            }
            Ok(())
        }
    }
}
