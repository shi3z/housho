//! 概念 ID から過去コンテキストを引く転置インデックス。
//!
//! 1件は追記専用の JSONL に保存し、開くときに読み直して組み立てる。概念は ID だけで扱い、
//! 概念名の比較も、全コンテキストの密ベクトルの総当たりもしない。問い合わせの計算量は、
//! 問い合わせに含まれる概念の投稿リストの長さの合計に比例する。

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::os::raw::c_char;
use std::path::Path;

#[derive(Serialize, Deserialize, Clone)]
pub struct Entry {
    /// コンテキスト ID (MemoryStore のアドレス)
    pub id: u64,
    pub time: f64,
    /// 元のコンテキストへの参照
    pub source: String,
    pub model: String,
    /// (概念 ID, 活性値)。活性値の大きい順
    pub concepts: Vec<(u32, f32)>,
}

#[derive(Deserialize)]
pub struct Query {
    pub concepts: Vec<(u32, f32)>,
    pub n: usize,
    /// 問い合わせ側と文書側で使う上位の概念数
    pub query_top: usize,
    pub doc_top: usize,
    /// これ未満の活性値は使わない
    pub threshold: f32,
    /// 多くのコンテキストに出る概念を軽くする
    pub idf: bool,
}

#[derive(Serialize)]
pub struct Hit {
    pub id: u64,
    pub score: f32,
    /// 寄与の大きい共通概念
    pub shared: Vec<u32>,
}

pub struct Index {
    model: String,
    log: File,
    entries: Vec<Entry>,
    /// 概念 -> (entries の添字, 活性値, 文書内の順位)
    postings: HashMap<u32, Vec<(u32, f32, u16)>>,
}

impl Index {
    pub fn open(path: &Path, model: &str) -> Result<Self, String> {
        let mut entries = Vec::new();
        if let Ok(f) = File::open(path) {
            for line in BufReader::new(f).lines() {
                let line = line.map_err(|e| e.to_string())?;
                let e: Entry = serde_json::from_str(&line).map_err(|e| e.to_string())?;
                // 別の版の概念 ID は意味が違うので混ぜない
                if e.model != model {
                    return Err(format!("インデックスのモデル版が違う: {} != {model}", e.model));
                }
                entries.push(e);
            }
        }
        let log = OpenOptions::new().create(true).append(true).open(path).map_err(|e| e.to_string())?;
        let mut index = Index { model: model.into(), log, entries: Vec::new(), postings: HashMap::new() };
        for e in entries {
            index.insert(e);
        }
        Ok(index)
    }

    fn insert(&mut self, e: Entry) {
        let doc = self.entries.len() as u32;
        for (rank, &(c, a)) in e.concepts.iter().enumerate() {
            self.postings.entry(c).or_default().push((doc, a, rank as u16));
        }
        self.entries.push(e);
    }

    pub fn add(&mut self, e: Entry) -> Result<(), String> {
        if e.model != self.model {
            return Err("モデル版が違う".into());
        }
        let mut line = serde_json::to_string(&e).map_err(|e| e.to_string())?;
        line.push('\n');
        self.log.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
        self.insert(e);
        Ok(())
    }

    pub fn query(&self, q: &Query) -> Vec<Hit> {
        let n = self.entries.len() as f32;
        let mut scores: HashMap<u32, (f32, Vec<(f32, u32)>)> = HashMap::new();
        for &(c, qa) in q.concepts.iter().take(q.query_top) {
            if qa < q.threshold {
                continue;
            }
            let Some(list) = self.postings.get(&c) else { continue };
            let usable = |p: &&(u32, f32, u16)| (p.2 as usize) < q.doc_top && p.1 >= q.threshold;
            let df = list.iter().filter(usable).count();
            if df == 0 {
                continue;
            }
            let weight = if q.idf { (1.0 + (n - df as f32 + 0.5) / (df as f32 + 0.5)).ln() } else { 1.0 };
            for &(doc, da, _) in list.iter().filter(usable) {
                let s = scores.entry(doc).or_default();
                let v = weight * qa * da;
                s.0 += v;
                s.1.push((v, c));
            }
        }
        let mut hits: Vec<(u32, f32, Vec<(f32, u32)>)> = scores.into_iter().map(|(d, (s, c))| (d, s, c)).collect();
        // 同点は新しい方を先に
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
        hits.truncate(q.n);
        hits.into_iter()
            .map(|(doc, score, mut shared)| {
                shared.sort_by(|a, b| b.0.total_cmp(&a.0));
                Hit { id: self.entries[doc as usize].id, score, shared: shared.into_iter().take(8).map(|x| x.1).collect() }
            })
            .collect()
    }
}

// ---------------------------------------------------------------- Python (ctypes) から呼ぶ口

unsafe fn text<'a>(p: *const c_char) -> &'a str {
    CStr::from_ptr(p).to_str().unwrap_or("")
}

#[no_mangle]
pub unsafe extern "C" fn uci_open(path: *const c_char, model: *const c_char) -> *mut Index {
    match Index::open(Path::new(text(path)), text(model)) {
        Ok(i) => Box::into_raw(Box::new(i)),
        Err(e) => {
            eprintln!("uceidx: {e}");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn uci_add(index: *mut Index, entry: *const c_char) -> i32 {
    match serde_json::from_str::<Entry>(text(entry)).map_err(|e| e.to_string()).and_then(|e| (*index).add(e)) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("uceidx: {e}");
            -1
        }
    }
}

/// 結果の JSON を返す。uci_free で解放する。不正な問い合わせは null
#[no_mangle]
pub unsafe extern "C" fn uci_query(index: *const Index, query: *const c_char) -> *mut c_char {
    let Ok(q) = serde_json::from_str::<Query>(text(query)) else { return std::ptr::null_mut() };
    CString::new(serde_json::to_string(&(*index).query(&q)).unwrap()).unwrap().into_raw()
}

#[no_mangle]
pub unsafe extern "C" fn uci_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(id: u64, concepts: &[(u32, f32)]) -> Entry {
        Entry { id, time: 0.0, source: format!("s{id}"), model: "m1".into(), concepts: concepts.to_vec() }
    }

    #[test]
    fn ranks_persists_and_checks_version() {
        let path = std::env::temp_dir().join(format!("uceidx-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut index = Index::open(&path, "m1").unwrap();
        index.add(entry(1, &[(7, 0.9), (1, 0.9)])).unwrap();
        index.add(entry(2, &[(7, 0.9), (2, 0.9)])).unwrap();
        index.add(entry(3, &[(7, 0.9), (3, 0.5)])).unwrap();
        let q = Query { concepts: vec![(7, 0.9), (2, 0.9)], n: 2, query_top: 8, doc_top: 8, threshold: 0.0, idf: true };
        let ids = |h: Vec<Hit>| h.iter().map(|x| x.id).collect::<Vec<_>>();
        assert_eq!(ids(index.query(&q)), [2, 3]); // まれな概念 2 が効き、残りは新しい順
        assert_eq!(ids(Index::open(&path, "m1").unwrap().query(&q)), [2, 3]);
        assert!(Index::open(&path, "m2").is_err());
        let strict = Query { threshold: 0.95, ..q };
        assert!(index.query(&strict).is_empty());
        std::fs::remove_file(path).unwrap();
    }
}
