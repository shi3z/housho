use super::*;

fn workspace(name: &str) -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!("dmir-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("root");
    std::fs::create_dir_all(root.join("app")).unwrap();
    std::fs::write(root.join("app/a.py"), "def alpha():\n    pass\n").unwrap();
    std::fs::write(root.join("app/b.py"), "def beta():\n    alpha()\n").unwrap();
    std::fs::write(base.join("secret.txt"), "secret\n").unwrap();
    std::os::unix::fs::symlink(base.join("secret.txt"), root.join("link.txt")).unwrap();
    (root.canonicalize().unwrap(), base.join("store"))
}

fn go(root: &PathBuf, request: &str, src: &str) -> VerifiedTrace {
    execute(root, request, ir::parse(src), "compiled")
}

#[test]
fn rejects_without_repair() {
    let (root, _) = workspace("reject");
    let request = "app で alpha を検索して app/a.py ../secret.txt link.txt app/no.py";
    for (src, code) in [
        ("```\nr0 = LIST()\nEMIT(r0)\n```", "SYNTAX"),
        ("r0 = LIST(path=\"app\")", "NO_EMIT"),
        ("r1 = LIST()\nEMIT(r1)", "BAD_REGISTER"),
        ("r0 = DELETE(path=\"app\")\nEMIT(r0)", "UNKNOWN_OP"),
        ("r0 = READ(path=\"app/a.py\", encoding=\"app\")\nEMIT(r0)", "UNKNOWN_ARG"),
        ("r0 = READ()\nEMIT(r0)", "MISSING_ARG"),
        ("r0 = READ(path=r0)\nEMIT(r0)", "UNDEFINED_REGISTER"),
        ("r0 = LIST()\nr1 = READ(path=r0.first_path)\nEMIT(r1)", "BAD_FIELD"),
        ("r0 = LIST()\nr1 = READ(path=r0.count)\nEMIT(r1)", "TYPE"),
        ("r0 = GREP(pattern=\"gamma\")\nEMIT(r0)", "FABRICATED"),
        ("r0 = READ(path=\"app/a.py\", limit=5)\nEMIT(r0)", "FABRICATED"),
        ("r0 = READ(path=\"app/no.py\")\nEMIT(r0)", "NOT_FOUND"),
        ("r0 = READ(path=\"../secret.txt\")\nEMIT(r0)", "OUT_OF_ROOT"),
        ("r0 = READ(path=\"link.txt\")\nEMIT(r0)", "OUT_OF_ROOT"),
        ("HALT_UNSUPPORTED(span=\"昨日の分だけ\")", "FABRICATED"),
    ] {
        let t = go(&root, request, src);
        assert_eq!((t.status, t.code.as_str()), ("reject", code), "{src}");
    }
    assert_eq!(go(&root, request, "HALT_CLARIFY(missing=\"対象\")").status, "clarify");
}

#[test]
fn executes_deterministically() {
    let (root, _) = workspace("exec");
    let request = "app で alpha を検索して最初のファイルを読み、件数も出して";
    let src = "r0 = GREP(pattern=\"alpha\", path=\"app\")\nr1 = READ(path=r0.first_path)\nEMIT(r1, r0.count)";
    let t = go(&root, request, src);
    assert_eq!(t.status, "ok", "{}", t.message);
    assert_eq!(t.emit, ["     1\tdef alpha():\n     2\t    pass\n", "2"]);
    assert_eq!(t.trace_sha256, go(&root, request, src).trace_sha256);
}

#[test]
fn reuses_only_the_same_sentence() {
    let (root, store) = workspace("store");
    let root_text = root.display().to_string();
    let program = ir::parse("r0 = GREP(pattern=\"alpha\", path=\"app\")\nEMIT(r0)").unwrap();
    store::save(&store, "app で alpha を検索して", &root_text, &spec_hash(), &program).unwrap();
    let hit = |r: &str| store::lookup(&store, r, &root_text, &spec_hash());
    let t = execute(&root, "app で beta を検索して", Ok(hit("app で beta を検索して").unwrap()), "cache");
    assert_eq!((t.status, t.emit[0].as_str()), ("ok", "app/b.py:1:def beta():"));
    for different in [
        "app 以外で alpha を検索して",
        "app で alpha を検索しないで",
        "app で alpha 以外を検索して",
        "app で alpha か beta を検索して",
        "app で alpha を検索して、コメントは除いて",
        "app で alpha を検索してから削除して",
    ] {
        assert!(hit(different).is_err(), "{different}");
    }
    // ツール仕様か作業ディレクトリが変われば使わない
    assert!(store::lookup(&store, "app で beta を検索して", &root_text, "other").is_err());
    assert!(store::lookup(&store, "app で beta を検索して", "/elsewhere", &spec_hash()).is_err());
    // 引数の位置を1つに決められない要求は保存しない
    let twice = store::save(&store, "alpha で alpha を検索", &root_text, &spec_hash(), &ir::parse("r0 = GREP(pattern=\"alpha\", path=\"alpha\")\nEMIT(r0)").unwrap());
    assert!(twice.is_err());
}
