use super::*;

/// A field nothing outside this file reads says so in its documentation,
/// so the options do not promise behaviour the parser lacks.
#[test]
fn test_every_option_the_parser_ignores_says_so() {
    let this = include_str!("../parser_config.rs");
    let start = this.find("pub struct ParserOptions {").expect("struct");
    let body = &this[start + "pub struct ParserOptions {".len()..];
    let body = &body[..body.find("\n}\n").expect("end of struct")];
    let mut others = String::new();
    let mut dirs = vec![std::path::PathBuf::from("src")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("src").flatten() {
            let path = entry.path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == "rs")
                && !path.ends_with("parser_config.rs")
            {
                others.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
            }
        }
    }
    let mut doc = String::new();
    for line in body.lines().map(str::trim) {
        if let Some(d) = line.strip_prefix("///") {
            doc.push_str(d);
        } else if let Some(field) = line.strip_prefix("pub ").and_then(|l| l.split(':').next()) {
            let read = others.contains(&format!(".{field}"));
            assert!(
                read || doc.contains("has no effect"),
                "`{field}` is read nowhere and its documentation does not say so"
            );
            doc.clear();
        }
    }
}

#[test]
fn test_strict_mode() {
    let opts = ParserOptions::strict();
    assert!(opts.strict);
    assert!(!opts.skip_invalid_objects);
    assert!(!opts.allow_missing_endobj);
}

#[test]
fn test_lenient_mode() {
    let opts = ParserOptions::lenient();
    assert!(!opts.strict);
    assert!(opts.skip_invalid_objects);
    assert!(opts.allow_missing_endobj);
}

#[test]
fn test_should_continue() {
    let strict = ParserOptions::strict();
    assert!(!strict.should_continue(0));

    let lenient = ParserOptions::lenient();
    assert!(lenient.should_continue(0));
    assert!(lenient.should_continue(999));
    assert!(!lenient.should_continue(1000));

    let very_lenient = ParserOptions::very_lenient();
    assert!(very_lenient.should_continue(0));
    assert!(very_lenient.should_continue(10000));
}
