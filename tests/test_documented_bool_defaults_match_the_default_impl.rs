//! A `bool` field whose doc comment states its default ("Default: true",
//! "**Default**: false", "Default `true`") holds that value in the struct's
//! `impl Default`. A doc that says one thing while `Default` does the other
//! misleads every caller who reads the doc instead of the code.

use std::path::{Path, PathBuf};

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The value a doc line states as the default, if it states one:
/// "Default: true", "**Default**: `false`", "Default `true`", "(default:
/// true)", "Defaults to `false`", "The default is true".
fn documented_default(doc: &str) -> Option<bool> {
    let lower = doc.to_ascii_lowercase();
    for (at, _) in lower.match_indices("default") {
        let mut rest = lower[at + "default".len()..].trim_start_matches('s');
        rest = rest.trim_start_matches(['*', ' ', '`']);
        for word in ["to ", "is "] {
            if let Some(r) = rest.strip_prefix(word) {
                rest = r;
            }
        }
        let rest = rest.trim_start_matches(['*', ':', '=', ' ', '`']);
        if rest.starts_with("true") {
            return Some(true);
        }
        if rest.starts_with("false") {
            return Some(false);
        }
    }
    None
}

/// `(struct, field, documented default, struct derives Default)` for each
/// documented `pub field: bool`.
fn documented_fields(lines: &[&str]) -> Vec<(String, String, bool, bool)> {
    let mut out = Vec::new();
    let mut current_struct = String::new();
    let mut derives = false;
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("pub struct ") {
            current_struct = rest
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .next()
                .unwrap_or("")
                .to_string();
            derives = lines[..i]
                .iter()
                .rev()
                .map(|l| l.trim())
                .take_while(|l| l.starts_with("#[") || l.starts_with("///") || l.starts_with("//"))
                .any(|l| l.starts_with("#[derive(") && l.contains("Default"));
            continue;
        }
        let Some(field) = t
            .strip_prefix("pub ")
            .and_then(|r| r.strip_suffix(": bool,"))
        else {
            continue;
        };
        let mut j = i;
        while j > 0 {
            j -= 1;
            let above = lines[j].trim();
            if above.starts_with("#[") {
                continue;
            }
            let Some(doc) = above.strip_prefix("///") else {
                break;
            };
            if let Some(value) = documented_default(doc) {
                out.push((current_struct.clone(), field.to_string(), value, derives));
                break;
            }
        }
    }
    out
}

/// The text of the block whose header starts at `start` (brace-matched).
fn block(text: &str, start: usize) -> &str {
    let body = &text[start..];
    let mut depth = 0usize;
    for (k, c) in body.char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &body[..k];
                }
            },
            _ => {},
        }
    }
    body
}

/// The literal a block assigns to `field`, if it assigns one.
fn assigned(body: &str, field: &str) -> Option<bool> {
    let mut found = None;
    for line in body.lines() {
        if let Some(rest) = line.trim().strip_prefix(&format!("{field}:")) {
            let rest = rest.trim();
            if rest.starts_with("true") {
                found = Some(true);
            } else if rest.starts_with("false") {
                found = Some(false);
            }
        }
    }
    found
}

/// The value `name`'s `Default` gives `field`: the literal its `impl
/// Default` assigns, or the one assigned by the constructor that impl
/// delegates to (`Self::new()`, `Name::balanced()`), or `false` when the
/// struct derives `Default`.
fn default_value(text: &str, name: &str, field: &str, derived: bool) -> Option<bool> {
    let Some(start) = text.find(&format!("impl Default for {name} {{")) else {
        return derived.then_some(false);
    };
    let body = block(text, start);
    if let Some(value) = assigned(body, field) {
        return Some(value);
    }
    // A delegating default: `Self::f()` or `Name::f()`.
    let call = body
        .split(|c: char| c.is_whitespace() || c == '{' || c == '}')
        .find_map(|tok| {
            tok.strip_prefix("Self::")
                .or_else(|| tok.strip_prefix(&format!("{name}::")))
                .and_then(|r| r.strip_suffix("()"))
        })?;
    let header = format!("impl {name} {{");
    for (at, _) in text.match_indices(&header) {
        let imp = block(text, at);
        if let Some(f) = imp.find(&format!("fn {call}(")) {
            let fn_start = at + f;
            return assigned(block(text, fn_start), field);
        }
    }
    None
}

#[test]
fn test_documented_bool_defaults_match_the_default_impl() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    files.sort();
    let mut checked = 0;
    let mut wrong = Vec::new();
    for file in &files {
        let text = std::fs::read_to_string(file).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (name, field, documented, derived) in documented_fields(&lines) {
            let Some(actual) = default_value(&text, &name, &field, derived) else {
                continue;
            };
            checked += 1;
            if actual != documented {
                wrong.push(format!(
                    "{}: {name}::{field} is documented as defaulting to {documented}, \
                     but `impl Default` sets {actual}",
                    file.strip_prefix(&root).unwrap().display()
                ));
            }
        }
    }
    assert!(checked > 5, "found only {checked} documented defaults; the scan is broken");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn test_a_documented_default_is_read_in_each_spelling() {
    assert_eq!(documented_default(" **Default**: true (adaptive)"), Some(true));
    assert_eq!(documented_default(" Default: `false`."), Some(false));
    assert_eq!(documented_default(" Default `true`."), Some(true));
    assert_eq!(documented_default(" Defaults are listed below."), None);
    assert_eq!(documented_default(" Draw a frame (default: true)."), Some(true));
    assert_eq!(documented_default(" Defaults to `false`."), Some(false));
    assert_eq!(documented_default(" The default is true."), Some(true));
}

#[test]
fn test_a_derived_default_and_a_delegating_default_are_read() {
    let derived =
        "#[derive(Debug, Default)]\npub struct D {\n    /// Default: true\n    pub on: bool,\n}\n";
    let lines: Vec<&str> = derived.lines().collect();
    let fields = documented_fields(&lines);
    assert_eq!(fields, vec![("D".to_string(), "on".to_string(), true, true)]);
    assert_eq!(default_value(derived, "D", "on", true), Some(false));

    let delegating =
        "impl Default for E {\n    fn default() -> Self {\n        Self::new()\n    }\n}\n\
                      impl E {\n    pub fn new() -> Self {\n        Self { on: true }\n    }\n}\n";
    assert_eq!(default_value(delegating, "E", "on", false), None);
    let delegating =
        delegating.replace("Self { on: true }", "Self {\n            on: true,\n        }");
    assert_eq!(default_value(&delegating, "E", "on", false), Some(true));
}
