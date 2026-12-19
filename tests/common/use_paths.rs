//! The crate paths a source file names, for the tests that check which layer
//! may use which.
//!
//! Every `use` is expanded to full paths (`use crate::{a::{b, c}, d::e}` gives
//! `crate::a::b`, `crate::a::c`, `crate::d::e`), `self::` and `super::` are
//! resolved against the file's own module, and a path written inline in code
//! (`crate::a::b::f(…)`) counts as well. Comments and `#[cfg(test)]` modules
//! are left out, wherever in the file they sit.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// Every `.rs` file under `dir`.
pub fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect(dir, &mut out);
    out.sort();
    out
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            collect(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The module path of `file` under `src` (`src/model/text.rs` is
/// `crate::model::text`, `src/model/mod.rs` is `crate::model`).
fn module_of(src: &Path, file: &Path) -> Vec<String> {
    let rel = file.strip_prefix(src).expect("file under src");
    let mut parts = vec!["crate".to_string()];
    for c in rel.components() {
        parts.push(c.as_os_str().to_string_lossy().into_owned());
    }
    let last = parts.pop().expect("file name");
    let stem = last.trim_end_matches(".rs");
    if stem != "mod" && stem != "lib" {
        parts.push(stem.to_string());
    }
    parts
}

/// `text` without comments, string literals and `#[cfg(test)]` modules.
fn code_of(text: &str) -> String {
    // Comments and strings out, character by character.
    let b = text.as_bytes();
    let mut s = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut depth = 0;
            while i < b.len() {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
        } else if b[i] == b'\'' && b.get(i + 2) == Some(&b'\'') {
            i += 3;
        } else if b[i] == b'\'' && b.get(i + 1) == Some(&b'\\') {
            i += 2;
            while i < b.len() && b[i] != b'\'' {
                i += 1;
            }
            i += 1;
        } else if b[i] == b'r'
            && (b.get(i + 1) == Some(&b'#') || b.get(i + 1) == Some(&b'"'))
            && !s.chars().last().is_some_and(is_ident)
        {
            let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
            let open = i + 1 + hashes;
            if b.get(open) != Some(&b'"') {
                s.push('r');
                i += 1;
                continue;
            }
            let close: Vec<u8> = std::iter::once(b'"')
                .chain(std::iter::repeat_n(b'#', hashes))
                .collect();
            i = open + 1;
            while i < b.len() && !b[i..].starts_with(&close) {
                i += 1;
            }
            i += close.len();
            s.push_str("\"\"");
        } else if b[i] == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i += 1;
            s.push_str("\"\"");
        } else {
            s.push(b[i] as char);
            i += 1;
        }
    }
    // `#[cfg(test)] mod name { … }` out, by brace depth.
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(at) = rest.find("#[cfg(test)]") {
        out.push_str(&rest[..at]);
        let after = rest[at + "#[cfg(test)]".len()..].trim_start();
        let is_mod = after.starts_with("mod ") || after.starts_with("pub mod ");
        let open = after.find(['{', ';']);
        match (is_mod, open) {
            (true, Some(o)) if after.as_bytes()[o] == b'{' => {
                let mut depth = 0usize;
                let mut end = after.len();
                for (k, ch) in after[o..].char_indices() {
                    match ch {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                end = o + k + 1;
                                break;
                            }
                        },
                        _ => {},
                    }
                }
                rest = &after[end..];
            },
            _ => {
                out.push_str("#[cfg(test)]");
                rest = &rest[at + "#[cfg(test)]".len()..];
            },
        }
    }
    out.push_str(rest);
    out
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Expand one use tree (`a::{b, c::{d}}`) onto `prefix`.
fn expand(tree: &str, prefix: &str, out: &mut Vec<String>) {
    let tree = tree.trim();
    if tree.is_empty() {
        return;
    }
    if let Some(open) = tree.find('{') {
        let head = tree[..open].trim().trim_end_matches("::");
        let close = tree.rfind('}').unwrap_or(tree.len());
        let inner = &tree[open + 1..close];
        let base = join(prefix, head);
        let mut depth = 0;
        let mut start = 0;
        for (k, ch) in inner.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => depth -= 1,
                ',' if depth == 0 => {
                    expand(&inner[start..k], &base, out);
                    start = k + 1;
                },
                _ => {},
            }
        }
        expand(&inner[start..], &base, out);
    } else {
        let path = tree.split(" as ").next().unwrap_or(tree).trim();
        let path = path.strip_suffix("::*").unwrap_or(path);
        if path == "self" {
            out.push(prefix.to_string());
        } else {
            out.push(join(prefix, path));
        }
    }
}

fn join(prefix: &str, rest: &str) -> String {
    match (prefix.is_empty(), rest.is_empty()) {
        (true, _) => rest.to_string(),
        (_, true) => prefix.to_string(),
        _ => format!("{prefix}::{rest}"),
    }
}

/// `path` with a leading `self::`/`super::` resolved against `module`.
fn resolve(path: &str, module: &[String]) -> String {
    let mut segs: Vec<&str> = path.split("::").map(str::trim).collect();
    let mut base: Vec<String> = module.to_vec();
    match segs.first().copied() {
        Some("self") => {
            segs.remove(0);
        },
        Some("super") => {
            while segs.first() == Some(&"super") {
                segs.remove(0);
                base.pop();
            }
        },
        _ => return path.split_whitespace().collect::<Vec<_>>().join(""),
    }
    let mut all = base;
    all.extend(segs.iter().map(|s| s.to_string()));
    all.join("::")
}

/// Every crate path `file` names.
pub fn paths_in(src: &Path, file: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(file).expect("read");
    paths_in_text(&text, &module_of(src, file))
}

/// Every crate path `text`, the source of module `module`
/// (`["crate", "model", "text"]`), names.
pub fn paths_in_text(text: &str, module: &[String]) -> Vec<String> {
    let code = code_of(text);
    let mut found = Vec::new();
    // `use` statements, expanded.
    let mut rest = code.as_str();
    while let Some(at) = rest.find("use ") {
        let before = rest[..at].chars().last();
        let stmt_start = at + 4;
        if before.is_some_and(is_ident) {
            rest = &rest[stmt_start..];
            continue;
        }
        let end = rest[stmt_start..]
            .find(';')
            .map_or(rest.len(), |e| stmt_start + e);
        let tree: String = rest[stmt_start..end]
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let mut paths = Vec::new();
        expand(&tree, "", &mut paths);
        for p in paths {
            let p = p.trim_start_matches("::").to_string();
            if p.starts_with("crate") || p.starts_with("super") || p.starts_with("self") {
                found.push(resolve(&p, module));
            }
        }
        rest = &rest[end..];
    }
    // Inline paths in code.
    for anchor in ["crate::", "super::"] {
        let mut from = 0;
        while let Some(k) = code[from..].find(anchor) {
            let at = from + k;
            let before = code[..at].chars().last();
            from = at + anchor.len();
            if before.is_some_and(|c| is_ident(c) || c == ':') {
                continue;
            }
            let tail: String = code[at..]
                .chars()
                .take_while(|&c| is_ident(c) || c == ':')
                .collect();
            let tail = tail.trim_end_matches(':');
            if tail != "crate" && tail != "super" {
                found.push(resolve(tail, module));
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

/// Each path in `files` under one of `layers` (`crate::extractors` covers
/// `crate::extractors::text::X`, not `crate::extractors_extra`), as
/// `file: path`.
pub fn uses_of(src: &Path, files: &[PathBuf], layers: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for file in files {
        for path in paths_in(src, file) {
            if layers
                .iter()
                .any(|l| path == *l || path.starts_with(&format!("{l}::")))
            {
                out.push(format!("{}: {path}", file.display()));
            }
        }
    }
    out
}
