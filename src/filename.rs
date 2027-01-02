//! Cross-platform-safe filename slug helpers.
//!
//! A single pure, deterministic primitive shared by features that turn
//! arbitrary user-controlled text (PDF bookmark titles, metadata) into
//! a filesystem-safe file stem — e.g. split-by-bookmarks.
//!
//! Windows is the strictest target and drives the rules (forbidden
//! characters, reserved device names, no trailing dot/space). The
//! function is **pure**: collision handling (e.g. appending ` (2)`) is
//! the caller's responsibility, never done here.
//!
//! NOTE (deviation from the original plan): Unicode NFC
//! normalization is intentionally deferred — it would require adding
//! `unicode-normalization` as a *direct* dependency (it is only a
//! transitive dep today), which is out of scope for this increment and
//! is a cosmetic nicety, not a filesystem-safety concern. Tracked as a
//! roadmap item; rule 1 here is whitespace-trim only.

/// Maximum slug length in bytes (keeps total paths well under the
/// 255-byte component limit common to ext4/APFS/NTFS).
pub const DEFAULT_MAX_SLUG_BYTES: usize = 80;

/// The names of Windows devices (case-insensitive), which the superscript digits one to
/// three number as well. A file of such a name, with whatever after its first dot, is the
/// device on releases before Windows 11.
const WINDOWS_RESERVED: &[&str] = &[
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    "COM0",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "COM\u{b9}",
    "COM\u{b2}",
    "COM\u{b3}",
    "LPT0",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
    "LPT\u{b9}",
    "LPT\u{b2}",
    "LPT\u{b3}",
];

/// Whether Windows takes a file called `name` for a device: by what stands before the
/// first dot, without the spaces at its end.
fn is_windows_device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default().trim_end();
    WINDOWS_RESERVED
        .iter()
        .any(|device| device.eq_ignore_ascii_case(stem))
}

/// A file name an embedded file's name from the document can safely be
/// saved under: the last path component only (a `/`- or `\\`-separated path,
/// `..`, an absolute or UNC path, and a drive prefix are dropped), with no
/// control character or character a file system reads as syntax
/// (`< > : " | ? *`), no trailing dot or space, and no Windows device name
/// (`CON`, `NUL`, `COM1`, … get a leading `_`). An empty result, `.` or `..`
/// is `attachment`. Anything else — spaces, parentheses, non-ASCII — is kept.
pub fn safe_attachment_name(name: &str) -> String {
    let last = name.rsplit(['/', '\\']).next().unwrap_or("");
    let mut out: String = last
        .chars()
        .filter(|c| !c.is_control())
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();
    while out.ends_with(['.', ' ']) {
        out.pop();
    }
    let out = out.trim_start().to_string();
    if out.is_empty() || out == "." || out == ".." {
        return "attachment".to_string();
    }
    if is_windows_device(&out) {
        format!("_{out}")
    } else {
        out
    }
}

/// Turn an arbitrary title into a cross-platform-safe file **stem**
/// (no extension), truncated to [`DEFAULT_MAX_SLUG_BYTES`].
///
/// Pure and deterministic. See [`slugify_title_with`] for a custom
/// byte budget. Never returns an empty string (falls back to
/// `"untitled"`).
pub fn slugify_title(title: &str) -> String {
    slugify_title_with(title, DEFAULT_MAX_SLUG_BYTES)
}

/// As [`slugify_title`] but with an explicit max byte budget. A
/// `max_bytes` of 0 is treated as [`DEFAULT_MAX_SLUG_BYTES`] (a 0-byte
/// filename is never useful — fail-safe, not fail-empty).
pub fn slugify_title_with(title: &str, max_bytes: usize) -> String {
    let budget = if max_bytes == 0 {
        DEFAULT_MAX_SLUG_BYTES
    } else {
        max_bytes
    };

    // Rule 1 (partial): trim surrounding whitespace. (NFC deferred —
    // see module docs.)
    let trimmed = title.trim();

    // Rules 2–3: replace forbidden / control / whitespace chars — and
    // a literal '-' — with '-', collapsing any run of those into a
    // single '-' (rule 3 collapses runs of whitespace *and* '-').
    let mut out = String::with_capacity(trimmed.len());
    let mut last_was_dash = false;
    for ch in trimmed.chars() {
        let forbidden = ch == '-'
            || matches!(ch, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|')
            || ch.is_control()
            || ch.is_whitespace();
        if forbidden {
            if !last_was_dash {
                out.push('-');
                last_was_dash = true;
            }
        } else {
            out.push(ch);
            last_was_dash = false;
        }
    }

    // Rule 3 (cont.): trim leading/trailing '-'.
    // Rule 4: Windows forbids a trailing '.' (there is no space left). Both
    // go together: a '.' behind a '-' is exposed by taking the '-' away, and
    // "." and ".." are no names of files.
    let mut slug = out
        .trim_start_matches('-')
        .trim_end_matches(['-', '.'])
        .to_string();

    // Rule 5: empty after sanitization => "untitled".
    if slug.is_empty() {
        slug = "untitled".to_string();
    }

    // Rule 6: Windows reserved device names (case-insensitive) → `_`-prefix.
    if is_windows_device(&slug) {
        slug.insert(0, '_');
    }

    // Rule 7: truncate to the byte budget without splitting a UTF-8
    // codepoint, then re-trim a dash or a dot the cut may have exposed.
    if slug.len() > budget {
        let mut end = budget;
        while end > 0 && !slug.is_char_boundary(end) {
            end -= 1;
        }
        slug.truncate(end);
        slug = slug.trim_end_matches(['-', '.']).to_string();
        if is_windows_device(&slug) {
            // One more letter would not fit.
            slug = slug.replacen(|_: char| true, "_", 1);
        }
        if slug.is_empty() {
            slug = "untitled".to_string();
        }
    }

    slug
}

#[cfg(test)]
#[path = "_tests/filename__tests.rs"]
mod tests;
