//! How much a validation says of a file.

/// How many errors, and how many warnings, a validation lists. A file states as much as it
/// likes that breaks a rule, and nobody reads more of them.
pub(crate) const MAX_FINDINGS: usize = 100_000;

/// The longest message or place of a finding, in bytes. What a file names is quoted in them.
const MAX_FINDING_BYTES: usize = 1000;

/// Add `finding` to `findings`; in the place of the first that is too many, what `rest`
/// gives: that there are more.
pub(crate) fn add_finding<T>(findings: &mut Vec<T>, finding: T, rest: impl FnOnce(String) -> T) {
    if findings.len() < MAX_FINDINGS {
        findings.push(finding);
    } else if findings.len() == MAX_FINDINGS {
        findings.push(rest(format!(
            "there are more than {MAX_FINDINGS} findings; the others are not listed"
        )));
    }
}

/// `text` as a finding has it: a longer one is cut.
pub(crate) fn finding_text(text: impl Into<String>) -> String {
    let mut text = text.into();
    if text.len() > MAX_FINDING_BYTES {
        let mut end = MAX_FINDING_BYTES;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push('\u{2026}');
        text.shrink_to_fit();
    }
    text
}

#[cfg(test)]
#[path = "_tests/findings__tests.rs"]
mod tests;
