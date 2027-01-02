//! The line of a page's Markdown that is being written.

/// A line that knows where its text ends before the white space after it, and how many
/// list markers it begins with. Both are asked for with each run of a page, and a page
/// may write a line of any length.
#[derive(Default)]
pub(super) struct LineBuffer {
    text: String,
    /// The length of the line without the white space at its end.
    ends_at: usize,
    /// The length of the `- ` markers the line begins with.
    markers: usize,
}

/// Text that is added to at its end.
pub(super) trait Line: std::ops::Deref<Target = str> {
    fn push_str(&mut self, text: &str);
    fn pop(&mut self) -> Option<char>;

    fn push(&mut self, c: char) {
        self.push_str(c.encode_utf8(&mut [0; 4]));
    }
}

impl Line for String {
    fn push_str(&mut self, text: &str) {
        Self::push_str(self, text);
    }

    fn pop(&mut self) -> Option<char> {
        Self::pop(self)
    }
}

impl Line for LineBuffer {
    fn push_str(&mut self, text: &str) {
        let trimmed = text.trim_end().len();
        if trimmed > 0 {
            self.ends_at = self.text.len() + trimmed;
        }
        self.text.push_str(text);
        while self.text[self.markers..].starts_with("- ") {
            self.markers += 2;
        }
    }

    fn pop(&mut self) -> Option<char> {
        let last = self.text.chars().next_back()?;
        self.truncate(self.text.len() - last.len_utf8());
        Some(last)
    }
}

impl LineBuffer {
    pub(super) fn truncate(&mut self, length: usize) {
        self.text.truncate(length);
        if length < self.ends_at {
            self.ends_at = self.text.trim_end().len();
        }
        self.markers = self.markers.min(self.text.len() / 2 * 2);
    }

    pub(super) fn clear(&mut self) {
        *self = Self {
            text: std::mem::take(&mut self.text),
            ..Self::default()
        };
        self.text.clear();
    }

    /// Take the white space at the end of the line away from it.
    pub(super) fn take_trailing_space(&mut self) -> String {
        let space = self.text.split_off(self.ends_at);
        self.markers = self.markers.min(self.text.len() / 2 * 2);
        space
    }

    /// The line without the white space at its end.
    pub(super) fn trimmed_end(&self) -> &str {
        &self.text[..self.ends_at]
    }

    pub(super) fn is_blank(&self) -> bool {
        self.ends_at == 0
    }

    /// [`super::ends_with_word_hyphen`] of the line, without a look at its white space.
    pub(super) fn ends_with_word_hyphen(&self) -> bool {
        super::word_hyphen_ends(self.trimmed_end(), self.ends_at != self.text.len())
    }

    /// Whether the line has nothing but list markers so far.
    pub(super) fn is_blank_after_markers(&self) -> bool {
        self.ends_at <= self.markers
    }
}

impl std::ops::Deref for LineBuffer {
    type Target = str;

    fn deref(&self) -> &str {
        &self.text
    }
}

#[cfg(test)]
#[path = "_tests/line_buffer__tests.rs"]
mod tests;
