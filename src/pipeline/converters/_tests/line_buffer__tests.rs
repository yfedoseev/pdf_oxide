use super::*;

/// What a line says of itself is what a look at its text says, whatever was done to it.
#[test]
fn test_a_line_knows_its_ends() {
    let mut state = 5_u32;
    let mut next = |below: usize| {
        state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (state >> 16) as usize % below
    };
    let pieces = [
        "- ", "-", " ", "", "a", "\u{3000}", "- - ", " é ", "\n", "- x",
    ];
    let mut line = LineBuffer::default();
    let mut text = String::new();
    for step in 0..20_000 {
        match next(12) {
            0 => {
                line.clear();
                text.clear();
            },
            1 => assert_eq!(line.pop(), text.pop()),
            2 => {
                let mut length = next(text.len() + 1);
                while !text.is_char_boundary(length) {
                    length -= 1;
                }
                line.truncate(length);
                text.truncate(length);
            },
            3 => {
                let space = text.split_off(text.trim_end().len());
                assert_eq!(line.take_trailing_space(), space);
            },
            4 => {
                line.push('-');
                text.push('-');
            },
            _ => {
                let piece = pieces[next(pieces.len())];
                line.push_str(piece);
                text.push_str(piece);
            },
        }
        let seen = (&*line, line.trimmed_end(), line.is_blank(), line.is_blank_after_markers());
        let after_markers = text.trim_start_matches("- ").trim();
        let expected =
            (text.as_str(), text.trim_end(), text.trim().is_empty(), after_markers.is_empty());
        assert_eq!(seen, expected, "step {step}");
    }
}

#[test]
fn test_a_line_knows_its_word_hyphen_as_the_text_does() {
    let pieces = ["sub-", " ", "-", "", "word", "\n", "--", "1] -"];
    for first in pieces {
        for second in pieces {
            for third in pieces {
                let mut line = LineBuffer::default();
                for piece in [first, second, third] {
                    line.push_str(piece);
                }
                assert_eq!(
                    line.ends_with_word_hyphen(),
                    crate::pipeline::converters::ends_with_word_hyphen(&line),
                    "{:?}",
                    &*line
                );
            }
        }
    }
}
