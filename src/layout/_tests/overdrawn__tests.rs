use super::*;

fn piece(text: &str, x: f32, sequence: usize) -> Piece<'_> {
    let width = text.chars().count() as f32 * 5.0;
    Piece {
        bbox: Rect::new(x, 700.0, width, 10.0),
        sequence,
        size: 10.0,
        text,
        parts: &[],
    }
}

fn read(line: &[Piece]) -> Option<String> {
    let order = of_line(line)?.order();
    Some(
        order
            .iter()
            .map(|&k| line[k].text)
            .collect::<Vec<_>>()
            .join(" "),
    )
}

#[test]
fn test_a_value_over_a_leader_is_read_after_it() {
    let mut line = vec![piece("Name", 0.0, 0)];
    line.extend((0..12).map(|k| piece(".", 25.0 + 8.0 * k as f32, 1 + k)));
    line.push(piece("Ann", 40.0, 20));
    line.push(piece("Lee", 60.0, 21));
    line.sort_by(|a, b| a.bbox.x.total_cmp(&b.bbox.x));
    assert_eq!(read(&line).as_deref(), Some("Name . . . . . . . . . . . . Ann Lee"));
}

#[test]
fn test_two_values_over_one_leader_keep_their_order() {
    let line = [
        piece("............", 0.0, 0),
        piece("one", 5.0, 9),
        piece("two", 40.0, 5),
    ];
    assert_eq!(read(&line).as_deref(), Some("............ one two"));
}

#[test]
fn test_text_that_only_touches_keeps_its_place() {
    // Kerned glyphs, each a show operation of its own, and a double strike.
    let mut line = vec![piece("T", 0.0, 0), piece(".", 3.2, 1), piece("S", 8.2, 2)];
    assert!(read(&line).is_none());
    line.push(piece("S", 8.3, 3));
    assert!(read(&line).is_none());
}

#[test]
fn test_an_accent_drawn_first_is_not_written_over() {
    let line = [
        piece("caf", 0.0, 0),
        piece("\u{b4}", 15.0, 1),
        piece("e is", 15.0, 2),
    ];
    assert!(read(&line).is_none());
}

#[test]
fn test_a_value_over_a_value_over_a_leader_is_read_once() {
    let line = [
        piece("........", 0.0, 0),
        piece("first", 5.0, 1),
        piece("second", 8.0, 2),
    ];
    assert_eq!(read(&line).as_deref(), Some("........ first second"));
}

#[test]
fn test_every_piece_is_kept_once_whatever_covers_what() {
    let words = ["aa", "bbb", "....", "c", "dddddd"];
    for seed in 0..500usize {
        let line: Vec<Piece> = (0..9)
            .map(|k| {
                let r = seed * 7919 + k * 104_729 + seed * k * 31;
                piece(words[r % 5], (r / 5 % 60) as f32, r / 11 % 9)
            })
            .collect();
        if let Some(layers) = of_line(&line) {
            let mut order = layers.order();
            order.sort_unstable();
            assert_eq!(order, (0..9).collect::<Vec<_>>(), "seed {seed}");
        }
    }
}

/// A word drawn in two fonts, where the first part's box reaches past its
/// last glyph into the next, is one word.
#[test]
fn test_a_word_goes_on_in_another_font_under_the_edge_of_a_box() {
    let mut line = vec![
        piece("a long h", 0.0, 0),
        piece("r", 36.0, 1),
        piece("bitov", 41.0, 2),
    ];
    line[0].bbox.width = 40.5;
    assert!(read(&line).is_none());
    // The same after a part of one glyph.
    let line = [
        piece("spole", 0.0, 0),
        piece("c", 25.0, 1),
        piece("nost", 25.7, 2),
    ];
    assert!(read(&line).is_none());
}

/// A superscript and the subscript under it start at one place and stand on
/// two baselines.
#[test]
fn test_a_superscript_over_a_subscript_is_not_written_over_it() {
    let mut line = [piece("R", 0.0, 0), piece("+", 5.0, 1), piece("n", 5.0, 2)];
    line[1].bbox.y += 4.0;
    line[2].bbox.y -= 1.5;
    assert!(read(&line).is_none());
}

/// An accent of its own, painted after the word it belongs to, and a full
/// stop that begins under the edge of a letter cover no text.
#[test]
fn test_an_accent_or_a_full_stop_painted_late_covers_nothing() {
    let mut line = [piece("Fabian", 0.0, 0), piece("\u{c2}", 25.5, 1)];
    line[1].bbox.width = 3.3;
    assert!(read(&line).is_none());
    let mut line = [
        piece("J", 0.0, 1),
        piece("1910", 12.0, 2),
        piece(".", 3.0, 3),
    ];
    line[2].bbox.width = 2.5;
    assert!(read(&line).is_none());
}

/// A short value covers one dot of a leader shown a dot at a time, and the
/// words printed after the leader are read after the value.
#[test]
fn test_a_short_value_is_read_between_its_leader_and_the_rest_of_the_line() {
    let mut line = vec![piece("Name", 0.0, 0)];
    line.extend((0..8).map(|k| {
        let mut dot = piece(".", 25.0 + 6.0 * k as f32, 1 + k);
        dot.bbox.width = 2.5;
        dot
    }));
    line.push(piece("Town", 80.0, 10));
    line.push(piece("7", 42.0, 11));
    line.sort_by(|a, b| a.bbox.x.total_cmp(&b.bbox.x));
    assert_eq!(read(&line).as_deref(), Some("Name . . . . . . . . 7 Town"));
}

/// A form of two labels, each with its blank, filled in afterwards.
#[test]
fn test_each_value_is_read_in_its_own_blank() {
    let line = [
        piece("Name:", 0.0, 0),
        piece("Ann Lee", 32.0, 4),
        piece("__________", 30.0, 1),
        piece("Date:", 84.0, 2),
        piece("__________", 113.0, 3),
        piece("5/1/24", 118.0, 5),
    ];
    let mut line = line;
    line.sort_by(|a, b| a.bbox.x.total_cmp(&b.bbox.x));
    assert_eq!(read(&line).as_deref(), Some("Name: __________ Ann Lee Date: __________ 5/1/24"));
}

/// A table's cell painted last, too long for its column, runs into the next
/// and still comes before it.
#[test]
fn test_a_cell_that_runs_into_the_next_keeps_its_place() {
    let mut line = [
        piece("Item 4", 0.0, 0),
        piece("A long description", 40.0, 2),
        piece("12.50", 120.0, 1),
    ];
    line[1].bbox.width = 95.0;
    assert!(read(&line).is_none());
}

/// A value stands a little over the dots it is written on.
#[test]
fn test_a_value_a_little_over_its_leader_is_read_after_it() {
    let mut value = piece("Ann", 10.0, 1);
    value.bbox.y += 1.5;
    let page = [
        piece("............", 0.0, 0),
        value,
        piece("the next line", 0.0, 2),
    ];
    let mut page = page;
    page[2].bbox.y -= 12.0;
    let layers = of_page(&page).expect("a value over a leader");
    assert!(layers.part(0, 1) && !layers.part(0, 2));
}

#[test]
fn test_a_formulas_kerned_glyphs_are_not_written_over() {
    // A glyph set back over the one before it, and the formula goes on.
    let line = [
        piece("A", 0.0, 0),
        piece("f", 5.0, 1),
        piece("b", 6.5, 2),
        piece("c", 11.0, 3),
        piece("d", 7.0, 4),
        piece("e", 13.0, 5),
        piece("gh", 18.0, 6),
    ];
    assert!(read(&line).is_none());
}

#[test]
fn test_a_long_word_that_ends_on_the_next_is_not_written_over() {
    let line = [piece("SAMPLING", 0.0, 0), piece("RUGGEDISED", 36.0, 1)];
    assert!(read(&line).is_none());
}

#[test]
fn test_a_text_woven_into_another_is_read_whole() {
    let mut line: Vec<Piece> = ["o", "l", "d", "t", "e", "x", "t"]
        .iter()
        .enumerate()
        .map(|(k, c)| piece(c, 5.0 * k as f32, k))
        .collect();
    line.extend(
        ["n", "e", "w", "o", "n", "e"]
            .iter()
            .enumerate()
            .map(|(k, c)| piece(c, 1.5 + 5.0 * k as f32, 10 + k)),
    );
    line.sort_by(|a, b| a.bbox.x.total_cmp(&b.bbox.x));
    assert_eq!(read(&line).as_deref(), Some("o l d t e x t n e w o n e"));
}

#[test]
fn test_an_exponent_over_the_subscript_of_a_joined_base_covers_nothing() {
    // `N` with `sum` lowered from it, joined in one piece, and the exponent
    // `MAX` over the subscript, on the piece's own baseline.
    let part = |x: f32, y: f32, width: f32, font_size: f32| DrawnPart {
        rect: Rect::new(x, y, width, font_size),
        font_size,
    };
    let parts = [part(0.0, 696.5, 5.0, 10.0), part(5.0, 693.1, 15.0, 7.0)];
    let mut base = piece("Nsum", 0.0, 0);
    base.parts = &parts;
    let mut exponent = piece("MAX", 5.0, 1);
    exponent.size = 7.0;
    assert!(read(&[base, exponent, piece("is", 25.0, 2)]).is_none());
    base.parts = &[];
    assert!(read(&[base, exponent, piece("is", 25.0, 2)]).is_some());
}

#[test]
fn test_a_watermark_is_on_no_line_of_the_text_it_crosses() {
    let mut mark = piece("DRAFT", 10.0, 9);
    mark.size = 60.0;
    mark.bbox = Rect::new(10.0, 699.0, 180.0, 60.0);
    let line = [piece("ENVIRONMENTAL", 0.0, 0), piece("LIMITS", 70.0, 1)];
    assert!(read(&[line[0], line[1], mark]).is_none());
    mark.size = 12.0;
    assert!(read(&[line[0], line[1], mark]).is_some());
}

#[test]
fn test_an_accent_over_the_last_of_a_formulas_dots_is_no_value_on_a_blank() {
    let line = [
        piece("\u{b7}", 0.0, 0),
        piece("\u{b7}", 5.0, 1),
        piece("\u{b7}\u{d7}", 10.0, 2),
        piece("\u{2c6}", 15.0, 3),
        piece("U", 21.0, 4),
    ];
    assert!(read(&line).is_none());
}

#[test]
fn test_the_padding_of_a_joined_piece_covers_nothing() {
    // `ab` with a lowered `c`, joined behind spaces that stand over a word:
    // the piece's box is where its ink begins, its first part's is not.
    let part = |x: f32, y: f32, width: f32| DrawnPart {
        rect: Rect::new(x, y, width, 10.0),
        font_size: 10.0,
    };
    let parts = [part(0.0, 700.0, 50.0), part(50.0, 697.0, 5.0)];
    let mut padded = piece("abc", 40.0, 1);
    padded.parts = &parts;
    assert!(read(&[piece("many words", 0.0, 0), padded]).is_none());
}

#[test]
fn test_a_stamp_across_a_contents_line_is_read_after_the_line() {
    // Over the entry's words and its leader, and over the leader alone.
    let line = [
        piece("Scope of tests", 0.0, 0),
        piece("..........", 70.0, 1),
        piece("12", 120.0, 2),
    ];
    let stamp = |x: f32| [line[0], line[1], line[2], piece("SPECIMEN", x, 9)];
    let whole = "Scope of tests .......... 12 SPECIMEN";
    assert_eq!(read(&stamp(45.0)).as_deref(), Some(whole));
    assert_eq!(read(&stamp(75.0)).as_deref(), Some(whole));
}

#[test]
fn test_a_stamp_mostly_over_the_leader_is_no_value_where_it_covers_words_too() {
    // The number stands off the leader's end, at the page's right edge.
    let line = [
        piece("Scope of tests", 0.0, 0),
        piece("....................", 70.0, 1),
        piece("12", 260.0, 2),
        piece("DRAFT SPECIMEN", 45.0, 9),
    ];
    let whole = "Scope of tests .................... 12 DRAFT SPECIMEN";
    assert_eq!(read(&line).as_deref(), Some(whole));
}

#[test]
fn test_a_value_on_a_rule_before_a_printed_number_is_read_on_the_rule() {
    let line = [
        piece("Dated", 0.0, 0),
        piece("__________", 40.0, 1),
        piece("2024", 95.0, 2),
        piece("5 May", 50.0, 9),
    ];
    assert_eq!(read(&line).as_deref(), Some("Dated __________ 5 May 2024"));
}

/// A piece of a base and its scripts is measured where each was painted; one
/// of more parts than that is measured whole.
#[test]
fn test_a_piece_of_very_many_parts_is_measured_by_its_whole_box() {
    let covered = |count: usize| {
        let parts: Vec<DrawnPart> = (0..count)
            .map(|k| DrawnPart {
                rect: Rect::new(100.0 * k as f32 / count as f32, 706.0, 100.0 / count as f32, 10.0),
                font_size: 10.0,
            })
            .collect();
        let mut leader = piece("Name ...............", 0.0, 0);
        leader.parts = &parts;
        read(&[leader, piece("Ann", 40.0, 1)]).is_some()
    };
    assert!(!covered(MAX_PARTS));
    assert!(covered(MAX_PARTS + 1));
}
