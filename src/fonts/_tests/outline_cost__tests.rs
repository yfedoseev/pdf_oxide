use super::*;

/// A charstring number.
fn number(n: i16) -> Vec<u8> {
    let mut out = vec![28];
    out.extend(n.to_be_bytes());
    out
}

fn index(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = u16::try_from(items.len()).unwrap().to_be_bytes().to_vec();
    if items.is_empty() {
        return out;
    }
    out.push(4);
    let mut offset = 1u32;
    out.extend(offset.to_be_bytes());
    for item in items {
        offset += u32::try_from(item.len()).unwrap();
        out.extend(offset.to_be_bytes());
    }
    out.extend(items.concat());
    out
}

/// A CFF program of the given global subroutines and glyphs, named by the
/// strings `sids` (glyph 0 is `.notdef`).
fn cff(global: &[Vec<u8>], glyphs: &[Vec<u8>], sids: &[u16]) -> Vec<u8> {
    let operand = |n: usize| {
        let mut out = vec![29];
        out.extend(i32::try_from(n).unwrap().to_be_bytes());
        out
    };
    let program = |charset_at: usize, charstrings_at: usize| {
        let mut top = operand(charset_at);
        top.push(15);
        top.extend(operand(charstrings_at));
        top.push(17);
        let mut out = vec![1, 0, 4, 4];
        out.extend(index(&[b"F".to_vec()]));
        out.extend(index(&[top]));
        out.extend(index(&[]));
        out.extend(index(global));
        out
    };
    let at = program(0, 0).len();
    let mut charset = vec![0];
    for sid in sids {
        charset.extend(sid.to_be_bytes());
    }
    let mut out = program(at, at + charset.len());
    out.extend(charset);
    out.extend(index(glyphs));
    out
}

/// Subroutines each calling the next `fan` times; the last draws a line.
fn chain(depth: i16, fan: usize) -> Vec<Vec<u8>> {
    (0..depth)
        .map(|i| {
            let mut code = if i + 1 == depth {
                [number(1), number(1), vec![5]].concat()
            } else {
                [number(i + 1 - 107), vec![29]].concat().repeat(fan)
            };
            code.push(11);
            code
        })
        .collect()
}

/// Moves to the origin, draws subroutine 0, ends.
fn calling() -> Vec<u8> {
    [number(0), number(0), vec![21], number(-107), vec![29, 14]].concat()
}

#[test]
fn test_a_charstring_is_judged_by_the_steps_it_takes_not_by_its_depth() {
    let straight = cff(&chain(9, 1), &[vec![14], calling()], &[66]);
    assert!(ttf_parser::cff::Table::parse(&straight).is_some());
    assert!(charstring_is_affordable(&straight, 1));
    let branching = cff(&chain(9, 8), &[vec![14], calling()], &[66]);
    assert!(ttf_parser::cff::Table::parse(&branching).is_some());
    assert!(!charstring_is_affordable(&branching, 1));
    assert!(charstring_is_affordable(&branching, 0), "the other glyph is drawn");
}

/// The bytes of a hint mask are data: read as operators, they hid the calls
/// after them.
#[test]
fn test_a_hint_mask_does_not_hide_the_calls_after_it() {
    let hinted = [
        [number(0), number(1), vec![18]].concat(),
        vec![19, 28],
        calling(),
    ]
    .concat();
    let font = cff(&chain(9, 8), &[vec![14], hinted], &[66]);
    assert!(!charstring_is_affordable(&font, 1));
}

#[test]
fn test_an_accented_glyph_costs_what_its_parts_do() {
    // `endchar` with adx ady bchar achar: `a` (97) under a grave (193).
    let accented = [number(0), number(0), number(97), number(193), vec![14]].concat();
    let glyphs = [vec![14], calling(), calling(), accented];
    let sids = [66, 124, 200];
    assert!(charstring_is_affordable(&cff(&chain(9, 1), &glyphs, &sids), 3));
    assert!(!charstring_is_affordable(&cff(&chain(9, 8), &glyphs, &sids), 3));
}

/// Composite glyphs each naming the next `fan` times; the last is a triangle.
fn components(depth: u16, fan: u16) -> (Vec<u8>, Vec<u8>) {
    let (mut glyf, mut loca) = (Vec::new(), vec![0; 4]);
    for i in 0..depth {
        let contours: i16 = if i + 1 == depth { 1 } else { -1 };
        glyf.extend(contours.to_be_bytes());
        glyf.extend([0; 8]);
        if i + 1 == depth {
            glyf.extend([0, 2, 0, 0]);
        } else {
            for n in 0..fan {
                let more = if n + 1 < fan { 0x20 } else { 0 };
                glyf.extend([0, 2 | more]);
                glyf.extend((i + 1).to_be_bytes());
                glyf.extend([0, 0]);
            }
        }
        loca.extend(u32::try_from(glyf.len()).unwrap().to_be_bytes());
    }
    (glyf, loca)
}

#[test]
fn test_a_composite_glyph_is_judged_by_its_components_in_all() {
    let within = |depth, fan| {
        let (glyf, loca) = components(depth, fan);
        let font = Glyf {
            glyf: &glyf,
            loca: &loca,
            long: true,
        };
        walk_component(&font, 0, 0, &mut { MAX_OUTLINE_STEPS })
    };
    assert!(within(30, 1));
    assert!(within(3, 20));
    assert!(!within(12, 6));
}

/// An index whose count takes four bytes, as CFF2 has them.
fn wide_index(items: &[Vec<u8>]) -> Vec<u8> {
    let narrow = index(items);
    [vec![0, 0], narrow].concat()
}

/// A `CFF2` table whose variation store has one list, of two regions.
fn cff2(global: &[Vec<u8>], glyphs: &[Vec<u8>]) -> Vec<u8> {
    let operand = |n: usize| [vec![29], (n as i32).to_be_bytes().to_vec()].concat();
    let program = |charstrings: usize, store: usize| {
        let top = [operand(charstrings), vec![17], operand(store), vec![24]].concat();
        let length = u16::try_from(top.len()).unwrap().to_be_bytes();
        [vec![2, 0, 5], length.to_vec(), top, wide_index(global)].concat()
    };
    let at = program(0, 0).len();
    let glyphs = wide_index(glyphs);
    let mut store = vec![0, 1];
    store.extend(12u32.to_be_bytes()); // its regions
    store.extend([0, 1]);
    store.extend(28u32.to_be_bytes()); // its one list
    store.extend([0, 1, 0, 2]); // one axis, two regions
    store.extend([0; 12]);
    store.extend([0, 0, 0, 0, 0, 2, 0, 0, 0, 1]);
    let length = u16::try_from(store.len()).unwrap().to_be_bytes().to_vec();
    [program(at, at + glyphs.len()), glyphs, length, store].concat()
}

/// A font file of `tables` and the three every font has.
fn font_file(tables: &[(&[u8; 4], Vec<u8>)], glyphs: u16) -> Vec<u8> {
    let mut head = vec![0; 54];
    head[1] = 1;
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    head[51] = 1; // long offsets
    let mut hhea = vec![0; 36];
    hhea[1] = 1;
    let mut maxp = vec![0, 1, 0, 0];
    maxp.extend(glyphs.to_be_bytes());
    maxp.extend([0; 26]);
    let mut all: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"head", head), (b"hhea", hhea), (b"maxp", maxp)];
    all.extend(tables.iter().cloned());
    all.sort_by_key(|(tag, _)| **tag);
    let mut at = 12 + 16 * all.len();
    let mut out = vec![0, 1, 0, 0, 0, all.len() as u8, 0, 0, 0, 0, 0, 0];
    for (tag, data) in &all {
        out.extend(*tag);
        out.extend([0; 4]);
        out.extend(u32::try_from(at).unwrap().to_be_bytes());
        out.extend(u32::try_from(data.len()).unwrap().to_be_bytes());
        at += data.len();
    }
    all.iter().for_each(|(_, data)| out.extend(data));
    out
}

fn judged(file: &[u8], gid: u16) -> bool {
    face_glyph_is_affordable(&ttf_parser::Face::parse(file, 0).expect("a font"), gid)
}

struct Drawn(usize);

impl ttf_parser::OutlineBuilder for Drawn {
    fn move_to(&mut self, _: f32, _: f32) {}
    fn line_to(&mut self, _: f32, _: f32) {
        self.0 += 1;
    }
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {}
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
    fn close(&mut self) {}
}

#[test]
fn test_a_cff2_glyph_is_judged_as_the_others_are() {
    // CFF2 has no `return` and no `endchar`.
    let unended = |mut code: Vec<u8>| {
        code.pop();
        code
    };
    let subroutines = |fan| chain(9, fan).into_iter().map(unended).collect::<Vec<_>>();
    // A blend of one value and its two deltas, before the calls.
    let blended = [
        [number(0), number(5), number(5), number(1), vec![16]].concat(),
        number(0),
        vec![21],
        number(-107),
        vec![29],
    ]
    .concat();
    for glyph in [unended(calling()), blended] {
        let file =
            |fan| font_file(&[(b"CFF2", cff2(&subroutines(fan), &[vec![], glyph.clone()]))], 2);
        let straight = file(1);
        let mut drawn = Drawn(0);
        ttf_parser::Face::parse(&straight, 0)
            .unwrap()
            .outline_glyph(ttf_parser::GlyphId(1), &mut drawn);
        assert_eq!(drawn.0, 1, "the reader draws it");
        assert!(judged(&straight, 1));
        assert!(!judged(&file(8), 1));
    }
}

/// More offsets than there can be glyphs: the reader leaves `glyf` and draws
/// from `CFF `, and so must the walk.
#[test]
fn test_the_glyph_is_judged_in_the_table_it_is_drawn_from() {
    let program = cff(&chain(9, 8), &[vec![14], calling()], &[66]);
    let file = |offsets: usize| {
        font_file(
            &[
                (b"CFF ", program.clone()),
                (b"glyf", vec![0; 12]),
                (b"loca", vec![0; offsets * 4]),
            ],
            2,
        )
    };
    assert!(judged(&file(3), 1), "an empty glyph");
    assert!(!judged(&file(65_536), 1));
}

/// Where each contour of a glyph starts.
struct Starts(Vec<(f32, f32)>);

impl ttf_parser::OutlineBuilder for Starts {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push((x, y));
    }
    fn line_to(&mut self, _: f32, _: f32) {}
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {}
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
    fn close(&mut self) {}
}

fn starts(program: &[u8], gid: u16) -> Vec<(f32, f32)> {
    let mut drawn = Starts(Vec::new());
    let table = ttf_parser::cff::Table::parse(program).unwrap();
    let _ = table.outline(ttf_parser::GlyphId(gid), &mut drawn);
    drawn.0
}

/// TN #5177: `dotsection` is no operation. A stem, a move and a line, then
/// `dotsection` and a second contour, as in an `i` converted from Type 1; the
/// hint mask after it is as long as before.
#[test]
fn test_a_dotsection_is_taken_out_and_the_glyph_keeps_its_contours() {
    let line = [number(10), number(10), vec![5]].concat();
    let first = [
        number(1),
        number(2),
        vec![1],
        number(3),
        number(4),
        vec![21],
    ]
    .concat();
    let second = [number(5), number(6), vec![21]].concat();
    let glyph = |mark: &[u8]| {
        let parts = [&first, &line, mark, &[19, 0x80], &second, &line, &[14]];
        parts.concat()
    };
    let program = cff(&[], &[vec![14], glyph(&[12, 0])], &[66]);
    assert_eq!(starts(&program, 1), [(3.0, 4.0)], "the reader stops at the operator");

    let drawable = without_dot_sections(&program).unwrap();
    assert_eq!(drawable, cff(&[], &[vec![14], glyph(&[1, 1])], &[66]));
    assert_eq!(starts(&drawable, 1), [(3.0, 4.0), (18.0, 20.0)]);

    let file = |cff: Vec<u8>| font_file(&[(b"CFF ", cff)], 2);
    let mut wrapped = file(program);
    let mut expected = file(drawable);
    for font in [&mut wrapped, &mut expected] {
        font[..4].copy_from_slice(b"OTTO");
    }
    assert_eq!(without_dot_sections(&wrapped).unwrap(), expected);
}

/// In a subroutine that two glyphs call it is one operator.
#[test]
fn test_a_dotsection_in_a_subroutine_is_taken_out() {
    let subroutine = |mark: [u8; 2]| [mark.to_vec(), vec![11]].concat();
    let glyphs = [vec![14], calling(), calling()];
    let program = cff(&[subroutine([12, 0])], &glyphs, &[66, 67]);
    let expected = cff(&[subroutine([1, 1])], &glyphs, &[66, 67]);
    assert_eq!(without_dot_sections(&program), Some(expected));
}

/// The two bytes elsewhere are not the operator: in a number, in a hint mask,
/// in a glyph the walk stops before; nor is a font of another kind read.
#[test]
fn test_bytes_that_are_no_dotsection_are_left_alone() {
    let stems = [number(1), number(2)].concat().repeat(9);
    for glyph in [
        [number(12 * 256), number(1), vec![21, 14]].concat(),
        [stems, vec![19, 12, 0, 14]].concat(),
        vec![14, 12, 0],
    ] {
        let program = cff(&[], &[vec![14], glyph], &[66]);
        assert!(program.windows(2).any(|w| w == [12, 0]));
        assert_eq!(without_dot_sections(&program), None);
    }
    for other in [
        &b"%!PS-AdobeFont\x0c\0"[..],
        &[0, 1, 0, 0, 12, 0],
        b"OTTO\x0c\0",
        &[],
    ] {
        assert_eq!(without_dot_sections(other), None);
    }
}

#[test]
fn test_the_font_dict_of_every_glyph_is_that_of_each_glyph() {
    // TN #5176 §19: format 0 has one for each glyph, format 3 ranges that start
    // at a glyph. The last two are damaged: one starts late and goes back, one
    // is cut short.
    let selects: [&[u8]; 5] = [
        &[0, 2, 1, 0, 1],
        &[3, 0, 2, 0, 0, 1, 0, 3, 0, 0, 6],
        &[1, 0, 0],
        &[3, 0, 3, 0, 1, 1, 0, 4, 2, 0, 2, 0, 0, 6],
        &[3, 0, 9, 0, 0, 1, 0],
    ];
    let expected = [
        vec![Some(2), Some(1), Some(0), Some(1), None, None],
        vec![Some(1), Some(1), Some(1), Some(0), Some(0), Some(0)],
        vec![None; 6],
        vec![None, Some(1), Some(1), Some(1), Some(0), Some(0)],
        vec![Some(1); 6],
    ];
    for (select, expected) in selects.into_iter().zip(expected) {
        assert_eq!(fd_indices(select, 6), expected, "{select:?}");
        let each: Vec<_> = (0..6).map(|gid| fd_index(select, gid)).collect();
        assert_eq!(each, expected, "{select:?}, one by one");
    }
}
