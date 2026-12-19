//! Synthetic multi-script pages for reading-order and layout tests.
//!
//! Every script is set the way it is written: words of their natural length,
//! spaces only where the script puts them (none inside a Chinese, Japanese or
//! Thai phrase), its own digits in the line tags, right-to-left scripts
//! aligned to the right edge of their column. Glyph advances follow the
//! script — a full em for ideographs, kana and Hangul, about half an em for
//! Latin, Cyrillic, Arabic and Hebrew — so a rule measured in em sees the
//! extents a real page would give it. The text is written for the tests and
//! says nothing in particular.
#![allow(dead_code)]

/// A script a fixture page can be set in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Script {
    English,
    Russian,
    Chinese,
    Japanese,
    Korean,
    Thai,
    Arabic,
    Hebrew,
    Hindi,
}

pub const ALL_SCRIPTS: [Script; 9] = [
    Script::English,
    Script::Russian,
    Script::Chinese,
    Script::Japanese,
    Script::Korean,
    Script::Thai,
    Script::Arabic,
    Script::Hebrew,
    Script::Hindi,
];

impl Script {
    /// Written right to left.
    pub fn rtl(self) -> bool {
        matches!(self, Script::Arabic | Script::Hebrew)
    }

    /// The words lines are made of: neutral nouns and adjectives, each a
    /// word of the script's ordinary length.
    pub fn words(self) -> &'static [&'static str] {
        match self {
            Script::English => &[
                "the", "garden", "river", "morning", "light", "stone", "path", "quiet", "small",
                "window", "table", "paper", "green", "field", "after", "under", "along", "wind",
            ],
            Script::Russian => &[
                "сад",
                "река",
                "утро",
                "свет",
                "камень",
                "тропа",
                "тихий",
                "малый",
                "окно",
                "стол",
                "бумага",
                "поле",
                "после",
                "ветер",
                "вдоль",
            ],
            Script::Chinese => &[
                "园中", "河水", "清晨", "光线", "石路", "安静", "小窗", "桌上", "纸张", "绿田",
                "风后", "沿着",
            ],
            Script::Japanese => &[
                "庭の",
                "小道を",
                "朝の",
                "光が",
                "静かに",
                "川の",
                "水は",
                "窓の",
                "外には",
                "紙と",
                "机の",
                "上に",
            ],
            Script::Korean => &[
                "정원",
                "강물",
                "아침",
                "빛이",
                "조용한",
                "작은",
                "창문",
                "종이",
                "들판",
                "바람",
                "따라",
            ],
            Script::Thai => &[
                "สวน",
                "แม่น้ำ",
                "ตอนเช้า",
                "แสง",
                "หิน",
                "ทาง",
                "เงียบ",
                "เล็ก",
                "หน้าต่าง",
                "โต๊ะ",
                "กระดาษ",
                "ทุ่ง",
                "ลม",
            ],
            Script::Arabic => &[
                "الحديقة",
                "النهر",
                "الصباح",
                "الضوء",
                "الحجر",
                "الطريق",
                "هادئ",
                "صغير",
                "النافذة",
                "الطاولة",
                "الورق",
                "الحقل",
                "الريح",
            ],
            Script::Hebrew => &[
                "הגן",
                "הנהר",
                "בוקר",
                "אור",
                "אבן",
                "שביל",
                "שקט",
                "קטן",
                "חלון",
                "שולחן",
                "נייר",
                "שדה",
                "רוח",
            ],
            Script::Hindi => &[
                "बगीचा",
                "नदी",
                "सुबह",
                "रोशनी",
                "पत्थर",
                "रास्ता",
                "शांत",
                "छोटा",
                "खिड़की",
                "मेज",
                "कागज",
                "खेत",
                "हवा",
            ],
        }
    }

    /// What separates two words: a space, except inside a Chinese or
    /// Japanese line and inside a Thai phrase.
    fn separator(self, nth: usize) -> &'static str {
        match self {
            Script::Chinese | Script::Japanese => "",
            // Thai sets a space between phrases, not between words.
            Script::Thai => {
                if nth % 4 == 3 {
                    " "
                } else {
                    ""
                }
            },
            _ => " ",
        }
    }

    /// A number in the script's own digits.
    pub fn number(self, n: usize) -> String {
        let zero = match self {
            Script::Arabic => '\u{0660}',
            Script::Thai => '\u{0E50}',
            Script::Hindi => '\u{0966}',
            Script::Chinese | Script::Japanese => {
                let d = ['〇', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
                return format!("{}{}", d[n / 10 % 10], d[n % 10]);
            },
            _ => '0',
        };
        let digit = |d: usize| char::from_u32(zero as u32 + d as u32).unwrap();
        format!("{}{}", digit(n / 10 % 10), digit(n % 10))
    }

    /// A tag that opens line `n` of column `col` (0 = first) and is found
    /// nowhere else on the page: a word for the side, then the line's number
    /// across the page (twenty to a column). In a right-to-left script the
    /// number is written in letters of its own alphabet, so the tag stays one
    /// word of one direction and bidi does not move it to the word's far side.
    pub fn tag(self, col: usize, n: usize) -> String {
        let side = match (self, col) {
            (Script::English, 0) => "Left",
            (Script::English, _) => "Right",
            (Script::Russian, 0) => "Лев",
            (Script::Russian, _) => "Прав",
            (Script::Chinese | Script::Japanese, 0) => "左",
            (Script::Chinese | Script::Japanese, _) => "右",
            (Script::Korean, 0) => "왼쪽",
            (Script::Korean, _) => "오른쪽",
            (Script::Thai, 0) => "ซ้าย",
            (Script::Thai, _) => "ขวา",
            (Script::Arabic, 0) => "يمين",
            (Script::Arabic, _) => "يسار",
            (Script::Hebrew, 0) => "ימין",
            (Script::Hebrew, _) => "שמאל",
            (Script::Hindi, 0) => "बायाँ",
            (Script::Hindi, _) => "दायाँ",
        };
        let index = col * 20 + n;
        let number = match self {
            Script::Arabic => letters("ابتثجحخدذرزسشصضطظعغفقكلمنهوي", index),
            Script::Hebrew => letters("אבגדהוזחטיכלמנסעפצקרשת", index),
            _ => self.number(index),
        };
        format!("{side}{number}")
    }

    /// A line of running text for column `col`, line `n`, filling about
    /// 85% of a measure of `measure_em` em at the script's own advances.
    pub fn line(self, col: usize, n: usize, measure_em: f32) -> String {
        let words = self.words();
        let mut text = self.tag(col, n);
        let mut k = n * 7 + col * 3;
        let mut nth = 0;
        loop {
            let sep = if nth == 0 { " " } else { self.separator(nth) };
            let candidate = format!("{text}{sep}{}", words[k % words.len()]);
            if em_width(&candidate) > 0.9 * measure_em {
                break;
            }
            text = candidate;
            k += 1;
            nth += 1;
            if em_width(&text) >= 0.8 * measure_em {
                break;
            }
        }
        text
    }
}

/// `index` as two letters of `alphabet`, most significant first.
fn letters(alphabet: &str, index: usize) -> String {
    let a: Vec<char> = alphabet.chars().collect();
    format!("{}{}", a[index / a.len() % a.len()], a[index % a.len()])
}

/// A character's advance in thousandths of an em: full width for
/// ideographs, kana, Hangul and full-width forms; none for combining marks;
/// the script's ordinary width otherwise.
pub fn advance(c: char) -> u32 {
    let u = c as u32;
    match u {
        0x0300..=0x036F
        | 0x0610..=0x061A
        | 0x064B..=0x065F
        | 0x0E31
        | 0x0E34..=0x0E3A
        | 0x0E47..=0x0E4E
        | 0x0900..=0x0903
        | 0x093A..=0x094F
        | 0x05B0..=0x05C7 => 0,
        0x1100..=0x11FF | 0x2E80..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0xFF00..=0xFF60 => {
            1000
        },
        0x0E00..=0x0E7F => 550,
        0x0900..=0x097F => 600,
        _ if c == ' ' => 250,
        _ => 500,
    }
}

/// Width of `text` in em.
pub fn em_width(text: &str) -> f32 {
    text.chars().map(advance).sum::<u32>() as f32 / 1000.0
}

/// A run of text placed on the page.
#[derive(Debug, Clone)]
pub struct Placed {
    /// Left edge of the run, in points.
    pub x: f32,
    /// Baseline, in points.
    pub y: f32,
    /// Font size, in points.
    pub size: f32,
    pub text: String,
}

impl Placed {
    /// A run of right-to-left `text` whose right edge is at `right`, drawn
    /// as producers draw it: in visual order, the glyphs left to right as
    /// they stand on the page — the letters reversed, a number's digits
    /// still in their own order.
    pub fn right_aligned(right: f32, y: f32, size: f32, text: String) -> Self {
        let x = right - em_width(&text) * size;
        Placed {
            x,
            y,
            size,
            text: visual_order(&text),
        }
    }
}

/// `text`, written right to left, in the order its glyphs stand on the page:
/// the runs reversed, a run of digits kept in its own order.
pub fn visual_order(text: &str) -> String {
    let mut runs: Vec<(bool, String)> = Vec::new();
    for c in text.chars() {
        let digit = c.is_numeric();
        match runs.last_mut() {
            Some((d, run)) if *d == digit => run.push(c),
            _ => runs.push((digit, c.to_string())),
        }
    }
    runs.iter()
        .rev()
        .map(|(digit, run)| {
            if *digit {
                run.clone()
            } else {
                run.chars().rev().collect()
            }
        })
        .collect()
}

/// A one-page PDF drawing `runs` in one Type0 font: Identity-H, or
/// Identity-V for vertical writing (where `x` is the column and `y` the top
/// of the run). Codes are assigned per distinct character, mapped back by a
/// ToUnicode CMap, and given the advances of [`advance`] through `/W`.
pub fn type0_page(runs: &[Placed], vertical: bool) -> Vec<u8> {
    type0_page_with_rules(runs, vertical, &[])
}

/// [`type0_page`], with `rules` stroked half a point wide: each a horizontal
/// line `(x0, x1, y)`.
pub fn type0_page_with_rules(
    runs: &[Placed],
    vertical: bool,
    rules: &[(f32, f32, f32)],
) -> Vec<u8> {
    let mut content = String::new();
    for r in runs {
        content.push_str(&format!(
            "BT /F1 {:.1} Tf 1 0 0 1 {:.2} {:.2} Tm \u{27E8}{}\u{27E9} Tj ET\n",
            r.size, r.x, r.y, r.text
        ));
    }
    for (x0, x1, y) in rules {
        content.push_str(&format!("0.5 w {x0:.2} {y:.2} m {x1:.2} {y:.2} l S\n"));
    }
    type0_page_from_stream(&content, vertical)
}

/// A one-page PDF whose content stream is `stream`, with every string to
/// draw written as `⟨text⟩` in place of a hex string: the operators are the
/// caller's, so a test can draw a word as a producer does (one `TJ`, a `TD`
/// back, a change of `Tc`). The font is [`type0_page`]'s, `/F1`.
pub fn type0_page_from_stream(stream: &str, vertical: bool) -> Vec<u8> {
    let mut chars: Vec<char> = Vec::new();
    let mut inside = false;
    for c in stream.chars() {
        match c {
            '\u{27E8}' => inside = true,
            '\u{27E9}' => inside = false,
            _ if inside && !chars.contains(&c) => chars.push(c),
            _ => {},
        }
    }
    let code = |c: char| chars.iter().position(|&d| d == c).unwrap() + 1;
    let mut content = String::new();
    let mut inside = false;
    for c in stream.chars() {
        match c {
            '\u{27E8}' => {
                inside = true;
                content.push('<');
            },
            '\u{27E9}' => {
                inside = false;
                content.push('>');
            },
            _ if inside => content.push_str(&format!("{:04X}", code(c))),
            _ => content.push(c),
        }
    }
    let bf: String = chars
        .iter()
        .map(|&c| {
            let mut units = [0u16; 2];
            let hex: String = c
                .encode_utf16(&mut units)
                .iter()
                .map(|u| format!("{u:04X}"))
                .collect();
            format!("<{:04X}> <{hex}>\n", code(c))
        })
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
         {} beginbfchar\n{bf}endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend",
        chars.len()
    );
    let widths: String = chars
        .iter()
        .map(|&c| format!("{} [{}] ", code(c), advance(c)))
        .collect();
    let encoding = if vertical { "Identity-V" } else { "Identity-H" };
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 << /Type /Font /Subtype /Type1 \
         /BaseFont /Helvetica /Encoding /WinAnsiEncoding >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /TestScripts /Encoding /{encoding} \
             /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
        ),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestScripts \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 8 0 R /DW 1000 /W [{widths}] >>"
        ),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        "<< /Type /FontDescriptor /FontName /TestScripts /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A page of two columns of running text whose paragraphs break at different
/// heights (left 4, 3, 5 lines; right 3, 6, 3), a line's gap between
/// paragraphs. Returns the PDF and each column's line tags in order.
pub fn two_column_prose(script: Script) -> (Vec<u8>, [Vec<String>; 2]) {
    const SIZE: f32 = 10.0;
    const PITCH: f32 = 13.0;
    let (left_x, right_x, measure) = (72.0_f32, 318.0_f32, 222.0_f32);
    let mut runs = Vec::new();
    let mut tags = [Vec::new(), Vec::new()];
    for (col, paragraphs) in [(0usize, [4usize, 3, 5]), (1, [3, 6, 3])] {
        // The first column in reading order: the left in a left-to-right
        // script, the right in a right-to-left one.
        let x = if (col == 0) != script.rtl() {
            left_x
        } else {
            right_x
        };
        let mut y = 720.0_f32;
        let mut n = 0;
        for lines in paragraphs {
            for _ in 0..lines {
                let text = script.line(col, n, measure / SIZE);
                tags[col].push(script.tag(col, n));
                runs.push(if script.rtl() {
                    Placed::right_aligned(x + measure, y, SIZE, text)
                } else {
                    Placed {
                        x,
                        y,
                        size: SIZE,
                        text,
                    }
                });
                y -= PITCH;
                n += 1;
            }
            y -= PITCH;
        }
    }
    (type0_page(&runs, false), tags)
}

/// Where each tag first appears in `text`, in the order given.
pub fn tag_positions(text: &str, tags: &[String]) -> Vec<Option<usize>> {
    tags.iter().map(|t| text.find(t.as_str())).collect()
}

/// Is every column read whole and in order: each tag present, in order, and
/// no other column's tag between a column's first and last?
pub fn columns_read_whole(text: &str, columns: &[Vec<String>]) -> Result<(), String> {
    let mut spans = Vec::new();
    for (c, tags) in columns.iter().enumerate() {
        let at = tag_positions(text, tags);
        if let Some(i) = at.iter().position(Option::is_none) {
            return Err(format!("column {c}: tag {:?} missing", tags[i]));
        }
        let at: Vec<usize> = at.into_iter().flatten().collect();
        if !at.windows(2).all(|w| w[0] < w[1]) {
            return Err(format!("column {c} out of order: {at:?}"));
        }
        spans.push((at[0], *at.last().unwrap()));
    }
    for (a, (s, e)) in spans.iter().enumerate() {
        for (b, tags) in columns.iter().enumerate() {
            if a == b {
                continue;
            }
            for p in tag_positions(text, tags).into_iter().flatten() {
                if p > *s && p < *e {
                    return Err(format!("column {b} read inside column {a}"));
                }
            }
        }
    }
    Ok(())
}

/// Lay out `paragraphs` (lines each) of running text for column `col` from
/// `top`, a line's gap between paragraphs, in a column `measure` points wide
/// whose reading-start edge is `edge` (its left edge, or its right edge in a
/// right-to-left script), numbering lines from `first`. Pushes the runs and
/// returns the line tags.
#[allow(clippy::too_many_arguments)]
fn column_of_paragraphs(
    script: Script,
    col: usize,
    edge: f32,
    measure: f32,
    top: f32,
    paragraphs: &[usize],
    first: usize,
    runs: &mut Vec<Placed>,
) -> Vec<String> {
    const SIZE: f32 = 10.0;
    const PITCH: f32 = 13.0;
    let mut tags = Vec::new();
    let mut y = top;
    let mut n = first;
    for &lines in paragraphs {
        for _ in 0..lines {
            let text = script.line(col, n, measure / SIZE);
            tags.push(script.tag(col, n));
            runs.push(if script.rtl() {
                Placed::right_aligned(edge, y, SIZE, text)
            } else {
                Placed {
                    x: edge,
                    y,
                    size: SIZE,
                    text,
                }
            });
            y -= PITCH;
            n += 1;
        }
        y -= PITCH;
    }
    tags
}

/// A sidebar of short paragraphs (3, 4 and 2 lines, 140 pt wide — a quarter
/// of the page) beside a body column (5 and 6 lines, 300 pt wide), on the
/// reading-start side. Returns the PDF and the sidebar's and the body's tags in order.
pub fn sidebar_and_body(script: Script) -> (Vec<u8>, [Vec<String>; 2]) {
    let mut runs = Vec::new();
    // Sidebar 140 pt, a 20 pt gutter, body 300 pt.
    let (side_edge, body_edge) = if script.rtl() {
        (540.0, 380.0)
    } else {
        (72.0, 232.0)
    };
    let side = column_of_paragraphs(script, 0, side_edge, 140.0, 720.0, &[3, 4, 2], 0, &mut runs);
    let body = column_of_paragraphs(script, 1, body_edge, 300.0, 720.0, &[5, 6], 0, &mut runs);
    (type0_page(&runs, false), [side, body])
}

/// A table of eight rows and four columns: a label of a word or two, then
/// three numbers in the script's digits, every cell well short of its
/// column's width. Returns the PDF and each row's cell texts in reading
/// order.
pub fn table_of_short_cells(script: Script) -> (Vec<u8>, Vec<Vec<String>>) {
    const SIZE: f32 = 10.0;
    let words = script.words();
    let columns: [f32; 4] = if script.rtl() {
        [540.0, 400.0, 300.0, 200.0]
    } else {
        [72.0, 200.0, 300.0, 400.0]
    };
    let mut runs = Vec::new();
    let mut rows = Vec::new();
    for r in 0..8 {
        let y = 700.0 - 16.0 * r as f32;
        let mut cells = vec![format!("{}{}", script.tag(0, r), words[r % words.len()])];
        for c in 1..4 {
            cells.push(script.number(r * 7 + c * 13 + 10));
        }
        for (c, cell) in cells.iter().enumerate() {
            runs.push(if script.rtl() {
                Placed::right_aligned(columns[c], y, SIZE, cell.clone())
            } else {
                Placed {
                    x: columns[c],
                    y,
                    size: SIZE,
                    text: cell.clone(),
                }
            });
        }
        rows.push(cells);
    }
    (type0_page(&runs, false), rows)
}

/// Two columns of running text (4, 5 and 3 lines on the left; 6 and 5 on the
/// right) with a displayed equation set after the first paragraph of each:
/// a base, a lowered subscript, a relation and a raised superscript as runs
/// of their own on three baselines. Returns the PDF and each column's tags.
pub fn columns_with_equations(script: Script) -> (Vec<u8>, [Vec<String>; 2]) {
    let mut runs = Vec::new();
    let (first, second) = if script.rtl() {
        (540.0, 294.0)
    } else {
        (72.0, 318.0)
    };
    let mut tags = [Vec::new(), Vec::new()];
    for (col, edge, paragraphs) in [(0usize, first, vec![4usize, 5, 3]), (1, second, vec![6, 5])] {
        let head =
            column_of_paragraphs(script, col, edge, 222.0, 720.0, &paragraphs[..1], 0, &mut runs);
        // The rest of the column below the equation, numbered after the head.
        let top_rest = 720.0 - 13.0 * (paragraphs[0] as f32 + 1.0) - 40.0;
        let rest = column_of_paragraphs(
            script,
            col,
            edge,
            222.0,
            top_rest,
            &paragraphs[1..],
            head.len(),
            &mut runs,
        );
        tags[col] = head.into_iter().chain(rest).collect();
        // The equation, centred in the column, between the two paragraphs.
        let left = if script.rtl() { edge - 222.0 } else { edge };
        let y = 720.0 - 13.0 * (paragraphs[0] as f32 + 1.0) - 14.0;
        let x = left + 80.0;
        for (dx, dy, size, text) in [
            (0.0, 0.0, 10.0, "x"),
            (5.0, -3.0, 7.0, "i"),
            (10.0, 0.0, 10.0, "="),
            (20.0, 0.0, 10.0, "y"),
            (25.0, 4.0, 7.0, "2"),
            (31.0, 0.0, 10.0, "+"),
            (41.0, 0.0, 10.0, "z"),
            (46.0, -3.0, 7.0, "k"),
        ] {
            runs.push(Placed {
                x: x + dx,
                y: y + dy,
                size,
                text: text.to_string(),
            });
        }
    }
    (type0_page(&runs, false), tags)
}

/// Four narrow columns of captions (90 pt) whose words are drawn as runs of
/// their own, as a newspaper page sets them, each column four lines. Returns
/// the PDF and each column's tags in reading order.
pub fn newspaper_captions(script: Script) -> (Vec<u8>, Vec<Vec<String>>) {
    const SIZE: f32 = 9.0;
    let edges: Vec<f32> = if script.rtl() {
        vec![540.0, 420.0, 300.0, 180.0]
    } else {
        vec![72.0, 192.0, 312.0, 432.0]
    };
    let mut runs = Vec::new();
    let mut columns = Vec::new();
    for (col, &edge) in edges.iter().enumerate() {
        let mut tags = Vec::new();
        for n in 0..4 {
            let y = 700.0 - 12.0 * n as f32 - 7.0 * col as f32;
            let text = script.line(col, n, 90.0 / SIZE);
            tags.push(script.tag(col, n));
            // One run per space-separated word; a script without spaces is
            // one run a line, which is how such a page draws it.
            let mut x = if script.rtl() {
                edge - em_width(&text) * SIZE
            } else {
                edge
            };
            // Left to right as the words stand on the page: a right-to-left
            // line's last word first, each drawn in visual order.
            let mut words: Vec<&str> = text.split(' ').collect();
            if script.rtl() {
                words.reverse();
            }
            for word in words {
                let drawn = if script.rtl() {
                    visual_order(word)
                } else {
                    word.to_string()
                };
                runs.push(Placed {
                    x,
                    y,
                    size: SIZE,
                    text: drawn,
                });
                x += (em_width(word) + em_width(" ")) * SIZE;
            }
        }
        columns.push(tags);
    }
    (type0_page(&runs, false), columns)
}

/// Two columns of vertical Japanese (Identity-V), read top to bottom, the
/// right column first: each column a run of its own, 30 glyphs at 12 pt.
/// Returns the PDF and each column's tags in reading order.
pub fn vertical_japanese() -> (Vec<u8>, Vec<Vec<String>>) {
    let script = Script::Japanese;
    let mut runs = Vec::new();
    let mut columns = Vec::new();
    // Reading order: the rightmost column first.
    for (col, x) in [(0usize, 520.0_f32), (1, 490.0), (2, 460.0), (3, 430.0)] {
        let text = script.line(col, 0, 30.0);
        columns.push(vec![script.tag(col, 0)]);
        runs.push(Placed {
            x,
            y: 720.0,
            size: 12.0,
            text,
        });
    }
    (type0_page(&runs, true), columns)
}

/// Is every row read whole, its cells in order and no other row's cell
/// between them?
pub fn rows_read_whole(text: &str, rows: &[Vec<String>]) -> Result<(), String> {
    let mut last = 0usize;
    for (r, cells) in rows.iter().enumerate() {
        let mut at = Vec::new();
        for c in cells {
            match text[last..].find(c.as_str()) {
                Some(p) => at.push(last + p),
                None => return Err(format!("row {r}: cell {c:?} not found in order")),
            }
        }
        if !at.windows(2).all(|w| w[0] < w[1]) {
            return Err(format!("row {r} out of order"));
        }
        last = *at.last().unwrap();
    }
    Ok(())
}

/// Two columns of running text (ten lines each) over a row of three
/// captions, each one line of a dozen words set under a figure. Returns the
/// PDF and each column's tags in reading order.
pub fn columns_over_captions(script: Script) -> (Vec<u8>, [Vec<String>; 2]) {
    const SIZE: f32 = 10.0;
    let mut runs = Vec::new();
    let mut tags = [Vec::new(), Vec::new()];
    let (first, second) = if script.rtl() {
        (540.0, 294.0)
    } else {
        (72.0, 318.0)
    };
    for (col, edge) in [(0usize, first), (1, second)] {
        for n in 0..10 {
            let text = script.line(col, n, 22.2);
            tags[col].push(script.tag(col, n));
            let y = 720.0 - 13.0 * n as f32;
            runs.push(if script.rtl() {
                Placed::right_aligned(edge, y, SIZE, text)
            } else {
                Placed {
                    x: edge,
                    y,
                    size: SIZE,
                    text,
                }
            });
        }
    }
    let words = script.words();
    for (k, x) in [72.0_f32, 240.0, 408.0].into_iter().enumerate() {
        let mut caption = String::new();
        for i in 0..6 {
            if i > 0 {
                caption.push_str(script.separator(i + 1).max(" "));
            }
            caption.push_str(words[(k * 5 + i) % words.len()]);
        }
        let caption = if script.separator(1).is_empty() {
            caption.replace(' ', "")
        } else {
            caption
        };
        runs.push(if script.rtl() {
            Placed::right_aligned(x + 140.0, 560.0, SIZE, caption)
        } else {
            Placed {
                x,
                y: 560.0,
                size: SIZE,
                text: caption,
            }
        });
    }
    (type0_page(&runs, false), tags)
}

/// Is every group read whole and in order, and each group after the one
/// before it?
pub fn groups_read_in_order(text: &str, groups: &[Vec<String>]) -> Result<(), String> {
    columns_read_whole(text, groups)?;
    let mut last_end = 0usize;
    for (g, tags) in groups.iter().enumerate() {
        let at: Vec<usize> = tag_positions(text, tags).into_iter().flatten().collect();
        if g > 0 && at[0] < last_end {
            return Err(format!("group {g} read before group {}", g - 1));
        }
        last_end = *at.last().unwrap();
    }
    Ok(())
}

/// A title of two lines (16 pt) over a body column (6 and 5 lines, 300 pt
/// wide), and beside the body, starting level with it below the title, a
/// sidebar of short paragraphs (4 and 3 lines, 140 pt wide) on the
/// reading-start side. The title stands over the body alone. Returns the PDF
/// and the title's, the sidebar's and the body's tags, in reading order.
pub fn title_over_body_beside_a_sidebar(script: Script) -> (Vec<u8>, Vec<Vec<String>>) {
    let mut runs = Vec::new();
    // Sidebar 140 pt, a 20 pt gutter, body 300 pt.
    let (side_edge, body_edge) = if script.rtl() {
        (540.0, 380.0)
    } else {
        (72.0, 232.0)
    };
    let mut title = Vec::new();
    for n in 0..2 {
        let text = script.line(2, n, 300.0 / 16.0);
        title.push(script.tag(2, n));
        let y = 760.0 - 20.0 * n as f32;
        runs.push(if script.rtl() {
            Placed::right_aligned(body_edge, y, 16.0, text)
        } else {
            Placed {
                x: body_edge,
                y,
                size: 16.0,
                text,
            }
        });
    }
    let side = column_of_paragraphs(script, 0, side_edge, 140.0, 690.0, &[4, 3], 0, &mut runs);
    let body = column_of_paragraphs(script, 1, body_edge, 300.0, 690.0, &[6, 5], 0, &mut runs);
    (type0_page(&runs, false), vec![title, side, body])
}

/// Two columns (222 pt) under a grid of four figures, two to a row, each
/// figure's space empty (an image the text does not see) and its caption of
/// two lines under it; below the grid the columns' running text (4 and 5
/// lines on the reading-start side, 5 and 4 on the other). The captions are
/// numbered across the rows. Returns the PDF and the groups in reading
/// order: each caption, then each column.
pub fn captions_over_columns(script: Script) -> (Vec<u8>, Vec<Vec<String>>) {
    let (first, second) = if script.rtl() {
        (540.0, 294.0)
    } else {
        (72.0, 318.0)
    };
    let mut runs = Vec::new();
    let mut groups = Vec::new();
    // Figure rows: the image from the row's top down 80 pt, its caption
    // under it.
    for (row, top) in [(0usize, 730.0_f32), (1, 600.0)] {
        for (col, edge) in [(0usize, first), (1, second)] {
            let caption = column_of_paragraphs(
                script,
                col,
                edge,
                222.0,
                top - 90.0,
                &[2],
                row * 2,
                &mut runs,
            );
            groups.push(caption);
        }
    }
    let mut columns = Vec::new();
    for (col, edge, paragraphs) in [(0usize, first, [4usize, 5]), (1, second, [5, 4])] {
        columns.push(column_of_paragraphs(
            script,
            col,
            edge,
            222.0,
            440.0,
            &paragraphs,
            4,
            &mut runs,
        ));
    }
    groups.extend(columns);
    (type0_page(&runs, false), groups)
}

/// Two sections of two columns (222 pt), a rule drawn across both columns
/// between them, and the lower section's heading set on the reading-start
/// side in the space under the rule. Each section's columns are five and six
/// lines. Returns the PDF and the groups in reading order: the upper
/// section's columns, the heading, the lower section's columns.
pub fn sections_divided_by_a_rule(script: Script) -> (Vec<u8>, Vec<Vec<String>>) {
    let (first, second) = if script.rtl() {
        (540.0, 294.0)
    } else {
        (72.0, 318.0)
    };
    let mut runs = Vec::new();
    let mut groups = Vec::new();
    for (col, edge) in [(0usize, first), (1, second)] {
        groups.push(column_of_paragraphs(script, col, edge, 222.0, 720.0, &[5], 0, &mut runs));
    }
    let heading = script.line(3, 0, 8.0);
    groups.push(vec![script.tag(3, 0)]);
    runs.push(if script.rtl() {
        Placed::right_aligned(first, 640.0, 12.0, heading)
    } else {
        Placed {
            x: first,
            y: 640.0,
            size: 12.0,
            text: heading,
        }
    });
    for (col, edge) in [(0usize, first), (1, second)] {
        groups.push(column_of_paragraphs(script, col, edge, 222.0, 620.0, &[6], 5, &mut runs));
    }
    (type0_page_with_rules(&runs, false, &[(72.0, 540.0, 655.0)]), groups)
}

/// One tagged `/P` of `lines` (baseline y, text), each line one marked run
/// in a Type0 Identity-H font, 10 pt, from x = 72.
pub fn tagged_paragraph(lines: &[(f32, &str)]) -> Vec<u8> {
    let mut chars: Vec<char> = Vec::new();
    for (_, t) in lines {
        for c in t.chars() {
            if !chars.contains(&c) {
                chars.push(c);
            }
        }
    }
    let code = |c: char| chars.iter().position(|&d| d == c).unwrap() + 1;
    let mut content = String::new();
    for (k, (y, t)) in lines.iter().enumerate() {
        let hex: String = t.chars().map(|c| format!("{:04X}", code(c))).collect();
        content.push_str(&format!(
            "/P <</MCID {k}>> BDC BT /F1 10 Tf 1 0 0 1 72 {y:.1} Tm <{hex}> Tj ET EMC\n"
        ));
    }
    let bf: String = chars
        .iter()
        .map(|&c| format!("<{:04X}> <{:04X}>\n", code(c), c as u32))
        .collect();
    let cmap = format!(
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
         /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
         1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
         {} beginbfchar\n{bf}endbfchar\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend",
        chars.len()
    );
    let widths: String = chars
        .iter()
        .map(|&c| format!("{} [{}] ", code(c), advance(c)))
        .collect();
    let kids: String = (0..lines.len()).map(|k| format!("{k} ")).collect();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 9 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type0 /BaseFont /TestScripts /Encoding /Identity-H \
         /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>"
            .to_string(),
        format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /TestScripts \
             /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
             /FontDescriptor 8 0 R /DW 1000 /W [{widths}] >>"
        ),
        format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()),
        "<< /Type /FontDescriptor /FontName /TestScripts /Flags 4 \
         /FontBBox [0 -120 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 \
         /CapHeight 700 /StemV 80 >>"
            .to_string(),
        "<< /Type /StructTreeRoot /K [10 0 R] >>".to_string(),
        format!("<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K [{kids}] >>"),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}
