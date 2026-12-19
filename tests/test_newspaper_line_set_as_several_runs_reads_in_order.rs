//! A two-column newspaper page whose lines are set as several runs reads
//! each line in order in `extract_text`, whatever the runs' boxes say about
//! a fraction of a point.
//!
//! The page has a headline across both columns and two justified columns of
//! body text, each line drawn one word per show string. It takes the
//! topological block order: the union-find groups each column into a block
//! and the blocks are emitted left column first. Within a block the spans
//! were emitted by a strict (top edge descending, left ascending) sort. A
//! producer that positions a wrap continuation a hair lower than the rest of
//! its line — `ing` at 0.13 pt below `the council's patience …` — therefore
//! had its first run sorted *after* the line it opens, and the wrapped word
//! `test-` / `ing` could never be rejoined: the text surface read `she was
//! test- the council's patience by asking a third ing`, while `to_markdown`,
//! which takes the column reorder and bands rows, read `testing`.
//!
//! ISO 32000-1:2008 §9.4.4: a horizontal run does not move vertically as it
//! is painted, so runs of one printed line share a row, and the row — not
//! each run's own box — is the reading-order key.

use pdf_oxide::PdfDocument;

fn advance(c: char) -> f32 {
    match c {
        'a' | 'c' | 'e' | 'g' | 'n' | 'o' | 'p' | 'q' | 's' | 'u' | 'v' | 'x' | 'y' | 'z' => 556.0,
        'b' | 'd' | 'h' | 'k' => 556.0,
        'f' | 'r' | 't' => 278.0,
        'i' | 'j' | 'l' => 222.0,
        'm' => 833.0,
        'w' => 722.0,
        'A' | 'B' | 'E' | 'P' | 'R' | 'S' | 'T' | 'V' | 'Q' | 'K' | 'Y' => 667.0,
        'C' | 'D' | 'H' | 'N' | 'U' | 'M' | 'O' | 'G' | 'W' => 722.0,
        'I' | 'F' | 'L' | 'J' => 556.0,
        '0'..='9' => 556.0,
        '(' | ')' | '-' | '.' | ',' | ' ' | ':' | '/' | '\'' => 278.0,
        _ => 556.0,
    }
}

fn width_of(s: &str, size: f32) -> f32 {
    s.chars().map(|c| advance(c) / 1000.0 * size).sum()
}

const SIZE: f32 = 9.0;
const LEAD: f32 = 11.0;
const MEASURE: f32 = 230.0;
const LEFT_X: f32 = 60.0;
const RIGHT_X: f32 = 322.0;

/// A justified line set one word per show string with its own `Tm`, as a
/// newspaper typesetter's PDF export writes it: the justification is carried
/// by the word positions, not by `Tw`.
fn line(x: f32, y: f32, text: &str) -> String {
    let words: Vec<&str> = text.split(' ').filter(|w| !w.is_empty()).collect();
    let ink: f32 = words.iter().map(|w| width_of(w, SIZE)).sum();
    let gap = (MEASURE - ink) / (words.len() - 1).max(1) as f32;
    let mut s = String::new();
    let mut cx = x;
    for (i, w) in words.iter().enumerate() {
        // A wrap continuation is positioned a hair below the rest of its
        // line, as the measured page's producer did (0.13 pt at 7 pt).
        let dip = if i == 0 && *w == "ing" { 0.13 } else { 0.0 };
        s += &format!("BT /F1 {SIZE} Tf 1 0 0 1 {cx:.2} {:.2} Tm ({w}) Tj ET\n", y - dip);
        cx += width_of(w, SIZE) + gap;
    }
    s
}

fn centred(y: f32, size: f32, text: &str) -> String {
    let x = (LEFT_X + RIGHT_X + MEASURE) * 0.5 - width_of(text, size) * 0.5;
    format!("BT /F1 {size} Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET\n")
}

const LEFT: &[&str] = &[
    "The village hall was full by seven, and the",
    "committee had run out of chairs before the",
    "first speaker stood up. Nobody minded. The",
    "question of the footpath had been argued in",
    "the pub for a decade and everyone had come",
    "to hear it argued once more in public. Mrs",
    "Hale, who has walked the route every morn-",
    "ing since the war, spoke first and longest.",
    "She said the stile had been there before the",
    "farm, and would be there after it, and that",
    "she was test- ",
    "ing the council's patience by asking a third",
    "time for the gate to be mended. The chair",
    "agreed to write again. A vote was taken on",
    "whether to write, and carried, and a second",
    "vote on what to write was deferred. By nine",
    "the hall was half empty and the tea had gone",
    "cold, and the footpath was where it had al-",
    "ways been, between the two fields, unmended.",
    "The next meeting is on the first Tuesday.",
    "In other business the clock on the church",
    "tower has been slow since the spring and the",
    "warden has asked whether it might simply be",
    "set to the wrong time on purpose, so that it",
    "is right twice a day at least. The rector said",
    "that this was not how clocks worked. Nobody",
    "was sure that it was not. The matter rests",
    "with the diocese, which has not replied. The",
    "flower rota is short of hands in August and",
    "the harvest supper is on the twenty-first, at",
    "the hall, tickets from the shop, bring a dish.",
    "The bell-ringers are practising on Thursdays",
    "again, which the houses nearest the tower",
    "have noticed. A request that they practise",
    "more quietly was received with good humour",
    "and no discernible effect. The allotment",
    "society reports a fair year for beans and a",
    "poor one for everything else, and blames the",
    "weather, which is at least consistent with",
    "the contractor. The judging is on Saturday.",
];

const RIGHT: &[&str] = &[
    "Across the river the new bridge is a month",
    "late and the contractor blames the weather.",
    "The county says the weather was in the plan.",
    "Either way the bus goes round by the mill",
    "until further notice, which adds twenty min-",
    "utes to the school run and has not improved",
    "anybody's temper. The school has moved its",
    "bell back a quarter of an hour and the head",
    "says she will move it back again when the",
    "bridge opens, and not before. A petition to",
    "let the children out to play in the delay",
    "was signed by the children and nobody else.",
    "The parish council has asked for a timetable",
    "and been given a letter. The letter says the",
    "bridge will open when it is finished, which",
    "the council already knew. A second letter is",
    "expected. Meanwhile the mill road is busier",
    "than it has been since the flood, and the",
    "shop at the corner is doing very well out of",
    "it, and does not want the bridge at all.",
    "The library van will call on alternate weeks",
    "from October, which is half as often as now",
    "and twice as often as the county first pro-",
    "posed. The reading group has decided that",
    "this is a victory and has ordered a cake. The",
    "van will stop outside the old post office as",
    "before, and not at the new stop by the green,",
    "which the driver could not find. The green",
    "itself is to be mown less, for the bees, and",
    "the bees have not yet been asked. A notice",
    "explaining the long grass has been put up",
    "and has itself been mown around. The cricket",
    "club's season ended in the rain, as it began,",
    "with the middle part also largely in the rain",
    "and the pavilion roof still letting it in. The",
    "treasurer reports that the roof fund stands",
    "at a little under half the estimate and that",
    "the estimate has since gone up. A quiz night",
    "is planned. Questions are being sought from",
    "anyone who knows anything, and answers too.",
];

/// The standfirst under the headline: four full-measure lines, one run each.
const STANDFIRST: &[&str] = &[
    "Two long meetings, one long letter, and a stile that has outlasted them all. Our",
    "correspondent sat through both evenings so that you did not have to, and reports",
    "that the footpath is still where it was, the bridge is still not where it should be,",
    "and the tea, on both occasions, went cold before anyone had decided anything.",
];

fn newspaper_page() -> Vec<u8> {
    let mut content = String::new();
    content += &centred(740.0, 22.0, "PARISH NEWS: THE FOOTPATH AND THE BRIDGE");
    for (i, t) in STANDFIRST.iter().enumerate() {
        content += &format!(
            "BT /F1 {SIZE} Tf 1 0 0 1 {LEFT_X:.2} {:.2} Tm ({t}) Tj ET\n",
            705.0 - i as f32 * LEAD
        );
    }
    let top = 640.0;
    for (i, t) in LEFT.iter().enumerate() {
        content += &line(LEFT_X, top - i as f32 * LEAD, t);
    }
    for (i, t) in RIGHT.iter().enumerate() {
        content += &line(RIGHT_X, top - i as f32 * LEAD, t);
    }
    build_page(&content)
}

fn text_rejoined(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let text = doc.extract_text(0).expect("text");
    let joined = text
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .replace("-\n", "")
        .replace('\n', " ");
    (text, joined)
}

#[test]
fn test_wrap_continuation_drawn_a_hair_low_still_opens_its_line() {
    let (text, joined) = text_rejoined(newspaper_page());
    assert!(
        joined.contains("she was testing the council's patience by asking a third time"),
        "the continuation run opens its line and the wrap rejoins. Got:\n{text}"
    );
    assert!(
        joined.contains("adds twenty minutes to the school run"),
        "the right column reads down as well. Got:\n{text}"
    );
}

#[test]
fn test_columns_read_left_then_right_under_the_headline() {
    let (text, _) = text_rejoined(newspaper_page());
    let at = |s: &str| {
        text.find(s)
            .unwrap_or_else(|| panic!("{s:?} missing from:\n{text}"))
    };
    assert!(at("PARISH NEWS") < at("went cold before"), "headline first:\n{text}");
    assert!(
        at("went cold before") < at("The village hall"),
        "standfirst before the columns:\n{text}"
    );
    assert!(
        at("The judging is on Saturday.") < at("Across the river"),
        "the whole left column precedes the right column:\n{text}"
    );
}

/// Minimal single-content-stream page writer.
fn build_page(content: &str) -> Vec<u8> {
    let content = content.as_bytes().to_vec();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
           /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
            content,
            b"\nendstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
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
