//! One page built from rows that give each run its place, size and drawn
//! width, for reading-order fixtures. All text is invented.
//!
//! Rows (tab separated):
//! - `face  size  scale  x  y  text`: one run, `face` one of [`FACES`], `scale`
//!   the horizontal scale (`Tz`) that gives the run its drawn width;
//! - `media  x0 y0 x1 y1`: the page's media box (default `0 0 612 792`);
//! - `mode  n`: the text render mode of the runs after it (3: invisible, as
//!   a recogniser's text layer over a scan is set);
//! - `re  x  y  w  h`: a stroked rectangle (a figure frame, a rule);
//! - `fill  x  y  w  h  grey`: a filled rectangle in a grey (0 black, 1 white);
//! - `img  x  y  w  h`: an image placed in that box.
//!
//! Lines starting with `#` and blank lines are skipped.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The faces a run row may name: `F1`/`F2` regular and bold; `R0`–`R5` and
/// `B0`–`B5` one standard face per family (regular and bold).
const FACES: [(&str, &str); 14] = [
    ("F1", "Helvetica"),
    ("F2", "Helvetica-Bold"),
    ("R0", "Helvetica"),
    ("R1", "Times-Roman"),
    ("R2", "Courier"),
    ("R3", "Helvetica-Oblique"),
    ("R4", "Times-Italic"),
    ("R5", "Courier-Oblique"),
    ("B0", "Helvetica-Bold"),
    ("B1", "Times-Bold"),
    ("B2", "Courier-Bold"),
    ("B3", "Helvetica-BoldOblique"),
    ("B4", "Times-BoldItalic"),
    ("B5", "Courier-BoldOblique"),
];

/// The page's PDF from its rows.
pub fn pdf(rows: &str) -> Vec<u8> {
    let mut content = String::new();
    let mut media = "0 0 612 792".to_string();
    let mut mode = String::new();
    for row in rows.lines() {
        let row = row.trim_end_matches('\r');
        if row.trim().is_empty() || row.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = row.split('\t').collect();
        match f[0] {
            "media" => media = f[1].to_string(),
            "mode" => mode = format!("{} Tr ", f[1]),
            "re" => content.push_str(&format!("{} {} {} {} re S\n", f[1], f[2], f[3], f[4])),
            "fill" => content
                .push_str(&format!("q {} g {} {} {} {} re f Q\n", f[5], f[1], f[2], f[3], f[4])),
            "img" => content
                .push_str(&format!("q {} 0 0 {} {} {} cm /Im1 Do Q\n", f[3], f[4], f[1], f[2])),
            _ => {
                let f: Vec<&str> = row.splitn(6, '\t').collect();
                assert_eq!(f.len(), 6, "run row: {row:?}");
                content.push_str(&format!(
                    "BT {mode}/{} {} Tf {} Tz 1 0 0 1 {} {} Tm ({}) Tj ET\n",
                    f[0], f[1], f[2], f[3], f[4], f[5]
                ));
            },
        }
    }
    let mut objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        Vec::new(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
    ];
    let mut resources = String::new();
    for (i, (name, base)) in FACES.iter().enumerate() {
        resources.push_str(&format!("/{name} {} 0 R ", 5 + i));
        objs.push(
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>"
            )
            .into_bytes(),
        );
    }
    let mut image = b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace \
        /DeviceGray /BitsPerComponent 8 /Length 1 >>\nstream\n"
        .to_vec();
    image.extend_from_slice(&[0x80]);
    image.extend_from_slice(b"\nendstream");
    objs.push(image);
    objs[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [{media}] /Resources << /Font << \
         {resources}>> /XObject << /Im1 {} 0 R >> >> /Contents 4 0 R >>",
        objs.len()
    )
    .into_bytes();
    let mut buf: Vec<u8> = b"%PDF-1.7\n".to_vec();
    let mut off = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        off.push(buf.len());
        buf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for o in off {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objs.len() + 1
        )
        .as_bytes(),
    );
    buf
}

/// The page read on one surface: `text`, `md` or `html`.
pub fn read(rows: &str, surface: &str) -> String {
    let doc = PdfDocument::from_bytes(pdf(rows)).expect("open");
    let opts = ConversionOptions::default();
    match surface {
        "text" => doc.extract_text(0).expect("text"),
        "md" => doc.to_markdown(0, &opts).expect("md"),
        "html" => doc.to_html(0, &opts).expect("html"),
        other => panic!("no surface {other}"),
    }
}

/// The words of `s`, markup left out: runs of letters and digits.
pub fn words(s: &str) -> Vec<String> {
    let mut plain = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                plain.push(' ');
            },
            _ if in_tag => {},
            _ => plain.push(c),
        }
    }
    plain
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Whether the words of `phrase` are read in order and unbroken in `out`.
pub fn reads(out: &str, phrase: &str) -> bool {
    let have = words(out);
    let want = words(phrase);
    !want.is_empty() && have.windows(want.len()).any(|w| w == want.as_slice())
}

/// Where the words of `phrase` first begin in `out`, counted in words.
pub fn word_at(out: &str, phrase: &str) -> Option<usize> {
    let have = words(out);
    let want = words(phrase);
    if want.is_empty() {
        return None;
    }
    have.windows(want.len()).position(|w| w == want.as_slice())
}

/// The output with its white space folded to single spaces.
pub fn folded(out: &str) -> String {
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether `first` is read, and read before `then`.
pub fn before(out: &str, first: &str, then: &str) -> bool {
    matches!((word_at(out, first), word_at(out, then)), (Some(a), Some(b)) if a < b)
}
