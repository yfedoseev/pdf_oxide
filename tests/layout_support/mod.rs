//! Small builders for synthetic untagged pages used by the reading-order
//! tests: runs placed by text matrix, one page, Helvetica and Helvetica-Bold.
#![allow(dead_code)]

/// One text run: lower-left origin, size, bold, text.
#[derive(Clone)]
pub struct Run {
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub bold: bool,
    pub text: String,
}

pub fn run(x: f32, y: f32, size: f32, text: &str) -> Run {
    Run {
        x,
        y,
        size,
        bold: false,
        text: text.to_string(),
    }
}

pub fn bold(x: f32, y: f32, size: f32, text: &str) -> Run {
    Run {
        bold: true,
        ..run(x, y, size, text)
    }
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)")
}

/// A one-page PDF whose content draws `runs` in order.
pub fn page(runs: &[Run]) -> Vec<u8> {
    let mut content = String::new();
    for r in runs {
        content.push_str(&format!(
            "BT /{} {} Tf 1 0 0 1 {} {} Tm ({}) Tj ET\n",
            if r.bold { "F2" } else { "F1" },
            r.size,
            r.x,
            r.y,
            escape(&r.text)
        ));
    }
    page_from_stream(&content)
}

pub fn page_from_stream(content: &str) -> Vec<u8> {
    page_from_stream_sized(content, 612.0, 792.0)
}

/// [`page_from_stream`] on a page of the given size in points.
pub fn page_from_stream_sized(content: &str, width: f32, height: f32) -> Vec<u8> {
    let objs: Vec<(usize, String)> = vec![
        (1, "<< /Type /Catalog /Pages 2 0 R >>".into()),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        (
            3,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] \
                 /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
            ),
        ),
        (4, format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len())),
        (
            5,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .into(),
        ),
        (
            6,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .into(),
        ),
    ];
    let mut buf: Vec<u8> = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut off = [0usize; 7];
    for (id, body) in &objs {
        off[*id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for o in off.iter().skip(1) {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

/// A document with one letter-size page per content stream.
pub fn pages_from_streams(contents: &[String]) -> Vec<u8> {
    let first = 10usize;
    let kids: Vec<String> = (0..contents.len())
        .map(|i| format!("{} 0 R", first + 2 * i))
        .collect();
    let mut objs: Vec<(usize, String)> = vec![
        (1, "<< /Type /Catalog /Pages 2 0 R >>".into()),
        (
            2,
            format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids.join(" "), contents.len()),
        ),
        (
            5,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .into(),
        ),
        (
            6,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
                .into(),
        ),
    ];
    for (i, content) in contents.iter().enumerate() {
        let page = first + 2 * i;
        objs.push((
            page,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents {} 0 R >>",
                page + 1
            ),
        ));
        objs.push((
            page + 1,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        ));
    }
    let max = objs.iter().map(|(id, _)| *id).max().unwrap_or(0);
    let mut off = vec![None; max + 1];
    let mut buf: Vec<u8> = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    for (id, body) in &objs {
        off[*id] = Some(buf.len());
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", max + 1).as_bytes());
    for o in off.iter().skip(1) {
        match o {
            Some(o) => buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes()),
            None => buf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", max + 1)
            .as_bytes(),
    );
    buf
}

/// `Ok` when every needle occurs in `text` after the one before it.
pub fn in_order(text: &str, needles: &[&str]) -> Result<(), String> {
    let mut from = 0usize;
    for n in needles {
        match text[from..].find(n) {
            Some(i) => from += i + n.len(),
            None => {
                let anywhere = text.contains(n);
                return Err(format!(
                    "{n:?} {} in order; output: {text:?}",
                    if anywhere { "is out of" } else { "is missing" }
                ));
            },
        }
    }
    Ok(())
}

const WORDS: [&str; 40] = [
    "the",
    "committee",
    "reviewed",
    "several",
    "proposals",
    "and",
    "decided",
    "that",
    "funding",
    "should",
    "continue",
    "for",
    "another",
    "season",
    "of",
    "careful",
    "observation",
    "in",
    "a",
    "small",
    "number",
    "of",
    "sites",
    "where",
    "results",
    "were",
    "already",
    "available",
    "from",
    "earlier",
    "work",
    "carried",
    "out",
    "by",
    "local",
    "teams",
    "during",
    "the",
    "previous",
    "year",
];

/// The `i`th word of running text.
pub fn word(i: usize) -> String {
    // A multiplicative hash, so the sequence does not repeat with a short
    // period and no two lines of a page are alike.
    WORDS[((i as u64).wrapping_mul(2_654_435_761) >> 5) as usize % WORDS.len()].to_string()
}

/// Helvetica-like advance of `s` at `size`, in points.
pub fn width(s: &str, size: f32) -> f32 {
    s.chars()
        .map(|c| match c {
            ' ' | '.' | ',' | 'i' | 'j' | 'l' | 't' | 'f' | 'r' => 0.28,
            'm' | 'w' => 0.78,
            _ => 0.54,
        })
        .sum::<f32>()
        * size
}

/// Line `n` of column `col`'s running text: words filling most of `measure`
/// points at `size`. The same lines come back each call, and a line is
/// found in the page's text as a whole.
pub fn prose_line(col: usize, n: usize, size: f32, measure: f32) -> String {
    let mut next = col * 100_000 + 3;
    let mut line = String::new();
    for _ in 0..=n {
        line.clear();
        loop {
            let w = word(next);
            let cand = if line.is_empty() {
                w
            } else {
                format!("{line} {w}")
            };
            if width(&cand, size) > measure {
                break;
            }
            line = cand;
            next += 1;
        }
    }
    line
}
