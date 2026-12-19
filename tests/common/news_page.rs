//! Synthetic news-style pages: Helvetica runs in a regular, bold or oblique
//! face at stated positions and sizes, stroked rules and boxes, and small
//! grey images, so a test can lay out headlines, columns, boxed briefs,
//! pictures and captions in code.
#![allow(dead_code)]

/// The face a run is set in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Face {
    Regular,
    Bold,
    Oblique,
}

/// One thing drawn on a page.
#[derive(Debug, Clone)]
pub enum Mark {
    /// A run of text at `(x, y)` (its baseline start), `size` points.
    Text {
        x: f32,
        y: f32,
        size: f32,
        face: Face,
        text: String,
    },
    /// A stroked rectangle (a box, or a rule when one side is thin).
    Stroke { x: f32, y: f32, w: f32, h: f32 },
    /// A grey image filling the rectangle.
    Image { x: f32, y: f32, w: f32, h: f32 },
}

/// A run in the regular face.
pub fn text(x: f32, y: f32, size: f32, t: &str) -> Mark {
    Mark::Text {
        x,
        y,
        size,
        face: Face::Regular,
        text: t.to_string(),
    }
}

/// A run in the bold face.
pub fn bold(x: f32, y: f32, size: f32, t: &str) -> Mark {
    Mark::Text {
        x,
        y,
        size,
        face: Face::Bold,
        text: t.to_string(),
    }
}

/// A run in the oblique face.
pub fn oblique(x: f32, y: f32, size: f32, t: &str) -> Mark {
    Mark::Text {
        x,
        y,
        size,
        face: Face::Oblique,
        text: t.to_string(),
    }
}

/// `count` lines of a column: each line opens with its own marker
/// (`{tag}01`, `{tag}02`, ...) so a test can find it in the output, then a
/// few words of neutral text short enough for a narrow column.
pub fn column(tag: &str, x: f32, top: f32, size: f32, pitch: f32, count: usize) -> Vec<Mark> {
    const TAILS: [&str; 6] = [
        "the river ran on",
        "past the old mill",
        "and the low field",
        "where the reeds grew",
        "along the far bank",
        "under a grey sky",
    ];
    (0..count)
        .map(|k| {
            text(
                x,
                top - pitch * k as f32,
                size,
                &format!("{tag}{:02} {}", k + 1, TAILS[k % TAILS.len()]),
            )
        })
        .collect()
}

fn escape(t: &str) -> String {
    let mut out = String::new();
    for c in t.chars() {
        if matches!(c, '(' | ')' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Encode `t` as WinAnsi bytes (Latin text and the typographic quotes).
fn win_ansi(t: &str) -> Vec<u8> {
    escape(t)
        .chars()
        .map(|c| match c {
            '\u{201C}' => 0x93,
            '\u{201D}' => 0x94,
            '\u{2018}' => 0x91,
            '\u{2019}' => 0x92,
            '\u{2014}' => 0x97,
            '\u{2013}' => 0x96,
            c if (c as u32) < 0x100 => c as u8,
            _ => b'?',
        })
        .collect()
}

/// A PDF of `pages` on US Letter, each a list of marks.
pub fn news_pdf(pages: &[Vec<Mark>]) -> Vec<u8> {
    // 1 catalog, 2 pages, 3..=5 fonts, 6 image, then per page content + page.
    let n = pages.len();
    let first = 7;
    let mut objects: Vec<Vec<u8>> = Vec::new();
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    let kids: Vec<String> = (0..n)
        .map(|i| format!("{} 0 R", first + 2 * i + 1))
        .collect();
    objects.push(format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")).into_bytes());
    for base in ["Helvetica", "Helvetica-Bold", "Helvetica-Oblique"] {
        objects.push(
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>"
            )
            .into_bytes(),
        );
    }
    let pixels = vec![0x80u8; 64 * 64];
    let mut image = format!(
        "<< /Type /XObject /Subtype /Image /Width 64 /Height 64 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length {} >>\nstream\n",
        pixels.len()
    )
    .into_bytes();
    image.extend_from_slice(&pixels);
    image.extend_from_slice(b"\nendstream");
    objects.push(image);
    for (i, marks) in pages.iter().enumerate() {
        let mut content: Vec<u8> = Vec::new();
        for m in marks {
            match m {
                Mark::Text {
                    x,
                    y,
                    size,
                    face,
                    text,
                } => {
                    let font = match face {
                        Face::Regular => "F1",
                        Face::Bold => "F2",
                        Face::Oblique => "F3",
                    };
                    content
                        .extend_from_slice(format!("BT /{font} {size} Tf {x} {y} Td (").as_bytes());
                    content.extend_from_slice(&win_ansi(text));
                    content.extend_from_slice(b") Tj ET\n");
                },
                Mark::Stroke { x, y, w, h } => {
                    content.extend_from_slice(format!("0.5 w {x} {y} {w} {h} re S\n").as_bytes());
                },
                Mark::Image { x, y, w, h } => {
                    content.extend_from_slice(
                        format!("q {w} 0 0 {h} {x} {y} cm /Im1 Do Q\n").as_bytes(),
                    );
                },
            }
        }
        let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
        stream.extend_from_slice(&content);
        stream.extend_from_slice(b"endstream");
        objects.push(stream);
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> \
                 /XObject << /Im1 6 0 R >> >> /Contents {} 0 R >>",
                first + 2 * i
            )
            .into_bytes(),
        );
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

/// The position of the first occurrence of `needle` in `hay`, panicking with
/// the output when it is missing.
pub fn pos(hay: &str, needle: &str) -> usize {
    hay.find(needle)
        .unwrap_or_else(|| panic!("{needle:?} missing from the output:\n{hay}"))
}

/// Assert that the markers appear in `hay` in the order given.
pub fn assert_in_order(hay: &str, markers: &[&str]) {
    let at: Vec<usize> = markers.iter().map(|m| pos(hay, m)).collect();
    for w in 0..at.len().saturating_sub(1) {
        assert!(
            at[w] < at[w + 1],
            "{:?} must come before {:?}:\n{hay}",
            markers[w],
            markers[w + 1]
        );
    }
}
