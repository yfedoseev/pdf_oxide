//! Multi-page synthetic text PDFs for converter-semantics tests: Helvetica,
//! Helvetica-Bold and Courier lines at stated positions and sizes, an
//! optional raised or lowered baseline, and an optional outline.
#![allow(dead_code)]

/// The face a line is set in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Face {
    Regular,
    Bold,
    Mono,
}

/// One run of text: where it starts, its size, face and baseline shift (`Ts`).
#[derive(Debug, Clone)]
pub struct Line {
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub face: Face,
    pub rise: f32,
    pub text: String,
}

/// A run in the regular face on its own baseline.
pub fn line(x: f32, y: f32, size: f32, text: &str) -> Line {
    Line {
        x,
        y,
        size,
        face: Face::Regular,
        rise: 0.0,
        text: text.to_string(),
    }
}

/// A run in the bold face.
pub fn bold(x: f32, y: f32, size: f32, text: &str) -> Line {
    Line {
        face: Face::Bold,
        ..line(x, y, size, text)
    }
}

/// A run in a monospace face.
pub fn mono(x: f32, y: f32, size: f32, text: &str) -> Line {
    Line {
        face: Face::Mono,
        ..line(x, y, size, text)
    }
}

/// A run in the regular face raised by `rise` points.
pub fn raised(x: f32, y: f32, size: f32, rise: f32, text: &str) -> Line {
    Line {
        rise,
        ..line(x, y, size, text)
    }
}

/// The advance of `text` set in Helvetica at `size`, in points (the standard
/// font's widths for ASCII letters, digits, space and `. ,`).
pub fn width(text: &str, size: f32) -> f32 {
    let units: f32 = text
        .chars()
        .map(|c| match c {
            ' ' | 'f' | 't' | '.' | ',' | 'I' => 278.0,
            'a' | 'b' | 'd' | 'e' | 'g' | 'h' | 'n' | 'o' | 'p' | 'q' | 'u' | '0'..='9' => 556.0,
            'c' | 'k' | 's' | 'v' | 'x' | 'y' | 'z' | 'J' => 500.0,
            'i' | 'j' | 'l' => 222.0,
            'r' => 333.0,
            'm' => 833.0,
            'w' => 722.0,
            'A' | 'B' | 'E' | 'K' | 'P' | 'S' | 'V' | 'X' | 'Y' => 667.0,
            'C' | 'D' | 'H' | 'N' | 'R' | 'U' => 722.0,
            'F' | 'T' | 'Z' => 611.0,
            'G' | 'O' | 'Q' => 778.0,
            'L' => 556.0,
            'M' => 833.0,
            'W' => 944.0,
            _ => 556.0,
        })
        .sum();
    units * size / 1000.0
}

/// An outline entry: title, zero-based page, depth (0 is a top-level entry).
pub type Entry<'a> = (&'a str, usize, usize);

fn escape(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '(' | ')' | '\\' => {
                out.push('\\');
                out.push(c);
            },
            _ => out.push(c),
        }
    }
    out
}

/// A PDF of `pages`, each a list of runs, with an outline when `outline` is
/// not empty. Text is WinAnsi, so keep it Latin.
pub fn text_pdf(pages: &[Vec<Line>], outline: &[Entry<'_>]) -> Vec<u8> {
    // Objects: 1 catalog, 2 pages, 3..=5 fonts, then per page a content and a
    // page object, then the outline.
    let n_pages = pages.len();
    let first_page_obj = 6;
    let outline_root = first_page_obj + 2 * n_pages;
    let mut objects: Vec<Vec<u8>> = Vec::new();
    let outlines_entry = if outline.is_empty() {
        String::new()
    } else {
        format!(" /Outlines {outline_root} 0 R")
    };
    objects.push(format!("<< /Type /Catalog /Pages 2 0 R{outlines_entry} >>").into_bytes());
    let kids: Vec<String> = (0..n_pages)
        .map(|i| format!("{} 0 R", first_page_obj + 2 * i + 1))
        .collect();
    objects.push(
        format!("<< /Type /Pages /Kids [{}] /Count {n_pages} >>", kids.join(" ")).into_bytes(),
    );
    for base in ["Helvetica", "Helvetica-Bold", "Courier"] {
        objects.push(
            format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>"
            )
            .into_bytes(),
        );
    }
    for (i, runs) in pages.iter().enumerate() {
        let mut content = String::new();
        for r in runs {
            let font = match r.face {
                Face::Regular => "F1",
                Face::Bold => "F2",
                Face::Mono => "F3",
            };
            content.push_str(&format!(
                "BT /{font} {} Tf {} Ts {} {} Td ({}) Tj ET\n",
                r.size,
                r.rise,
                r.x,
                r.y,
                escape(&r.text)
            ));
        }
        objects.push(
            format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        );
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> \
                 /Contents {} 0 R >>",
                first_page_obj + 2 * i
            )
            .into_bytes(),
        );
    }
    if !outline.is_empty() {
        // Item k is object outline_root + 1 + k. Parent of an item: the
        // nearest earlier item one level up.
        let n = outline.len();
        let item_obj = |k: usize| outline_root + 1 + k;
        // One pass with a stack of the open ancestors, so a large outline
        // is built in linear time.
        let mut parents: Vec<Option<usize>> = Vec::with_capacity(n);
        let mut positions: Vec<usize> = Vec::with_capacity(n);
        let mut kids: std::collections::HashMap<Option<usize>, Vec<usize>> =
            std::collections::HashMap::new();
        let mut open: Vec<usize> = Vec::new();
        for k in 0..n {
            while open.last().is_some_and(|&j| outline[j].2 >= outline[k].2) {
                open.pop();
            }
            let parent = open.last().copied();
            parents.push(parent);
            let list = kids.entry(parent).or_default();
            positions.push(list.len());
            list.push(k);
            open.push(k);
        }
        let parent_of = |k: usize| -> Option<usize> { parents[k] };
        let none: Vec<usize> = Vec::new();
        let children_of = |p: Option<usize>| -> &Vec<usize> { kids.get(&p).unwrap_or(&none) };
        let top = children_of(None);
        objects.push(
            format!(
                "<< /Type /Outlines /First {} 0 R /Last {} 0 R /Count {n} >>",
                item_obj(top[0]),
                item_obj(*top.last().unwrap())
            )
            .into_bytes(),
        );
        for k in 0..n {
            let (title, page, _) = outline[k];
            let siblings = children_of(parent_of(k));
            let pos = positions[k];
            let mut d = format!(
                "<< /Title ({}) /Parent {} 0 R /Dest [{} 0 R /Fit]",
                escape(title),
                parent_of(k).map_or(outline_root, item_obj),
                first_page_obj + 2 * page + 1
            );
            if pos > 0 {
                d.push_str(&format!(" /Prev {} 0 R", item_obj(siblings[pos - 1])));
            }
            if pos + 1 < siblings.len() {
                d.push_str(&format!(" /Next {} 0 R", item_obj(siblings[pos + 1])));
            }
            let own = children_of(Some(k));
            if !own.is_empty() {
                d.push_str(&format!(
                    " /First {} 0 R /Last {} 0 R /Count {}",
                    item_obj(own[0]),
                    item_obj(*own.last().unwrap()),
                    own.len()
                ));
            }
            d.push_str(" >>");
            objects.push(d.into_bytes());
        }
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

/// `count` lines of body text, `size` points, starting at `y` and stepping
/// down by `pitch`. Each line is a different sentence, so no line repeats.
pub fn body_lines(x: f32, y: f32, size: f32, pitch: f32, count: usize) -> Vec<Line> {
    const SENTENCES: [&str; 8] = [
        "the measured values were taken at the end of each week and",
        "written into the register kept beside the instrument for the",
        "people who read them later in the season to compare against",
        "the earlier years of the same station along the river bank",
        "where the water rose slowly through the spring and fell again",
        "once the snow on the high ground had gone from the hills and",
        "the fields were dry enough for the crews to return to work",
        "after which the figures were copied out and sent to the office",
    ];
    (0..count)
        .map(|k| line(x, y - pitch * k as f32, size, SENTENCES[k % SENTENCES.len()]))
        .collect()
}
