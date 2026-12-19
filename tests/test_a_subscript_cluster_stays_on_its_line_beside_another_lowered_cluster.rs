//! A formula line `|v|` with a subscript cluster `W`, `0` under `1`, `(D)`
//! set 2.5 pt low after it, then `= <g v, g v>` with `1/2` over a second
//! lowered cluster `K`, `2`, `(D)`, then a full stop. Both clusters are
//! scripts of the line they hang from: neither is read as a line of its own
//! after it. With only the first cluster the line already read whole; the
//! second, lowered by about the same amount, pulled the first out of the
//! line with it. Invented text.

use pdf_oxide::PdfDocument;

fn page(second_cluster: bool) -> Vec<u8> {
    let run = |size: f32, x: f32, y: f32, text: &str| {
        format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
    };
    let mut c = String::new();
    c.push_str(&run(11.96, 72.0, 194.40, "the space is complete in the plain norm"));
    c.push_str(&run(11.96, 238.32, 172.80, "|v|"));
    c.push_str(&run(7.97, 257.04, 170.28, "W"));
    c.push_str(&run(5.98, 264.00, 167.76, "0"));
    c.push_str(&run(5.98, 264.60, 173.04, "1"));
    c.push_str(&run(7.97, 268.68, 170.28, "(D)"));
    c.push_str(&run(11.96, 285.12, 172.80, "="));
    c.push_str(&run(11.96, 297.60, 172.80, "<g v, g v>"));
    c.push_str(&run(7.97, 345.36, 178.92, "1"));
    c.push_str(&run(7.97, 349.56, 178.92, "/2"));
    if second_cluster {
        c.push_str(&run(7.97, 345.36, 168.84, "K"));
        c.push_str(&run(5.98, 351.12, 171.12, "2"));
        c.push_str(&run(7.97, 355.32, 168.84, "(D)"));
    }
    c.push_str(&run(11.96, 370.44, 172.80, "."));
    c.push_str(&run(
        11.96,
        72.0,
        150.0,
        "We note that the rule holds on every part of the set.",
    ));
    // Body text below, so the line's own size is the page's.
    for k in 0..8 {
        c.push_str(&run(
            11.96,
            72.0,
            130.0 - 14.0 * k as f32,
            "and so the bound carries over to the whole of the space as well",
        ));
    }
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

/// The line holding `|v|`, as text.
fn formula_line(text: &str) -> &str {
    text.lines().find(|l| l.contains("|v|")).unwrap_or_default()
}

#[test]
#[ignore = "open: a second lowered script cluster pulls the first off its line"]
fn test_a_subscript_cluster_stays_on_its_line_beside_another_lowered_cluster() {
    let text = PdfDocument::from_bytes(page(true))
        .expect("open")
        .extract_text(0)
        .expect("text");
    let line = formula_line(&text);
    let (w, eq) = (line.find('W'), line.find('='));
    assert!(w.is_some_and(|w| eq.is_some_and(|eq| w < eq)), "W before =: {text:?}");
    assert!(line.contains('K') && line.contains('.'), "both clusters on the line: {text:?}");
    // The superscript over the second cluster is read whole, before it.
    let (half, k) = (line.find("1/2"), line.find('K'));
    assert!(half.is_some_and(|h| k.is_some_and(|k| h < k)), "1/2 whole, then K: {text:?}");
}

/// With the first cluster alone the line reads whole; this guards it.
#[test]
fn test_a_lone_subscript_cluster_stays_on_its_line() {
    let text = PdfDocument::from_bytes(page(false))
        .expect("open")
        .extract_text(0)
        .expect("text");
    let line = formula_line(&text);
    let (w, eq) = (line.find('W'), line.find('='));
    assert!(w.is_some_and(|w| eq.is_some_and(|eq| w < eq)), "W before =: {text:?}");
}
