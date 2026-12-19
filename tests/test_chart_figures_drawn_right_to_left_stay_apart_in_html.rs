//! A bar chart's rows: a label at the left, the change at the right edge
//! and the bar's amount at the end of its bar. The structure tree reads
//! each row label, change, amount (ISO 32000-1 §14.8.2.3, the logical
//! order), so the amount comes after the change though it is drawn a
//! column to its left, on the same baseline. Neither figure carries a
//! letter, so nothing in the text sets a reading direction; the step back
//! of a column says they are two words. HTML must not glue them
//! (`-2.9$95,450`). Invented labels and figures.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// The runs in reading order, each its own marked-content sequence of one
/// paragraph: (x, baseline, text).
const RUNS: &[(f32, f32, &str)] = &[
    (70.82, 626.86, "Group one"),
    (473.82, 622.39, "-2.9"),
    (351.91, 623.36, "$95,450"),
    (70.82, 545.95, "Group three"),
    (483.43, 541.79, "-0.6"),
    (384.38, 542.30, "$108,700"),
];

fn page() -> Vec<u8> {
    let mut c = String::new();
    for (i, (x, y, t)) in RUNS.iter().enumerate() {
        c.push_str(&format!(
            "/P <</MCID {i}>> BDC BT /F1 8 Tf 1 0 0 1 {x} {y} Tm ({t}) Tj ET EMC\n"
        ));
    }
    let mcids: Vec<String> = (0..RUNS.len()).map(|i| i.to_string()).collect();
    let parents = vec!["7 0 R"; RUNS.len()].join(" ");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>"
            .to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{c}\nendstream", c.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        b"<< /Type /StructTreeRoot /K [7 0 R] /ParentTree 8 0 R >>".to_vec(),
        format!("<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K [{}] >>", mcids.join(" "))
            .into_bytes(),
        format!("<< /Nums [0 [{parents}]] >>").into_bytes(),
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

#[test]
fn test_chart_figures_drawn_right_to_left_stay_apart_in_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    for glued in ["-2.9$95,450", "-0.6$108,700"] {
        assert!(!html.contains(glued), "{glued} is two words:\n{html}");
    }
    for figure in ["-2.9 $95,450", "-0.6 $108,700"] {
        assert!(html.contains(figure), "{figure} reads as two words:\n{html}");
    }
}
