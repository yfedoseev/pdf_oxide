//! A cross-reference stream's predictor rows are `/Columns` wide (ISO 32000-1
//! §7.4.4.4), whatever its `/W` entry width (§7.5.8.2): entries may run across
//! rows. A stream written in 5-byte entries and 7-byte rows reads as declared.
//! A stream whose rows do not fit its `/Columns` — written in rows of 7 but
//! declaring 8 — decodes to row tags outside 0–4; it is refused and the file is
//! rebuilt from its objects, so the page still opens with its text.

use pdf_oxide::document::PdfDocument;
use std::io::Write as _;

fn document(w: [usize; 3], columns: usize) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut off = [0u32; 6];
    let content = "BT /F1 24 Tf 20 100 Td (STREAMXREF) Tj ET";
    let objs = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Resources << /Font << /F1 5 0 R >> >> \
         /Contents 4 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    for (i, body) in objs.iter().enumerate() {
        off[i + 1] = pdf.len() as u32;
        pdf.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
    }
    let xref_at = pdf.len() as u32;
    // Entries packed at the `/W` widths, then cut into PNG-Up rows of 7.
    let mut entries: Vec<(u8, u32, u16)> = vec![(0, 0, 65535)];
    entries.extend((1..=5).map(|n| (1, off[n], 0)));
    entries.push((1, xref_at, 0));
    let mut packed = Vec::new();
    for (t, o, g) in &entries {
        packed.push(*t);
        packed.extend(&o.to_be_bytes()[4 - w[1]..]);
        packed.extend(&g.to_be_bytes()[2 - w[2]..]);
    }
    packed.resize(packed.len().div_ceil(7) * 7, 0);
    let mut raw = Vec::new();
    let mut prev = [0u8; 7];
    for row in packed.chunks(7) {
        raw.push(2);
        raw.extend((0..7).map(|k| row[k].wrapping_sub(prev[k])));
        prev.copy_from_slice(row);
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(&raw).unwrap();
    let data = z.finish().unwrap();
    pdf.extend(
        format!(
            "6 0 obj\n<< /Type /XRef /Size 7 /W [{} {} {}] /Root 1 0 R \
             /DecodeParms << /Columns {columns} /Predictor 12 >> \
             /Filter /FlateDecode /Length {} >>\nstream\n",
            w[0],
            w[1],
            w[2],
            data.len()
        )
        .bytes(),
    );
    pdf.extend(&data);
    pdf.extend(format!("\nendstream\nendobj\nstartxref\n{xref_at}\n%%EOF\n").bytes());
    pdf
}

#[test]
fn test_an_xref_stream_whose_entries_run_across_its_rows_reads_as_declared() {
    let doc = PdfDocument::from_bytes(document([1, 2, 2], 7)).expect("open");
    assert_eq!(doc.page_count().expect("page count"), 1);
    assert!(doc.extract_text(0).expect("text").contains("STREAMXREF"));
}

#[test]
fn test_a_page_behind_an_xref_stream_whose_rows_do_not_fit_its_columns_opens_with_its_text() {
    let doc = PdfDocument::from_bytes(document([1, 4, 2], 8)).expect("open");
    assert_eq!(doc.page_count().expect("page count"), 1);
    assert!(doc.extract_text(0).expect("text").contains("STREAMXREF"));
}
