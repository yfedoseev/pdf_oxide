//! A name tree whose nodes share children is walked once per node.
//!
//! §7.9.6: a name tree is a tree — each node has one parent. The walkers that
//! look up a named destination and collect embedded files followed every
//! `/Kids` entry, so a node listing the next level three times, nested thirty
//! levels deep, was walked 3^30 times. A node already walked is now skipped.

use pdf_oxide::PdfDocument;
use std::sync::mpsc;
use std::time::Duration;

/// A one-page document whose catalog carries `catalog_extra`, with a name
/// tree of `depth` levels at object 10 onward, each listing the next three
/// times, the last holding `leaf`; `extra` objects follow the tree.
fn document(catalog_extra: &str, depth: usize, leaf: &str, extra: &[(usize, &str)]) -> Vec<u8> {
    let mut bodies: Vec<(usize, String)> = vec![
        (1, format!("<< /Type /Catalog /Pages 2 0 R {catalog_extra} >>")),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into()),
        (3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".into()),
    ];
    for level in 0..depth {
        let (node, child) = (10 + level, 11 + level);
        bodies.push((node, format!("<< /Kids [{child} 0 R {child} 0 R {child} 0 R] >>")));
    }
    bodies.push((10 + depth, leaf.to_string()));
    bodies.extend(extra.iter().map(|(id, b)| (*id, (*b).to_string())));
    let size = bodies.iter().map(|(id, _)| id + 1).max().unwrap_or(1);
    let mut offsets = vec![None; size];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    for (id, body) in &bodies {
        offsets[*id] = Some(pdf.len());
        pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets[1..] {
        match off {
            Some(off) => pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes()),
            None => pdf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn finishes<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(work());
    });
    rx.recv_timeout(Duration::from_secs(60))
        .expect("did not finish")
}

#[test]
fn test_looking_up_a_name_in_a_shared_name_tree_ends() {
    // The outline item names `n`, which the tree does not hold, so the
    // lookup searches every node of the thirty shared levels.
    let pdf = document(
        "/Outlines 4 0 R /Names << /Dests 10 0 R >>",
        30,
        "<< /Names [(m) [3 0 R /Fit]] >>",
        &[
            (4, "<< /Type /Outlines /First 5 0 R /Last 5 0 R /Count 1 >>"),
            (5, "<< /Title (Item) /Parent 4 0 R /Dest (n) >>"),
        ],
    );
    let outline = finishes(move || {
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        doc.get_outline().map(|o| o.map(|items| items.len()))
    });
    assert!(outline.is_ok(), "{outline:?}");
}

#[test]
fn test_embedded_files_in_a_shared_name_tree_are_collected_once() {
    let pdf = document(
        "/Names << /EmbeddedFiles 10 0 R >>",
        30,
        "<< /Names [(a.txt) 60 0 R] >>",
        &[
            (60, "<< /Type /Filespec /F (a.txt) /EF << /F 61 0 R >> >>"),
            (61, "<< /Type /EmbeddedFile /Length 3 >>\nstream\nabc\nendstream"),
        ],
    );
    let files = finishes(move || {
        let doc = PdfDocument::from_bytes(pdf).expect("open");
        doc.extract_embedded_files().expect("files")
    });
    assert_eq!(files, [("a.txt".to_string(), b"abc".to_vec())]);
}
