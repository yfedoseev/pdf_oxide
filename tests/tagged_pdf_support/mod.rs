//! Builder for small tagged one-page PDFs used by the structure-semantics
//! tests. Every document is assembled in code from plain object bodies.
//!
//! Fixed object ids: 1 catalog, 2 page tree, 3 page, 4 content stream, 5 font,
//! 7 structure tree root. Callers number their own objects from 8 up.
#![allow(dead_code)]

/// One indirect object: its number and everything between `obj` and `endobj`.
pub type Obj = (usize, String);

/// A stream object body holding ASCII `data`.
pub fn stream_body(data: &str) -> String {
    format!("<< /Length {} >>\nstream\n{}\nendstream", data.len(), data)
}

/// Pieces of a tagged document that vary between tests.
pub struct Doc<'a> {
    /// Page content stream.
    pub content: &'a str,
    /// Extra entries of the page dictionary (for example `/Annots [...]`).
    pub page_extra: &'a str,
    /// Extra entries of the catalog (for example `/Lang (en)`).
    pub catalog_extra: &'a str,
    /// Entries of the structure tree root besides `/Type`.
    pub root: &'a str,
    /// All other objects (numbered 8 and up) in any order.
    pub objects: Vec<Obj>,
    /// `/MarkInfo` body, default `/Marked true`.
    pub mark_info: &'a str,
}

impl<'a> Default for Doc<'a> {
    fn default() -> Self {
        Doc {
            content: "",
            page_extra: "",
            catalog_extra: "",
            root: "",
            objects: Vec::new(),
            mark_info: "/Marked true",
        }
    }
}

/// Assemble the PDF bytes of `doc`.
pub fn build(doc: &Doc) -> Vec<u8> {
    let mut objs: Vec<Obj> = vec![
        (
            1,
            format!(
                "<< /Type /Catalog /Pages 2 0 R /MarkInfo << {} >> /StructTreeRoot 7 0 R {} >>",
                doc.mark_info, doc.catalog_extra
            ),
        ),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string()),
        (
            3,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R /StructParents 0 {} >>",
                doc.page_extra
            ),
        ),
        (4, stream_body(doc.content)),
        (
            5,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_string(),
        ),
        (7, format!("<< /Type /StructTreeRoot {} >>", doc.root)),
    ];
    objs.extend(doc.objects.iter().cloned());
    assemble(&objs)
}

/// Write `objs` with a cross-reference table; gaps in the numbering are free
/// entries.
pub fn assemble(objs: &[Obj]) -> Vec<u8> {
    let max = objs.iter().map(|(id, _)| *id).max().unwrap_or(0);
    let mut off = vec![None; max + 1];
    let mut buf: Vec<u8> = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    for (id, body) in objs {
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

/// Content of a three-cell table: "Total", "alpha", "beta" (MCIDs 0, 1, 2).
pub const TABLE_CONTENT: &str = "BT /F1 12 Tf\n\
    /TD <</MCID 0>> BDC 1 0 0 1 72 700 Tm (Total) Tj EMC\n\
    /TD <</MCID 1>> BDC 1 0 0 1 72 676 Tm (alpha) Tj EMC\n\
    /TD <</MCID 2>> BDC 1 0 0 1 200 676 Tm (beta) Tj EMC\n\
    ET\n";

/// A two-row table whose first row holds one cell.
pub fn table_with_cell_attributes(first_cell_extra: &str, root_extra: &str) -> Vec<u8> {
    build(&Doc {
        content: TABLE_CONTENT,
        root: &format!("/K [8 0 R] {root_extra}"),
        objects: vec![
            (8, "<< /Type /StructElem /S /Table /P 7 0 R /K [9 0 R 10 0 R] >>".into()),
            (9, "<< /Type /StructElem /S /TR /P 8 0 R /K [11 0 R] >>".into()),
            (10, "<< /Type /StructElem /S /TR /P 8 0 R /K [12 0 R 13 0 R] >>".into()),
            (
                11,
                format!(
                    "<< /Type /StructElem /S /TD /P 9 0 R /Pg 3 0 R /K 0 {first_cell_extra} >>"
                ),
            ),
            (12, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 1 >>".into()),
            (13, "<< /Type /StructElem /S /TD /P 10 0 R /Pg 3 0 R /K 2 >>".into()),
            (20, "<< /O /Table /ColSpan 2 >>".into()),
        ],
        ..Doc::default()
    })
}
