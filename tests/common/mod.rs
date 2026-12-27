//! Shared PDF-building helpers for integration tests.
//!
//! Each integration test compiles this module on its own and calls only the
//! helper it needs, so unused `pub` items here are expected.
#![allow(dead_code)]

pub mod cost;
pub mod form_pages;
pub mod news_page;
pub mod oracles;
pub mod press_profiles;
pub mod raw_pdf;
pub mod run_page;
pub mod scan;
pub mod scripts;
pub mod stream_page;
pub mod tagged_update;
pub mod text_pages;

// two fn for building common PDF objects -- they write one object each,
// recording its offset as they go:
// - `buf`      the buffer we're writing into
// - `off[id]`  start of object definition

// -- write a plain dictionary object --
pub fn obj(buf: &mut Vec<u8>, off: &mut [usize], id: usize, body: &str) {
    off[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
}

// -- write a `stream` object - used here for page content --
pub fn stream(buf: &mut Vec<u8>, off: &mut [usize], id: usize, data: &[u8]) {
    off[id] = buf.len();
    buf.extend_from_slice(format!("{id} 0 obj\n<< /Length {} >>\nstream\n", data.len()).as_bytes());
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
}

/// Minimal single-page-content PDF builder: N pages, each with a body
/// paragraph plus arbitrary extra content-stream text supplied per page.
pub fn build_pdf_with_page_extras(
    page_count: usize,
    extra_per_page: impl Fn(usize) -> String,
) -> Vec<u8> {
    // buffer for the PDF we're building
    let mut buf: Vec<u8> = Vec::new();

    // `off[N]` = byte offset where object N's bytes start, filled in as
    // each object is written below. `xref_off` (further down) separately
    // records where the xref table itself starts.
    let mut off = vec![0usize; 4 + page_count * 2];

    // PDF File header
    buf.extend_from_slice(b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n");

    // Catalog
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");

    // Pages tree root
    // Build the /Kids array value ahead of time: "5 0 R 7 0 R 9 0 R ..."
    // — one indirect reference per page object we're about to create.
    // (Page objects are 5, 7, 9, ... because each page also needs a
    // content-stream object right before it: 4, 6, 8, ... — see the loop
    // below.)
    let kids: String = (0..page_count)
        .map(|i| format!("{} 0 R", 5 + i * 2))
        .collect::<Vec<_>>()
        .join(" ");
    obj(
        &mut buf,
        &mut off,
        2,
        &format!("<< /Type /Pages /Kids [{kids}] /Count {page_count} >>"),
    );

    // Font resource
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );

    // --- One content stream + one page object, per page ---
    for i in 0..page_count {
        let content_id = 4 + i * 2; // 4, 6, 8, ...
        let page_id = 5 + i * 2; // 5, 7, 9, ...

        // text object per page + whatever the test wants to insert
        let content = format!(
            "BT /F1 12 Tf 1 0 0 1 72 400 Tm (Body text placeholder) Tj ET\n{}",
            extra_per_page(i)
        );
        stream(&mut buf, &mut off, content_id, content.as_bytes());

        // Page object:
        // physical size - `/MediaBox`, in points `[0 0 612 792]` is US Letter
        // resources it can reference by name - `/Resources`
        // -  just our one font as `/F1`
        // object w/ drawing instructions `/Contents` with content-stream object
        obj(
            &mut buf,
            &mut off,
            page_id,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ),
        );
    }

    write_xref(&mut buf, &off);
    buf
}

/// One US-Letter page whose content stream is exactly `content`.
/// `/F1` is Helvetica with WinAnsiEncoding. Nothing else is drawn.
pub fn one_page(content: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

pub fn write_xref(buf: &mut Vec<u8>, off: &[usize]) {
    let xref_off = buf.len();
    let total_objs = off.len();
    buf.extend_from_slice(format!("xref\n0 {total_objs}\n").as_bytes());
    buf.extend_from_slice(b"0000000000 65535 f \n");
    for offset in &off[1..] {
        buf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size {total_objs} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n")
            .as_bytes(),
    );
}

/// Build a PDF from `(object number, generation, body)` triples. Object 1 is
/// the catalog. A body is the bytes between `obj` and `endobj`, so a stream
/// object supplies its own dictionary, `stream` and `endstream` keywords.
/// Numbers that no triple names are written as free entries.
pub fn build_pdf_from_objects(objects: &[(u32, u16, Vec<u8>)]) -> Vec<u8> {
    let mut buf: Vec<u8> = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let max_id = objects.iter().map(|(id, _, _)| *id).max().unwrap_or(0);
    let mut entries: Vec<Option<(usize, u16)>> = vec![None; max_id as usize + 1];
    for (id, gen, body) in objects {
        entries[*id as usize] = Some((buf.len(), *gen));
        buf.extend_from_slice(format!("{id} {gen} obj\n").as_bytes());
        buf.extend_from_slice(body);
        buf.extend_from_slice(b"\nendobj\n");
    }
    let xref_off = buf.len();
    buf.extend_from_slice(format!("xref\n0 {}\n", max_id + 1).as_bytes());
    buf.extend_from_slice(b"0000000000 65535 f \n");
    for entry in &entries[1..] {
        match entry {
            Some((off, gen)) => {
                buf.extend_from_slice(format!("{off:010} {gen:05} n \n").as_bytes())
            },
            None => buf.extend_from_slice(b"0000000000 65535 f \n"),
        }
    }
    buf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n",
            max_id + 1
        )
        .as_bytes(),
    );
    buf
}

/// Overwrite the `id 0 obj` header of an object, so that its cross-reference
/// entry leads to bytes that are no object and loading it is an error. (A
/// dictionary that merely breaks off is read as far as it goes.)
pub fn make_unreadable(pdf: &mut [u8], id: u32) {
    let header = format!("\n{id} 0 obj\n").into_bytes();
    let at = pdf
        .windows(header.len())
        .position(|window| window == header)
        .expect("the object is in the file");
    pdf[at + 1..at + header.len() - 1].fill(b'?');
}

/// A stream object body: `dict_entries` are extra dictionary entries.
pub fn stream_body(dict_entries: &str, data: &[u8]) -> Vec<u8> {
    let mut body = format!("<< {dict_entries} /Length {} >>\nstream\n", data.len()).into_bytes();
    body.extend_from_slice(data);
    body.extend_from_slice(b"\nendstream");
    body
}

/// One page of `width` × `height` points whose content stream is `content`,
/// for fixtures larger than a letter page. `/F1` is Helvetica with
/// WinAnsiEncoding. `page_entries` and `catalog_entries` are added to the
/// page and catalog dictionaries; `extra` objects are numbered from 6 (1
/// catalog, 2 pages, 3 the page, 4 its content, 5 the font).
pub fn sized_page(
    content: &str,
    (width, height): (f64, f64),
    page_entries: &str,
    catalog_entries: &str,
    extra: &[String],
) -> Vec<u8> {
    let mut bodies = vec![
        format!("<< /Type /Catalog /Pages 2 0 R {catalog_entries} >>").into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] \
             /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R {page_entries} >>"
        )
        .into_bytes(),
        stream_body("", content.as_bytes()),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    ];
    bodies.extend(extra.iter().map(|e| e.clone().into_bytes()));
    let objects: Vec<(u32, u16, Vec<u8>)> = bodies
        .into_iter()
        .enumerate()
        .map(|(i, b)| (i as u32 + 1, 0, b))
        .collect();
    build_pdf_from_objects(&objects)
}

/// The fastest of `runs` alternating runs of `small` and `large`, as the
/// ratio tests compare them: a busy stretch of the machine slows both arms.
pub fn best_of_alternating(
    runs: usize,
    mut small: impl FnMut() -> std::time::Duration,
    mut large: impl FnMut() -> std::time::Duration,
) -> (std::time::Duration, std::time::Duration) {
    let (mut s, mut l) = (std::time::Duration::MAX, std::time::Duration::MAX);
    for _ in 0..runs {
        s = s.min(small());
        l = l.min(large());
    }
    (s, l)
}
