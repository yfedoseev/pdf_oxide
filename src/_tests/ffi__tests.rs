/// A path the OCR engine cannot use is reported as the caller's error, by
/// kind, before any model is read: none given is an invalid argument, one
/// that names no readable file (missing, or a directory) an I/O error.
#[test]
#[cfg(feature = "ocr")]
fn test_ocr_engine_paths_it_cannot_use_are_caller_errors_by_kind() {
    let code_for = |det: &str, rec: &str, dict: &str| {
        let (det, rec, dict) = (
            std::ffi::CString::new(det).unwrap(),
            std::ffi::CString::new(rec).unwrap(),
            std::ffi::CString::new(dict).unwrap(),
        );
        let mut err = -1;
        let engine = pdf_ocr_engine_create(det.as_ptr(), rec.as_ptr(), dict.as_ptr(), &mut err);
        assert!(engine.is_null());
        err
    };
    let scratch = std::env::temp_dir().join(format!("pdf_oxide_ocr_paths_{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let file = scratch.join("probe.onnx");
    std::fs::write(&file, b"x").unwrap();
    let file = file.to_str().unwrap().to_string();
    let dir = std::env::temp_dir().to_str().unwrap().to_string();
    assert_eq!(code_for("", &file, &file), ERR_INVALID_ARG, "no detection model path");
    assert_eq!(code_for(&file, &file, ""), ERR_INVALID_ARG, "no dictionary path");
    assert_eq!(code_for("/no/such/dir/det.onnx", &file, &file), ERR_IO, "a missing model");
    assert_eq!(code_for(&file, &file, &dir), ERR_IO, "a directory as the dictionary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let locked = scratch.join("locked.onnx");
        std::fs::write(&locked, b"x").unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        // A user who may read any file (root) can open it all the same.
        if std::fs::File::open(&locked).is_err() {
            let locked = locked.to_str().unwrap().to_string();
            assert_eq!(code_for(&locked, &file, &file), ERR_IO, "a model that cannot be read");
        }
    }
    // Readable files that hold no model reach the engine, whose failure is its own.
    assert_eq!(code_for(&file, &file, &file), ERR_INTERNAL, "a file that is not a model");
    let _ = std::fs::remove_dir_all(&scratch);
}

/// The `_with_tables` conversions take each table mode and refuse any
/// other value with an invalid-argument error and no string.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_conversions_with_tables_take_each_mode_and_refuse_others() {
    let pdf = text_annotation_pdf(None);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    for mode in [PDF_TABLES_OFF, PDF_TABLES_RULED_ONLY, PDF_TABLES_FULL] {
        for out in [
            pdf_document_to_markdown_with_tables(doc, 0, mode, &mut err),
            pdf_document_to_html_with_tables(doc, 0, mode, &mut err),
            pdf_document_to_markdown_all_with_tables(doc, mode, &mut err),
            pdf_document_to_html_all_with_tables(doc, mode, &mut err),
        ] {
            assert_eq!(err, ERR_SUCCESS, "mode {mode}");
            assert!(!out.is_null(), "mode {mode}");
            free_string(out);
        }
    }
    let out = pdf_document_to_markdown_with_tables(doc, 0, 7, &mut err);
    assert_eq!(err, ERR_INVALID_ARG);
    assert!(out.is_null());
    let out = pdf_document_to_html_all_with_tables(doc, -1, &mut err);
    assert_eq!(err, ERR_INVALID_ARG);
    assert!(out.is_null());
    pdf_document_free(doc);
}

/// An annotation index past the end of the list is an error for every
/// per-annotation getter, whichever value the getter returns.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_every_annotation_getter_refuses_an_index_past_the_end() {
    let pdf = text_annotation_pdf(None);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let list = pdf_document_get_page_annotations(doc, 0, &mut err);
    assert_eq!(pdf_oxide_annotation_count(list), 1);
    let past = 5;
    pdf_oxide_annotation_get_modification_date(list, past, &mut err);
    assert_eq!(err, ERR_INVALID_PAGE, "modification date");
    pdf_oxide_annotation_is_marked_deleted(list, past, &mut err);
    assert_eq!(err, ERR_INVALID_PAGE, "marked deleted");
    pdf_oxide_annotation_get_creation_date(list, past, &mut err);
    assert_eq!(err, ERR_INVALID_PAGE, "creation date");
    // An index that exists is not an error.
    pdf_oxide_annotation_get_modification_date(list, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    pdf_oxide_annotation_list_free(list);
    pdf_document_free(doc);
}

/// A one-page PDF drawing `content` with Helvetica as `/F1`.
fn helvetica_text_pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>".to_string(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".to_string(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]\
             /Resources<</Font<</F1 4 0 R>>>>/Contents 5 0 R>>"
            .to_string(),
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>".to_string(),
        format!("<</Length {}>>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut out = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for o in offsets {
        out.push_str(&format!("{o:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    ));
    out.into_bytes()
}

/// Two lines of text, the second rotated, in two sizes.
const TWO_LINES: &str = "BT /F1 12 Tf 20 150 Td (Alpha Beta) Tj ET \
                             BT /F1 9 Tf 0 1 -1 0 200 40 Tm (Gamma) Tj ET";

/// The bytes of a borrowed string; `None` when it is absent.
fn borrowed(s: PdfOxideStr) -> Option<Vec<u8>> {
    if s.ptr.is_null() {
        return None;
    }
    // SAFETY: a non-null `PdfOxideStr` from a live list has `len` bytes.
    Some(unsafe { std::slice::from_raw_parts(s.ptr as *const u8, s.len) }.to_vec())
}

/// The bytes of a C string a getter returned, which this frees; `None`
/// for null.
fn taken(p: *mut c_char) -> Option<Vec<u8>> {
    if p.is_null() {
        return None;
    }
    // SAFETY: a getter's non-null answer is a NUL-terminated C string.
    let bytes = unsafe { std::ffi::CStr::from_ptr(p) }.to_bytes().to_vec();
    free_string(p);
    Some(bytes)
}

/// The records of `n` items, as a slice.
fn records_slice<'a, R>(p: *const R, n: i32) -> &'a [R] {
    assert!(!p.is_null());
    // SAFETY: a records call's answer has `n` records.
    unsafe { std::slice::from_raw_parts(p, n as usize) }
}

/// Every field of every word record is what that word's getter answers.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_word_records_answer_what_the_word_getters_answer() {
    let pdf = helvetica_text_pdf(TWO_LINES);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let list = pdf_document_extract_words(doc, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let n = pdf_oxide_word_count(list);
    assert!(n >= 3, "three words drawn, {n} read");
    let mut count = -1;
    let p = pdf_oxide_word_list_records(list, &mut count, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    assert_eq!(count, n);
    for (i, r) in records_slice(p, count).iter().enumerate() {
        let i = i as i32;
        let mut e = ERR_SUCCESS;
        assert_eq!(borrowed(r.text), taken(pdf_oxide_word_get_text(list, i, &mut e)));
        assert_eq!(borrowed(r.font_name), taken(pdf_oxide_word_get_font_name(list, i, &mut e)));
        let (mut x, mut y, mut w, mut h) = (0f32, 0f32, 0f32, 0f32);
        pdf_oxide_word_get_bbox(list, i, &mut x, &mut y, &mut w, &mut h, &mut e);
        assert_eq!(
            (r.x.to_bits(), r.y.to_bits(), r.width.to_bits(), r.height.to_bits()),
            (x.to_bits(), y.to_bits(), w.to_bits(), h.to_bits())
        );
        assert_eq!(r.font_size.to_bits(), pdf_oxide_word_get_font_size(list, i, &mut e).to_bits());
        assert_eq!(r.is_bold != 0, pdf_oxide_word_is_bold(list, i, &mut e));
        assert_eq!(r.sequence, pdf_oxide_word_get_sequence(list, i, &mut e));
        assert_eq!(
            r.rotation_degrees.to_bits(),
            pdf_oxide_word_get_rotation(list, i, &mut e).to_bits()
        );
        assert_eq!(e, ERR_SUCCESS);
    }
    // The rotated word is among them, so the rotation field is read.
    assert!(records_slice(p, count)
        .iter()
        .any(|r| r.rotation_degrees != 0.0));
    // A second call answers the same records, not a new copy.
    let mut again = -1;
    assert_eq!(pdf_oxide_word_list_records(list, &mut again, &mut err), p);
    assert_eq!(again, count);
    pdf_oxide_word_list_free(list);
    pdf_document_free(doc);
}

/// Every field of every character record is what that character's
/// getters answer, the optional ones included.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_char_records_answer_what_the_char_getters_answer() {
    let pdf = helvetica_text_pdf(TWO_LINES);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let list = pdf_document_extract_chars(doc, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let n = pdf_oxide_char_count(list);
    assert!(n >= 15, "fifteen glyphs drawn, {n} read");
    let mut count = -1;
    let p = pdf_oxide_char_list_records(list, &mut count, &mut err);
    assert_eq!((err, count), (ERR_SUCCESS, n));
    let bits = |v: f32| v.to_bits();
    for (i, r) in records_slice(p, count).iter().enumerate() {
        let i = i as i32;
        let mut e = ERR_SUCCESS;
        assert_eq!(r.character, pdf_oxide_char_get_char(list, i, &mut e));
        assert_eq!(borrowed(r.font_name), taken(pdf_oxide_char_get_font_name(list, i, &mut e)));
        let (mut x, mut y, mut w, mut h) = (0f32, 0f32, 0f32, 0f32);
        pdf_oxide_char_get_bbox(list, i, &mut x, &mut y, &mut w, &mut h, &mut e);
        assert_eq!(
            [bits(r.x), bits(r.y), bits(r.width), bits(r.height)],
            [bits(x), bits(y), bits(w), bits(h)]
        );
        assert_eq!(bits(r.font_size), bits(pdf_oxide_char_get_font_size(list, i, &mut e)));
        assert_eq!(r.synthetic != 0, pdf_oxide_char_get_synthetic(list, i, &mut e));
        assert_eq!(bits(r.ascent), bits(pdf_oxide_char_get_ascent(list, i, &mut e)));
        assert_eq!(bits(r.descent), bits(pdf_oxide_char_get_descent(list, i, &mut e)));
        assert_eq!(
            bits(r.rendered_advance),
            bits(pdf_oxide_char_get_rendered_advance(list, i, &mut e))
        );
        assert_eq!(r.sequence, pdf_oxide_char_get_sequence(list, i, &mut e));
        let mut m = [0f32; 6];
        let has_matrix = pdf_oxide_char_get_matrix(list, i, m.as_mut_ptr(), &mut e);
        assert_eq!(r.has_matrix != 0, has_matrix);
        assert_eq!(r.matrix.map(bits), m.map(bits));
        let mut v = 0f32;
        assert_eq!(r.has_font_ascent != 0, pdf_oxide_char_get_font_ascent(list, i, &mut v, &mut e));
        assert_eq!(bits(r.font_ascent), bits(v));
        let mut v = 0f32;
        assert_eq!(
            r.has_font_descent != 0,
            pdf_oxide_char_get_font_descent(list, i, &mut v, &mut e)
        );
        assert_eq!(bits(r.font_descent), bits(v));
        let mut rgb = [0f32; 3];
        assert!(pdf_oxide_char_get_color(list, i, rgb.as_mut_ptr(), &mut e));
        assert_eq!(r.color.map(bits), rgb.map(bits));
        let mut rgb = [0f32; 3];
        assert_eq!(
            r.has_stroke_color != 0,
            pdf_oxide_char_get_stroke_color(list, i, rgb.as_mut_ptr(), &mut e)
        );
        assert_eq!(r.stroke_color.map(bits), rgb.map(bits));
        assert_eq!(r.render_mode, pdf_oxide_char_get_render_mode(list, i, &mut e));
        assert_eq!(e, ERR_SUCCESS);
    }
    assert!(records_slice(p, count).iter().all(|r| r.has_matrix != 0));
    pdf_oxide_char_list_free(list);
    pdf_document_free(doc);
}

/// Every field of every line record is what that line's getters answer.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_line_records_answer_what_the_line_getters_answer() {
    let pdf = helvetica_text_pdf(TWO_LINES);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let list = pdf_document_extract_text_lines(doc, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let n = pdf_oxide_line_count(list);
    assert!(n >= 2, "two lines drawn, {n} read");
    let mut count = -1;
    let p = pdf_oxide_line_list_records(list, &mut count, &mut err);
    assert_eq!((err, count), (ERR_SUCCESS, n));
    for (i, r) in records_slice(p, count).iter().enumerate() {
        let i = i as i32;
        let mut e = ERR_SUCCESS;
        assert_eq!(borrowed(r.text), taken(pdf_oxide_line_get_text(list, i, &mut e)));
        let (mut x, mut y, mut w, mut h) = (0f32, 0f32, 0f32, 0f32);
        pdf_oxide_line_get_bbox(list, i, &mut x, &mut y, &mut w, &mut h, &mut e);
        assert_eq!((r.x, r.y, r.width, r.height), (x, y, w, h));
        assert_eq!(r.word_count, pdf_oxide_line_get_word_count(list, i, &mut e));
        assert_eq!(e, ERR_SUCCESS);
    }
    pdf_oxide_line_list_free(list);
    pdf_document_free(doc);
}

/// A NUL byte in a text is left out of its record, as the getter's C
/// string leaves it out, and the record's bytes are the getter's.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_records_leave_out_a_nul_byte_as_the_getters_do() {
    let pdf = helvetica_text_pdf(TWO_LINES);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let read = pdf_document_extract_words(doc, 0, &mut err);
    let mut words = handle_ref(read).words.clone();
    pdf_oxide_word_list_free(read);
    words[0].text = "a\0b\u{e9}".to_string();
    words[1].text = String::new();
    let list = into_handle(FfiWordList::new(words));
    let mut count = 0;
    let p = pdf_oxide_word_list_records(list, &mut count, &mut err);
    let records = records_slice(p, count);
    assert_eq!(borrowed(records[0].text).unwrap(), "ab\u{e9}".as_bytes());
    assert_eq!(borrowed(records[0].text), taken(pdf_oxide_word_get_text(list, 0, &mut err)));
    // An empty text is present, with no bytes.
    assert_eq!(borrowed(records[1].text), Some(Vec::new()));
    pdf_oxide_word_list_free(list);
    pdf_document_free(doc);
}

fn table_cell(text: &str) -> crate::structure::table_extractor::TableCell {
    crate::structure::table_extractor::TableCell {
        text: text.to_string(),
        spans: Vec::new(),
        colspan: 1,
        rowspan: 1,
        mcids: Vec::new(),
        bbox: None,
        is_header: false,
    }
}

/// A table record holds every cell of its table, row by row, each the
/// text the cell getter answers; a cell past the end of a short row,
/// which that getter refuses, is absent.
#[test]
fn test_table_records_hold_each_cell_and_mark_one_a_short_row_lacks() {
    use crate::structure::table_extractor::{Table, TableRow};
    let row = |cells: &[&str]| TableRow {
        cells: cells.iter().map(|t| table_cell(t)).collect(),
        is_header: false,
    };
    let tables = vec![
        Table {
            rows: vec![
                row(&["h1", "h2", "h3"]),
                row(&["a", "b"]),
                row(&["c", "", "e"]),
            ],
            has_header: true,
            col_count: 3,
            ..Table::default()
        },
        Table {
            rows: Vec::new(),
            col_count: 0,
            ..Table::default()
        },
        Table {
            rows: vec![row(&["x\0y"])],
            col_count: 1,
            ..Table::default()
        },
    ];
    let list = into_handle(FfiTableList::new(tables));
    let mut err = ERR_SUCCESS;
    let mut count = -1;
    let p = pdf_oxide_table_list_records(list, &mut count, &mut err);
    assert_eq!((err, count), (ERR_SUCCESS, pdf_oxide_table_count(list)));
    for (t, r) in records_slice(p, count).iter().enumerate() {
        let t = t as i32;
        let mut e = ERR_SUCCESS;
        assert_eq!(r.row_count, pdf_oxide_table_get_row_count(list, t, &mut e));
        assert_eq!(r.col_count, pdf_oxide_table_get_col_count(list, t, &mut e));
        assert_eq!(r.has_header != 0, pdf_oxide_table_has_header(list, t, &mut e));
        let cells = if r.cells.is_null() {
            &[][..]
        } else {
            records_slice(r.cells, r.row_count * r.col_count)
        };
        assert_eq!(cells.len() as i32, r.row_count * r.col_count);
        for row in 0..r.row_count {
            for col in 0..r.col_count {
                let mut ce = ERR_SUCCESS;
                let getter = taken(pdf_oxide_table_get_cell_text(list, t, row, col, &mut ce));
                let cell = cells[(row * r.col_count + col) as usize];
                assert_eq!(borrowed(cell), getter, "table {t} cell {row},{col}");
                assert_eq!(cell.ptr.is_null(), ce != ERR_SUCCESS);
            }
        }
    }
    let records = records_slice(p, count);
    assert!(records[1].cells.is_null());
    let first = records_slice(records[0].cells, 9);
    assert!(first[5].ptr.is_null(), "the second row has no third cell");
    assert_eq!(borrowed(first[7]), Some(Vec::new()), "an empty cell is present");
    assert_eq!(borrowed(records_slice(records[2].cells, 1)[0]).unwrap(), b"xy");
    pdf_oxide_table_list_free(list);
}

/// A page drawing one 32×32 RGB image (the least size extraction keeps),
/// its samples stored unfiltered.
fn raw_image_pdf() -> Vec<u8> {
    let samples: Vec<u8> = (0..32 * 32 * 3).map(|i| (i % 251) as u8).collect();
    let samples = &samples[..];
    let content = "q 100 0 0 100 50 50 cm /Im1 Do Q";
    let mut objects: Vec<Vec<u8>> = vec![
        b"<</Type/Catalog/Pages 2 0 R>>".to_vec(),
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>".to_vec(),
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]\
               /Resources<</XObject<</Im1 4 0 R>>>>/Contents 5 0 R>>"
            .to_vec(),
    ];
    let mut image = format!(
        "<</Type/XObject/Subtype/Image/Width 32/Height 32/ColorSpace/DeviceRGB\
             /BitsPerComponent 8/Length {}>>\nstream\n",
        samples.len()
    )
    .into_bytes();
    image.extend_from_slice(samples);
    image.extend_from_slice(b"\nendstream");
    objects.push(image);
    objects
        .push(format!("<</Length {}>>\nstream\n{content}\nendstream", content.len()).into_bytes());
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for o in offsets {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF", objects.len() + 1)
            .as_bytes(),
    );
    out
}

/// An extracted image's borrowed bytes are the bytes the copying getter
/// returns, read from the list itself on every call; a bad list or
/// index is refused with a length of 0.
#[test]
fn test_borrowed_extracted_image_bytes_are_the_copied_bytes() {
    let pdf = raw_image_pdf();
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let list = pdf_document_get_embedded_images(doc, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    assert_eq!(pdf_oxide_image_count(list), 1);
    let mut copied_len = 0i32;
    let copied = pdf_oxide_image_get_data(list, 0, &mut copied_len, &mut err);
    assert!(!copied.is_null() && copied_len > 0);
    // SAFETY: the getter returned `copied_len` bytes at `copied`.
    let copied_bytes = unsafe { std::slice::from_raw_parts(copied, copied_len as usize) }.to_vec();
    free_bytes(copied);
    let mut len = 0usize;
    let borrowed = pdf_oxide_image_get_data_borrowed(list, 0, &mut len, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    // SAFETY: the list is live and holds `len` bytes at `borrowed`.
    assert_eq!(unsafe { std::slice::from_raw_parts(borrowed, len) }, &copied_bytes[..]);
    let mut again = 0usize;
    assert_eq!(pdf_oxide_image_get_data_borrowed(list, 0, &mut again, &mut err), borrowed);
    let mut bad = 9usize;
    assert!(pdf_oxide_image_get_data_borrowed(list, 1, &mut bad, &mut err).is_null());
    assert_eq!((err, bad), (ERR_INVALID_PAGE, 0));
    bad = 9;
    assert!(pdf_oxide_image_get_data_borrowed(list, -1, &mut bad, &mut err).is_null());
    assert_eq!((err, bad), (ERR_INVALID_ARG, 0));
    bad = 9;
    assert!(pdf_oxide_image_get_data_borrowed(ptr::null(), 0, &mut bad, &mut err).is_null());
    assert_eq!((err, bad), (ERR_INVALID_ARG, 0));
    pdf_oxide_image_list_free(list);
    pdf_document_free(doc);
}

/// The borrowed image bytes are the bytes the copying getter returns,
/// read from the image itself on every call.
#[test]
#[cfg(all(feature = "rendering", not(target_arch = "wasm32")))]
fn test_borrowed_image_bytes_are_the_copied_bytes() {
    let pdf = helvetica_text_pdf(TWO_LINES);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let img = pdf_render_page(doc, 0, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let mut copied_len = 0i32;
    let copied = pdf_get_rendered_image_data(img, &mut copied_len, &mut err);
    assert!(!copied.is_null() && copied_len > 0);
    // SAFETY: the getter returned `copied_len` bytes at `copied`.
    let copied_bytes = unsafe { std::slice::from_raw_parts(copied, copied_len as usize) }.to_vec();
    free_bytes(copied);
    let mut len = 0usize;
    let borrowed = pdf_get_rendered_image_data_borrowed(img, &mut len, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    // SAFETY: the image is live and holds `len` bytes at `borrowed`.
    assert_eq!(unsafe { std::slice::from_raw_parts(borrowed, len) }, &copied_bytes[..]);
    let mut again = 0usize;
    assert_eq!(pdf_get_rendered_image_data_borrowed(img, &mut again, &mut err), borrowed);
    let mut bad = 9usize;
    assert!(pdf_get_rendered_image_data_borrowed(ptr::null(), &mut bad, &mut err).is_null());
    assert_eq!((err, bad), (ERR_INVALID_ARG, 0));
    pdf_rendered_image_free(img);
    pdf_document_free(doc);
}

/// A null list or count is an invalid argument, with a count of 0.
#[test]
fn test_records_refuse_a_null_list() {
    let mut err = ERR_SUCCESS;
    let mut count = 7;
    assert!(pdf_oxide_word_list_records(ptr::null(), &mut count, &mut err).is_null());
    assert_eq!((err, count), (ERR_INVALID_ARG, 0));
    count = 7;
    assert!(pdf_oxide_char_list_records(ptr::null(), &mut count, &mut err).is_null());
    assert_eq!((err, count), (ERR_INVALID_ARG, 0));
    count = 7;
    assert!(pdf_oxide_line_list_records(ptr::null(), &mut count, &mut err).is_null());
    assert_eq!((err, count), (ERR_INVALID_ARG, 0));
    count = 7;
    assert!(pdf_oxide_table_list_records(ptr::null(), &mut count, &mut err).is_null());
    assert_eq!((err, count), (ERR_INVALID_ARG, 0));
    let list = into_handle(FfiWordList::new(Vec::new()));
    assert!(pdf_oxide_word_list_records(list, ptr::null_mut(), &mut err).is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    pdf_oxide_word_list_free(list);
}

/// Every field of every span record is what that span's getters answer.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_element_records_answer_what_the_element_getters_answer() {
    let pdf = helvetica_text_pdf(TWO_LINES);
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let list = pdf_page_get_elements_with_reading_order(doc, 0, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let n = pdf_oxide_element_count(list);
    assert!(n >= 2, "two runs drawn, {n} read");
    let mut count = -1;
    let p = pdf_oxide_element_list_records(list, &mut count, &mut err);
    assert_eq!((err, count), (ERR_SUCCESS, n));
    for (i, r) in records_slice(p, count).iter().enumerate() {
        let i = i as i32;
        let mut e = ERR_SUCCESS;
        assert_eq!(borrowed(r.text), taken(pdf_oxide_element_get_text(list, i, &mut e)));
        let provenance = pdf_oxide_element_get_provenance(list, i, &mut e);
        if provenance.is_null() {
            assert!(r.provenance.ptr.is_null());
        } else {
            assert_eq!(borrowed(r.provenance), taken(provenance));
        }
        assert_eq!(r.sequence, pdf_oxide_element_get_sequence(list, i, &mut e));
        let (mut x, mut y, mut w, mut h) = (0f32, 0f32, 0f32, 0f32);
        pdf_oxide_element_get_rect(list, i, &mut x, &mut y, &mut w, &mut h, &mut e);
        assert_eq!(
            (r.x.to_bits(), r.y.to_bits(), r.width.to_bits(), r.height.to_bits()),
            (x.to_bits(), y.to_bits(), w.to_bits(), h.to_bits())
        );
        pdf_oxide_element_get_page_rect(list, i, &mut x, &mut y, &mut w, &mut h, &mut e);
        assert_eq!(
            (
                r.page_x.to_bits(),
                r.page_y.to_bits(),
                r.page_width.to_bits(),
                r.page_height.to_bits()
            ),
            (x.to_bits(), y.to_bits(), w.to_bits(), h.to_bits())
        );
        assert_eq!(e, ERR_SUCCESS);
    }
    let mut bad = 7;
    assert!(pdf_oxide_element_list_records(ptr::null(), &mut bad, &mut err).is_null());
    assert_eq!((err, bad), (ERR_INVALID_ARG, 0));
    pdf_oxide_elements_free(list);
    pdf_document_free(doc);
}

/// Every field of every form-field record is what that field's getters
/// answer, the computed type and value texts included.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_form_field_records_answer_what_the_form_field_getters_answer() {
    let pdf = form_pdf("Paris");
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    let list = pdf_document_get_form_fields(doc, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let n = pdf_oxide_form_field_count(list);
    assert_eq!(n, 1);
    let mut count = -1;
    let p = pdf_oxide_form_field_list_records(list, &mut count, &mut err);
    assert_eq!((err, count), (ERR_SUCCESS, n));
    for (i, r) in records_slice(p, count).iter().enumerate() {
        let i = i as i32;
        let mut e = ERR_SUCCESS;
        assert_eq!(borrowed(r.name), taken(pdf_oxide_form_field_get_name(list, i, &mut e)));
        assert_eq!(borrowed(r.field_type), taken(pdf_oxide_form_field_get_type(list, i, &mut e)));
        assert_eq!(borrowed(r.value), taken(pdf_oxide_form_field_get_value(list, i, &mut e)));
        assert_eq!(r.readonly != 0, pdf_oxide_form_field_is_readonly(list, i, &mut e));
        assert_eq!(r.required != 0, pdf_oxide_form_field_is_required(list, i, &mut e));
        assert_eq!(e, ERR_SUCCESS);
    }
    assert_eq!(borrowed(records_slice(p, count)[0].value).unwrap(), b"Paris");
    let mut bad = 7;
    assert!(pdf_oxide_form_field_list_records(ptr::null(), &mut bad, &mut err).is_null());
    assert_eq!((err, bad), (ERR_INVALID_ARG, 0));
    pdf_oxide_form_field_list_free(list);
    pdf_document_free(doc);
}

fn text_annotation_pdf(icon: Option<&str>) -> Vec<u8> {
    let name = icon.map(|n| format!("/Name/{n}")).unwrap_or_default();
    text_annotation_pdf_with(&name)
}

/// A one-page PDF whose text annotation carries `extra` dictionary entries.
fn text_annotation_pdf_with(extra: &str) -> Vec<u8> {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>".to_string(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".to_string(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[4 0 R]>>".to_string(),
        format!("<</Type/Annot/Subtype/Text/Rect[10 10 30 30]/Contents(note){extra}>>"),
    ];
    let mut out = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for o in offsets {
        out.push_str(&format!("{o:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    ));
    out.into_bytes()
}

fn annotation_dates_of(pdf: &[u8]) -> ((i64, i32), (i64, i32)) {
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    assert!(!doc.is_null());
    let list = pdf_document_get_page_annotations(doc, 0, &mut err);
    assert_eq!(pdf_oxide_annotation_count(list), 1);
    let mut created_err = ERR_SUCCESS;
    let created = pdf_oxide_annotation_get_creation_date(list, 0, &mut created_err);
    let mut modified_err = ERR_SUCCESS;
    let modified = pdf_oxide_annotation_get_modification_date(list, 0, &mut modified_err);
    pdf_oxide_annotation_list_free(list);
    pdf_document_free(doc);
    ((created, created_err), (modified, modified_err))
}

/// The dates of an annotation are its `/CreationDate` and `/M` entries as
/// Unix seconds, with the UTC offset applied.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_annotation_dates_are_served_as_unix_seconds() {
    let pdf =
        text_annotation_pdf_with("/CreationDate(D:20240102030405Z)/M(D:20240102030405+01'00')");
    let ((created, created_err), (modified, modified_err)) = annotation_dates_of(&pdf);
    assert_eq!((created, created_err), (1_704_164_645, ERR_SUCCESS));
    assert_eq!((modified, modified_err), (1_704_161_045, ERR_SUCCESS));
}

/// An annotation without dates answers zero with no error.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_an_annotation_without_dates_answers_zero_without_an_error() {
    let ((created, created_err), (modified, modified_err)) =
        annotation_dates_of(&text_annotation_pdf(None));
    assert_eq!((created, created_err, modified, modified_err), (0, ERR_SUCCESS, 0, ERR_SUCCESS));
}

/// Free text in a date entry is accepted (it has no timestamp), so one
/// annotation never fails the listing of a page.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_an_annotation_date_that_is_free_text_answers_zero_without_an_error() {
    let pdf = text_annotation_pdf_with("/CreationDate(yesterday)/M(D:2024)");
    let ((created, created_err), (modified, modified_err)) = annotation_dates_of(&pdf);
    assert_eq!((created, created_err), (0, ERR_SUCCESS));
    // A year alone is a valid PDF date.
    assert_eq!((modified, modified_err), (1_704_067_200, ERR_SUCCESS));
}

fn icon_of(pdf: &[u8]) -> Option<String> {
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    assert!(!doc.is_null());
    let list = pdf_document_get_page_annotations(doc, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    assert_eq!(pdf_oxide_annotation_count(list), 1);
    let ptr = pdf_oxide_text_annotation_get_icon_name(list, 0, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    let icon = if ptr.is_null() {
        None
    } else {
        let text = unsafe { std::ffi::CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        free_string(ptr);
        Some(text)
    };
    pdf_oxide_annotation_list_free(list);
    pdf_document_free(doc);
    icon
}

/// A text annotation reports its icon (`/Name`, which defaults to `Note`).
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_a_text_annotation_reports_its_icon_name() {
    assert_eq!(icon_of(&text_annotation_pdf(Some("Comment"))).as_deref(), Some("Comment"));
    assert_eq!(icon_of(&text_annotation_pdf(None)).as_deref(), Some("Note"));
}

fn form_pdf(field_value: &str) -> Vec<u8> {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[5 0 R]>>>>".to_string(),
        "<</Type/Pages/Kids[3 0 R]/Count 1>>".to_string(),
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[5 0 R]>>".to_string(),
        "<</Length 0>>stream\nendstream".to_string(),
        format!(
            "<</Type/Annot/Subtype/Widget/FT/Tx/T(city)/V({field_value})/Rect[10 10 100 30]/P 3 0 R>>"
        ),
    ];
    let mut out = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for o in offsets {
        out.push_str(&format!("{o:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    ));
    out.into_bytes()
}

/// A text field's value crosses the C ABI as its text, not as a debug
/// rendering of the value type.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_a_text_fields_value_is_its_plain_text() {
    let pdf = form_pdf("Paris");
    let mut err = ERR_SUCCESS;
    let doc = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    assert!(!doc.is_null());
    let list = pdf_document_get_form_fields(doc, &mut err);
    assert_eq!(err, ERR_SUCCESS);
    assert_eq!(pdf_oxide_form_field_count(list), 1);
    let value = pdf_oxide_form_field_get_value(list, 0, &mut err);
    let text = unsafe { std::ffi::CStr::from_ptr(value) }
        .to_string_lossy()
        .into_owned();
    free_string(value);
    pdf_oxide_form_field_list_free(list);
    pdf_document_free(doc);
    assert_eq!(text, "Paris");
}

/// The library reports the version it was built as, and the caller frees it.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_the_library_reports_its_own_version() {
    let ptr = pdf_oxide_version();
    assert!(!ptr.is_null());
    let text = unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    assert_eq!(text, env!("CARGO_PKG_VERSION"));
}

fn last_error_text() -> Option<String> {
    let ptr = pdf_oxide_last_error_message();
    if ptr.is_null() {
        return None;
    }
    let text = unsafe { std::ffi::CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    free_string(ptr);
    Some(text)
}

/// A failing call leaves its reason readable on the calling thread, and
/// the next successful call takes it away.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_the_reason_for_a_failure_is_readable_until_the_next_call() {
    let garbage = b"definitely not a document";
    let mut err = ERR_SUCCESS;
    let handle = pdf_document_open_from_bytes(garbage.as_ptr(), garbage.len(), &mut err);
    assert!(handle.is_null());
    assert_ne!(err, ERR_SUCCESS);
    let reason = last_error_text().expect("a failed open explains itself");
    assert!(!reason.is_empty());

    let pdf = crate::api::Pdf::from_text("fine").unwrap().into_bytes();
    let handle = pdf_document_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    assert!(!handle.is_null());
    assert_eq!(err, ERR_SUCCESS);
    assert_eq!(last_error_text(), None);
    pdf_document_free(handle);
}

/// A failure reported by an argument check carries no stale message from
/// an earlier, different failure.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_an_argument_error_does_not_show_an_earlier_failures_reason() {
    let garbage = b"definitely not a document";
    let mut err = ERR_SUCCESS;
    let handle = pdf_document_open_from_bytes(garbage.as_ptr(), garbage.len(), &mut err);
    assert!(handle.is_null());
    assert!(last_error_text().is_some());

    let handle = pdf_document_open_from_bytes(ptr::null(), 0, &mut err);
    assert!(handle.is_null());
    assert_eq!(err, ERR_INVALID_ARG);
    assert_eq!(last_error_text(), None);
}

/// The signature save options are reachable through the C ABI (surface
/// only; their behaviour is tested in the editor), and a null handle is
/// an argument error.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_signature_save_options_are_exposed() {
    let pdf = crate::api::Pdf::from_text("options").unwrap().into_bytes();
    let mut err = -1;
    let handle = document_editor_open_from_bytes(pdf.as_ptr(), pdf.len(), &mut err);
    assert!(!handle.is_null());
    assert_eq!(document_editor_allow_invalidating_signatures(handle, true, &mut err), 0);
    assert_eq!(err, ERR_SUCCESS);
    assert_eq!(document_editor_allow_changes_certification_forbids(handle, true, &mut err), 0);
    assert_eq!(err, ERR_SUCCESS);
    document_editor_free(handle);
    let null = ptr::null_mut();
    assert_eq!(document_editor_allow_invalidating_signatures(null, true, &mut err), -1);
    assert_eq!(err, ERR_INVALID_ARG);
}

/// A byte buffer the allocator could not provide is an error, not a
/// success with a null pointer: `vec_to_ffi_bytes` returned the null
/// after its callers had already written `ERR_SUCCESS` and the length, so
/// a C caller read `len` bytes from address 0.
#[test]
fn test_ffi_bytes_out_reports_a_failed_allocation() {
    let mut err = -1;
    let mut len: usize = 99;
    let ptr = ffi_bytes_out_with(vec![1, 2, 3], &mut len, &mut err, |_| ptr::null_mut());
    assert!(ptr.is_null());
    assert_eq!((err, len), (ERR_INTERNAL, 0));
}

/// A length an `i32` out-parameter cannot hold is refused rather than
/// written truncated (`bytes.len() as i32` wrapped above 2 GiB).
#[test]
fn test_ffi_len_refuses_a_length_its_type_cannot_hold() {
    assert_eq!(ffi_len::<i32>(i32::MAX as usize), Some(i32::MAX));
    assert_eq!(ffi_len::<i32>(i32::MAX as usize + 1), None);
    assert_eq!(ffi_len::<usize>(usize::MAX), Some(usize::MAX));
}

#[test]
fn test_ffi_bytes_out_copies_and_reports_success() {
    let mut err = -1;
    let mut len: i32 = 0;
    let ptr = ffi_bytes_out(vec![7, 8, 9], &mut len, &mut err);
    assert_eq!((err, len), (ERR_SUCCESS, 3));
    let copied = unsafe { std::slice::from_raw_parts(ptr, 3) }.to_vec();
    unsafe { libc::free(ptr as *mut libc::c_void) };
    assert_eq!(copied, [7, 8, 9]);
}

use super::*;
use crate::error::Error;

// classify_error must map each error variant to the correct FFI code.
// Previously Error::Barcode fell through to ERR_INTERNAL (5) via string
// matching; now variant matching guarantees _ERR_UNSUPPORTED (8).

#[test]
fn classify_barcode_error_returns_unsupported() {
    let e = Error::Barcode("requires barcodes feature".into());
    assert_eq!(classify_error(&e), _ERR_UNSUPPORTED);
}

#[test]
fn classify_unsupported_error_returns_unsupported() {
    let e = Error::Unsupported("not supported".into());
    assert_eq!(classify_error(&e), _ERR_UNSUPPORTED);
}

#[test]
fn classify_unsupported_filter_returns_unsupported() {
    let e = Error::UnsupportedFilter("JBIG2".into());
    assert_eq!(classify_error(&e), _ERR_UNSUPPORTED);
}

#[test]
fn classify_io_error_returns_io() {
    let e = Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "missing"));
    assert_eq!(classify_error(&e), ERR_IO);
}

#[test]
fn classify_parse_error_returns_parse() {
    let e = Error::ParseError {
        offset: 0,
        reason: "bad token".into(),
    };
    assert_eq!(classify_error(&e), ERR_PARSE);
}

#[test]
fn classify_invalid_pdf_returns_parse() {
    let e = Error::InvalidPdf("corrupt".into());
    assert_eq!(classify_error(&e), ERR_PARSE);
}

#[test]
fn classify_invalid_operation_returns_invalid_arg() {
    let e = Error::InvalidOperation("called on closed doc".into());
    assert_eq!(classify_error(&e), ERR_INVALID_ARG);
}

#[test]
fn classify_layout_analysis_returns_extraction() {
    let e = Error::LayoutAnalysis("layout failed".into());
    assert_eq!(classify_error(&e), ERR_EXTRACTION);
}

// ── FFI builder/page helpers ─────────────────────────────────────────

unsafe fn new_test_builder() -> *mut FfiDocumentBuilder {
    let mut ec = 0i32;
    let b = pdf_document_builder_create(&mut ec);
    assert!(!b.is_null(), "pdf_document_builder_create ec={ec}");
    b
}

unsafe fn new_test_page(b: *mut FfiDocumentBuilder) -> *mut FfiPageBuilder {
    let mut ec = 0i32;
    let p = pdf_document_builder_a4_page(b, &mut ec);
    assert!(!p.is_null(), "pdf_document_builder_a4_page ec={ec}");
    p
}

/// Free without replaying — suitable for tests that don't need the PDF bytes.
unsafe fn free_test_pair(b: *mut FfiDocumentBuilder, p: *mut FfiPageBuilder) {
    pdf_page_builder_free(p);
    pdf_document_builder_free(b);
}

/// Each handle kind has its own tag, and none is the released tag.
#[test]
fn test_every_handle_kind_has_a_distinct_tag() {
    let tags: Vec<u64> = HANDLE_NAMES.iter().map(|n| handle_tag(n)).collect();
    for (i, a) in tags.iter().enumerate() {
        assert_ne!(*a, RELEASED_TAG, "{}", HANDLE_NAMES[i]);
        for (j, b) in tags.iter().enumerate().skip(i + 1) {
            assert_ne!(a, b, "{} and {}", HANDLE_NAMES[i], HANDLE_NAMES[j]);
        }
    }
}

/// A commit that panics leaves the page handle with the caller: nothing
/// is released until the caller frees it, and freeing it releases it
/// exactly once.
#[test]
fn test_a_panicking_commit_leaves_the_page_for_one_free() {
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        let drops_before = PAGE_BUILDER_DROPS.with(|c| c.get());
        PANIC_IN_COMMIT.with(|c| c.set(true));
        let mut ec = -1i32;
        let rc = pdf_page_builder_done(p, &mut ec);
        PANIC_IN_COMMIT.with(|c| c.set(false));
        assert_eq!(rc, -1);
        assert_eq!(ec, ERR_INTERNAL);
        assert_eq!(
            PAGE_BUILDER_DROPS.with(|c| c.get()),
            drops_before,
            "the failed commit released nothing"
        );
        pdf_page_builder_free(p);
        assert_eq!(PAGE_BUILDER_DROPS.with(|c| c.get()), drops_before + 1);
        // The builder's page slot is free again.
        let next = pdf_document_builder_a4_page(b, &mut ec);
        assert_eq!(ec, ERR_SUCCESS);
        free_test_pair(b, next);
    }
}

// ── Form data import ─────────────────────────────────────────────────

/// A one-page form with a text field `given`.
fn form_pdf_bytes() -> Vec<u8> {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R/AcroForm<</Fields[4 0 R]/DA(/Helv 0 Tf 0 g)>>>>",
        "<</Type/Pages/Kids[3 0 R]/Count 1>>",
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Annots[4 0 R]>>",
        "<</Type/Annot/Subtype/Widget/FT/Tx/T(given)/Rect[10 150 190 170]/F 4>>",
    ];
    let mut out = String::from("%PDF-1.7\n");
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for o in offsets {
        out.push_str(&format!("{o:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer<</Size {}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF",
        objects.len() + 1
    ));
    out.into_bytes()
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_an_editor_imports_fdf_and_xfdf_bytes() {
    let form = form_pdf_bytes();
    let mut err = ERR_SUCCESS;
    let editor = document_editor_open_from_bytes(form.as_ptr(), form.len(), &mut err);
    assert!(!editor.is_null(), "open ec={err}");
    let fdf =
        b"%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [ << /T (given) /V (Ada) >> ] >> >>\nendobj\n";
    let rc = pdf_editor_import_fdf_bytes(editor.cast(), fdf.as_ptr(), fdf.len(), &mut err);
    assert_eq!((rc, err), (0, ERR_SUCCESS));
    let xfdf = br#"<xfdf xmlns="http://ns.adobe.com/xfdf/"><fields><field name="given"><value>Grace</value></field></fields></xfdf>"#;
    let rc = pdf_editor_import_xfdf_bytes(editor.cast(), xfdf.as_ptr(), xfdf.len(), &mut err);
    assert_eq!((rc, err), (0, ERR_SUCCESS));
    document_editor_free(editor);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn test_importing_something_that_is_not_form_data_is_an_error() {
    let form = form_pdf_bytes();
    let mut err = ERR_SUCCESS;
    let editor = document_editor_open_from_bytes(form.as_ptr(), form.len(), &mut err);
    let junk = b"not form data";
    let rc = pdf_editor_import_fdf_bytes(editor.cast(), junk.as_ptr(), junk.len(), &mut err);
    assert_eq!((rc, err), (-1, ERR_PARSE));
    let rc = pdf_editor_import_xfdf_bytes(editor.cast(), junk.as_ptr(), junk.len(), &mut err);
    assert_eq!((rc, err), (-1, ERR_PARSE));
    let rc = pdf_editor_import_fdf_bytes(ptr::null(), junk.as_ptr(), junk.len(), &mut err);
    assert_eq!((rc, err), (-1, ERR_INVALID_ARG));
    document_editor_free(editor);
}

#[test]
fn test_importing_form_data_through_a_read_only_document_names_the_editor() {
    let mut err = ERR_SUCCESS;
    let rc = pdf_document_import_form_data(ptr::null(), ptr::null(), &mut err);
    assert_eq!((rc, err), (-1, _ERR_UNSUPPORTED));
    let text = unsafe { std::ffi::CStr::from_ptr(pdf_oxide_last_error_message()) }
        .to_string_lossy()
        .into_owned();
    assert!(text.contains("DocumentEditor"), "message: {text}");
}

#[test]
fn test_importing_a_form_file_through_a_read_only_document_names_the_editor() {
    let mut err = ERR_SUCCESS;
    let path = std::ffi::CString::new("form.fdf").unwrap();
    let ok = pdf_form_import_from_file(ptr::null(), path.as_ptr(), &mut err);
    assert_eq!((ok, err), (false, _ERR_UNSUPPORTED));
    let text = unsafe { std::ffi::CStr::from_ptr(pdf_oxide_last_error_message()) }
        .to_string_lossy()
        .into_owned();
    assert!(text.contains("DocumentEditor"), "message: {text}");
}

// ── Panic paths reset scalar outputs ─────────────────────────────────

#[test]
fn test_a_panic_resets_every_named_scalar_output() {
    let mut ec = 0i32;
    let (mut x, mut y, mut w) = (1.5f32, 2.5f32, 3.5f32);
    let (px, py, pw): (*mut f32, *mut f32, *mut f32) = (&mut x, &mut y, &mut w);
    let out: i32 =
        ffi_guard_reset!(&mut ec, -1, [px, py, pw], || -> i32 { panic!("forced failure") });
    assert_eq!(out, -1);
    assert_eq!((x, y, w), (0.0, 0.0, 0.0));
    assert_eq!(ec, ERR_INTERNAL);
}

#[test]
fn test_a_panic_resets_outputs_of_mixed_types_and_ignores_null_ones() {
    let mut major = 7u8;
    let mut count = 9i32;
    let (pmajor, pcount): (*mut u8, *mut i32) = (&mut major, &mut count);
    let null_slot: *mut f64 = ptr::null_mut();
    let _: () = ffi_guard_reset!(ptr::null_mut(), (), [pmajor, pcount, null_slot], || {
        panic!("forced failure")
    });
    assert_eq!((major, count), (0, 0));
}

#[test]
fn test_outputs_a_call_set_are_kept_when_it_does_not_panic() {
    let mut ec = 0i32;
    let mut x = 4.0f32;
    let px: *mut f32 = &mut x;
    let out: i32 = ffi_guard_reset!(&mut ec, -1, [px], || 5);
    assert_eq!(out, 5);
    assert_eq!(x, 4.0);
}

// ── Panic paths reset the length output ──────────────────────────────

#[test]
fn test_a_panic_resets_every_element_of_an_array_output() {
    let mut ec = 0i32;
    let mut matrix = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let out: *mut f32 = matrix.as_mut_ptr();
    ffi_guard_reset_arrays!(&mut ec, (), arrays [(out, 6)], buffers [], || {
        panic!("forced failure")
    });
    assert_eq!(ec, ERR_INTERNAL);
    assert_eq!(matrix, [0.0; 6]);
}

#[test]
fn test_a_panic_nulls_a_raw_buffer_output_and_ignores_null_slots() {
    let mut ec = 0i32;
    let mut byte = 7u8;
    let mut buffer: *mut u8 = &mut byte;
    let slot: *mut *mut u8 = &mut buffer;
    let none: *mut f32 = ptr::null_mut();
    let rc = ffi_guard_reset_arrays!(&mut ec, -1, arrays[(none, 6)], buffers[slot], || -> i32 {
        panic!("forced failure")
    });
    assert_eq!((rc, ec), (-1, ERR_INTERNAL));
    assert!(buffer.is_null());
}

#[test]
fn test_arrays_a_call_set_are_kept_when_it_does_not_panic() {
    let mut ec = 0i32;
    let mut matrix = [0.0f32; 6];
    let out: *mut f32 = matrix.as_mut_ptr();
    ffi_guard_reset_arrays!(&mut ec, (), arrays [(out, 6)], buffers [], || {
        for i in 0..6 {
            unsafe { *out.add(i) = i as f32 };
        }
    });
    assert_eq!(matrix, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
}

/// Every export with an array or raw-buffer out-parameter -- a parameter
/// named `matrix`, `out`, or `*out_data` that is a mutable pointer -- runs
/// under [`ffi_guard_reset_arrays!`]. The exports are found by scanning
/// this file, so a new one written with the plain guard fails here.
#[test]
fn test_every_export_with_an_array_or_buffer_output_resets_it_on_a_panic() {
    let src = include_str!("../ffi.rs");
    let mut checked = Vec::new();
    let mut rest = src;
    while let Some(at) = rest.find("pub extern \"C\" fn ") {
        rest = &rest[at + "pub extern \"C\" fn ".len()..];
        let name_end = rest.find('(').unwrap();
        let name = &rest[..name_end];
        let params_end = rest.find(") ").or_else(|| rest.find(")\n")).unwrap();
        let params = &rest[name_end..params_end];
        let has_array_out = params.split(',').any(|p| {
            let p = p.trim().trim_start_matches('(');
            let Some((pname, ty)) = p.split_once(':') else {
                return false;
            };
            let (pname, ty) = (pname.trim(), ty.trim());
            (pname == "matrix" || pname == "out" || pname.ends_with("out_data"))
                && ty.starts_with("*mut")
        });
        if !has_array_out {
            continue;
        }
        let body_start = rest.find("{\n").unwrap();
        let guard: String = rest[body_start..].chars().take(160).collect();
        assert!(
            guard.contains("ffi_guard_reset_arrays!"),
            "{name} has an array or buffer output and must reset it: {guard}"
        );
        checked.push(name.to_string());
    }
    for expected in [
        "pdf_oxide_image_get_matrix",
        "pdf_oxide_char_get_matrix",
        "pdf_add_timestamp",
    ] {
        assert!(
            checked.iter().any(|n| n == expected),
            "{expected} not found by the scan: {checked:?}"
        );
    }
}

/// `pdf_add_timestamp` produces no buffer: whatever the caller's slots held
/// must be null and zero on return, not left for the caller to free or read.
#[test]
fn test_add_timestamp_leaves_neither_a_stale_buffer_nor_a_stale_length() {
    let mut ec = ERR_SUCCESS;
    let mut byte = 7u8;
    let mut buffer: *mut u8 = &mut byte;
    let mut len: usize = 99;
    let ok = pdf_add_timestamp(ptr::null(), 0, 0, ptr::null(), &mut buffer, &mut len, &mut ec);
    assert!(!ok);
    assert_eq!(ec, _ERR_UNSUPPORTED);
    assert!(buffer.is_null());
    assert_eq!(len, 0);
}

/// Every exported function, including those a macro writes out, runs its
/// body under a panic guard: an unwind that reaches an `extern "C"` frame
/// aborts the host process.
#[test]
fn test_every_export_runs_under_a_panic_guard() {
    let src = include_str!("../ffi.rs");
    let mut unguarded = Vec::new();
    let mut total = 0;
    let mut rest = src;
    while let Some(at) = rest.find("extern \"C\" fn ") {
        rest = &rest[at + "extern \"C\" fn ".len()..];
        let name = &rest[..rest.find('(').unwrap()];
        // The test module itself names no exports.
        if name.is_empty() {
            continue;
        }
        total += 1;
        let body_start = rest.find("{\n").unwrap();
        let head: String = rest[body_start..].chars().take(200).collect();
        if !head.contains("ffi_guard") {
            unguarded.push(name.to_string());
        }
    }
    assert!(total > 400, "the scan found only {total} exports");
    assert!(unguarded.is_empty(), "exports without a panic guard: {unguarded:?}");
}

#[test]
fn test_a_panic_resets_the_length_output_to_zero() {
    let mut ec = 0i32;
    let mut len = 0xdead_beef_usize;
    let out: *mut u8 =
        ffi_guard_len(&mut ec, &mut len, ptr::null_mut(), || panic!("forced failure"));
    assert!(out.is_null());
    assert_eq!(len, 0);
    assert_eq!(ec, ERR_INTERNAL);
}

#[test]
fn test_a_panic_resets_a_signed_length_output_to_zero() {
    let mut ec = 0i32;
    let mut len = 123_456i32;
    let out: *mut u8 =
        ffi_guard_len(&mut ec, &mut len, ptr::null_mut(), || panic!("forced failure"));
    assert!(out.is_null());
    assert_eq!(len, 0);
}

#[test]
fn test_a_call_that_does_not_panic_keeps_the_length_it_set() {
    let mut ec = 0i32;
    let mut len = 7usize;
    let out: i32 = ffi_guard_len(&mut ec, &mut len, -1, || 5);
    assert_eq!(out, 5);
    assert_eq!(len, 7);
}

// ── Page builder outliving its document builder ─────────────────────

#[test]
fn test_page_finished_after_its_builder_was_freed_reports_an_error() {
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        pdf_document_builder_free(b);
        let mut ec = 0i32;
        let rc = pdf_page_builder_done(p, &mut ec);
        assert_ne!(rc, 0, "a page must not commit into a freed builder");
        assert_eq!(ec, ERR_INVALID_ARG);
        // Freeing the page afterwards must not touch the freed builder either.
        pdf_page_builder_free(p);
    }
}

#[test]
fn test_page_freed_after_its_builder_was_freed_does_not_write_through_it() {
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        assert!(!handle_ref(p).parent.get().is_null(), "the parent is live while it is open");
        pdf_document_builder_free(b);
        assert!(
            handle_ref(p).parent.get().is_null(),
            "freeing the builder must tell its pages it is gone"
        );
        pdf_page_builder_free(p);
    }
}

// ── Dashed stroke tests ──────────────────────────────────────────────

#[test]
fn stroke_rect_dashed_returns_success() {
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        let dash = [5.0f32, 3.0f32];
        let mut ec = 0i32;
        let rc = pdf_page_builder_stroke_rect_dashed(
            p,
            10.0,
            10.0,
            200.0,
            100.0,
            2.0,
            0.0,
            0.0,
            1.0,
            dash.as_ptr(),
            dash.len(),
            0.0,
            &mut ec,
        );
        assert_eq!(rc, 0, "expected 0, ec={ec}");
        assert_eq!(ec, ERR_SUCCESS);
        free_test_pair(b, p);
    }
}

#[test]
fn stroke_line_dashed_returns_success() {
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        let dash = [4.0f32, 2.0f32];
        let mut ec = 0i32;
        let rc = pdf_page_builder_stroke_line_dashed(
            p,
            10.0,
            10.0,
            200.0,
            10.0,
            1.5,
            0.0,
            0.5,
            0.5,
            dash.as_ptr(),
            dash.len(),
            1.0,
            &mut ec,
        );
        assert_eq!(rc, 0, "expected 0, ec={ec}");
        assert_eq!(ec, ERR_SUCCESS);
        free_test_pair(b, p);
    }
}

#[test]
fn stroke_rect_dashed_null_dash_array_is_solid() {
    // NULL dash array + zero length = solid stroke (no error).
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        let mut ec = 0i32;
        let rc = pdf_page_builder_stroke_rect_dashed(
            p,
            0.0,
            0.0,
            100.0,
            50.0,
            1.0,
            0.0,
            0.0,
            0.0,
            std::ptr::null(),
            0,
            0.0,
            &mut ec,
        );
        assert_eq!(rc, 0, "ec={ec}");
        free_test_pair(b, p);
    }
}

// ── StreamingTable batch-tracking tests ──────────────────────────────

unsafe fn begin_single_col_table(p: *mut FfiPageBuilder) {
    let hdr = b"Col\0";
    let hdrs = [hdr.as_ptr() as *const c_char];
    let widths = [100.0f32];
    let aligns = [0i32];
    let mut ec = 0i32;
    pdf_page_builder_streaming_table_begin_v2(
        p,
        1,
        hdrs.as_ptr(),
        widths.as_ptr(),
        aligns.as_ptr(),
        1,
        0,
        20,
        0.0,
        9999.0,
        1,
        &mut ec,
    );
    assert_eq!(ec, ERR_SUCCESS, "streaming_table_begin_v2 failed");
}

unsafe fn push_str_row(p: *mut FfiPageBuilder, val: &str) {
    let s = format!("{val}\0");
    let ptr = s.as_ptr() as *const c_char;
    let cells = [ptr];
    let mut ec = 0i32;
    pdf_page_builder_streaming_table_push_row(p, 1, cells.as_ptr(), &mut ec);
    assert_eq!(ec, ERR_SUCCESS, "push_row failed for {val:?}");
}

#[test]
fn streaming_table_set_batch_size_resets_counts() {
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        begin_single_col_table(p);
        let mut ec = 0i32;
        pdf_page_builder_streaming_table_set_batch_size(p, 5, &mut ec);
        assert_eq!(ec, ERR_SUCCESS);
        assert_eq!(pdf_page_builder_streaming_table_pending_row_count(p), 0);
        assert_eq!(pdf_page_builder_streaming_table_batch_count(p), 0);
        pdf_page_builder_streaming_table_finish(p, &mut ec);
        free_test_pair(b, p);
    }
}

#[test]
fn streaming_table_auto_flush_at_batch_boundary() {
    // batch_size=3, push 7 rows → 2 auto-flushes (at row 3 and row 6),
    // 1 row pending.
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        begin_single_col_table(p);
        let mut ec = 0i32;
        pdf_page_builder_streaming_table_set_batch_size(p, 3, &mut ec);
        assert_eq!(ec, ERR_SUCCESS);

        for i in 0..7 {
            push_str_row(p, &format!("r{i}"));
        }
        assert_eq!(pdf_page_builder_streaming_table_batch_count(p), 2);
        assert_eq!(pdf_page_builder_streaming_table_pending_row_count(p), 1);

        pdf_page_builder_streaming_table_finish(p, &mut ec);
        free_test_pair(b, p);
    }
}

#[test]
fn streaming_table_explicit_flush_marks_boundary() {
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        begin_single_col_table(p);
        let mut ec = 0i32;
        pdf_page_builder_streaming_table_set_batch_size(p, 100, &mut ec);

        push_str_row(p, "a");
        push_str_row(p, "b");
        assert_eq!(pdf_page_builder_streaming_table_batch_count(p), 0);
        assert_eq!(pdf_page_builder_streaming_table_pending_row_count(p), 2);

        pdf_page_builder_streaming_table_flush(p, &mut ec);
        assert_eq!(ec, ERR_SUCCESS);
        assert_eq!(pdf_page_builder_streaming_table_batch_count(p), 1);
        assert_eq!(pdf_page_builder_streaming_table_pending_row_count(p), 0);

        pdf_page_builder_streaming_table_finish(p, &mut ec);
        free_test_pair(b, p);
    }
}

#[test]
fn streaming_table_finish_records_final_batch() {
    // finish() should bump batch_count if rows are still pending.
    // After finish the counts reset (st_batch_size = 0).
    unsafe {
        let b = new_test_builder();
        let p = new_test_page(b);
        begin_single_col_table(p);
        let mut ec = 0i32;
        pdf_page_builder_streaming_table_set_batch_size(p, 100, &mut ec);
        push_str_row(p, "only");
        assert_eq!(pdf_page_builder_streaming_table_pending_row_count(p), 1);
        pdf_page_builder_streaming_table_finish(p, &mut ec);
        assert_eq!(ec, ERR_SUCCESS);
        // After finish the state is reset; pending=0
        assert_eq!(pdf_page_builder_streaming_table_pending_row_count(p), 0);
        free_test_pair(b, p);
    }
}
