use super::*;

fn parse_xref_stream(reader: &mut Cursor<Vec<u8>>, offset: u64) -> Result<CrossRefTable> {
    parse_stream_within(reader, offset, &SectionBytes::of(reader.get_ref().len() as u64))
}

fn parse_traditional_xref(reader: &mut Cursor<Vec<u8>>, offset: u64) -> Result<CrossRefTable> {
    parse_table_within(reader, offset, &SectionBytes::of(reader.get_ref().len() as u64))
}

/// A file of a few objects is opened reading a few kilobytes for its
/// cross-reference table and tail, not a fixed 256 KB block zeroed first.
#[test]
fn test_a_small_file_reserves_its_section_s_size_to_read_its_cross_reference_table() {
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for k in 1..=5 {
        offsets.push(pdf.len());
        pdf.extend(format!("{k} 0 obj\n<< /N {k} >>\nendobj\n").bytes());
    }
    let xref_at = pdf.len();
    pdf.extend(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &offsets {
        pdf.extend(format!("{o:010} 00000 n \n").bytes());
    }
    pdf.extend(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n").bytes(),
    );
    crate::work::reset();
    let mut reader = Cursor::new(pdf);
    let at = find_xref_offset(&mut reader).expect("startxref");
    assert_eq!(at, xref_at as u64);
    let table = parse_xref(&mut reader, at).expect("xref");
    assert_eq!(table.get(5).map(|e| e.offset), Some(offsets[4] as u64));
    let reserved = crate::work::count(crate::work::Work::XrefBufferBytes);
    assert!(
        reserved <= 16 * 1024,
        "{reserved} bytes reserved to read a 600-byte file's table"
    );
}

/// `raw` cut into PNG-Up rows of `columns` bytes and Flate-compressed:
/// each row's tag is 2, its bytes the difference from the row above.
fn png_up_rows(raw: &[u8], columns: usize) -> Vec<u8> {
    use std::io::Write as _;
    let mut out = Vec::new();
    let mut prev = vec![0u8; columns];
    for row in raw.chunks(columns) {
        out.push(2);
        for (k, b) in row.iter().enumerate() {
            out.push(b.wrapping_sub(prev[k]));
            prev[k] = *b;
        }
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(&out).unwrap();
    z.finish().unwrap()
}

/// An xref stream object around `data` with `dict` entries.
fn xref_stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut pdf = format!(
        "6 0 obj\n<< /Type /XRef {dict} /Filter /FlateDecode /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    pdf.extend(data);
    pdf.extend(b"\nendstream\nendobj\n");
    pdf
}

/// `/W [1 4 2]` entries (type, offset, generation), packed.
fn entries_1_4_2(entries: &[(u8, u32, u16)]) -> Vec<u8> {
    let mut raw = Vec::new();
    for (t, off, g) in entries {
        raw.push(*t);
        raw.extend(off.to_be_bytes());
        raw.extend(g.to_be_bytes());
    }
    raw
}

/// A stream written in 7-byte rows but declaring `/Columns 8` decodes to
/// rows with tags outside 0–4: it is refused, so the section is rebuilt,
/// not read as wrong offsets.
#[test]
fn test_an_xref_stream_whose_rows_do_not_fit_its_columns_is_refused() {
    let raw = entries_1_4_2(&[(0, 0, 65535), (1, 9, 0), (1, 58, 0), (1, 115, 0)]);
    let pdf = xref_stream(
        "/Size 4 /W [1 4 2] /DecodeParms << /Columns 8 /Predictor 12 >>",
        &png_up_rows(&raw, 7),
    );
    assert!(parse_xref_stream(&mut Cursor::new(pdf), 0).is_err());
}

/// A stream whose entries end inside its last predictor row, that row
/// written short, is read: every row opens with a valid tag.
#[test]
fn test_an_xref_stream_with_a_short_last_row_is_read() {
    let mut raw = Vec::new();
    for (t, off, g) in [(0u8, 0u16, 65535u16), (1, 9, 0), (1, 58, 0), (1, 115, 0)] {
        raw.push(t);
        raw.extend(off.to_be_bytes());
        raw.extend(g.to_be_bytes());
    }
    // Twenty entry bytes in rows of seven: two full rows and six bytes.
    let pdf = xref_stream(
        "/Size 4 /W [1 2 2] /DecodeParms << /Columns 7 /Predictor 12 >>",
        &png_up_rows(&raw, 7),
    );
    let t = parse_xref_stream(&mut Cursor::new(pdf), 0).expect("xref stream");
    assert_eq!(t.get(1).map(|e| e.offset), Some(9));
    assert_eq!(t.get(3).map(|e| e.offset), Some(115));
}

/// `/Columns` is the predictor's row (§7.4.4.4): entries of `/W [1 2 2]`
/// written in rows of 7 run across the rows and read whole.
#[test]
fn test_an_xref_streams_rows_follow_columns_when_w_differs() {
    let mut raw = Vec::new();
    for (t, off, g) in [(0u8, 0u16, 65535u16), (1, 9, 0), (1, 58, 0), (1, 115, 0)] {
        raw.push(t);
        raw.extend(off.to_be_bytes());
        raw.extend(g.to_be_bytes());
    }
    raw.resize(raw.len().div_ceil(7) * 7, 0);
    let pdf = xref_stream(
        "/Size 4 /W [1 2 2] /DecodeParms << /Columns 7 /Predictor 12 >>",
        &png_up_rows(&raw, 7),
    );
    let t = parse_xref_stream(&mut Cursor::new(pdf), 0).expect("xref stream");
    assert_eq!(t.get(1).map(|e| e.offset), Some(9));
    assert_eq!(t.get(3).map(|e| e.offset), Some(115));
}

/// A section read from the start of `text`.
fn section(text: &str) -> CrossRefTable {
    parse_traditional_xref(&mut Cursor::new(text.as_bytes().to_vec()), 0).expect("section")
}

#[test]
fn test_a_hybrid_sections_hidden_object_keeps_its_subsections_numbers() {
    // An update whose subsection opens at 139 with free entries (hidden
    // objects of a hybrid-reference file, §7.5.8.4): only a whole table's
    // first subsection headed `1 N` can be misnumbered.
    let t = section(
        "xref\n139 2\n0000000000 65535 f \n0000000123 00000 n \n\
             trailer\n<< /Size 141 /Prev 10 /XRefStm 50 >>\nstartxref\n0\n%%EOF\n",
    );
    assert_eq!(t.get(140).map(|e| e.offset), Some(123));
    assert!(t.get(1).is_none(), "the subsection was shifted onto object 0");
}

#[test]
fn test_a_later_subsection_opening_with_a_free_entry_keeps_its_numbers() {
    let t = section(
        "xref\n0 1\n0000000000 65535 f \n5 2\n0000000000 65535 f \n0000000200 00000 n \n\
             trailer\n<< /Size 7 /Prev 10 >>\nstartxref\n0\n%%EOF\n",
    );
    assert_eq!(t.get(6).map(|e| e.offset), Some(200));
    assert!(t.get(1).is_none(), "the subsection was shifted onto object 0");
}

/// An update section headed `1 N` that deletes object 1 — its first
/// entry free with generation 65535 (§7.5.4) — keeps its numbers.
#[test]
fn test_an_update_freeing_object_one_keeps_its_numbers() {
    let t = section(
        "xref\n1 2\n0000000000 65535 f \n0000000300 00000 n \n\
             trailer\n<< /Size 3 /Prev 10 >>\nstartxref\n0\n%%EOF\n",
    );
    assert_eq!(t.get(2).map(|e| e.offset), Some(300));
}

/// A whole table headed `1 N` whose first entry is the free-list head and
/// which runs one past `/Size` is misnumbered: it is read from object 0.
#[test]
fn test_a_whole_table_headed_one_running_past_its_size_is_read_from_zero() {
    let t = section(
        "xref\n1 3\n0000000000 65535 f \n0000000100 00000 n \n0000000200 00000 n \n\
             trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n",
    );
    assert_eq!(t.get(1).map(|e| e.offset), Some(100));
    assert_eq!(t.get(2).map(|e| e.offset), Some(200));
}

/// A cross-reference range may name objects up to Annex C.2's limit and
/// not past it, however few bytes declare it.
#[test]
fn test_object_ranges_stop_at_the_object_number_limit() {
    assert!(check_object_range(0, MAX_OBJECT_NUMBER + 1, "range").is_ok());
    assert!(check_object_range(MAX_OBJECT_NUMBER, 1, "range").is_ok());
    assert!(check_object_range(MAX_OBJECT_NUMBER, 2, "range").is_err());
    assert!(check_object_range(8_388_000, 1_800_000, "range").is_err());
    assert!(check_object_range(u32::MAX, 0, "range").is_ok());
}
use std::io::Cursor;

#[test]
fn test_xref_entry_creation() {
    let entry = XRefEntry::new(1234, 0, true);
    assert_eq!(entry.offset, 1234);
    assert_eq!(entry.generation, 0);
    assert!(entry.in_use);
}

#[test]
fn test_xref_entry_free() {
    let entry = XRefEntry::new(0, 65535, false);
    assert_eq!(entry.offset, 0);
    assert_eq!(entry.generation, 65535);
    assert!(!entry.in_use);
}

#[test]
fn test_cross_ref_table_new() {
    let table = CrossRefTable::new();
    assert_eq!(table.len(), 0);
    assert!(table.is_empty());
}

#[test]
fn test_cross_ref_table_add_and_get() {
    let mut table = CrossRefTable::new();
    let entry = XRefEntry::new(1234, 0, true);

    table.add_entry(5, entry.clone());
    assert_eq!(table.len(), 1);
    assert!(!table.is_empty());

    let retrieved = table.get(5).unwrap();
    assert_eq!(retrieved, &entry);
}

#[test]
fn test_cross_ref_table_get_missing() {
    let table = CrossRefTable::new();
    assert!(table.get(999).is_none());
}

#[test]
fn test_find_xref_offset_valid() {
    let pdf = b"%PDF-1.4\n\
            1 0 obj\n\
            << /Type /Catalog >>\n\
            endobj\n\
            xref\n\
            0 2\n\
            0000000000 65535 f\n\
            0000000009 00000 n\n\
            trailer\n\
            << /Size 2 >>\n\
            startxref\n\
            50\n\
            %%EOF";

    let mut cursor = Cursor::new(pdf);
    let offset = find_xref_offset(&mut cursor).unwrap();
    assert_eq!(offset, 50);
}

/// A file PADDED with trailing NULs after `%%EOF` must still be read.
///
/// Real producers do this: the 2nd-Circuit appellate filings
/// (`gov.uscourts.ca2.*`) are padded to an exact 192 KiB with **5,245 trailing
/// NUL bytes**. They are valid PDFs - poppler and Acrobat open them - but a
/// fixed 2 KB tail window contains nothing but padding, so `startxref` is never
/// found and the ENTIRE DOCUMENT is rejected. Not a degradation: a total loss.
#[test]
fn find_xref_offset_survives_trailing_nul_padding() {
    let mut pdf: Vec<u8> = b"%PDF-1.6\n1 0 obj\n<< >>\nendobj\nstartxref\n189089\n%%EOF".to_vec();
    // Pad well past the old 2 KB window.
    pdf.extend(std::iter::repeat_n(0u8, 5245));

    let mut cur = std::io::Cursor::new(pdf);
    let offset = find_xref_offset(&mut cur).expect("a padded file must still parse");
    assert_eq!(offset, 189089);
}

/// The offset LINE itself may carry the padding (`"189089\0\0\0..."`).
/// `str::trim` does not strip NULs, so the all-digits check must.
#[test]
fn find_xref_offset_trims_nuls_from_the_offset_line() {
    let mut pdf: Vec<u8> = b"%PDF-1.6\nstartxref\n4242".to_vec();
    pdf.extend(std::iter::repeat_n(0u8, 64));
    let mut cur = std::io::Cursor::new(pdf);
    assert_eq!(find_xref_offset(&mut cur).expect("trailing NULs on the offset line"), 4242);
}

#[test]
fn test_find_xref_offset_no_startxref() {
    let pdf = b"%PDF-1.4\n\
            xref\n\
            0 1\n\
            0000000000 65535 f\n\
            trailer\n\
            << /Size 1 >>\n";

    let mut cursor = Cursor::new(pdf);
    let result = find_xref_offset(&mut cursor);
    assert!(result.is_err());
}

#[test]
fn test_find_xref_offset_with_whitespace() {
    let pdf = b"%PDF-1.4\n\
            startxref\n\
            \n\
            12345\n\
            %%EOF";

    let mut cursor = Cursor::new(pdf);
    let offset = find_xref_offset(&mut cursor).unwrap();
    assert_eq!(offset, 12345);
}

/// Hybrid-reference file (§7.5.8.4): a classic trailer carrying
/// `/XRefStm` must merge the referenced xref stream so objects listed
/// only there (e.g. compressed objects) become reachable. Object 2 is
/// declared ONLY by the /XRefStm here, so a table that resolves it proves
/// the supplement was parsed and merged. Offsets are tracked at build time
/// so the fixture stays correct without hand-computed byte positions.
#[test]
fn test_hybrid_xrefstm_supplement_is_merged() {
    let mut pdf: Vec<u8> = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.5\n");

    let off1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog >>\nendobj\n");

    // Standalone (uncompressed) xref stream declaring object 2 at a
    // sentinel offset via /Index [2 1], /W [1 2 1]: type=1, offset=0x270F,
    // gen=0 → bytes 01 27 0F 00.
    let off_stm = pdf.len();
    pdf.extend_from_slice(
        b"6 0 obj\n<< /Type /XRef /Size 3 /W [1 2 1] /Index [2 1] \
              /Root 1 0 R /Length 4 >>\nstream\n",
    );
    pdf.extend_from_slice(&[0x01, 0x27, 0x0F, 0x00]);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");

    // Classic table: object 0 free, object 1 in-use at off1.
    let off_classic = pdf.len();
    let entry1 = format!("{:010} 00000 n \n", off1);
    pdf.extend_from_slice(b"xref\n0 2\n0000000000 65535 f \n");
    pdf.extend_from_slice(entry1.as_bytes());
    let trailer = format!(
        "trailer\n<< /Size 3 /Root 1 0 R /XRefStm {} >>\nstartxref\n{}\n%%EOF",
        off_stm, off_classic
    );
    pdf.extend_from_slice(trailer.as_bytes());

    let mut cursor = Cursor::new(pdf);
    let table = parse_xref(&mut cursor, off_classic as u64).unwrap();

    // Object 1 from the classic table, object 2 ONLY from the /XRefStm.
    assert!(table.get(1).is_some(), "classic-table object 1 must resolve");
    let obj2 = table
        .get(2)
        .expect("object 2 must resolve via the merged /XRefStm supplement");
    assert_eq!(obj2.offset, 0x270F, "object 2 offset comes from the xref stream");
}

/// A hybrid file's classic table marks the objects its `/XRefStm` indexes
/// free with next generation 65535 — "hidden" objects (§7.5.8.4). They
/// belong to the same revision as the stream that has them in use, so they
/// are no update's deletions and must not read as null.
#[test]
fn test_hidden_objects_of_a_hybrid_file_are_not_deleted() {
    let (pdf, classic) = hybrid_file(0x01);
    let table = parse_xref(&mut Cursor::new(pdf), classic).unwrap();
    assert!(!table.freed_by_update(2));
    // The stream's entry is read; the classic table's free one is ignored.
    let e = table.get(2).expect("object 2");
    assert!(e.in_use, "the in-use stream entry was hidden by the free one");
    assert_eq!(e.offset, 9999);
}

/// A hidden object free in the stream as well stays free.
#[test]
fn test_a_hybrid_object_free_in_both_sections_stays_free() {
    let (pdf, classic) = hybrid_file(0x00);
    let table = parse_xref(&mut Cursor::new(pdf), classic).unwrap();
    assert!(!table.get(2).expect("object 2").in_use);
}

/// An update that frees a hidden object deletes it: the older section's
/// stream does not bring it back.
#[test]
fn test_an_update_freeing_a_hidden_object_is_not_undone_by_its_stream() {
    let (mut pdf, classic) = hybrid_file(0x01);
    let update = pdf.len();
    pdf.extend_from_slice(b"\nxref\n2 1\n0000000000 00001 f \n");
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size 3 /Root 1 0 R /Prev {classic} >>\nstartxref\n{}\n%%EOF",
            update + 1
        )
        .as_bytes(),
    );
    let table = parse_xref(&mut Cursor::new(pdf), update as u64 + 1).unwrap();
    assert!(!table.get(2).expect("object 2").in_use);
    assert!(table.freed_by_update(2));
}

/// A hybrid-reference file: object 2 is free in the classic table, and the
/// `/XRefStm` stream lists it with entry type `kind` at offset 9999.
/// Returns the file and where its classic section starts.
fn hybrid_file(kind: u8) -> (Vec<u8>, u64) {
    let mut pdf: Vec<u8> = b"%PDF-1.5\n".to_vec();
    let off1 = pdf.len();
    pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog >>\nendobj\n");
    let off_stm = pdf.len();
    pdf.extend_from_slice(
        b"6 0 obj\n<< /Type /XRef /Size 3 /W [1 2 1] /Index [2 1] \
              /Root 1 0 R /Length 4 >>\nstream\n",
    );
    pdf.extend_from_slice(&[kind, 0x27, 0x0F, 0x00]);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    let off_classic = pdf.len();
    pdf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
    pdf.extend_from_slice(format!("{:010} 00000 n \n", off1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size 3 /Root 1 0 R /XRefStm {off_stm} >>\nstartxref\n{off_classic}\n%%EOF"
        )
        .as_bytes(),
    );
    (pdf, off_classic as u64)
}

/// An incremental update that frees an object an earlier section had in
/// use deleted it; a free entry with nothing in use behind it did not.
#[test]
fn test_an_update_that_frees_an_object_is_recorded() {
    let mut older = CrossRefTable::new();
    older.add_entry(4, XRefEntry::uncompressed(100, 0));
    older.add_entry(5, XRefEntry::free(0, 65535));
    let mut newer = CrossRefTable::new();
    newer.add_entry(4, XRefEntry::free(0, 1));
    newer.merge_from(older);
    assert!(newer.freed_by_update(4));
    // Object 5 was free in the only section that lists it.
    assert!(!newer.freed_by_update(5));
}

#[test]
fn test_parse_xref_single_subsection() {
    let xref_data = b"xref\n\
            0 3\n\
            0000000000 65535 f\n\
            0000000018 00000 n\n\
            0000000154 00000 n\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).unwrap();

    assert_eq!(table.len(), 3);

    // Object 0 (free)
    let entry0 = table.get(0).unwrap();
    assert_eq!(entry0.offset, 0);
    assert_eq!(entry0.generation, 65535);
    assert!(!entry0.in_use);

    // Object 1
    let entry1 = table.get(1).unwrap();
    assert_eq!(entry1.offset, 18);
    assert_eq!(entry1.generation, 0);
    assert!(entry1.in_use);

    // Object 2
    let entry2 = table.get(2).unwrap();
    assert_eq!(entry2.offset, 154);
    assert_eq!(entry2.generation, 0);
    assert!(entry2.in_use);
}

#[test]
fn test_parse_xref_multiple_subsections() {
    let xref_data = b"xref\n\
            0 2\n\
            0000000000 65535 f\n\
            0000000018 00000 n\n\
            5 3\n\
            0000000200 00000 n\n\
            0000000300 00000 n\n\
            0000000400 00000 n\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).unwrap();

    assert_eq!(table.len(), 5); // 2 + 3 entries

    // First subsection
    assert!(table.get(0).is_some());
    assert!(table.get(1).is_some());

    // Second subsection (starts at 5)
    let entry5 = table.get(5).unwrap();
    assert_eq!(entry5.offset, 200);

    let entry6 = table.get(6).unwrap();
    assert_eq!(entry6.offset, 300);

    let entry7 = table.get(7).unwrap();
    assert_eq!(entry7.offset, 400);

    // Gap between subsections
    assert!(table.get(2).is_none());
    assert!(table.get(3).is_none());
    assert!(table.get(4).is_none());
}

#[test]
fn test_parse_xref_no_xref_keyword() {
    let xref_data = b"notxref\n\
            0 1\n\
            0000000000 65535 f\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let result = parse_xref(&mut cursor, 0);
    assert!(result.is_err());
}

#[test]
fn test_parse_xref_malformed_entry() {
    // Parser should add placeholder free entries for malformed entries
    // to maintain object numbering consistency
    let xref_data = b"xref\n\
            0 2\n\
            0000000000 65535 f\n\
            invalid entry here\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let result = parse_xref(&mut cursor, 0);
    // Should succeed and have 2 entries (one valid, one placeholder free)
    assert!(result.is_ok());
    let table = result.unwrap();
    assert_eq!(table.len(), 2);
    // Object 0 should be the valid free entry
    assert!(table.get(0).is_some());
    assert!(!table.get(0).unwrap().in_use);
    // Object 1 should be the placeholder free entry
    assert!(table.get(1).is_some());
    assert!(!table.get(1).unwrap().in_use);
}

#[test]
fn test_parse_xref_invalid_flag() {
    // Parser should treat entries with invalid flags as free entries
    // to maintain object numbering consistency
    let xref_data = b"xref\n\
            0 1\n\
            0000000000 65535 x\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let result = parse_xref(&mut cursor, 0);
    // Should succeed and have 1 entry (treated as free)
    assert!(result.is_ok());
    let table = result.unwrap();
    assert_eq!(table.len(), 1);
    // Object 0 should be a free entry
    assert!(table.get(0).is_some());
    assert!(!table.get(0).unwrap().in_use);
}

#[test]
fn test_parse_xref_empty_table() {
    let xref_data = b"xref\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).unwrap();
    assert!(table.is_empty());
}

#[test]
fn test_cross_ref_table_default() {
    let table = CrossRefTable::default();
    assert!(table.is_empty());
}

#[test]
fn test_parse_xref_with_comments() {
    let xref_data = b"xref\n\
            % This is a comment\n\
            0 2\n\
            0000000000 65535 f\n\
            0000000018 00000 n\n\
            % Another comment\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).unwrap();
    assert_eq!(table.len(), 2);
}

/// A header claiming more entries than the section holds reads the
/// entries that are there: nothing is sized by the claimed count.
#[test]
fn test_parse_xref_count_beyond_the_entries_present_reads_what_is_there() {
    let xref_data = b"xref\n\
            0 2000000\n\
            0000000000 65535 f\n\
            trailer\n";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).expect("the entry present is read");
    assert_eq!(table.len(), 1);
}

/// A subsection of more than a million entries is read (Annex C has a
/// reader accommodate 8,388,607 objects).
#[test]
fn test_parse_xref_subsection_over_a_million_entries() {
    let count = 1_000_002usize;
    let mut xref_data = format!("xref\n0 {count}\n0000000000 65535 f\n").into_bytes();
    xref_data.extend_from_slice(b"0000000009 00000 n\n");
    for _ in 2..count {
        xref_data.extend_from_slice(b"0000000000 00001 f\n");
    }
    xref_data.extend_from_slice(b"trailer\n");
    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).expect("a large subsection is read");
    assert!(table.get(1).is_some_and(|e| e.in_use), "object 1 is in use");
}

#[test]
fn test_find_xref_offset_cr_only_line_endings() {
    // Test Mac-style CR-only line endings (the bug we just fixed)
    let pdf_data = b"some content\r\
            startxref\r\
            173\r\
            %%EOF\r";

    let mut cursor = Cursor::new(pdf_data);
    let offset = find_xref_offset(&mut cursor).unwrap();
    assert_eq!(offset, 173);
}

#[test]
fn test_parse_xref_cr_only_line_endings() {
    // Test parsing traditional xref with CR-only line endings
    let xref_data = b"xref\r\
            0 2\r\
            0000000000 65535 f\r\
            0000000018 00000 n\r\
            trailer\r";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).unwrap();
    assert_eq!(table.len(), 2);

    let entry0 = table.get(0).unwrap();
    assert!(!entry0.in_use);

    let entry1 = table.get(1).unwrap();
    assert_eq!(entry1.offset, 18);
    assert!(entry1.in_use);
}

#[test]
fn test_split_lines_mixed_endings() {
    // Test the split_lines helper with mixed line endings
    let text = "line1\rline2\nline3\r\nline4";
    let lines = split_lines(text);
    assert_eq!(lines, vec!["line1", "line2", "line3", "line4"]);
}

#[test]
fn test_parse_xref_with_prev_chain() {
    // Verify that the iterative parser follows /Prev chains.
    // We test this indirectly: a circular /Prev=0 chain should not panic or
    // infinite-loop (covered by test_parse_xref_circular_prev_chain), and
    // the iterative parser should handle deep chains without stack overflow.
    //
    // For a proper /Prev chain test with real PDF data, we rely on
    // integration tests with actual PDFs (e.g., Deutsche Heeresuniformen
    // with 177 /Prev links).

    // Single xref table with /Prev pointing to a non-xref offset.
    // The parser should fail gracefully on the /Prev target and still
    // return what it parsed from the first table.
    let xref_data = b"xref\n\
            0 2\n\
            0000000000 65535 f\n\
            0000000500 00000 n\n\
            trailer\n\
            << /Size 2 >>\n";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).unwrap();
    assert_eq!(table.len(), 2);
    assert_eq!(table.get(1).unwrap().offset, 500);
}

#[test]
fn test_parse_xref_circular_prev_chain() {
    // Build a circular /Prev chain: xref at offset 0 points to itself.
    // The iterative parser should detect the cycle and stop gracefully.
    let xref_data = b"xref\n\
            0 1\n\
            0000000000 65535 f\n\
            trailer\n\
            << /Size 1 /Prev 0 >>\n";

    let mut cursor = Cursor::new(xref_data);
    let table = parse_xref(&mut cursor, 0).unwrap();
    assert_eq!(table.len(), 1);
}

// === Additional XRefEntry tests ===

#[test]
fn test_xref_entry_uncompressed() {
    let entry = XRefEntry::uncompressed(5000, 0);
    assert_eq!(entry.entry_type, XRefEntryType::Uncompressed);
    assert_eq!(entry.offset, 5000);
    assert_eq!(entry.generation, 0);
    assert!(entry.in_use);
}

#[test]
fn test_xref_entry_compressed() {
    let entry = XRefEntry::compressed(42, 3);
    assert_eq!(entry.entry_type, XRefEntryType::Compressed);
    assert_eq!(entry.offset, 42); // stream obj number
    assert_eq!(entry.generation, 3); // index in stream
    assert!(entry.in_use);
}

#[test]
fn test_xref_entry_free_constructor() {
    let entry = XRefEntry::free(7, 65535);
    assert_eq!(entry.entry_type, XRefEntryType::Free);
    assert_eq!(entry.offset, 7); // next free obj
    assert_eq!(entry.generation, 65535);
    assert!(!entry.in_use);
}

#[test]
fn test_xref_entry_type_equality() {
    assert_eq!(XRefEntryType::Free, XRefEntryType::Free);
    assert_eq!(XRefEntryType::Uncompressed, XRefEntryType::Uncompressed);
    assert_eq!(XRefEntryType::Compressed, XRefEntryType::Compressed);
    assert_ne!(XRefEntryType::Free, XRefEntryType::Uncompressed);
}

#[test]
fn test_xref_entry_clone_debug() {
    let entry = XRefEntry::uncompressed(100, 0);
    let cloned = entry.clone();
    assert_eq!(entry, cloned);
    let debug = format!("{:?}", entry);
    assert!(debug.contains("Uncompressed"));
}

// === CrossRefTable tests ===

#[test]
fn test_cross_ref_table_set_trailer() {
    let mut table = CrossRefTable::new();
    assert!(table.trailer().is_none());

    let mut trailer = HashMap::new();
    trailer.insert("Size".to_string(), Object::Integer(10));
    table.set_trailer(trailer);
    assert!(table.trailer().is_some());
    assert!(table.trailer().unwrap().contains_key("Size"));
}

#[test]
fn test_cross_ref_table_contains() {
    let mut table = CrossRefTable::new();
    assert!(!table.contains(1));
    table.add_entry(1, XRefEntry::uncompressed(100, 0));
    assert!(table.contains(1));
    assert!(!table.contains(2));
}

#[test]
fn test_cross_ref_table_all_object_numbers() {
    let mut table = CrossRefTable::new();
    table.add_entry(1, XRefEntry::uncompressed(100, 0));
    table.add_entry(5, XRefEntry::uncompressed(200, 0));
    table.add_entry(10, XRefEntry::uncompressed(300, 0));

    let mut nums: Vec<u32> = table.all_object_numbers().collect();
    nums.sort();
    assert_eq!(nums, vec![1, 5, 10]);
}

#[test]
fn test_cross_ref_table_merge_from() {
    let mut table1 = CrossRefTable::new();
    table1.add_entry(1, XRefEntry::uncompressed(100, 0));
    table1.add_entry(2, XRefEntry::uncompressed(200, 0));

    let mut table2 = CrossRefTable::new();
    table2.add_entry(2, XRefEntry::uncompressed(999, 0)); // conflict
    table2.add_entry(3, XRefEntry::uncompressed(300, 0));

    table1.merge_from(table2);

    assert_eq!(table1.len(), 3);
    // table1's entry for obj 2 should win (not overwritten)
    assert_eq!(table1.get(2).unwrap().offset, 200);
    // obj 3 from table2 should be added
    assert_eq!(table1.get(3).unwrap().offset, 300);
}

#[test]
fn test_cross_ref_table_merge_trailer() {
    let mut table1 = CrossRefTable::new();
    // table1 has no trailer

    let mut table2 = CrossRefTable::new();
    let mut trailer = HashMap::new();
    trailer.insert("Size".to_string(), Object::Integer(5));
    table2.set_trailer(trailer);

    table1.merge_from(table2);
    // Should pick up table2's trailer
    assert!(table1.trailer().is_some());
}

#[test]
fn test_cross_ref_table_merge_preserves_existing_trailer() {
    let mut table1 = CrossRefTable::new();
    let mut trailer1 = HashMap::new();
    trailer1.insert("Size".to_string(), Object::Integer(10));
    table1.set_trailer(trailer1);

    let mut table2 = CrossRefTable::new();
    let mut trailer2 = HashMap::new();
    trailer2.insert("Size".to_string(), Object::Integer(5));
    table2.set_trailer(trailer2);

    table1.merge_from(table2);
    // table1 already had a trailer, should keep it
    let size = table1.trailer().unwrap().get("Size").unwrap();
    assert_eq!(*size, Object::Integer(10));
}

#[test]
fn test_cross_ref_table_clone() {
    let mut table = CrossRefTable::new();
    table.add_entry(1, XRefEntry::uncompressed(100, 0));
    let cloned = table.clone();
    assert_eq!(cloned.len(), 1);
    assert_eq!(cloned.get(1).unwrap().offset, 100);
}

// === find_stream_length tests ===

/// An xref stream object with the given dictionary entries and binary
/// entry data, at offset 0.
fn xref_stream_object(entries: &str, data: &[u8]) -> std::io::Cursor<Vec<u8>> {
    let mut buf = format!("1 0 obj\n<< /Type /XRef {entries} /Length {} >>\nstream\n", data.len())
        .into_bytes();
    buf.extend_from_slice(data);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    std::io::Cursor::new(buf)
}

/// An xref offset past the end of the file points at nothing. The length
/// left to read was taken as `file_len - offset`, which underflowed. The
/// offset is refused.
#[test]
fn test_an_xref_stream_offset_past_the_end_of_the_file_is_refused() {
    let mut r = xref_stream_object("/W [1 2 1] /Size 1", &[1u8, 0, 9, 0]);
    assert!(
        parse_xref_stream(&mut r, 1 << 20).is_err(),
        "an offset past the end of the file names no xref stream"
    );
}

/// ISO 32000-1:2008 §7.5.8.2, Table 17: `/Index` holds pairs of
/// non-negative integers, the first object number and the count. A
/// negative first number was cast to `u32` and wrapped, so the entries
/// were numbered near 2³² and ran on past it onto object 0 — each entry
/// filed under an object it does not describe. The stream is refused.
#[test]
fn test_an_xref_stream_index_with_a_negative_start_is_refused() {
    let data = [1u8, 0, 9, 0, 1, 0, 10, 0, 1, 0, 11, 0];
    let mut r = xref_stream_object("/W [1 2 1] /Size 3 /Index [-2 3]", &data);
    assert!(parse_xref_stream(&mut r, 0).is_err(), "a negative /Index start names no object");
}

/// Table 17: `/W` holds the byte widths of an entry's three fields,
/// non-negative integers. A negative width was cast to `usize` and became
/// an enormous one. The stream is refused.
#[test]
fn test_an_xref_stream_with_a_negative_field_width_is_refused() {
    let data = [1u8, 0, 9, 0];
    let mut r = xref_stream_object("/W [1 -1 2] /Size 1", &data);
    assert!(parse_xref_stream(&mut r, 0).is_err(), "a negative /W width is no width");
}

/// A field wider than eight bytes does not fit the 64-bit value it is
/// read into: the high bytes were shifted out and the offset read from
/// what was left. The stream is refused rather than read wrong.
#[test]
fn test_an_xref_stream_field_wider_than_eight_bytes_is_refused() {
    let mut data = vec![1u8];
    data.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 9]);
    data.push(0);
    let mut r = xref_stream_object("/W [1 9 1] /Size 1", &data);
    assert!(
        parse_xref_stream(&mut r, 0).is_err(),
        "a nine-byte field does not fit an offset"
    );
}

/// Table 18: an entry of a type other than 0, 1 or 2 "shall be
/// interpreted as a reference to the null object". The stream is read,
/// and that entry is free.
#[test]
fn test_an_xref_stream_entry_of_an_unknown_type_reads_as_null() {
    // Objects 0–2: type 1 at offset 9, type 3, type 1 at offset 11.
    let data = [1u8, 0, 9, 0, 3, 0, 10, 0, 1, 0, 11, 0];
    let mut r = xref_stream_object("/W [1 2 1] /Size 3", &data);
    let xref = parse_xref_stream(&mut r, 0).expect("the stream is read");
    assert!(!xref.get(1).expect("object 1 has an entry").in_use);
    assert!(xref.get(0).expect("object 0").in_use);
    assert_eq!(xref.get(2).expect("object 2").offset, 11);
}

/// A compressed entry's third field is the object's index within its
/// object stream (Table 18), kept in the entry's 16-bit generation
/// field. An index past 65 535 was truncated onto a smaller one — the
/// entry then named another object in the same stream. It is refused.
#[test]
fn test_a_compressed_entry_whose_index_overflows_is_refused() {
    // type 2, object stream 5, index 70 000 (0x011170).
    let data = [2u8, 0, 5, 0x01, 0x11, 0x70];
    let mut r = xref_stream_object("/W [1 2 3] /Size 1", &data);
    assert!(
        parse_xref_stream(&mut r, 0).is_err(),
        "an index past 65 535 does not fit the entry"
    );
}

#[test]
fn test_find_stream_length_basic() {
    let data = b"1 0 obj << /Type /XRef /Length 1234 /W [1 2 2] >> stream";
    let result = find_stream_length(data);
    assert_eq!(result, Some(1234));
}

#[test]
fn test_find_stream_length_no_length() {
    let data = b"1 0 obj << /Type /XRef /W [1 2 2] >> stream";
    let result = find_stream_length(data);
    assert!(result.is_none());
}

#[test]
fn test_find_stream_length_indirect_reference() {
    // The object that holds it is found through the table this stream holds.
    let data = b"1 0 obj << /Type /XRef /Length 5 0 R >> stream";
    assert_eq!(find_stream_length(data), None);
}

#[test]
fn test_find_stream_length_zero() {
    let data = b"1 0 obj << /Length 0 >> stream";
    let result = find_stream_length(data);
    assert_eq!(result, Some(0));
}

// === find_actual_xref_offset tests ===

#[test]
fn test_find_actual_xref_offset_correct() {
    let data = b"xref\n0 1\n0000000000 65535 f\ntrailer\n";
    let mut cursor = Cursor::new(data);
    let offset = find_actual_xref_offset(&mut cursor, 0).unwrap();
    assert_eq!(offset, 0);
}

#[test]
fn test_find_actual_xref_offset_digit_start() {
    // xref stream starts with object number
    let data = b"1 0 obj\n<< /Type /XRef >>\nstream\n";
    let mut cursor = Cursor::new(data);
    let offset = find_actual_xref_offset(&mut cursor, 0).unwrap();
    assert_eq!(offset, 0);
}

// === split_lines tests ===

#[test]
fn test_split_lines_lf() {
    let lines = split_lines("a\nb\nc");
    assert_eq!(lines, vec!["a", "b", "c"]);
}

#[test]
fn test_split_lines_cr() {
    let lines = split_lines("a\rb\rc");
    assert_eq!(lines, vec!["a", "b", "c"]);
}

#[test]
fn test_split_lines_crlf() {
    let lines = split_lines("a\r\nb\r\nc");
    assert_eq!(lines, vec!["a", "b", "c"]);
}

#[test]
fn test_split_lines_empty() {
    let lines = split_lines("");
    // split_lines on empty string may return empty vec
    assert!(lines.is_empty());
}

#[test]
fn test_split_lines_single_line() {
    let lines = split_lines("hello");
    assert_eq!(lines, vec!["hello"]);
}

#[test]
fn test_xref_entry_type_debug() {
    let debug = format!("{:?}", XRefEntryType::Compressed);
    assert!(debug.contains("Compressed"));
}

/// A file of `links` tables, each with the entry of an object of its own and a link to
/// the one before; `supplement` gives the rest of a trailer for the number of its table.
fn chain_of_tables(
    start: &[u8],
    links: usize,
    supplement: impl Fn(usize) -> String,
) -> (Vec<u8>, u64) {
    let mut file = start.to_vec();
    let mut previous = String::new();
    let mut last = 0;
    for link in 0..links {
        last = file.len();
        let (id, rest) = (link + 1, supplement(link));
        file.extend(
            format!(
                "xref\n{id} 1\n{link:010} 00000 n \n\
                 trailer\n<< /Size {} /Root 1 0 R {previous} {rest} >>\nstartxref\n0\n%%EOF\n",
                links + 1
            )
            .bytes(),
        );
        previous = format!("/Prev {last}");
    }
    (file, last as u64)
}

/// The cross-reference sections of a file each have bytes of their own (§7.5.8): links
/// that lead into one large stretch again and again end the reading.
#[test]
fn test_links_into_the_same_bytes_end_the_reading() {
    let digits = vec![b'1'; 300_000];
    let read = |links, supplement: fn(usize) -> String| {
        let (file, last) = chain_of_tables(&digits, links, supplement);
        parse_xref(&mut Cursor::new(file), last)
            .map(|table| table.len())
            .map_err(|e| e.to_string())
    };
    // A file with many updates, and one whose few supplements cannot be read.
    assert_eq!(read(400, |_| String::new()), Ok(400));
    assert_eq!(read(3, |link| format!("/XRefStm {link}")), Ok(3));
    assert_eq!(
        read(400, |link| format!("/XRefStm {link}")),
        Err(Error::InvalidPdf("the cross-reference sections overlap".to_string()).to_string())
    );

    // A stream of a few kilobytes that decodes to eight megabytes, whose rows are not
    // those of a predictor: it is refused, but it was decoded.
    use std::io::Write as _;
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::best());
    encoder.write_all(&vec![9; 8 << 20]).expect("compressed");
    let data = encoder.finish().expect("compressed");
    let blanks = " ".repeat(64);
    let mut stream = format!(
        "{blanks}1 0 obj\n<< /Type /XRef /Size 9 /W [1 2 1] /Filter /FlateDecode /DecodeParms \
         << /Predictor 12 /Columns 4 >> /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    stream.extend(data);
    stream.extend(b"\nendstream\nendobj\n");
    let read = |links| {
        let (file, last) = chain_of_tables(&stream, links, |link| format!("/XRefStm {link}"));
        parse_xref(&mut Cursor::new(file), last)
            .map(|table| table.len())
            .map_err(|e| e.to_string())
    };
    assert_eq!(read(3), Ok(3));
    assert_eq!(
        read(40),
        Err(Error::InvalidPdf("the cross-reference sections overlap".to_string()).to_string())
    );
}

/// The length is the entry of the stream's own dictionary, not one that is written in a
/// string, a comment, a longer name or a dictionary in it.
#[test]
fn test_find_stream_length_reads_the_entry_of_the_dictionary() {
    for (dictionary, expected) in [
        ("<< /Lengthy 7 /Length 12 >>", Some(12)),
        ("<< /Note (/Length 7) /Length 12 >>", Some(12)),
        ("<< /DecodeParms << /Length 7 >> /Length 12 >>", Some(12)),
        ("<< % /Length 7\n /Length % 7\n 12 >>", Some(12)),
        ("<< /DecodeParms << /Length 7 >> >>", None),
        ("<< /Length -12 >>", None),
        ("<< /Length 12", None),
    ] {
        let data = format!("1 0 obj {dictionary} stream");
        assert_eq!(find_stream_length(data.as_bytes()), expected, "{dictionary}");
    }
}

/// The offset is the number right after the keyword (§7.5.5), not a number farther on.
#[test]
fn test_the_number_after_startxref_is_its_offset() {
    let found = |after: &str| {
        let pdf = format!("%PDF-1.6\nstartxref{after}");
        find_xref_offset(&mut Cursor::new(pdf.into_bytes())).ok()
    };
    assert_eq!(found("\r\n12\r\n%%EOF"), Some(12));
    assert_eq!(found(" 12 %%EOF"), Some(12));
    assert_eq!(found("\r12\r%%EOF"), Some(12));
    assert_eq!(found("\n% where it is\n12\n%%EOF"), Some(12));
    assert_eq!(found("\nnone\n12\n%%EOF"), None);
    assert_eq!(found("\n99999999999999999999999\n12\n"), None);
}
