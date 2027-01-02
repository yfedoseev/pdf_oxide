use crate::document::PdfDocument;
use crate::object::ObjectRef;
use crate::signatures::pades::{append_dss, RevocationMaterial};
use crate::signatures::{
    sign_pdf_bytes, sign_pdf_bytes_pades, PadesLevel, SignOptions, SigningCredentials,
};

const HEADER: &str = "%PDF-1.7\n";

fn credentials() -> SigningCredentials {
    let cert = include_str!("../../../tests/fixtures/test_signing_cert.pem");
    let key = include_str!("../../../tests/fixtures/test_signing_key.pem");
    SigningCredentials::from_pem(cert, key).expect("the test key pair")
}

/// An object with nothing or a comment in it, as some editors leave where they deleted one,
/// has no end to look for in the rest of the file.
#[test]
fn test_a_file_of_many_empty_objects_is_signed() {
    for nothing in ["", "% (deleted"] {
        let mut objects = page_objects();
        let used = objects.len();
        objects.extend(vec![nothing.to_string(); 400]);
        objects.push(content(&"x".repeat(1 << 20)));
        let size = objects.len() + 1;
        let pdf = file("", &objects, size, &[], "");
        assert!(pdf.len() * (size - used) > 16 * pdf.len() + (256 << 20));
        assert_eq!(text_of(&sign(&pdf).expect("signed")), "Pay 100", "{nothing}");
    }
}

/// The four objects of a page that shows "Pay 100", object 4 its content.
fn page_objects() -> Vec<String> {
    vec![
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         >> >> >> >>"
            .into(),
        content("Pay 100"),
    ]
}

fn content(text: &str) -> String {
    let data = format!("BT /F1 24 Tf 72 700 Td ({text}) Tj ET");
    format!("<< /Length {} >>\nstream\n{data}\nendstream", data.len())
}

/// A file of `objects`, numbered from 1, whose table also has `extra`
/// entries (number, offset from the end of the file without `tail`), then
/// `tail` after its end-of-file marker. Offsets count from the header, which
/// `prefix` precedes.
fn file(
    prefix: &str,
    objects: &[String],
    size: usize,
    extra: &[(u32, usize)],
    tail: &str,
) -> Vec<u8> {
    let mut body = String::from(HEADER);
    let mut entries = String::new();
    for (i, object) in objects.iter().enumerate() {
        entries.push_str(&format!("{} 1\n{:010} 00000 n \n", i + 1, body.len()));
        body.push_str(&format!("{} 0 obj\n{object}\nendobj\n", i + 1));
    }
    let xref = body.len();
    let extra_len = extra
        .iter()
        .map(|(id, _)| format!("{id} 1\n").len() + 20)
        .sum::<usize>();
    let trailer = format!(
        "trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
        prefix.len() + xref
    );
    let end = xref + "xref\n".len() + entries.len() + extra_len + trailer.len();
    for (id, past_end) in extra {
        entries.push_str(&format!("{id} 1\n{:010} 00000 n \n", end + past_end));
    }
    format!("{prefix}{body}xref\n{entries}{trailer}{tail}").into_bytes()
}

fn sign(pdf: &[u8]) -> crate::error::Result<Vec<u8>> {
    sign_pdf_bytes(pdf, &credentials(), SignOptions::default())
}

fn refusal(result: crate::error::Result<Vec<u8>>) -> String {
    match result {
        Ok(_) => "no refusal".to_string(),
        Err(e) => e.to_string(),
    }
}

fn text_of(pdf: &[u8]) -> String {
    let doc = PdfDocument::from_bytes(pdf.to_vec()).expect("the file opens");
    doc.extract_text(0)
        .expect("the page reads")
        .trim()
        .to_string()
}

fn one_certificate() -> RevocationMaterial {
    RevocationMaterial {
        certificates: vec![b"CERTIFICATE".to_vec()],
        ..RevocationMaterial::default()
    }
}

fn with_store(pdf: &[u8]) -> crate::error::Result<Vec<u8>> {
    let doc = PdfDocument::from_bytes(pdf.to_vec())?;
    append_dss(pdf, &doc, &one_certificate(), &[])
}

#[test]
fn test_an_ordinary_file_is_signed_and_reads_as_before() {
    let pdf = file("", &page_objects(), 5, &[], "");
    let signed = sign(&pdf).expect("signed");
    assert_eq!(signed[..pdf.len()], pdf[..]);
    assert_eq!(text_of(&signed), "Pay 100");
    let stored = with_store(&signed).expect("a store is appended");
    assert_eq!(stored[..signed.len()], signed[..]);
    assert_eq!(text_of(&stored), "Pay 100");
}

/// §7.3.4.3: a hexadecimal string runs to its `>`; left open at the end of
/// the file it would run on into the signature's unsigned `/Contents`.
#[test]
fn test_an_object_open_at_the_end_of_the_file_does_not_take_in_the_signature() {
    for open in [
        "5 0 obj\n<41",
        "5 0 obj\n<41\n",
        "5 0 obj\n[ 1 2",
        "5 0 obj\n<< /A 1",
        "5 0 obj\n<< /Length 9 >>\nstream\n",
    ] {
        let pdf = file("", &page_objects(), 6, &[(5, 0)], open);
        assert_eq!(text_of(&pdf), "Pay 100", "{open}");
        let expected =
            "Invalid PDF: object 5 has no end in the file, and would run on into the update";
        assert_eq!(refusal(sign(&pdf)), expected, "{open}");
        assert_eq!(refusal(with_store(&pdf)), expected, "{open}");
    }
}

/// An `endobj` inside an open string does not end it, whichever object of the
/// file the string is in.
#[test]
fn test_a_string_open_to_the_end_of_the_file_is_refused() {
    let expected = "Invalid PDF: object 5 has no end in the file, and would run on into the update";
    for open in ["5 0 obj <41 endobj", "5 0 obj (41 endobj"] {
        let pdf = file("", &page_objects(), 6, &[(5, 0)], open);
        assert_eq!(text_of(&pdf), "Pay 100", "{open}");
        assert_eq!(refusal(sign(&pdf)), expected, "{open}");
        assert_eq!(refusal(with_store(&pdf)), expected, "{open}");
    }
    let mut objects = page_objects();
    objects.extend(["(41".to_string(), "42".to_string()]);
    let pdf = file("", &objects, 7, &[], "");
    assert_eq!(text_of(&pdf), "Pay 100");
    assert_eq!(refusal(sign(&pdf)), expected);
}

/// An object that runs on is found whichever way the reader finds it: the
/// words of its header any white space apart (§7.2.2), no entry of the table
/// for it, or an entry that leads elsewhere.
#[test]
fn test_an_object_without_an_end_is_found_by_its_header() {
    let expected = "Invalid PDF: object 5 has no end in the file, and would run on into the update";
    let long = "<< /Length 5000 >>\nstream\n41\nendstream\nendobj\n";
    for open in ["(41 endobj", long] {
        for header in ["5  0 obj ", "5\n0\tobj\n"] {
            let tail = format!("{header}{open}");
            let listed = file("", &page_objects(), 6, &[(5, 0)], &tail);
            assert_eq!(refusal(sign(&listed)), expected, "{tail:?}");
            assert_eq!(refusal(with_store(&listed)), expected, "{tail:?}");
        }
        let tail = format!("5 0 obj {open}");
        let mut objects = page_objects();
        objects[0] = "<< /Type /Catalog /Pages 2 0 R /A 5 0 R >>".into();
        let unlisted = file("", &objects, 6, &[], &tail);
        let elsewhere = file("", &objects, 6, &[(5, 4)], &tail);
        for pdf in [unlisted, elsewhere] {
            assert_eq!(text_of(&pdf), "Pay 100");
            assert_eq!(refusal(sign(&pdf)), expected, "{tail:?}");
            assert_eq!(refusal(with_store(&pdf)), expected, "{tail:?}");
        }
    }
}

/// An object that neither the table nor another object leads to keeps its
/// number: a reader that scans the file finds it.
#[test]
fn test_an_update_takes_no_number_of_an_object_nothing_leads_to() {
    let pdf = file("", &page_objects(), 5, &[], "6 0 obj\n(41)\nendobj\n");
    for updated in [
        sign(&pdf).expect("signed"),
        with_store(&pdf).expect("stored"),
    ] {
        assert_eq!(text_of(&updated), "Pay 100");
        let after = PdfDocument::from_bytes(updated).unwrap();
        assert!(!after.xref_table().contains(6));
        assert_eq!(size_of(&after), Some(8));
    }
}

/// §7.5.4: an entry's offset is where its object begins; one at or past the
/// end of the file would name whatever the update puts there.
#[test]
fn test_an_entry_past_the_end_of_the_file_does_not_name_a_part_of_the_update() {
    for past_end in [0, 400] {
        let pdf = file("", &page_objects(), 6, &[(5, past_end)], "");
        let expected = "Invalid PDF: the cross-reference table places object 5 past the end of \
                        the file, where the update would be read as that object";
        assert_eq!(refusal(sign(&pdf)), expected, "{past_end}");
        assert_eq!(refusal(with_store(&pdf)), expected, "{past_end}");
    }
}

/// §7.3.10: a reference to an undefined object is a reference to null, and
/// stays one; an object the `/Size` leaves out is not replaced either.
#[test]
fn test_an_update_takes_no_number_the_document_defines_or_refers_to() {
    let mut dangling = page_objects();
    dangling[0] = "<< /Type /Catalog /Pages 2 0 R /A 5 0 R /B 6 0 R /C 9 0 R >>".into();
    let mut beyond_size = page_objects();
    beyond_size.extend((5..=9).map(|n| format!("({n})")));
    for (objects, size) in [(dangling, 9), (beyond_size, 12)] {
        let pdf = file("", &objects, 5, &[], "");
        let before = PdfDocument::from_bytes(pdf.clone()).unwrap();
        for updated in [
            sign(&pdf).expect("signed"),
            with_store(&pdf).expect("stored"),
        ] {
            let after = PdfDocument::from_bytes(updated).unwrap();
            for id in [5, 6, 9] {
                let r = ObjectRef::new(id, 0);
                assert_eq!(after.load_object(r).unwrap(), before.load_object(r).unwrap(), "{r:?}");
            }
            assert_eq!(size_of(&after), Some(size));
        }
    }
}

fn size_of(doc: &PdfDocument) -> Option<i64> {
    doc.trailer().as_dict().unwrap()["Size"].as_integer()
}

/// An object the table leaves out is found by its header, and what it refers
/// to, listed or not, is in use as well.
#[test]
fn test_an_update_takes_no_number_of_an_object_the_table_leaves_out() {
    for undefined in ["", "/A 5 0 R /B 6 0 R"] {
        let mut listed = page_objects();
        listed[1] = "<< /Type /Pages /Kids [7 0 R] /Count 1 >>".into();
        let page = listed[2].replace("/Contents 4 0 R", &format!("/Contents 8 0 R {undefined}"));
        listed[2] = "null".into();
        listed[3] = "null".into();
        let unlisted =
            format!("7 0 obj\n{page}\nendobj\n8 0 obj\n{}\nendobj\n", content("Pay 100"));
        let pdf = [HEADER.as_bytes(), unlisted.as_bytes()].concat();
        let rest = file("", &listed, 5, &[], "");
        // The table's offsets and its own place move by what was put in.
        let pdf = [pdf, rest[HEADER.len()..].to_vec()].concat();
        let pdf = with_offsets_moved(&pdf, unlisted.len());
        assert_eq!(text_of(&pdf), "Pay 100");
        for updated in [
            sign(&pdf).expect("signed"),
            with_store(&pdf).expect("stored"),
        ] {
            assert_eq!(text_of(&updated), "Pay 100");
            let after = PdfDocument::from_bytes(updated).unwrap();
            let first = if undefined.is_empty() { 7 } else { 11 };
            assert_eq!(size_of(&after), Some(first), "{undefined}");
        }
    }
}

/// `pdf`, a file of [`file`], with each offset in it `by` greater.
fn with_offsets_moved(pdf: &[u8], by: usize) -> Vec<u8> {
    let text = String::from_utf8(pdf.to_vec()).unwrap();
    let (body, tail) = text.split_at(text.find("\nxref\n").unwrap());
    let moved: Vec<String> = tail
        .split('\n')
        .map(|line| match line.strip_suffix(" 00000 n ") {
            Some(offset) => format!("{:010} 00000 n ", offset.parse::<usize>().unwrap() + by),
            None if !line.is_empty() && line.bytes().all(|b| b.is_ascii_digit()) => {
                (line.parse::<usize>().unwrap() + by).to_string()
            },
            None => line.to_string(),
        })
        .collect();
    format!("{body}{}", moved.join("\n")).into_bytes()
}

/// Annex C.2: a number past 8 388 607 is damage, and none to go on from.
#[test]
fn test_a_number_past_the_limit_is_not_gone_on_from() {
    let high_size = file("", &page_objects(), 4_294_967_295, &[], "");
    let mut objects = page_objects();
    objects[0] = "<< /Type /Catalog /Pages 2 0 R /A 99999999 0 R >>".into();
    let high_reference = file("", &objects, 5, &[], "");
    for pdf in [high_size, high_reference] {
        for updated in [
            sign(&pdf).expect("signed"),
            with_store(&pdf).expect("stored"),
        ] {
            assert_eq!(text_of(&updated), "Pay 100");
            assert_eq!(size_of(&PdfDocument::from_bytes(updated).unwrap()), Some(7));
        }
    }
}

/// §7.3.8.2: `/Length` is the number of bytes of the stream's data. One that
/// goes past the end of the file would cover a part of the update.
#[test]
fn test_a_length_past_the_end_of_the_file_is_refused() {
    let data = "BT /F1 24 Tf 72 700 Td (Pay 100) Tj ET";
    let mut direct = page_objects();
    direct[3] = format!("<< /Length 5000 >>\nstream\n{data}\nendstream");
    let mut by_reference = page_objects();
    by_reference[3] = format!("<< /Length 5 0 R >>\nstream\n{data}\nendstream");
    by_reference.push("5000".into());
    for objects in [direct, by_reference] {
        let pdf = file("", &objects, objects.len() + 1, &[], "");
        assert_eq!(text_of(&pdf), "Pay 100");
        let expected =
            "Invalid PDF: object 4 has no end in the file, and would run on into the update";
        assert_eq!(refusal(sign(&pdf)), expected);
        assert_eq!(refusal(with_store(&pdf)), expected);
    }
    // One that is only wrong, and ends inside the file, is no reason.
    let mut wrong = page_objects();
    wrong[3] = format!("<< /Length 60 >>\nstream\n{data}\nendstream");
    assert_eq!(text_of(&sign(&file("", &wrong, 5, &[], "")).expect("signed")), "Pay 100");
}

/// §7.5.4: an entry is exactly 20 bytes long; §7.5.5: `%%EOF` has the last
/// line for itself.
#[test]
fn test_an_update_is_laid_out_as_a_table_and_lines_of_its_own() {
    let mut pdf = file("", &page_objects(), 5, &[], "");
    pdf.pop();
    for updated in [
        sign(&pdf).expect("signed"),
        with_store(&pdf).expect("stored"),
    ] {
        assert_eq!(updated[pdf.len()..][..9], *b"\n5 0 obj\n");
        let text = String::from_utf8_lossy(&updated[pdf.len()..]).into_owned();
        let table = &text[text.find("\nxref\n").unwrap() + 6..text.find("trailer\n").unwrap()];
        let mut rest = table;
        while !rest.is_empty() {
            let (head, rows) = rest.split_once('\n').unwrap();
            let count: usize = head.split_once(' ').unwrap().1.parse().unwrap();
            for row in rows.as_bytes()[..20 * count].chunks(20) {
                assert_eq!(row[10..], *b" 00000 n \n");
            }
            rest = &rows[20 * count..];
        }
    }
}

/// A signed file is signed again, and the first signature still holds for the
/// bytes it covers.
#[test]
fn test_a_signed_file_is_signed_again() {
    let once = sign(&file("", &page_objects(), 5, &[], "")).expect("signed");
    let twice = sign(&once).expect("signed again");
    assert_eq!(twice[..once.len()], once[..]);
    assert_eq!(text_of(&twice), "Pay 100");
    let doc = PdfDocument::from_bytes(twice.clone()).unwrap();
    let signatures = crate::signatures::enumerate_signatures(&doc).expect("listed");
    assert_eq!(signatures.len(), 2);
    for signature in signatures {
        let range: [i64; 4] = signature.byte_range.clone().try_into().unwrap();
        let signed = crate::signatures::ByteRangeCalculator::extract_signed_bytes(&twice, &range);
        let verdict = crate::signatures::verify_signer_detached(
            signature.contents.as_deref().unwrap(),
            &signed.unwrap(),
        );
        assert_eq!(verdict.unwrap(), crate::signatures::SignerVerify::Valid);
    }
}

/// A file with bytes put before it counts its entries and its `startxref`
/// from its header, and so does the update.
#[test]
fn test_the_place_of_the_update_counts_from_where_the_file_counts_it() {
    for before in [20, 200] {
        let pdf = [
            vec![b'#'; before - 1],
            vec![b'\n'],
            file("", &page_objects(), 5, &[], ""),
        ]
        .concat();
        assert_eq!(text_of(&pdf), "Pay 100");
        for updated in [
            sign(&pdf).expect("signed"),
            with_store(&pdf).expect("stored"),
        ] {
            assert_eq!(text_of(&updated), "Pay 100");
            // Without the bytes before it, every offset is a position.
            let alone = &updated[before..];
            let at = super::previous_xref_offset(alone).unwrap() as usize;
            assert_eq!(alone[at..][..5], *b"xref\n");
            let doc = PdfDocument::from_bytes(alone.to_vec()).unwrap();
            assert!(!doc.xref_was_rebuilt());
            assert_eq!(text_of(alone), "Pay 100");
        }
    }
}

/// A file whose entries count from a header that other bytes precede gets
/// entries that count from it as well.
#[test]
fn test_entries_of_the_update_count_from_where_the_entries_of_the_file_count() {
    // A copy of the file with another text and no header or catalog of its
    // own: what an entry counted from the file's first byte would find.
    let mut other = page_objects();
    other[3] = content("Pay 999");
    let prefix = String::from_utf8(file("", &other, 5, &[], ""))
        .unwrap()
        .replace("%PDF-", "%xxx-")
        .replacen("1 0 obj", "       ", 1);
    let pdf = file(&prefix, &page_objects(), 5, &[], "");
    assert_eq!(text_of(&pdf), "Pay 100");
    let level = |level| {
        let stamp = |_: &[u8]| Ok(vec![0x30, 0x03, 0x02, 0x01, 0x2A]);
        sign_pdf_bytes_pades(
            &pdf,
            &credentials(),
            SignOptions::default(),
            level,
            Some(&stamp),
            &one_certificate(),
        )
        .expect("signed")
    };
    for signed in [
        sign(&pdf).expect("signed"),
        level(PadesLevel::BLt),
        level(PadesLevel::BLta),
    ] {
        assert_eq!(text_of(&signed), "Pay 100");
        let doc = PdfDocument::from_bytes(signed).unwrap();
        let signatures = crate::signatures::enumerate_signatures(&doc).expect("listed");
        assert!(!signatures.is_empty());
    }
}

/// A file whose table is damaged is read from a scan of its objects, the
/// last one of a number counting. Its chain, readable once the update makes
/// the file longer, must not bring the first one back.
#[test]
fn test_a_damaged_table_is_not_made_readable_by_the_update() {
    let mut pdf = String::from(HEADER);
    let mut entries = String::from("0 5\n0000000000 65535 f \n");
    let mut objects = page_objects();
    objects[3] = content("Pay 999");
    for (i, object) in objects.iter().enumerate() {
        entries.push_str(&format!("{:010} 00000 n \n", pdf.len()));
        pdf.push_str(&format!("{} 0 obj\n{object}\nendobj\n", i + 1));
    }
    pdf.push_str(&format!("4 0 obj\n{}\nendobj\n", content("Pay 100")));
    let xref = pdf.len();
    pdf.push_str(&format!(
        "xref\n{entries}trailer\n<< /Size 5 /Root 1 0 R /Prev 9000 >>\nstartxref\n{xref}\n%%EOF\n"
    ));
    let pdf = pdf.into_bytes();
    assert_eq!(text_of(&pdf), "Pay 100");
    assert_eq!(text_of(&sign(&pdf).expect("signed")), "Pay 100");
}
