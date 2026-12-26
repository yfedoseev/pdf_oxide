//! The small PDFs the language-binding tests open are built here, so their
//! content is reviewable as code and a committed copy can be checked against
//! its generator.
//!
//! `PDF_OXIDE_REGENERATE_FIXTURES=1 cargo test --features signatures --test
//! test_binding_fixtures_match_their_generators` rewrites them.
//!
//! `tests/fixtures/other_recipient_cert.pem` and `other_recipient_key.pem`
//! are a throwaway self-signed RSA pair (`openssl req -x509 -newkey rsa:2048
//! -nodes`), a certificate the encrypted fixture is not addressed to.

use pdf_oxide::PdfDocument;

const VIEWER_FIXTURE: &str = "tests/fixtures/viewer_settings_open_action.pdf";

fn regenerate() -> bool {
    std::env::var_os("PDF_OXIDE_REGENERATE_FIXTURES").is_some()
}

fn assemble(objects: &[Vec<u8>], trailer_extra: &str) -> Vec<u8> {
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
        format!("trailer\n<< /Size {n} /Root 1 0 R {trailer_extra}>>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

/// One page whose catalog asks for the outline panel, a two-column layout,
/// a hidden toolbar and right-to-left order, and opens at the first page
/// fitted to the window.
fn viewer_fixture() -> Vec<u8> {
    let content = b"BT /F1 18 Tf 72 700 Td (Viewer settings) Tj ET";
    assemble(
        &[
            b"<< /Type /Catalog /Pages 2 0 R /PageMode /UseOutlines \
              /PageLayout /TwoColumnLeft \
              /ViewerPreferences << /HideToolbar true /Direction /R2L >> \
              /OpenAction [3 0 R /Fit] >>"
                .to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ],
        "",
    )
}

#[test]
fn test_the_viewer_settings_fixture_matches_its_generator() {
    let bytes = viewer_fixture();
    if regenerate() {
        std::fs::write(VIEWER_FIXTURE, &bytes).unwrap();
    }
    let committed = std::fs::read(VIEWER_FIXTURE).expect("the committed fixture");
    assert!(committed == bytes, "{VIEWER_FIXTURE} differs from its generator");

    let doc = PdfDocument::from_bytes(committed).unwrap();
    let s = doc.viewer_settings().unwrap();
    assert_eq!(s.page_mode, pdf_oxide::viewer::PageMode::UseOutlines);
    assert!(s.preferences.hide_toolbar && s.preferences.right_to_left);
    assert!(doc.open_action().unwrap().is_some());
}

const READ_FIXTURE: &str = "tests/fixtures/read_surface.pdf";

fn stream_object(dict: &str, data: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes(),
        data.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

/// One page for the binding read, conversion and text-order tests: a
/// catalog with an additional action, an extension, a JavaScript and a
/// destination name tree and piece data; a page with a user unit, a tab
/// order, a display duration, a transition, an additional action and a
/// modification date; text drawn out of reading order (one run inside a
/// form XObject, two runs touching on a line), a line in a font whose
/// descriptor declares its ascent and descent, and a running header marked
/// as an artifact; an `/Info` title and a file identifier.
fn read_fixture() -> Vec<u8> {
    let content = b"/Artifact BMC BT /F1 9 Tf 72 760 Td (Running header) Tj ET EMC \
                    BT /F1 10 Tf 300 700 Td (tail) Tj ET \
                    /Fm0 Do \
                    BT /F1 10 Tf 72 700 Td (Bo) Tj ET \
                    BT /F1 10 Tf 84.23 700 Td (dy) Tj ET \
                    BT /F2 10 Tf 72 650 Td (Ledger) Tj ET";
    let form = b"BT /F1 10 Tf 72 720 Td (Title) Tj ET";
    assemble(
        &[
            b"<< /Type /Catalog /Pages 2 0 R /AA << /WC 9 0 R >> \
              /Extensions << /ADBE << /BaseVersion /1.7 /ExtensionLevel 3 >> >> \
              /Names << /JavaScript << /Names [(Init) 9 0 R] >> \
              /Dests << /Names [(Intro) [3 0 R /Fit]] >> >> \
              /PieceInfo << /SyntheticApp << /LastModified (D:20260101000000Z) \
              /Private (synthetic data) >> >> >>"
                .to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> /XObject << /Fm0 8 0 R >> >> \
              /UserUnit 2 /Tabs /S /Dur 5 /Trans << /S /Dissolve /D 2 >> \
              /AA << /O 10 0 R >> /LastModified (D:20260102030405Z) >>"
                .to_vec(),
            stream_object("", content),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /SyntheticFace /FontDescriptor 7 0 R >>"
                .to_vec(),
            b"<< /Type /FontDescriptor /FontName /SyntheticFace /Flags 32 \
              /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
              /CapHeight 700 /StemV 80 >>"
                .to_vec(),
            stream_object(
                "/Type /XObject /Subtype /Form /BBox [0 0 612 792] \
                 /Resources << /Font << /F1 5 0 R >> >>",
                form,
            ),
            b"<< /S /JavaScript /JS (var ready = true;) >>".to_vec(),
            b"<< /S /URI /URI (https://example.invalid/) >>".to_vec(),
            b"<< /Title (Read surface) >>".to_vec(),
        ],
        "/Info 11 0 R /ID [<00112233445566778899AABBCCDDEEFF> \
         <00112233445566778899AABBCCDDEEFF>] ",
    )
}

#[test]
fn test_the_read_surface_fixture_matches_its_generator() {
    let bytes = read_fixture();
    if regenerate() {
        std::fs::write(READ_FIXTURE, &bytes).unwrap();
    }
    let committed = std::fs::read(READ_FIXTURE).expect("the committed fixture");
    assert!(committed == bytes, "{READ_FIXTURE} differs from its generator");
    let doc = PdfDocument::from_bytes(committed).unwrap();
    assert_eq!(doc.page_user_unit(0).unwrap(), 2.0);
}

const TO_UNICODE_FIXTURE: &str = "tests/fixtures/to_unicode_one_letter_off.pdf";

/// One page showing `sat` in a font whose `/ToUnicode` is one letter off, so
/// it reads `tbu`, and `sat` when the map is not used.
fn to_unicode_fixture() -> Vec<u8> {
    let map = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CMapName /OneLetterOff def \
                1 begincodespacerange <00> <FF> endcodespacerange \
                1 beginbfrange <61> <79> <0062> endbfrange \
                endcmap CMapName currentdict /CMap defineresource pop end end";
    assemble(
        &[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
            stream_object("", b"BT /F1 24 Tf 72 700 Td (sat) Tj ET"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
              /Encoding /WinAnsiEncoding /ToUnicode 6 0 R >>"
                .to_vec(),
            stream_object("", map),
        ],
        "",
    )
}

#[test]
fn test_the_to_unicode_fixture_matches_its_generator() {
    let bytes = to_unicode_fixture();
    if regenerate() {
        std::fs::write(TO_UNICODE_FIXTURE, &bytes).unwrap();
    }
    let committed = std::fs::read(TO_UNICODE_FIXTURE).expect("the committed fixture");
    assert!(committed == bytes, "{TO_UNICODE_FIXTURE} differs from its generator");
    let doc = PdfDocument::from_bytes(committed).unwrap();
    assert_eq!(doc.extract_text(0).unwrap().trim_end(), "tbu");
}

/// A document encrypted (AES-256, `adbe.pkcs7.s5`) for the test signing
/// certificate alone. Its envelope is random, so it is checked by opening
/// it rather than byte for byte.
#[cfg(feature = "signatures")]
mod certificate {
    use super::*;
    use pdf_oxide::encryption::{
        CertSubFilter, CertificateEncryption, RecipientInfo, RecipientPermissions,
    };
    use pdf_oxide::signatures::SigningCredentials;
    use pdf_oxide::writer::ObjectSerializer;

    const CERT_FIXTURE: &str = "tests/fixtures/certificate_encrypted.pdf";

    fn credentials() -> SigningCredentials {
        let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
        SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12")
    }

    fn certificate_fixture() -> Vec<u8> {
        let creds = credentials();
        let recipient = RecipientInfo::from_der(&creds.certificate)
            .unwrap()
            .with_permissions(RecipientPermissions::print_only());
        let handler = CertificateEncryption::new()
            .add_recipient(recipient)
            .sub_filter(CertSubFilter::Pkcs7S5)
            .build()
            .expect("the recipient envelope");
        let content = b"BT /F1 24 Tf 72 700 Td (Recipient only) Tj ET";
        let encrypted = handler.encrypt_stream(content, 4, 0).unwrap();
        let encrypt = ObjectSerializer::new()
            .try_serialize(&handler.encrypt_dict().to_object())
            .unwrap();
        assemble(
            &[
                b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
                b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                  /Resources << /Font << /F1 5 0 R >> >> >>"
                    .to_vec(),
                [
                    format!("<< /Length {} >>\nstream\n", encrypted.len()).into_bytes(),
                    encrypted,
                    b"\nendstream".to_vec(),
                ]
                .concat(),
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
                encrypt,
            ],
            "/Encrypt 6 0 R /ID [<0123456789abcdef0123456789abcdef> \
             <0123456789abcdef0123456789abcdef>] ",
        )
    }

    #[test]
    fn test_the_certificate_fixture_opens_only_with_the_recipient_key() {
        if regenerate() {
            std::fs::write(CERT_FIXTURE, certificate_fixture()).unwrap();
        }
        let doc = PdfDocument::open(CERT_FIXTURE).expect("the committed fixture");
        assert!(!doc
            .extract_text(0)
            .unwrap_or_default()
            .contains("Recipient only"));
        let creds = credentials();
        assert!(doc
            .authenticate_with_certificate(&creds.certificate, &creds.private_key)
            .unwrap());
        assert!(doc.extract_text(0).unwrap().contains("Recipient only"));
    }
}

const SIGNATURE_FIELD_FIXTURE: &str = "tests/fixtures/empty_signature_field.pdf";

/// One page prepared for signing: an empty, invisible signature field
/// `Approval` (object 5, a merged field and widget, ISO 32000-1:2008
/// §12.7.4.5) listed in the interactive form, with no seed value or lock.
/// The binding signing tests sign into it by name.
fn signature_field_fixture() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (Prepared for signing) Tj ET";
    assemble(
        &[
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 7 0 R >> >> /Annots [5 0 R] >>"
                .to_vec(),
            stream_object("", content),
            b"<< /Type /Annot /Subtype /Widget /FT /Sig /T (Approval) /Rect [0 0 0 0] \
              /F 132 /P 3 0 R >>"
                .to_vec(),
            b"<< /Fields [5 0 R] >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ],
        "",
    )
}

#[test]
fn test_the_signature_field_fixture_matches_its_generator() {
    let bytes = signature_field_fixture();
    if regenerate() {
        std::fs::write(SIGNATURE_FIELD_FIXTURE, &bytes).unwrap();
    }
    let committed = std::fs::read(SIGNATURE_FIELD_FIXTURE).expect("the committed fixture");
    assert!(committed == bytes, "{SIGNATURE_FIELD_FIXTURE} differs from its generator");
    let doc = PdfDocument::from_bytes(committed).unwrap();
    assert!(doc
        .extract_text(0)
        .unwrap()
        .contains("Prepared for signing"));
}

/// Signing into the fixture's field puts the signature in it and adds no
/// second field.
#[cfg(feature = "signatures")]
#[test]
fn test_the_signature_field_fixture_signs_into_its_field() {
    use pdf_oxide::object::{Object, ObjectRef};
    use pdf_oxide::signatures::{
        enumerate_signatures, sign_pdf_bytes_targeted, SignOptions, SignTarget, SigningCredentials,
    };
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let creds = SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12");
    let signed = sign_pdf_bytes_targeted(
        &signature_field_fixture(),
        &creds,
        SignOptions::default(),
        &SignTarget::new().into_field("Approval"),
    )
    .expect("sign");
    let doc = PdfDocument::from_bytes(signed).unwrap();
    assert_eq!(enumerate_signatures(&doc).unwrap().len(), 1);
    let field = doc.load_object(ObjectRef::new(5, 0)).unwrap();
    assert!(matches!(field.as_dict().and_then(|d| d.get("V")), Some(Object::Reference(_))));
}

const PASSWORD_FIXTURE: &str = "tests/fixtures/password_locked.pdf";

/// One synthetic page encrypted with AES-256 for the user password
/// `user-secret` and the owner password `owner-secret`. Its key and
/// initialization vectors are random, so it is checked by opening it rather
/// than byte for byte. The binding password tests open it with a wrong one.
fn password_fixture() -> Vec<u8> {
    use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
    let plain = assemble(
        &[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
            stream_object("", b"BT /F1 12 Tf 72 700 Td (Behind a password) Tj ET"),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ],
        "",
    );
    let mut editor = DocumentEditor::from_bytes(plain).unwrap();
    let config = EncryptionConfig::new("user-secret", "owner-secret")
        .with_algorithm(EncryptionAlgorithm::Aes256);
    editor
        .save_to_bytes_with_options(SaveOptions::with_encryption(config))
        .unwrap()
}

#[test]
fn test_the_password_fixture_opens_only_with_its_passwords() {
    if regenerate() {
        std::fs::write(PASSWORD_FIXTURE, password_fixture()).unwrap();
    }
    for password in ["user-secret", "owner-secret"] {
        let doc = PdfDocument::open(PASSWORD_FIXTURE).expect("the committed fixture");
        assert!(doc.authenticate(password.as_bytes()).unwrap());
        assert!(doc.extract_text(0).unwrap().contains("Behind a password"));
    }
    let doc = PdfDocument::open(PASSWORD_FIXTURE).unwrap();
    assert!(!doc.authenticate(b"wrong").unwrap());
}

const FORMS_ANNOTATIONS_FIXTURE: &str = "tests/fixtures/forms_annotations.pdf";

/// One page with a filled text field `Name` (value `Ada`, a merged field and
/// widget, ISO 32000-1:2008 §12.7.4.3) listed in the interactive form, and a
/// text annotation (§12.5.6.4) whose contents are `Reviewed`. The binding
/// examples that list form fields and annotations run on it.
fn forms_annotations_fixture() -> Vec<u8> {
    let content = b"BT /F1 12 Tf 72 700 Td (Form and annotation sample) Tj ET";
    assemble(
        &[
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm 7 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 8 0 R >> >> /Annots [5 0 R 6 0 R] >>"
                .to_vec(),
            stream_object("", content),
            b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (Name) /V (Ada) \
              /Rect [72 600 272 620] /F 4 /P 3 0 R >>"
                .to_vec(),
            b"<< /Type /Annot /Subtype /Text /Rect [300 600 320 620] \
              /Contents (Reviewed) /P 3 0 R >>"
                .to_vec(),
            b"<< /Fields [5 0 R] >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ],
        "",
    )
}

#[test]
fn test_the_forms_and_annotations_fixture_matches_its_generator() {
    let bytes = forms_annotations_fixture();
    if regenerate() {
        std::fs::write(FORMS_ANNOTATIONS_FIXTURE, &bytes).unwrap();
    }
    let committed = std::fs::read(FORMS_ANNOTATIONS_FIXTURE).expect("the committed fixture");
    assert!(committed == bytes, "{FORMS_ANNOTATIONS_FIXTURE} differs from its generator");
    let doc = PdfDocument::from_bytes(committed).unwrap();
    let fields = pdf_oxide::extractors::forms::FormExtractor::extract_fields(&doc).unwrap();
    assert_eq!(fields.len(), 1);
    assert_eq!(fields[0].name, "Name");
    let annotations = doc.get_annotations(0).unwrap();
    assert!(annotations
        .iter()
        .any(|a| a.contents.as_deref() == Some("Reviewed")));
}

const MERGED_CELL_TABLE_FIXTURE: &str = "tests/fixtures/merged_cell_table.pdf";

/// One page with a ruled table of three columns and four rows whose first
/// row is one cell across all three columns (no rules inside it): the
/// extracted table's first row has one cell where the table has three
/// columns, the short row every binding's table read must handle.
fn merged_cell_table_fixture() -> Vec<u8> {
    let (left, top, w, h) = (40, 250, 100, 20);
    let mut ops = vec![
        "0.5 w".to_string(),
        format!("{left} {} {} {} re S", top - 4 * h, 3 * w, 4 * h),
    ];
    for r in 1..4 {
        ops.push(format!("{left} {} m {} {} l S", top - r * h, left + 3 * w, top - r * h));
    }
    for c in 1..3 {
        ops.push(format!("{} {} m {} {} l S", left + c * w, top - 4 * h, left + c * w, top - h));
    }
    ops.push(format!(
        "BT /F1 9 Tf {} {} Td (Merged heading over three) Tj ET",
        left + 5,
        top - h + 6
    ));
    for r in 1..4 {
        for c in 0..3 {
            ops.push(format!(
                "BT /F1 9 Tf {} {} Td (r{r}c{c}) Tj ET",
                left + c * w + 5,
                top - (r + 1) * h + 6
            ));
        }
    }
    let content = ops.join("\n");
    assemble(
        &[
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
            stream_object("", content.as_bytes()),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ],
        "",
    )
}

#[test]
fn test_the_merged_cell_table_fixture_matches_its_generator_and_has_a_short_row() {
    let bytes = merged_cell_table_fixture();
    if regenerate() {
        std::fs::write(MERGED_CELL_TABLE_FIXTURE, &bytes).unwrap();
    }
    let committed = std::fs::read(MERGED_CELL_TABLE_FIXTURE).expect("the committed fixture");
    assert!(committed == bytes, "{MERGED_CELL_TABLE_FIXTURE} differs from its generator");
    let doc = PdfDocument::from_bytes(committed).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1);
    assert_eq!(tables[0].col_count, 3);
    assert_eq!(tables[0].rows[0].cells.len(), 1, "the merged row is short");
    assert_eq!(tables[0].rows[1].cells.len(), 3);
}
