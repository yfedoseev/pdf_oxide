//! An encrypted object stream is decrypted before it is parsed.
//!
//! `load_compressed_object` parsed every object stream **without decryption
//! first** and only fell back to decrypting when that parse returned `Err`.
//! The comment justifying the order named the no-decryption path
//! "spec-compliant" and an encrypted object stream "non-standard". Both are
//! the wrong way round.
//!
//! ## The two clauses
//!
//! ISO 32000-1:2008 §7.5.7, Object Streams (`docs/spec/pdf.md:3799`):
//!
//! > In an encrypted file (i.e., entire object stream is encrypted), strings
//! > occurring anywhere in an object stream shall not be separately encrypted.
//!
//! The parenthetical is the point. The object stream **is** encrypted, as a
//! stream, like every other stream in the file; the rule being stated is that
//! the strings *inside* it must not be decrypted a second time. §7.6.2 says the
//! same thing from the exclusions side (`docs/spec/pdf.md:4488`) — encryption
//! is not applied to "any strings that are inside streams such as content
//! streams and compressed object streams, **which themselves are encrypted**".
//!
//! The exemption the old comment was reaching for exists, but it names a
//! different object — §7.5.8.2 (`docs/spec/pdf.md:4077`):
//!
//! > The cross-reference stream shall not be encrypted and strings appearing in
//! > the cross-reference stream dictionary shall not be encrypted.
//!
//! A cross-reference stream is exempt. An object stream is not. The old comment
//! applied the /XRef rule to /ObjStm.
//!
//! ## Why the fallback was not a guard
//!
//! `parse_object_stream_with_decryption` skips an object it cannot parse
//! (`continue`) and returns `Ok` with whatever it recovered, so feeding it
//! ciphertext does not reliably produce an `Err` — and only an `Err` reached
//! the decrypting fallback. The one thing standing between a document and total
//! loss was whether the *ciphertext* happened to fail the pairs-section scan.
//!
//! Under AESV3 the first sixteen bytes of an encrypted stream are the CBC
//! initialisation vector, which the producer chooses freely and which
//! constrains the plaintext not at all. `DIGIT_IV` below is such an IV, sixteen
//! bytes that read as eight integers. With it the undecrypted parse accepts the
//! pairs section, fails to parse any object, returns `Ok` with an empty map,
//! and every object in the stream — catalog, page tree, page — becomes Null.
//! `OPAQUE_IV` differs in those sixteen bytes alone and recovers. That is the
//! measurement: the guard was sixteen caller-chosen bytes wide.
//!
//! ## What is not claimed
//!
//! Reports 16 corpus documents losing 100% of their text to this. That
//! was checked and **is not reproduced**: every `/Encrypt` + `/ObjStm` document
//! in the local corpus that any engine can open extracts the same character
//! count as `pdftotext`, and the documents that yield nothing yield nothing to
//! poppler too (five use the `Adobe.PubSec` handler and need a recipient's
//! private key, three carry a real user password, one is genuinely empty, two
//! have a corrupt Flate stream). The defect asserted here is the one that can
//! be demonstrated: the order was inverted against the specification and its
//! only protection was accidental.
//!
//! ## Why this test lives in `src/`
//!
//! The fixture needs AES-256-CBC under a *chosen* IV, and both
//! `encryption::aes` and the R6 key-wrapping helpers are crate-private.
//! `EncryptionWriteHandler::encrypt_stream` generates its own random IV, so it
//! cannot express the fixture. Everything else here is ordinary synthetic
//! in-code PDF bytes (CONTRIBUTING §2).

use super::{aes, algorithms, Algorithm, EncryptionWriteHandler};

/// The text on the page, which lives in a content stream referenced only from
/// an object inside the object stream.
const SECRET: &str = "OBJSTMSECRET";

/// Sixteen bytes that parse as eight integers, used as the CBC IV. Nothing in
/// the specification forbids them; a producer with a weak random source could
/// emit any sixteen bytes, and the point is precisely that the reader must not
/// care which.
const DIGIT_IV: &[u8; 16] = b"1 0 2 5 3 9 4 12";

/// Sixteen bytes that parse as nothing. The only difference from `DIGIT_IV`.
const OPAQUE_IV: &[u8; 16] = &[0xFF; 16];

/// `/First` — the offset of the objects section within the object stream, and
/// so the length of the pairs section that the undecrypted parse misreads.
const FIRST: usize = 16;

/// How the object stream's bytes are stored.
#[derive(Clone, Copy)]
enum ObjStmStorage {
    /// In clear text, which a non-conforming producer may do and which the
    /// reader must still handle.
    Clear,
    /// Encrypted as a stream, per §7.5.7, under this IV.
    Encrypted(&'static [u8; 16]),
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect()
}

/// The three objects that live inside the object stream: catalog, page tree,
/// page. Nothing outside the stream names them except the cross-reference
/// stream, so losing the stream loses the document.
fn objstm_members() -> [&'static [u8]; 3] {
    [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 5 0 R\
          /Resources<</Font<</F1 4 0 R>>>>>>",
    ]
}

/// The object stream's decoded payload: a `FIRST`-byte pairs section followed
/// by the objects.
fn objstm_payload() -> Vec<u8> {
    let mut body = Vec::new();
    let mut pairs = String::new();
    for (i, member) in objstm_members().iter().enumerate() {
        pairs.push_str(&format!("{} {} ", i + 1, body.len()));
        body.extend_from_slice(member);
        body.push(b' ');
    }
    let pairs = pairs.trim_end().to_string();
    assert!(
        pairs.len() <= FIRST,
        "the pairs section is {} bytes but /First is {FIRST}; the fixture would \
         truncate its own object table",
        pairs.len()
    );
    let mut payload = pairs.into_bytes();
    payload.resize(FIRST, b' ');
    payload.extend_from_slice(&body);
    payload
}

/// Assemble the document.
///
/// Objects 1–3 live in the object stream (object 6). Objects 4 (font), 5
/// (content stream) and 8 (the encryption dictionary) are uncompressed;
/// object 7 is the cross-reference stream, which §7.5.8.2 forbids encrypting
/// and which is therefore always written in clear text.
fn document(encrypted: bool, storage: ObjStmStorage) -> Vec<u8> {
    document_with_xref(encrypted, storage, XrefMembers::Compressed)
}

/// How the cross-reference stream describes the object stream's members.
#[derive(Clone, Copy, PartialEq)]
enum XrefMembers {
    /// Type 2 entries naming object 6, as §7.5.8.3 (Table 18) requires.
    Compressed,
    /// Type 0 (free) entries — a producer defect seen in the wild. Nothing but
    /// the reader's object-stream recovery sweep can then find objects 1–3.
    MarkedFree,
}

fn document_with_xref(encrypted: bool, storage: ObjStmStorage, members: XrefMembers) -> Vec<u8> {
    let content = format!("BT /F1 24 Tf 20 100 Td ({SECRET}) Tj ET").into_bytes();
    let payload = objstm_payload();

    let mut content_bytes = content;
    let mut objstm_bytes = payload.clone();
    let mut encrypt_dict = None;

    if encrypted {
        let (u, ue, key) = algorithms::compute_u_and_ue(b"", 32, 6).expect("compute /U and /UE");
        let (o, oe) =
            algorithms::compute_o_and_oe(b"owner", b"", &key, &u, 6).expect("compute /O and /OE");
        let handler = EncryptionWriteHandler::with_file_key(key.clone(), Algorithm::Aes256, true);
        content_bytes = handler.encrypt_stream(&content_bytes, 5, 0).unwrap();
        if let ObjStmStorage::Encrypted(iv) = storage {
            let mut bytes = iv.to_vec();
            bytes.extend(
                aes::aes256_encrypt(&key, iv, &payload).expect("encrypt the object stream"),
            );
            objstm_bytes = bytes;
        }
        encrypt_dict = Some(format!(
            "<</Filter/Standard/V 5/R 6/Length 256/P -1\
             /CF<</StdCF<</CFM/AESV3/AuthEvent/DocOpen/Length 32>>>>\
             /StmF/StdCF/StrF/StdCF\
             /O<{}>/U<{}>/OE<{}>/UE<{}>>>",
            hex(&o),
            hex(&u),
            hex(&oe),
            hex(&ue)
        ));
    }

    let stream_object = |dict: String, data: &[u8]| -> Vec<u8> {
        [
            format!("{dict}\nstream\n").into_bytes(),
            data.to_vec(),
            b"\nendstream".to_vec(),
        ]
        .concat()
    };

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = [0usize; 9];
    let emit = |pdf: &mut Vec<u8>, num: usize, body: &[u8], offsets: &mut [usize; 9]| {
        offsets[num] = pdf.len();
        pdf.extend_from_slice(format!("{num} 0 obj\n").as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };

    emit(&mut pdf, 4, b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>", &mut offsets);
    emit(
        &mut pdf,
        5,
        &stream_object(format!("<</Length {}>>", content_bytes.len()), &content_bytes),
        &mut offsets,
    );
    emit(
        &mut pdf,
        6,
        &stream_object(
            format!(
                "<</Type/ObjStm/N {}/First {FIRST}/Length {}>>",
                objstm_members().len(),
                objstm_bytes.len()
            ),
            &objstm_bytes,
        ),
        &mut offsets,
    );
    if let Some(ref dict) = encrypt_dict {
        emit(&mut pdf, 8, dict.as_bytes(), &mut offsets);
    }

    let xref_offset = pdf.len();
    offsets[7] = xref_offset;
    let mut entries = Vec::new();
    let entry = |entries: &mut Vec<u8>, kind: u8, field2: u32, field3: u16| {
        entries.push(kind);
        entries.extend_from_slice(&field2.to_be_bytes());
        entries.extend_from_slice(&field3.to_be_bytes());
    };
    entry(&mut entries, 0, 0, 0xFFFF);
    for index in 0..3u16 {
        match members {
            XrefMembers::Compressed => entry(&mut entries, 2, 6, index),
            XrefMembers::MarkedFree => entry(&mut entries, 0, 0, 0xFFFF),
        }
    }
    for num in [4usize, 5, 6, 7] {
        entry(&mut entries, 1, offsets[num] as u32, 0);
    }
    if encrypt_dict.is_some() {
        entry(&mut entries, 1, offsets[8] as u32, 0);
    } else {
        entry(&mut entries, 0, 0, 0xFFFF);
    }

    let encrypt_entry = if encrypt_dict.is_some() {
        "/Encrypt 8 0 R"
    } else {
        ""
    };
    let id = "0123456789ABCDEF0123456789ABCDEF";
    pdf.extend_from_slice(b"7 0 obj\n");
    pdf.extend_from_slice(
        format!(
            "<</Type/XRef/Size 9/W[1 4 2]/Root 1 0 R{encrypt_entry}\
             /ID[<{id}><{id}>]/Length {}>>",
            entries.len()
        )
        .as_bytes(),
    );
    pdf.extend_from_slice(b"\nstream\n");
    pdf.extend_from_slice(&entries);
    pdf.extend_from_slice(b"\nendstream\nendobj\n");
    pdf.extend_from_slice(format!("startxref\n{xref_offset}\n%%EOF\n").as_bytes());
    pdf
}

/// Open, authenticate with the empty user password, extract page 0.
fn extracted_text(bytes: Vec<u8>) -> crate::Result<String> {
    let doc = crate::PdfDocument::from_bytes(bytes)?;
    assert!(
        doc.authenticate(b"")?,
        "the empty user password must authenticate; the fixture's /U was \
         computed from it"
    );
    doc.extract_text(0)
}

/// The defect. An object stream encrypted per §7.5.7, whose ciphertext happens
/// to survive the undecrypted pairs-section scan, must still yield its objects.
#[test]
fn test_encrypted_object_stream_is_decrypted_before_it_is_parsed() {
    let text =
        extracted_text(document(true, ObjStmStorage::Encrypted(DIGIT_IV))).unwrap_or_else(|e| {
            panic!(
                "the document could not be read at all: {e}. §7.5.7 makes the \
                 entire object stream encrypted, so it must be decrypted before \
                 it is parsed; parsing the ciphertext first recovers no objects \
                 and the catalog, page tree and page all become Null"
            )
        });
    assert!(
        text.contains(SECRET),
        "the page's text was lost: {text:?}. Every object naming it lives in an \
         encrypted object stream"
    );
}

/// **The premise.** The same fixture with no encryption at all must extract, or
/// nothing above measures decryption — it would only be measuring a
/// hand-assembled object stream and cross-reference stream that never worked.
#[test]
fn test_object_stream_fixture_extracts_unencrypted() {
    let text = extracted_text(document(false, ObjStmStorage::Clear)).expect("open the fixture");
    assert!(
        text.contains(SECRET),
        "the unencrypted fixture does not extract, so its object stream, \
         cross-reference stream or content stream is malformed: {text:?}"
    );
}

/// **The other premise.** The encrypted fixture must actually be encrypted. If
/// the object stream's bytes still held the plaintext object table, the test
/// above it would pass on any build.
#[test]
fn test_encrypted_object_stream_stores_ciphertext() {
    let table = &objstm_payload()[..FIRST];
    let plain = document(false, ObjStmStorage::Clear);
    assert!(
        plain.windows(table.len()).any(|w| w == table),
        "the unencrypted fixture must contain its own object table in clear \
         text, or this control is not looking for the right bytes"
    );
    for iv in [DIGIT_IV, OPAQUE_IV] {
        let encrypted = document(true, ObjStmStorage::Encrypted(iv));
        assert!(
            !encrypted.windows(table.len()).any(|w| w == table),
            "the encrypted fixture still carries its object table in clear text"
        );
    }
}

/// The sixteen bytes are the whole difference. An IV that reads as nothing
/// fails the undecrypted pairs-section scan, so the old order reached its
/// fallback and recovered — which is why the defect was invisible on every
/// document whose IV happened to look like ciphertext.
///
/// Green before the fix and after it. It is here to isolate the discriminator,
/// not to gate the change.
#[test]
fn test_opaque_ciphertext_extracts_under_either_order() {
    let text = extracted_text(document(true, ObjStmStorage::Encrypted(OPAQUE_IV)))
        .expect("open the fixture");
    assert!(text.contains(SECRET), "expected {SECRET:?}, got {text:?}");
}

/// Decryption must produce the *right* bytes, not merely enough of them to stop
/// the extraction failing.
#[test]
fn test_decrypted_object_stream_yields_the_same_text_as_clear_text() {
    let plain = extracted_text(document(false, ObjStmStorage::Clear)).expect("plain");
    for iv in [DIGIT_IV, OPAQUE_IV] {
        let encrypted =
            extracted_text(document(true, ObjStmStorage::Encrypted(iv))).expect("encrypted");
        assert_eq!(
            encrypted, plain,
            "the decrypted object stream must yield the same page as the \
             unencrypted one"
        );
    }
}

/// **What the fix must not pick up** (CONTRIBUTING §4). Putting decryption
/// first must not lose the documents the old order served: an encrypted file
/// whose producer left the object stream itself in clear text. Decrypting it
/// recovers nothing, so the clear-text parse must still be reached.
#[test]
fn test_clear_text_object_stream_in_encrypted_file_still_extracts() {
    let text = extracted_text(document(true, ObjStmStorage::Clear)).expect("open the fixture");
    assert!(
        text.contains(SECRET),
        "an encrypted file whose /ObjStm was written unencrypted must still \
         extract; decryption is the primary path, not the only one: {text:?}"
    );
}

/// **The premise of the recovery tests.** With every member of the object
/// stream marked free, an unencrypted document is still read — by the sweep
/// that parses each object stream in the file — or the test below measures
/// nothing about decryption.
#[test]
fn test_object_stream_recovery_sweep_reads_an_unencrypted_stream() {
    let text =
        extracted_text(document_with_xref(false, ObjStmStorage::Clear, XrefMembers::MarkedFree))
            .expect("open the fixture");
    assert!(text.contains(SECRET), "{text:?}");
}

/// The recovery sweep is held to the same clause as `load_compressed_object`:
/// §7.5.7 makes the entire object stream encrypted, so the sweep decrypts it
/// before parsing. It parsed the ciphertext, recovered nothing, and every
/// member of the stream became Null.
#[test]
fn test_object_stream_recovery_sweep_decrypts_an_encrypted_stream() {
    for iv in [DIGIT_IV, OPAQUE_IV] {
        let text = extracted_text(document_with_xref(
            true,
            ObjStmStorage::Encrypted(iv),
            XrefMembers::MarkedFree,
        ))
        .unwrap_or_else(|e| panic!("the document could not be read: {e}"));
        assert!(
            text.contains(SECRET),
            "the recovery sweep parsed the encrypted object stream without \
             decrypting it and recovered nothing: {text:?}"
        );
    }
}

/// The object stream, loaded from an authenticated copy of the encrypted
/// fixture.
fn encrypted_object_stream() -> (crate::PdfDocument, crate::object::Object, crate::object::ObjectRef)
{
    let doc = crate::PdfDocument::from_bytes(document(true, ObjStmStorage::Encrypted(OPAQUE_IV)))
        .expect("open");
    assert!(doc.authenticate(b"").expect("authenticate"));
    let stream_ref = crate::object::ObjectRef::new(6, 0);
    let stream = doc.load_object(stream_ref).expect("load the object stream");
    (doc, stream, stream_ref)
}

/// Decoding an object stream's data decrypts it: only the cross-reference
/// stream is exempt (§7.5.8.2), and the object stream is not.
#[test]
fn test_decoding_an_object_stream_decrypts_it() {
    let (doc, stream, stream_ref) = encrypted_object_stream();
    let decoded = doc
        .decode_stream_with_encryption(&stream, stream_ref)
        .expect("decode");
    assert_eq!(decoded, objstm_payload(), "the object stream's data came back undecrypted");
}

/// Copying an object stream out of an encrypted document decrypts it, like
/// every other stream copied into an output with no `/Encrypt` of its own.
#[test]
fn test_copying_an_object_stream_decrypts_it() {
    let (doc, stream, stream_ref) = encrypted_object_stream();
    let copied = doc
        .decrypt_stream_for_copy(stream, stream_ref)
        .expect("decrypt for copy");
    let crate::object::Object::Stream { data, .. } = copied else {
        panic!("not a stream");
    };
    assert_eq!(
        &data[..],
        &objstm_payload()[..],
        "the copied object stream still holds ciphertext"
    );
}
