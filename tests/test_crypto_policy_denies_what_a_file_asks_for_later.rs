//! What an encrypted file asks for only after it was opened is asked of the crypto policy
//! too: the filter of one stream, and the writing of an update under the file's own key.
//! The policy is set once a process, so each test reads its file in a process of its own.
#![cfg(legacy_crypto)]

use pdf_oxide::crypto::set_policy;
use pdf_oxide::editor::{DocumentEditor, EncryptionAlgorithm, EncryptionConfig, SaveOptions};
use pdf_oxide::encryption::{compute_encryption_key, Algorithm, EncryptDictBuilder};
use pdf_oxide::object::Object;
use pdf_oxide::writer::ObjectSerializer;
use pdf_oxide::PdfDocument;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Names the file in the process that has the policy.
const FILE: &str = "PDF_OXIDE_TEST_ENCRYPTED_FILE";

/// Runs the test `name` of this file again with the document `pdf` in a process of its own.
fn run_apart(name: &str, pdf: &[u8]) {
    // Where this file is a module of a larger test program, the test is named after it.
    let name = match module_path!().split_once("::") {
        Some((_, module)) => format!("{module}::{name}"),
        None => name.to_string(),
    };
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("source.pdf");
    std::fs::write(&path, pdf).expect("written");
    let run = Command::new(std::env::current_exe().expect("this binary"))
        .args([name.as_str(), "--exact", "--nocapture"])
        .env(FILE, &path)
        .output()
        .expect("run");
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    // A name that is not found is a success too, of no test.
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(said.contains("\nrunning 1 test\n"), "{said}");
}

fn file_of_this_process() -> Option<PathBuf> {
    std::env::var_os(FILE).map(PathBuf::from)
}

fn denied(mode: &str, what: &str) -> String {
    format!("Unsupported feature: the active crypto SecurityPolicy (mode={mode}) denies {what}")
}

/// RC4, for the test's own encryption under the file key as is.
fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut s: Vec<u8> = (0..=255).collect();
    let mut j = 0usize;
    for i in 0..256 {
        j = (j + s[i] as usize + key[i % key.len()] as usize) % 256;
        s.swap(i, j);
    }
    let (mut i, mut j) = (0usize, 0usize);
    data.iter()
        .map(|b| {
            i = (i + 1) % 256;
            j = (j + s[i] as usize) % 256;
            s.swap(i, j);
            b ^ s[(s[i] as usize + s[j] as usize) % 256]
        })
        .collect()
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    [
        format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes(),
        data.to_vec(),
        b"\nendstream".to_vec(),
    ]
    .concat()
}

fn pdf() -> Vec<u8> {
    pdf_with_strings_under("StdCF")
}

/// The file, whose strings are under the crypt filter `strings`.
fn pdf_with_strings_under(strings: &str) -> Vec<u8> {
    let file_id = b"0123456789abcdef";
    let encrypt = EncryptDictBuilder::new(Algorithm::Aes128)
        .build(file_id)
        .expect("encryption dictionary");
    // Algorithm 2: the file key for the empty user password (R4, 16 bytes).
    let key = compute_encryption_key(
        b"",
        &encrypt.owner_password,
        encrypt.permissions,
        file_id,
        4,
        16,
        true,
    )
    .expect("file key");
    // Add a crypt filter of method V2 (RC4) named MyCF.
    let Object::Dictionary(mut encrypt) = encrypt.to_object() else {
        panic!("not a dictionary");
    };
    if let Some(Object::Dictionary(cf)) = encrypt.get_mut("CF") {
        let mut my_cf = HashMap::new();
        my_cf.insert("CFM".to_string(), Object::Name("V2".to_string()));
        my_cf.insert("Length".to_string(), Object::Integer(16));
        cf.insert("MyCF".to_string(), Object::Dictionary(my_cf));
    }
    encrypt.insert("StrF".to_string(), Object::Name(strings.to_string()));
    let encrypt = ObjectSerializer::new()
        .try_serialize(&Object::Dictionary(encrypt))
        .unwrap();

    let identity = b"BT /F1 24 Tf 72 700 Td (Identity text) Tj ET";
    let named = b"BT /F1 24 Tf 72 600 Td (Named text) Tj ET";
    let hex: String = named.iter().map(|b| format!("{b:02X}")).collect();
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents [4 0 R 5 0 R] \
          /Resources << /Font << /F1 6 0 R >> >> >>"
            .to_vec(),
        // Identity: the bytes are in the clear.
        stream(
            "/Filter /Crypt /DecodeParms << /Type /CryptFilterDecodeParms /Name /Identity >>",
            identity,
        ),
        // MyCF: RC4 under the file key as is, then ASCIIHex.
        stream(
            "/Filter [/Crypt /ASCIIHexDecode] /DecodeParms [<< /Name /MyCF >> null]",
            &rc4(&key, format!("{hex}>").as_bytes()),
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        encrypt,
    ];
    let mut out = b"%PDF-1.6\n".to_vec();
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
    let id: String = file_id.iter().map(|b| format!("{b:02x}")).collect();
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {n} /Root 1 0 R /Encrypt 7 0 R /ID [<{id}> <{id}>] >>\n\
             startxref\n{xref}\n%%EOF\n"
        )
        .as_bytes(),
    );
    out
}

/// ISO 32000-1:2008 §7.4.10: a stream may name a filter that neither the other streams nor
/// the strings are under.
#[test]
fn test_the_filter_of_one_stream_is_asked_about() {
    let Some(path) = file_of_this_process() else {
        return run_apart("test_the_filter_of_one_stream_is_asked_about", &pdf());
    };
    set_policy("compat;deny:rc4@read".parse().expect("policy")).expect("set");
    let doc = PdfDocument::open(path).expect("AES-128 is allowed");
    let stream = |id| {
        let reference = pdf_oxide::object::ObjectRef::new(id, 0);
        let object = doc.load_object(reference).expect("a stream");
        doc.decode_stream_with_encryption(&object, reference)
            .map(|data| String::from_utf8_lossy(&data).into_owned())
            .map_err(|e| e.to_string())
    };
    assert_eq!(stream(4), Ok("BT /F1 24 Tf 72 700 Td (Identity text) Tj ET".to_string()));
    assert_eq!(stream(5), Err(denied("compat", "rc4 for read")));
}

/// §7.5.6: an update is encrypted with the key that the file was opened with for reading.
#[test]
fn test_an_update_is_not_written_with_a_denied_cipher() {
    let Some(path) = file_of_this_process() else {
        let config =
            EncryptionConfig::new("", "owner").with_algorithm(EncryptionAlgorithm::Rc4_128);
        let plain = pdf_oxide::api::Pdf::from_text("Hello").expect("built");
        let pdf = DocumentEditor::from_bytes(plain.into_bytes())
            .and_then(|mut e| e.save_to_bytes_with_options(SaveOptions::with_encryption(config)))
            .expect("encrypted");
        return run_apart("test_an_update_is_not_written_with_a_denied_cipher", &pdf);
    };
    set_policy("strict".parse().expect("policy")).expect("set");
    let update = |path: &Path| {
        let mut editor = DocumentEditor::open(path).expect("reading is allowed");
        editor.set_title("New");
        editor.save_with_options(path.with_extension("out"), SaveOptions::incremental())
    };
    assert_eq!(update(&path).unwrap_err().to_string(), denied("strict", "rc4 for write"));
}

/// An update encrypts its strings as its streams, which is wrong where the file says
/// otherwise (§7.6.5, `/StrF` and `/StmF`).
#[test]
fn test_an_update_is_refused_where_strings_are_encrypted_otherwise_than_streams() {
    let update = |pdf: Vec<u8>| {
        let folder = tempfile::tempdir().expect("a folder");
        let mut editor = DocumentEditor::from_bytes(pdf).expect("opened");
        editor.set_title("New");
        editor
            .save_with_options(folder.path().join("out.pdf"), SaveOptions::incremental())
            .map_err(|e| e.to_string())
    };
    assert_eq!(update(pdf()), Ok(()));
    let refused = "Unsupported feature: the document encrypts its strings and its streams with \
                   different methods; objects cannot be appended to it. Save it without \
                   `incremental`"
        .to_string();
    for strings in ["MyCF", "Identity"] {
        assert_eq!(update(pdf_with_strings_under(strings)), Err(refused.clone()), "{strings}");
    }
}
