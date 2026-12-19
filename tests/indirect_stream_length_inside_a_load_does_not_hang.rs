//! Resolving a stream's indirect `/Length` while another object is being
//! loaded does not wait on the load lock the same thread holds.
//!
//! A stream's data is read by its `/Length`, which §7.3.10 lets be an
//! indirect object, so reading one stream can load another object. When the
//! xref marks an object free, the loader recovers it by sweeping the
//! document's object streams while it holds the load lock; an object stream
//! with an indirect `/Length` then started a nested load that waited on that
//! same lock forever.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::PdfDocument;
use std::io::Write;
use std::sync::mpsc;
use std::time::Duration;

/// The font (object 5) lives in object stream 6, whose `/Length` is the
/// indirect object 7; the xref marks object 5 free, as some producers do, so
/// it is found by sweeping the object streams.
fn file() -> Vec<u8> {
    let content = "BT /F1 24 Tf 72 700 Td (Recovered text) Tj ET";
    // Object streams cannot hold streams, so the content stays a top-level
    // object; the font lives in the object stream.
    let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
    let header = "5 0 ";
    let body = format!("{header}{font}");
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(body.as_bytes()).unwrap();
    let packed = enc.finish().unwrap();

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = [0usize; 8];
    let mut put = |out: &mut Vec<u8>, id: usize, bytes: &[u8]| {
        offsets[id] = out.len();
        out.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
        out.extend_from_slice(bytes);
        out.extend_from_slice(b"\nendobj\n");
    };
    put(&mut out, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    put(&mut out, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    put(
        &mut out,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    put(
        &mut out,
        4,
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).as_bytes(),
    );
    let mut objstm = format!(
        "<< /Type /ObjStm /N 1 /First {} /Filter /FlateDecode /Length 7 0 R >>\nstream\n",
        header.len()
    )
    .into_bytes();
    objstm.extend_from_slice(&packed);
    objstm.extend_from_slice(b"\nendstream");
    put(&mut out, 6, &objstm);
    put(&mut out, 7, packed.len().to_string().as_bytes());

    let xref = out.len();
    out.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for id in 1..8 {
        if id == 5 {
            // Marked free although it lives in object stream 6.
            out.extend_from_slice(b"0000000000 00001 f \n");
        } else {
            out.extend_from_slice(format!("{:010} 00000 n \n", offsets[id]).as_bytes());
        }
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_object_stream_with_indirect_length_is_swept_without_hanging() {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let doc = PdfDocument::from_bytes(file()).unwrap();
        let _ = tx.send(doc.extract_text(0).unwrap());
    });
    let text = rx
        .recv_timeout(Duration::from_secs(60))
        .expect("loading the document did not finish: a nested load waited on its own lock");
    assert!(text.contains("Recovered text"), "{text:?}");
}
