//! Opening a file and extracting its text does not hold the file in memory:
//! the document reads it by offset through a cache of a few MiB, so the
//! process's peak resident size grows by far less than the file's size.
//!
//! One test in its own binary, so no other test's allocations share the
//! peak. The fixture is written to disk a piece at a time, never held whole.

#![cfg(target_os = "linux")]

use std::io::Write;

/// The peak resident size of this process so far, in bytes (`VmHWM`).
fn peak_resident_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").expect("proc status");
    let kib: u64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
        .expect("VmHWM");
    kib * 1024
}

/// Write a one-page PDF to `out` whose file is `payload` bytes longer than
/// the page: an image stream nothing draws holds them, as the scans of a
/// large document do. Returns the file's length.
fn write_large_pdf(out: &mut impl Write, payload: usize) -> u64 {
    let mut offsets = Vec::new();
    let mut written = 0u64;
    let put = |out: &mut dyn Write, bytes: &[u8], written: &mut u64| {
        out.write_all(bytes).expect("write");
        *written += bytes.len() as u64;
    };
    put(out, b"%PDF-1.7\n", &mut written);
    let content = b"BT /F1 12 Tf 72 700 Td (A large file read in place) Tj ET";
    let objects: [Vec<u8>; 4] = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
          /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        [
            format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(),
            &content[..],
            b"\nendstream",
        ]
        .concat(),
    ];
    for (i, body) in objects.iter().enumerate() {
        offsets.push(written);
        put(out, format!("{} 0 obj\n", i + 1).as_bytes(), &mut written);
        put(out, body, &mut written);
        put(out, b"\nendobj\n", &mut written);
    }
    offsets.push(written);
    put(
        out,
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        &mut written,
    );
    offsets.push(written);
    put(
        out,
        format!(
            "6 0 obj\n<< /Type /XObject /Subtype /Image /Width {payload} /Height 1 \
             /ColorSpace /DeviceGray /BitsPerComponent 8 /Length {payload} >>\nstream\n"
        )
        .as_bytes(),
        &mut written,
    );
    let piece = vec![0x5Au8; 1 << 20];
    let mut left = payload;
    while left > 0 {
        let n = left.min(piece.len());
        put(out, &piece[..n], &mut written);
        left -= n;
    }
    put(out, b"\nendstream\nendobj\n", &mut written);
    let xref = written;
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len() + 1);
    for off in &offsets {
        table.push_str(&format!("{off:010} 00000 n \n"));
    }
    table.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        offsets.len() + 1
    ));
    put(out, table.as_bytes(), &mut written);
    written
}

#[test]
fn test_extracting_text_from_a_large_file_does_not_hold_the_file_in_memory() {
    const PAYLOAD: usize = 192 << 20;
    let dir = tempfile::tempdir().expect("dir");
    let path = dir.path().join("large.pdf");
    let len = {
        let mut out = std::io::BufWriter::new(std::fs::File::create(&path).expect("create"));
        let len = write_large_pdf(&mut out, PAYLOAD);
        out.flush().expect("flush");
        len
    };
    let before = peak_resident_bytes();
    let doc = pdf_oxide::PdfDocument::open(&path).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("A large file read in place"), "{text}");
    let grown = peak_resident_bytes().saturating_sub(before);
    assert!(
        grown < len / 4,
        "peak resident size grew {grown} bytes for a {len}-byte file: the file is held in memory"
    );
}
