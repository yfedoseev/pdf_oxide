use super::*;
use std::io::Write as _;

/// A document whose objects 3 and on are Flate streams of `sizes` zero bytes, and after
/// them one that cannot be decoded.
fn document(sizes: &[usize]) -> PdfDocument {
    let mut file = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
        2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
        .to_vec();
    let mut streams: Vec<Vec<u8>> = sizes
        .iter()
        .map(|size| {
            let mut encoder =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
            encoder.write_all(&vec![0; *size]).expect("compressed");
            encoder.finish().expect("compressed")
        })
        .collect();
    streams.push(vec![0xFF; 40]);
    for (id, data) in (3..).zip(&streams) {
        let head =
            format!("{id} 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n", data.len());
        file.extend(head.bytes());
        file.extend(data);
        file.extend(b"\nendstream\nendobj\n");
    }
    file.extend(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    PdfDocument::from_bytes(file).expect("opened")
}

/// §7.4.7: the images of a document may share their globals, which are decoded once for
/// all of them, and no more of them are kept than there is room for.
#[test]
fn test_globals_are_decoded_once_and_bounded() {
    const MIB: usize = 1 << 20;
    let doc = document(&[3000, 63 * MIB, MIB, 2 * MIB]);
    // The length, or the message, and whether anything was decoded for it.
    let read = |id: u32| {
        let before = crate::decoders::bytes_decoded();
        let found = doc.jbig2_globals(ObjectRef::new(id, 0));
        let length = found
            .map(|data| data.map(|data| data.len()))
            .map_err(|e| e.to_string());
        (length, crate::decoders::bytes_decoded() > before)
    };
    assert_eq!(read(3), (Ok(Some(3000)), true));
    assert_eq!(read(3), (Ok(Some(3000)), false));
    assert_eq!(read(4), (Ok(Some(63 * MIB)), true));
    assert_eq!(read(4), (Ok(Some(63 * MIB)), false));
    // No room is left: a small one is decoded each time, a larger one for one image.
    assert_eq!(read(5), (Ok(Some(MIB)), true));
    assert_eq!(read(5), (Ok(Some(MIB)), true));
    let refused = "the JBIG2 globals 6 0 R take more than is left of the 67108864 bytes for \
                   those of a document";
    let refused = Err(Error::Image(refused.to_string()).to_string());
    assert_eq!(read(6), (Ok(Some(2 * MIB)), true));
    assert_eq!(read(6), (refused, false));
    assert_eq!(read(7).0, Ok(None));
    assert_eq!(read(7), (Ok(None), false));
}
