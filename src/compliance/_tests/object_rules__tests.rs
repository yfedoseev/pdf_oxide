use super::*;

fn icc(len: usize, class: &[u8; 4], space: &[u8; 4], major: u8) -> Vec<u8> {
    let mut d = vec![0u8; len];
    d[0..4].copy_from_slice(&(len as u32).to_be_bytes());
    d[8] = major;
    d[9] = 0x20;
    d[12..16].copy_from_slice(class);
    d[16..20].copy_from_slice(space);
    d[36..40].copy_from_slice(b"acsp");
    d
}

#[test]
fn test_icc_header_reads_version_class_and_space() {
    let h = icc_header(&icc(132, b"mntr", b"RGB ", 2)).unwrap();
    assert_eq!((h.major, h.minor), (2, 2));
    assert_eq!(&h.class, b"mntr");
    assert_eq!(icc_components(&h.colour_space), Some(3));
}

#[test]
fn test_icc_header_rejects_data_without_signature_or_short() {
    assert!(icc_header(&[0u8; 64]).is_err());
    let mut d = icc(132, b"mntr", b"RGB ", 2);
    d[36..40].copy_from_slice(b"xxxx");
    assert!(icc_header(&d).is_err());
    let mut d = icc(132, b"mntr", b"RGB ", 2);
    d[0..4].copy_from_slice(&1000u32.to_be_bytes());
    assert!(icc_header(&d).is_err(), "declared size past the data");
}

fn sfnt(tags: &[&[u8; 4]]) -> Vec<u8> {
    let mut d = vec![0, 1, 0, 0];
    d.extend_from_slice(&(tags.len() as u16).to_be_bytes());
    d.extend_from_slice(&[0; 6]);
    for t in tags {
        d.extend_from_slice(*t);
        d.extend_from_slice(&[0; 12]);
    }
    d
}

#[test]
fn test_sfnt_tables_lists_the_directory() {
    let tags = sfnt_tables(&sfnt(&[b"head", b"glyf"])).unwrap();
    assert_eq!(tags, vec![*b"head", *b"glyf"]);
    assert!(sfnt_tables(b"%!PS-AdobeFont").is_none());
}

#[test]
fn test_cmap_encodings_reads_subtable_records() {
    let mut d = sfnt(&[b"cmap"]);
    let cmap_at = d.len() as u32;
    d[12 + 8..12 + 12].copy_from_slice(&cmap_at.to_be_bytes());
    d.extend_from_slice(&[0, 0, 0, 2, 0, 3, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(cmap_encodings(&d), Some(vec![(3, 1), (1, 0)]));
    assert_eq!(cmap_encodings(&sfnt(&[b"head"])), None);
}

#[test]
fn test_jpx_header_reads_the_image_header_and_colour_boxes() {
    // ihdr: HEIGHT, WIDTH, NC=2, BPC=7, C, UnkC, IPR.
    let ihdr = [
        0, 0, 0, 22, b'i', b'h', b'd', b'r', 0, 0, 0, 8, 0, 0, 0, 8, 0, 2, 7, 7, 0, 0,
    ];
    let colr = [0, 0, 0, 15, b'c', b'o', b'l', b'r', 1, 0, 0, 0, 0, 0, 16];
    let mut jp2h = vec![
        0,
        0,
        0,
        (8 + ihdr.len() + colr.len()) as u8,
        b'j',
        b'p',
        b'2',
        b'h',
    ];
    jp2h.extend_from_slice(&ihdr);
    jp2h.extend_from_slice(&colr);
    let mut d = b"\0\0\0\x0cjP  \r\n\x87\n".to_vec();
    d.extend_from_slice(&jp2h);
    let h = jpx_header(&d).unwrap();
    assert_eq!((h.components, h.bpc), (2, 7));
    assert_eq!(h.colour_specs, vec![(1, 0, Some(16))]);
    assert_eq!(jpx_header(b"\xff\x4f\xff\x51"), None);
}

#[test]
fn test_jpx_header_stops_at_a_box_length_past_the_data() {
    // An extended box length near the 64-bit limit ends the walk.
    let mut d = b"\0\0\0\x0cjP  \r\n\x87\n".to_vec();
    d.extend_from_slice(&[0, 0, 0, 1]);
    d.extend_from_slice(b"jp2h");
    d.extend_from_slice(&(u64::MAX - 4).to_be_bytes());
    d.extend_from_slice(&[0; 16]);
    assert_eq!(jpx_header(&d), None);
    let mut d = b"\0\0\0\x0cjP  \r\n\x87\n".to_vec();
    d.extend_from_slice(&u32::MAX.to_be_bytes());
    d.extend_from_slice(b"jp2h");
    assert_eq!(jpx_header(&d), None);
}
