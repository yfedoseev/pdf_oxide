use super::*;

/// A stream compressed after others is the stream a new encoder makes: nothing
/// of one is left for the next, whatever their sizes.
#[test]
fn test_each_stream_is_compressed_as_if_it_were_the_first() {
    let long: Vec<u8> = (0..200_000u32)
        .flat_map(|i| i.wrapping_mul(i).to_le_bytes())
        .collect();
    let streams: [&[u8]; 5] = [b"0 0 m 9 9 l S", b"", &long, b"0 0 m 9 9 l S", b"q Q"];
    let mut shared = StreamCompressor::new();
    for data in streams {
        let alone = StreamCompressor::new().compress(data).expect("compressed");
        assert_eq!(shared.compress(data).expect("compressed"), alone);
        let mut read = Vec::new();
        std::io::Read::read_to_end(&mut flate2::read::ZlibDecoder::new(&alone[..]), &mut read)
            .expect("read back");
        assert_eq!(read, data);
    }
}
