#[test]
fn test_a_literal_run_cut_short_keeps_the_bytes_before_and_in_it() {
    assert_eq!(RunLengthDecoder.decode(&[4, b'H', b'e']).unwrap(), b"He");
}

#[test]
fn test_a_repeat_run_with_no_byte_keeps_the_bytes_before_it() {
    assert_eq!(RunLengthDecoder.decode(&[1, b'O', b'K', 250]).unwrap(), b"OK");
}

#[test]
fn test_a_stream_with_nothing_decoded_is_still_an_error() {
    assert!(RunLengthDecoder.decode(&[250]).is_err());
}
use super::*;

#[test]
fn test_runlength_decode_literal() {
    let decoder = RunLengthDecoder;
    // Length 4 (copy 5 bytes), then "Hello"
    let input = vec![4, b'H', b'e', b'l', b'l', b'o'];
    let output = decoder.decode(&input).unwrap();
    assert_eq!(output, b"Hello");
}

#[test]
fn test_runlength_decode_run() {
    let decoder = RunLengthDecoder;
    // Repeat 'A' 5 times (257-252=5)
    let input = vec![252, b'A'];
    let output = decoder.decode(&input).unwrap();
    assert_eq!(output, b"AAAAA");
}

#[test]
fn test_runlength_decode_mixed() {
    let decoder = RunLengthDecoder;
    // Literal "Hi" (length 1 = 2 bytes), then repeat 'X' 3 times (257-254=3)
    let input = vec![1, b'H', b'i', 254, b'X'];
    let output = decoder.decode(&input).unwrap();
    assert_eq!(output, b"HiXXX");
}

#[test]
fn test_runlength_decode_eod_marker() {
    let decoder = RunLengthDecoder;
    // Literal "Hi", EOD marker (128), garbage after
    let input = vec![1, b'H', b'i', 128, 99, 99, 99];
    let output = decoder.decode(&input).unwrap();
    assert_eq!(output, b"Hi");
}

#[test]
fn test_runlength_decode_max_literal() {
    let decoder = RunLengthDecoder;
    // Max literal run: 127 -> copy 128 bytes
    let mut input = vec![127];
    input.extend_from_slice(&[b'A'; 128]);
    let output = decoder.decode(&input).unwrap();
    assert_eq!(output.len(), 128);
    assert_eq!(output, vec![b'A'; 128]);
}

#[test]
fn test_runlength_decode_max_run() {
    let decoder = RunLengthDecoder;
    // Max run: 129 -> repeat 128 times (257-129=128)
    let input = vec![129, b'B'];
    let output = decoder.decode(&input).unwrap();
    assert_eq!(output.len(), 128);
    assert_eq!(output, vec![b'B'; 128]);
}

#[test]
fn test_runlength_decode_empty() {
    let decoder = RunLengthDecoder;
    let input = vec![];
    let output = decoder.decode(&input).unwrap();
    assert_eq!(output, b"");
}

#[test]
fn test_runlength_decode_insufficient_data_literal() {
    let decoder = RunLengthDecoder;
    // Says copy 5 bytes but only provides 3: those 3 are the stream.
    let input = vec![4, b'A', b'B', b'C'];
    assert_eq!(decoder.decode(&input).unwrap(), b"ABC");
}

#[test]
fn test_runlength_decode_missing_run_byte() {
    let decoder = RunLengthDecoder;
    // Says repeat but doesn't provide the byte to repeat
    let input = vec![252];
    let result = decoder.decode(&input);
    assert!(result.is_err());
}

#[test]
fn test_runlength_decoder_name() {
    let decoder = RunLengthDecoder;
    assert_eq!(decoder.name(), "RunLengthDecode");
}
