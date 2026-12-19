//! RunLengthDecode implementation.
//!
//! Decodes run-length encoded data according to PDF specification:
//! - Length byte 0-127: Copy next N+1 bytes literally
//! - Length byte 128: No-op (EOD marker)
//! - Length byte 129-255: Repeat next byte 257-N times

use crate::decoders::StreamDecoder;
use crate::error::{Error, Result};

/// RunLengthDecode filter implementation.
///
/// Decompresses run-length encoded data.
pub struct RunLengthDecoder;

impl StreamDecoder for RunLengthDecoder {
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>> {
        // A two-byte run writes 128 bytes, so the output can be 64 times the
        // input; it is stopped at the decompression limit as it grows.
        let limit = super::flate::decompression_limit();
        let mut output = Vec::new();
        let mut i = 0;

        while i < input.len() {
            if output.len() as u64 > limit {
                return Err(super::flate::limit_reached("RunLengthDecode", limit));
            }
            let length = input[i];
            i += 1;

            match length {
                0..=127 => {
                    // Copy next length+1 bytes literally
                    let count = length as usize + 1;

                    if i + count > input.len() {
                        // The bytes that are there are data; the rest of
                        // the run, and of the stream, is lost.
                        output.extend_from_slice(&input[i..]);
                        return recovered_prefix(
                            output,
                            format!("a literal run of {count} bytes has {} left", input.len() - i),
                        );
                    }

                    output.extend_from_slice(&input[i..i + count]);
                    i += count;
                },
                128 => {
                    // EOD marker - no-op, but we'll break to end decoding
                    break;
                },
                129..=255 => {
                    // Repeat next byte 257-length times
                    let count = 257 - length as usize;

                    if i >= input.len() {
                        return recovered_prefix(output, "a repeat run has no byte".to_string());
                    }

                    let byte = input[i];
                    i += 1;
                    output.resize(output.len() + count, byte);
                },
            }
        }
        if output.len() as u64 > limit {
            return Err(super::flate::limit_reached("RunLengthDecode", limit));
        }

        Ok(output)
    }

    fn name(&self) -> &str {
        "RunLengthDecode"
    }
}

/// A stream cut short (§7.4.5 says nothing of recovery): the bytes decoded
/// before the fault are the stream, as LZWDecode keeps its prefix, and the
/// loss is reported. Nothing decoded is still an error.
fn recovered_prefix(output: Vec<u8>, fault: String) -> Result<Vec<u8>> {
    if output.is_empty() {
        return Err(Error::Decode(format!("RunLengthDecode: {fault}")));
    }
    let message = format!(
        "RunLengthDecode stream recovered only in part, the rest is lost: {} bytes decoded \
         before the fault ({fault})",
        output.len()
    );
    log::warn!("{message}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::ContentSkipped,
        page: None,
        message,
        spec_section: Some("7.4.5"),
    });
    Ok(output)
}

#[cfg(test)]
mod tests {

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
}
