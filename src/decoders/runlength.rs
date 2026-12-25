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
    crate::extractors::warnings::note_stream_cut();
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
#[path = "_tests/runlength__tests.rs"]
mod tests;
