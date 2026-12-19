//! PNG predictor implementations for PDF stream decoding.
//!
//! PDF streams can use PNG predictors (algorithms 10-15) to improve compression.
//! These predictors encode differences between adjacent pixels, which are then
//! reversed during decoding.

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use crate::error::{Error, Result};

/// PNG predictor algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PngPredictor {
    /// No prediction (predictor 10)
    None = 10,
    /// Sub: each byte is the difference from the byte to its left (predictor 11)
    Sub = 11,
    /// Up: each byte is the difference from the byte above (predictor 12)
    Up = 12,
    /// Average: each byte is the difference from the average of left and above (predictor 13)
    Average = 13,
    /// Paeth: uses a complex predictor function (predictor 14)
    Paeth = 14,
    /// Optimum: PNG allows different predictor per row (predictor 15)
    Optimum = 15,
}

/// Decode parameters for stream decoders.
#[derive(Debug, Clone)]
pub struct DecodeParams {
    /// Predictor algorithm (1 = none, 2 = TIFF, 10-15 = PNG)
    pub predictor: i64,
    /// Number of columns (width in samples)
    pub columns: usize,
    /// Number of color components per sample (default 1)
    pub colors: usize,
    /// Bits per component (default 8)
    pub bits_per_component: usize,
}

impl Default for DecodeParams {
    fn default() -> Self {
        Self {
            predictor: 1, // No prediction
            columns: 1,
            colors: 1,
            bits_per_component: 8,
        }
    }
}

impl DecodeParams {
    /// Calculate the number of bytes per row.
    pub fn bytes_per_row(&self) -> usize {
        // Each row has: 1 byte for predictor tag + (columns * colors * bits_per_component) / 8
        // For PNG predictors (10-15), we need to add 1 for the predictor byte
        let pixel_bytes = (self.columns * self.colors * self.bits_per_component).div_ceil(8);

        if self.predictor >= 10 {
            pixel_bytes + 1 // PNG: add predictor tag byte
        } else {
            pixel_bytes
        }
    }

    /// Calculate the number of bytes of actual pixel data per row (without predictor tag).
    pub fn pixel_bytes_per_row(&self) -> usize {
        (self.columns * self.colors * self.bits_per_component).div_ceil(8)
    }

    /// The bytes of sample data in one row, checked: `/Columns`, `/Colors` and
    /// `/BitsPerComponent` are integers from the file, and their product sizes
    /// the rows the predictor allocates. A product that overflows, or a row
    /// wider than the crate's sample budget, is refused — no real image has a
    /// 256 MiB row, and a hostile `/Columns` asked for a petabyte.
    fn checked_pixel_bytes_per_row(&self) -> Result<usize> {
        let bits = self
            .columns
            .checked_mul(self.colors)
            .and_then(|n| n.checked_mul(self.bits_per_component));
        match bits.map(|b| b.div_ceil(8)) {
            Some(n) if n < crate::limits::MAX_SAMPLE_BUFFER_BYTES => Ok(n),
            _ => Err(Error::Decode(format!(
                "Predictor row of {} columns x {} colours x {} bits is over the decode limit",
                self.columns, self.colors, self.bits_per_component
            ))),
        }
    }
}

/// CCITT Group 3/4 Fax decode parameters.
///
/// PDF Spec: ISO 32000-1:2008, Section 7.4.6 - CCITTFaxDecode Filter Parameters
#[derive(Debug, Clone, PartialEq)]
pub struct CcittParams {
    /// Group indicator:
    ///  <0 = Group 4 (pure 2D)
    ///  0 = Group 3 (1-D)
    ///  >0 = Group 3 (2-D with specified K)
    pub k: i64,
    /// Image width in pixels (must match /Columns in DecodeParms)
    pub columns: u32,
    /// Image height in pixels (optional)
    pub rows: Option<u32>,
    /// Pixel interpretation:
    /// false = white is 0, black is 1 (PDF default)
    /// true = white is 1, black is 0 (inverted)
    pub black_is_1: bool,
    /// Include End-of-Line code
    pub end_of_line: bool,
    /// Align compressed data to byte boundaries
    pub encoded_byte_align: bool,
    /// Include Return-to-Control (RTC) code
    /// true = RTC code at end (default)
    /// false = no RTC code
    pub end_of_block: bool,
    /// Damaged rows tolerated before an error (`/DamagedRowsBeforeError`,
    /// Table 11); applies only with `end_of_line` and `k >= 0`
    pub damaged_rows_before_error: u32,
}

impl Default for CcittParams {
    fn default() -> Self {
        Self {
            k: 0, // ISO 32000-1 Table 11: default is Group 3, pure 1-D
            columns: 1,
            rows: None,
            black_is_1: false, // PDF default: white=0, black=1
            end_of_line: false,
            encoded_byte_align: false,
            end_of_block: true, // PDF default: RTC code present
            damaged_rows_before_error: 0,
        }
    }
}

impl CcittParams {
    /// Check if this is Group 4 encoding (`K < 0`).
    pub fn is_group_4(&self) -> bool {
        self.k < 0
    }

    /// Check if this is Group 3 encoding
    pub fn is_group_3(&self) -> bool {
        self.k >= 0
    }
}

/// Apply PNG predictor decoding to data.
///
/// PNG predictors encode differences between pixels. This function reverses
/// the prediction to restore the original data.
///
/// # Arguments
///
/// * `data` - The predictor-encoded data
/// * `params` - Decode parameters specifying predictor type and dimensions
///
/// # Returns
///
/// The decoded data with predictors reversed, or an error if decoding fails.
pub fn decode_predictor(data: &[u8], params: &DecodeParams) -> Result<Vec<u8>> {
    match params.predictor {
        1 => {
            // No predictor
            Ok(data.to_vec())
        },
        2 => {
            // TIFF Predictor 2
            decode_tiff_predictor(data, params)
        },
        10..=15 => {
            // PNG predictors
            decode_png_predictor(data, params)
        },
        _ => Err(Error::Decode(format!("Unsupported predictor: {}", params.predictor))),
    }
}

/// Decode TIFF Predictor 2.
///
/// §7.4.4.4: each colour component is predicted from the same component of
/// the pixel to its left, "taking into account the number of bits per
/// component": the sum is taken in `/BitsPerComponent`-bit arithmetic, on
/// 16-bit big-endian components or on components packed several to a byte.
fn decode_tiff_predictor(data: &[u8], params: &DecodeParams) -> Result<Vec<u8>> {
    let bytes_per_row = params.checked_pixel_bytes_per_row()?;
    let colors = params.colors;
    let bpc = params.bits_per_component;
    if bytes_per_row == 0 {
        return Err(Error::Decode("Predictor row size is zero".to_string()));
    }
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
        return Err(Error::Decode(format!(
            "TIFF predictor with /BitsPerComponent {bpc}; Table 8 allows 1, 2, 4, 8 and 16"
        )));
    }

    // A trailing partial row is decoded with the bytes it has (see
    // `decode_png_predictor`); `chunks` yields it short and the loops below
    // read only what is there.
    if !data.len().is_multiple_of(bytes_per_row) {
        log::debug!(
            "TIFF predictor data of {} bytes ends in a partial row (row size {}); decoding it short",
            data.len(),
            bytes_per_row
        );
    }

    let mut output = Vec::with_capacity(data.len());
    for row in data.chunks(bytes_per_row) {
        match bpc {
            8 => {
                let start = output.len();
                for (i, &byte) in row.iter().enumerate() {
                    let left = if i >= colors {
                        output[start + i - colors]
                    } else {
                        0
                    };
                    output.push(byte.wrapping_add(left));
                }
            },
            16 => {
                // Component k is the big-endian pair at 2k; a trailing odd
                // byte of a short row is kept as it is.
                let start = output.len();
                let pairs = row.len() / 2;
                for k in 0..pairs {
                    let value = u16::from_be_bytes([row[2 * k], row[2 * k + 1]]);
                    let left = if k >= colors {
                        let at = start + 2 * (k - colors);
                        u16::from_be_bytes([output[at], output[at + 1]])
                    } else {
                        0
                    };
                    output.extend_from_slice(&value.wrapping_add(left).to_be_bytes());
                }
                output.extend_from_slice(&row[2 * pairs..]);
            },
            _ => {
                // 1, 2 or 4 bits: unpack the row's components, add modulo
                // 2^bpc, and pack them back; the bits that pad the row's last
                // byte are kept as they are.
                let per_byte = 8 / bpc;
                // `bpc` is 1, 2 or 4 here, so the shift stays inside a byte.
                let mask: u8 = (1u8 << bpc) - 1;
                let count = (params.columns * colors).min(row.len() * per_byte);
                let mut samples: Vec<u8> = Vec::with_capacity(count);
                for k in 0..count {
                    let shift = 8 - bpc * (k % per_byte + 1);
                    let value = (row[k / per_byte] >> shift) & mask;
                    let left = if k >= colors { samples[k - colors] } else { 0 };
                    samples.push(value.wrapping_add(left) & mask);
                }
                let mut packed = row.to_vec();
                for (k, value) in samples.iter().enumerate() {
                    let shift = 8 - bpc * (k % per_byte + 1);
                    let byte = &mut packed[k / per_byte];
                    *byte = (*byte & !(mask << shift)) | (value << shift);
                }
                output.extend_from_slice(&packed);
            },
        }
    }

    Ok(output)
}

/// Decode PNG predictors (10-15).
///
/// PNG predictors can vary per row (when using predictor 15).
/// Each row starts with a predictor tag byte indicating which algorithm to use.
fn decode_png_predictor(data: &[u8], params: &DecodeParams) -> Result<Vec<u8>> {
    let pixel_bytes = params.checked_pixel_bytes_per_row()?;
    let bytes_per_row = pixel_bytes + 1; // Includes predictor tag byte
    if pixel_bytes == 0 {
        return Err(Error::Decode("Predictor row size is zero".to_string()));
    }

    // §7.4.4.4 lays the data out in rows of `Columns` samples behind a tag
    // byte. A producer that writes one byte too few leaves a partial final
    // row; refusing the whole stream for it threw away fifteen pdfium
    // encryption test files' cross-reference streams (twelve rows of eight
    // and a row of seven) and with them their /Encrypt entries. pdfium and
    // pdf.js decode the full rows and then the short one with the bytes it
    // has, and so does this: the short row is zero-padded for the predictor
    // arithmetic and only the bytes present reach the output.
    let full_rows = data.len() / bytes_per_row;
    let tail = data.len() % bytes_per_row;
    if tail != 0 {
        log::debug!(
            "PNG predictor data of {} bytes ends in a partial row of {} (row size {}); decoding it short",
            data.len(),
            tail,
            bytes_per_row
        );
    }
    // A lone tag byte carries no sample.
    let row_count = full_rows + usize::from(tail > 1);
    let mut output = Vec::with_capacity(row_count * pixel_bytes);
    // §7.4.4.4: the PNG predictors work on the corresponding byte of the
    // previous pixel, ceil(Colors × BitsPerComponent / 8) bytes back (at
    // least one byte for sub-byte pixels). The product cannot overflow: the
    // row size above was checked with it.
    let bpp = (params.colors * params.bits_per_component)
        .div_ceil(8)
        .max(1);
    let mut padded_row = Vec::new();

    let mut unknown_tag_reported = false;
    for row_idx in 0..row_count {
        let row_start = row_idx * bytes_per_row;
        let row_data: &[u8] = if row_start + bytes_per_row <= data.len() {
            &data[row_start..row_start + bytes_per_row]
        } else {
            padded_row.clear();
            padded_row.extend_from_slice(&data[row_start..]);
            padded_row.resize(bytes_per_row, 0);
            &padded_row
        };

        // PDF 32000-1:2008 §7.4.4.4: when PNG predictors (10-15) are used on
        // encoding, every row of the filtered data carries an explicit tag
        // byte identifying the per-row algorithm. For decoding, that per-row
        // tag is authoritative regardless of whether /Predictor is 10, 11,
        // 12, 13, 14, or 15 — the numeric /Predictor only signals encoder
        // intent. Honouring the declared predictor instead of the per-row
        // tag byte produces cascade noise on producers that emit tag 0
        // (None) under a non-10 /Predictor value, which the spec permits.
        let predictor_tag = row_data[0];

        let encoded_pixels = &row_data[1..]; // Skip predictor tag

        // Decode based on predictor type
        match predictor_tag {
            0 => {
                // None: copy as-is
                output.extend_from_slice(encoded_pixels);
            },
            1 => {
                // Sub: each byte is difference from left neighbor
                decode_png_sub(encoded_pixels, &mut output, bpp);
            },
            2 => {
                // Up: each byte is difference from above neighbor
                decode_png_up(encoded_pixels, &mut output, row_idx, pixel_bytes);
            },
            3 => {
                // Average: each byte is difference from average of left and above
                decode_png_average(encoded_pixels, &mut output, row_idx, pixel_bytes, bpp);
            },
            4 => {
                // Paeth: uses Paeth predictor function
                decode_png_paeth(encoded_pixels, &mut output, row_idx, pixel_bytes, bpp);
            },
            _ => {
                // §7.4.4.4 names tags 0-4. An unknown one is read as None,
                // as the per-row tag is read elsewhere, and reported once:
                // one bad tag byte no longer discards the whole image.
                if !unknown_tag_reported {
                    unknown_tag_reported = true;
                    let message = format!(
                        "PNG predictor row tag {predictor_tag} is not one of 0-4; the row is \
                         read as None"
                    );
                    log::warn!("{message}");
                    crate::extractors::warnings::push_global_warning(
                        crate::extractors::warnings::Warning {
                            category: crate::extractors::warnings::WarningCategory::SpecViolation,
                            page: None,
                            message,
                            spec_section: Some("7.4.4.4"),
                        },
                    );
                }
                output.extend_from_slice(encoded_pixels);
            },
        }
    }

    // The padding of a short final row was for the predictor arithmetic
    // only; it is not data.
    if tail > 1 {
        output.truncate(full_rows * pixel_bytes + (tail - 1));
    }

    Ok(output)
}

/// PNG Sub predictor: each byte is the difference from the left neighbor.
fn decode_png_sub(encoded: &[u8], output: &mut Vec<u8>, bpp: usize) {
    let start_pos = output.len();

    for (i, &byte) in encoded.iter().enumerate() {
        let left = if i >= bpp {
            output[start_pos + i - bpp]
        } else {
            0
        };
        output.push(byte.wrapping_add(left));
    }
}

/// PNG Up predictor: each byte is the difference from the byte above.
fn decode_png_up(encoded: &[u8], output: &mut Vec<u8>, row_idx: usize, pixel_bytes: usize) {
    for (i, &byte) in encoded.iter().enumerate() {
        let up = if row_idx > 0 {
            output[(row_idx - 1) * pixel_bytes + i]
        } else {
            0
        };
        output.push(byte.wrapping_add(up));
    }
}

/// PNG Average predictor: each byte is the difference from the average of left and above.
fn decode_png_average(
    encoded: &[u8],
    output: &mut Vec<u8>,
    row_idx: usize,
    pixel_bytes: usize,
    bpp: usize,
) {
    let start_pos = output.len();

    for (i, &byte) in encoded.iter().enumerate() {
        let left = if i >= bpp {
            output[start_pos + i - bpp] as u16
        } else {
            0
        };

        let up = if row_idx > 0 {
            output[(row_idx - 1) * pixel_bytes + i] as u16
        } else {
            0
        };

        // The mean of two bytes is a byte.
        let avg = u8::try_from((left + up) / 2).unwrap_or(u8::MAX);
        output.push(byte.wrapping_add(avg));
    }
}

/// PNG Paeth predictor: uses the Paeth filter function.
fn decode_png_paeth(
    encoded: &[u8],
    output: &mut Vec<u8>,
    row_idx: usize,
    pixel_bytes: usize,
    bpp: usize,
) {
    let start_pos = output.len();

    for (i, &byte) in encoded.iter().enumerate() {
        let left = if i >= bpp {
            output[start_pos + i - bpp] as i16
        } else {
            0
        };

        let up = if row_idx > 0 {
            output[(row_idx - 1) * pixel_bytes + i] as i16
        } else {
            0
        };

        let up_left = if row_idx > 0 && i >= bpp {
            output[(row_idx - 1) * pixel_bytes + i - bpp] as i16
        } else {
            0
        };

        // Paeth picks one of three bytes.
        let paeth = u8::try_from(paeth_predictor(left, up, up_left)).unwrap_or(u8::MAX);
        output.push(byte.wrapping_add(paeth));
    }
}

/// Paeth predictor function from PNG specification.
fn paeth_predictor(a: i16, b: i16, c: i16) -> i16 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();

    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_an_unknown_png_row_tag_is_read_as_none() {
        let params = DecodeParams {
            predictor: 12,
            columns: 3,
            colors: 1,
            bits_per_component: 8,
        };
        let encoded = [9u8, 10, 20, 30, 2, 1, 1, 1];
        assert_eq!(decode_predictor(&encoded, &params).unwrap(), vec![10, 20, 30, 11, 21, 31]);
    }
    use super::*;

    #[test]
    fn test_no_predictor() {
        let data = b"Hello, World!";
        let params = DecodeParams {
            predictor: 1,
            ..Default::default()
        };

        let result = decode_predictor(data, &params).unwrap();
        assert_eq!(result, data);
    }

    #[test]
    fn test_png_up_predictor() {
        // Create test data: 2 rows of 5 bytes each
        // Row 0: [10, 20, 30, 40, 50] (no prediction, stays same)
        // Row 1: each byte encoded as difference from above
        let params = DecodeParams {
            predictor: 12, // PNG Up
            columns: 5,
            colors: 1,
            bits_per_component: 8,
        };

        // Encoded data: predictor tag (2 for Up) + encoded bytes
        let encoded = vec![
            2, 10, 20, 30, 40, 50, // Row 0: tag + [10, 20, 30, 40, 50]
            2, 5, 5, 5, 5, 5, // Row 1: tag + [5, 5, 5, 5, 5] = [15, 25, 35, 45, 55] decoded
        ];

        let result = decode_predictor(&encoded, &params).unwrap();

        // Expected output (without predictor tags):
        // Row 0: [10, 20, 30, 40, 50]
        // Row 1: [15, 25, 35, 45, 55]
        assert_eq!(result, vec![10, 20, 30, 40, 50, 15, 25, 35, 45, 55]);
    }

    /// §7.4.4.4: PNG Sub at 16 bits per component and three colours steps
    /// back six bytes, a whole pixel.
    #[test]
    fn test_png_sub_steps_back_one_pixel_of_16_bit_components() {
        let params = DecodeParams {
            predictor: 11,
            columns: 2,
            colors: 3,
            bits_per_component: 16,
        };
        let pixels = [1u8, 2, 3, 4, 5, 6, 11, 22, 33, 44, 55, 66];
        let mut encoded = vec![1u8];
        for i in 0..pixels.len() {
            let left = if i >= 6 { pixels[i - 6] } else { 0 };
            encoded.push(pixels[i].wrapping_sub(left));
        }
        assert_eq!(decode_predictor(&encoded, &params).unwrap(), pixels);
    }

    /// Sub-byte pixels: three 4-bit colours are 12 bits, so the predictor
    /// steps back ceil(12 / 8) = 2 bytes.
    #[test]
    fn test_png_sub_steps_back_two_bytes_for_12_bit_pixels() {
        let params = DecodeParams {
            predictor: 11,
            columns: 4,
            colors: 3,
            bits_per_component: 4,
        };
        let row = [0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC];
        let mut encoded = vec![1u8];
        for i in 0..row.len() {
            let left = if i >= 2 { row[i - 2] } else { 0 };
            encoded.push(row[i].wrapping_sub(left));
        }
        assert_eq!(decode_predictor(&encoded, &params).unwrap(), row);
    }

    /// TIFF Predictor 2 adds 16-bit components with their carry.
    #[test]
    fn test_tiff_predictor_adds_16_bit_components_with_carry() {
        let params = DecodeParams {
            predictor: 2,
            columns: 2,
            colors: 1,
            bits_per_component: 16,
        };
        // 0x00FF then 0x0101: the difference 0x0002 carries into the high byte.
        let encoded = [0x00u8, 0xFF, 0x00, 0x02];
        assert_eq!(decode_predictor(&encoded, &params).unwrap(), [0x00, 0xFF, 0x01, 0x01]);
    }

    /// TIFF Predictor 2 adds 4-bit components modulo 16, component by
    /// component, two to a byte.
    #[test]
    fn test_tiff_predictor_adds_4_bit_components() {
        let params = DecodeParams {
            predictor: 2,
            columns: 4,
            colors: 1,
            bits_per_component: 4,
        };
        // Samples 3, 5, 15, 2 stored as differences 3, 2, 10, 3 (mod 16).
        let encoded = [0x32u8, 0xA3];
        assert_eq!(decode_predictor(&encoded, &params).unwrap(), [0x35, 0xF2]);
    }

    /// TIFF Predictor 2 at one bit per component: each bit is the XOR of the
    /// stored bit and the one before it in the same colour.
    #[test]
    fn test_tiff_predictor_adds_1_bit_components() {
        let params = DecodeParams {
            predictor: 2,
            columns: 8,
            colors: 1,
            bits_per_component: 1,
        };
        // Samples 1 1 1 0 0 0 1 1 are stored as differences 1 0 0 1 0 0 1 0.
        assert_eq!(decode_predictor(&[0b1001_0010], &params).unwrap(), [0b1110_0011]);
    }

    /// Table 8 allows 1, 2, 4, 8 and 16 bits per component; another value is
    /// refused rather than decoded as whole bytes.
    #[test]
    fn test_tiff_predictor_refuses_other_bit_depths() {
        let params = DecodeParams {
            predictor: 2,
            columns: 2,
            colors: 1,
            bits_per_component: 12,
        };
        assert!(decode_predictor(&[0, 1, 2], &params).is_err());
    }

    #[test]
    fn test_bytes_per_row_calculation() {
        let params = DecodeParams {
            predictor: 12, // PNG
            columns: 5,
            colors: 1,
            bits_per_component: 8,
        };

        assert_eq!(params.bytes_per_row(), 6); // 5 pixels + 1 predictor tag
        assert_eq!(params.pixel_bytes_per_row(), 5);
    }

    #[test]
    fn test_decode_params_default() {
        let params = DecodeParams::default();
        assert_eq!(params.predictor, 1);
        assert_eq!(params.columns, 1);
        assert_eq!(params.colors, 1);
        assert_eq!(params.bits_per_component, 8);
    }

    #[test]
    fn negative_k_values_select_group_4() {
        let params = CcittParams {
            k: -2,
            ..Default::default()
        };
        assert!(params.is_group_4());
        assert!(!params.is_group_3());
    }

    /// A producer may declare `/Predictor 12` and still write tag 0 (None)
    /// on every row. The per-row tag is authoritative for decoding, so
    /// rows must be copied verbatim even when the declared /Predictor
    /// nominally says Up.
    #[test]
    fn test_png_predictor_12_respects_per_row_tag_none() {
        let params = DecodeParams {
            predictor: 12,
            columns: 5,
            colors: 1,
            bits_per_component: 8,
        };
        let encoded = vec![
            0, 10, 20, 30, 40, 50, // Row 0: tag=None, raw bytes
            0, 11, 21, 31, 41, 51, // Row 1: tag=None, raw bytes (NOT diffs vs above)
        ];
        let result = decode_predictor(&encoded, &params).unwrap();
        assert_eq!(result, vec![10, 20, 30, 40, 50, 11, 21, 31, 41, 51]);
    }

    /// Mixed per-row tags (None on row 0, Up on row 1) under a single
    /// declared /Predictor 12 must still decode correctly. The PDF spec
    /// allows the encoder to pick a different PNG filter per row.
    #[test]
    fn test_png_predictor_12_mixed_per_row_tags() {
        let params = DecodeParams {
            predictor: 12,
            columns: 5,
            colors: 1,
            bits_per_component: 8,
        };
        let encoded = vec![
            0, 10, 20, 30, 40, 50, // Row 0: None
            2, 5, 5, 5, 5, 5, // Row 1: Up → [15, 25, 35, 45, 55]
        ];
        let result = decode_predictor(&encoded, &params).unwrap();
        assert_eq!(result, vec![10, 20, 30, 40, 50, 15, 25, 35, 45, 55]);
    }

    /// 4-bit-per-component indexed image row decodes by byte; predictor
    /// framing operates at byte granularity regardless of sub-byte sample
    /// packing. Two 710-pixel 4bpc rows → 355 bytes each + 1 tag byte.
    #[test]
    fn test_png_predictor_12_4bpc_tag_none() {
        let params = DecodeParams {
            predictor: 12,
            columns: 710,
            colors: 1,
            bits_per_component: 4,
        };
        assert_eq!(params.pixel_bytes_per_row(), 355);
        assert_eq!(params.bytes_per_row(), 356);

        let mut encoded = Vec::with_capacity(356 * 2);
        encoded.push(0); // Row 0 tag: None
        encoded.extend(std::iter::repeat_n(0xFFu8, 355));
        encoded.push(0); // Row 1 tag: None (not Up)
        encoded.extend(std::iter::repeat_n(0xFFu8, 355));

        let result = decode_predictor(&encoded, &params).unwrap();
        // Both rows are pure 0xFF; an Up-cascade on row 1 would wrap to
        // 0xFE (0xFF + 0xFF). The per-row tag=None must suppress that.
        assert_eq!(result.len(), 710);
        assert!(result.iter().all(|&b| b == 0xFF));
    }
}
