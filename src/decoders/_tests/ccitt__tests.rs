use super::*;

#[test]
fn test_ccitt_decode_passthrough() {
    let decoder = CcittFaxDecoder;
    let ccitt_data = b"\x00\x01\x02\x03";
    assert_eq!(decoder.decode(ccitt_data).unwrap(), ccitt_data);
}

/// The decoder against an independent Group 4 encoder: pseudo-random
/// pages of several widths, with runs of every length class, decode to
/// the rows that were encoded.
#[test]
fn test_decoder_matches_the_reference_g4_encoder() {
    use fax::{encoder::Encoder, Color, VecWriter};
    let mut state = 0x9E37_79B9_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for width in [1u32, 7, 8, 64, 333, 1728, 2600] {
        let rows = 40u32;
        // Runs of random length, so short and long (makeup) codes both occur.
        let mut page: Vec<Vec<bool>> = Vec::new();
        for _ in 0..rows {
            let mut row = Vec::with_capacity(width as usize);
            let mut black = false;
            while row.len() < width as usize {
                let run = 1 + (next() % if next() % 5 == 0 { 900 } else { 12 }) as usize;
                row.extend(std::iter::repeat_n(black, run));
                black = !black;
            }
            row.truncate(width as usize);
            page.push(row);
        }
        let mut encoder = Encoder::new(VecWriter::new());
        for row in &page {
            let pels = row
                .iter()
                .map(|&b| if b { Color::Black } else { Color::White });
            encoder.encode_line(pels, width).unwrap();
        }
        let encoded = encoder.finish().unwrap().finish();
        let params = CcittParams {
            k: -1,
            columns: width,
            rows: Some(rows),
            ..Default::default()
        };
        let decoded = decode(&encoded, &params).unwrap();
        let row_bytes = (width as usize).div_ceil(8);
        for (y, row) in page.iter().enumerate() {
            for (x, &black) in row.iter().enumerate() {
                let bit = decoded.data[y * row_bytes + x / 8] >> (7 - x % 8) & 1 == 1;
                assert_eq!(bit, black, "width {width}, row {y}, column {x}");
            }
        }
    }
}

#[test]
fn test_ccitt_decoder_name() {
    assert_eq!(CcittFaxDecoder.name(), "CCITTFaxDecode");
}

#[test]
fn test_tables_are_prefix_free() {
    for table in [WHITE_CODES, BLACK_CODES] {
        for &(la, ca, _) in table {
            for &(lb, cb, _) in table {
                if lb > la && (cb >> (lb - la)) == ca {
                    panic!("non-prefix-free pair: ({la},{ca:b}) vs ({lb},{cb:b})");
                }
            }
        }
    }
}

fn p(params: CcittParams, bits: &str) -> Result<CcittDecoded> {
    decode(&pack(bits), &params)
}

/// The bytes of a code written in `0` and `1`.
fn pack(bits: &str) -> Vec<u8> {
    let bits: Vec<u8> = bits.bytes().filter(|b| *b != b' ').collect();
    bits.chunks(8)
        .map(|byte| {
            byte.iter()
                .enumerate()
                .fold(0, |packed, (i, bit)| packed | ((bit - b'0') << (7 - i)))
        })
        .collect()
}

/// A `/Columns` past the decoder's `u16` row geometry is refused, not
/// wrapped.
///
/// `let width = params.columns as u16` wrapped silently: 200,000 became
/// **3,392**, so `bytes_per_row` — and with it the packed size
/// [`MAX_CCITT_PACKED_BYTES`] is applied to — came from a width the file
/// never declared, and the caller then unpacked 424 bytes per row as a
/// 200,000-pixel-wide row.
///
/// A single V0 code decodes one all-white row of any width, so on the
/// wrapped build this returned `Ok` with `data.len() == 424`. That is what
/// the assertion below distinguishes: the refusal names the declared width
/// and the limit, which a decode failure never would.
#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "shows the wrap the refusal prevents"
)]
fn test_a_column_count_past_the_row_geometry_is_refused_not_wrapped() {
    assert_eq!(200_000u32 as u16, 3_392, "the wrap this test exists to prevent");
    let params = CcittParams {
        k: -1,
        columns: 200_000,
        rows: Some(1),
        ..Default::default()
    };
    let text = match p(params, "1") {
        Err(error) => format!("{error}"),
        Ok(decoded) => panic!(
            "/Columns 200000 exceeds the u16 row geometry and must be refused; \
                 decoded {} rows into {} bytes instead",
            decoded.rows_decoded,
            decoded.data.len()
        ),
    };
    assert!(
        text.contains("200000") && text.contains("65535"),
        "the refusal must name the declared width and the limit, so it \
             cannot be mistaken for a decode failure: {text}"
    );
}

#[test]
fn test_g4_all_white_row_v0() {
    // 8-wide, 1 row. V0 against the imaginary white ref → all-white row.
    let params = CcittParams {
        k: -1,
        columns: 8,
        rows: Some(1),
        ..Default::default()
    };
    let d = p(params, "1").unwrap();
    assert_eq!(d.rows_decoded, 1);
    assert_eq!(d.data, vec![0u8]); // all white
    assert!(!d.recovered_partial);
}

#[test]
fn test_g4_horizontal_white3_black2() {
    // 8-wide row: Horizontal (001) + white run 3 (1000) + black run 2 (11)
    // ⇒ transitions [3,5], leaving a0=5; a trailing V0 (1) extends the final
    // white run to the right edge, completing the row.
    let params = CcittParams {
        k: -1,
        columns: 8,
        rows: Some(1),
        ..Default::default()
    };
    let d = p(params, "001 1000 11 1").unwrap();
    // pixels: white[0..3) black[3..5) white[5..8) ⇒ 0b00011000 = 0x18
    assert_eq!(d.data, vec![0b0001_1000]);
}

#[test]
fn test_g4_negative_k_with_unknown_rows_grows_output_fallibly() {
    let params = CcittParams {
        k: -2,
        columns: 8,
        rows: None,
        ..Default::default()
    };
    let d = p(params, "001 1000 11 1 000000000001").unwrap();
    assert_eq!(d.rows_decoded, 1);
    assert_eq!(d.data, vec![0b0001_1000]);
    assert!(!d.recovered_partial);
}

/// Table 11: with `/EndOfBlock false` the end-of-block pattern does not
/// end the image; it decodes to `/Rows` lines.
#[test]
fn test_g4_end_of_block_false_reads_past_an_eofb() {
    // Row 0 all white (`1`), an EOFB, then row 1 all black (horizontal
    // mode, white run 0, black run 8).
    let bits = "1 000000000001 001 00110101 000101";
    let params = CcittParams {
        k: -1,
        columns: 8,
        rows: Some(2),
        end_of_block: false,
        ..Default::default()
    };
    let d = p(params.clone(), bits).unwrap();
    assert_eq!(d.data, vec![0x00, 0xFF]);
    assert_eq!(d.rows_decoded, 2);
    // With the default (true) the EOFB ends the image.
    let d = p(
        CcittParams {
            end_of_block: true,
            ..params
        },
        bits,
    )
    .unwrap();
    assert_eq!(d.rows_decoded, 1);
}

#[test]
fn test_g4_encoded_byte_align() {
    // Two all-white rows, each coded as a single V0 (`1`). Row 0's 1-bit
    // code is byte-padded, so the stream is [0x80, 0x80]. WITH
    // /EncodedByteAlign both rows decode; WITHOUT it the fill zeros after
    // row 0 mis-read as an invalid mode and the 2nd row is unrecoverable —
    // exactly the real-world fax-scanner failure of an earlier report.
    let aligned = CcittParams {
        k: -1,
        columns: 8,
        rows: Some(2),
        encoded_byte_align: true,
        ..Default::default()
    };
    let d = decode(&[0x80, 0x80], &aligned).unwrap();
    assert_eq!(d.rows_decoded, 2);
    assert_eq!(d.data, vec![0u8, 0u8]); // both rows white
    assert!(!d.recovered_partial);

    let unaligned = CcittParams {
        encoded_byte_align: false,
        ..aligned
    };
    let d2 = decode(&[0x80, 0x80], &unaligned).unwrap();
    // Without alignment the 2nd row can't be found → 1 row decoded, the rest
    // recovered (white-padded) — NOT a silently-blank full page.
    assert_eq!(d2.rows_decoded, 1);
    assert!(d2.recovered_partial);
}

#[test]
fn test_g4_zero_rows_errs_not_white() {
    // Garbage that cannot start a row → Err, NOT an all-white Ok buffer.
    let params = CcittParams {
        k: -1,
        columns: 8,
        rows: Some(4),
        ..Default::default()
    };
    // "000000000000000" is the EOL/EOFB region but with no valid first mode
    // before data ends → no rows.
    let d = p(params, "000000000001"); // single EOL = immediate EOFB
                                       // EOFB on the very first read → EndOfBlock with 0 rows → padded white.
                                       // That is a legitimately-blank scan, so it returns Ok(all white). A
                                       // truly undecodable stream errors instead:
    assert!(d.is_ok());
    let bad = CcittParams {
        k: -1,
        columns: 8,
        rows: Some(4),
        ..Default::default()
    };
    // 0b0000001 = Extension as the very first mode → Error, 0 rows → Err.
    assert!(p(bad, "0000001").is_err());
}

// -- Group 3 (T.4) --------------------------------------------------------

#[test]
fn test_g3_1d_all_white_row() {
    // 8-wide K=0 row: a single white run of 8 (MH code 10011).
    let params = CcittParams {
        k: 0,
        columns: 8,
        rows: Some(1),
        ..Default::default()
    };
    let d = p(params, "10011").unwrap();
    assert_eq!(d.rows_decoded, 1);
    assert_eq!(d.data, vec![0u8]); // all white
    assert!(!d.recovered_partial);
}

#[test]
fn test_g3_1d_white3_black2() {
    // 8-wide K=0 row: white run 3 (1000) + black run 2 (11) + white run 3
    // (1000) ⇒ transitions [3,5] ⇒ 0b0001_1000, identical to the G4 case.
    let params = CcittParams {
        k: 0,
        columns: 8,
        rows: Some(1),
        ..Default::default()
    };
    let d = p(params, "1000 11 1000").unwrap();
    assert_eq!(d.data, vec![0b0001_1000]);
}

#[test]
fn test_g3_1d_eol_delimited_rows() {
    // Two all-white rows, each preceded by an EOL (000000000001) as a real
    // T.4 stream emits. The EOLs must be swallowed, not mis-read as runs.
    let params = CcittParams {
        k: 0,
        columns: 8,
        rows: Some(2),
        end_of_line: true,
        ..Default::default()
    };
    let d = p(params, "000000000001 10011 000000000001 10011").unwrap();
    assert_eq!(d.rows_decoded, 2);
    assert_eq!(d.data, vec![0u8, 0u8]);
    assert!(!d.recovered_partial);
}

/// ISO 32000-1 Table 11: with `/EndOfLine true`, up to
/// `/DamagedRowsBeforeError` damaged rows are tolerated. A damaged row
/// ends at the next EOL and is replaced by the previous row, or by a
/// white row when the previous row was damaged too; decoding goes on.
/// The parameter was never read, so decoding stopped at the first
/// damaged row and the rest of the image was white.
#[test]
fn test_damaged_rows_are_tolerated_up_to_the_declared_count() {
    const EOL: &str = "000000000001";
    const ROW: &str = "1000 11 1000"; // 0b0001_1000
    const DAMAGED: &str = "000000001"; // no white code; not an EOL
    let params = |rows: u32, tolerated: u32| CcittParams {
        k: 0,
        columns: 8,
        rows: Some(rows),
        end_of_line: true,
        damaged_rows_before_error: tolerated,
        ..Default::default()
    };

    let one = format!("{EOL} {ROW} {EOL} {DAMAGED} {EOL} {ROW}");
    let d = p(params(3, 1), &one).unwrap();
    assert_eq!(d.data, vec![0x18, 0x18, 0x18], "the damaged row is the previous row");
    assert!(d.recovered_partial);

    let two = format!("{EOL} {ROW} {EOL} {DAMAGED} {EOL} {DAMAGED} {EOL} {ROW}");
    let d = p(params(4, 2), &two).unwrap();
    assert_eq!(
        d.data,
        vec![0x18, 0x18, 0x00, 0x18],
        "a damaged row after a damaged row is white"
    );

    // **The control.** None tolerated (the default): decoding stops at
    // the damaged row, and the rows after it are white padding.
    let d = p(params(3, 0), &one).unwrap();
    assert_eq!(d.data, vec![0x18, 0x00, 0x00]);
    // More damaged rows than tolerated: the second one stops it.
    let d = p(params(4, 1), &two).unwrap();
    assert_eq!(d.data, vec![0x18, 0x18, 0x00, 0x00]);
}

#[test]
fn test_g3_1d_rtc_terminates() {
    // One white row then a return-to-control (6 EOLs) ⇒ stop cleanly; the
    // declared 3rd/4th rows are white-padded, not reported as decoded.
    let params = CcittParams {
        k: 0,
        columns: 8,
        rows: Some(4),
        ..Default::default()
    };
    let rtc = "000000000001".repeat(6);
    let d = p(params, &format!("10011 {rtc}")).unwrap();
    assert_eq!(d.rows_decoded, 1);
    assert_eq!(d.data, vec![0u8; 4]); // padded to declared height
}

// Real libtiff output for one 128×64 bilevel image, encoded both ways. The
// G4 path is already trusted, so decoding the G3 (K=0) stream to the *same*
// bitmap proves the new Modified-Huffman path — this is the codestream shape
// behind the blank-page reports (K=0 / Group 3 1-D), which the in-house
// decoder previously rejected outright.
#[rustfmt::skip]
const G3_1D_STREAM: &[u8] = &[
    0,17,192,240,103,0,24,3,193,104,0,77,120,3,192,172,0,77,92,1,224,176,0,38,165,0,120,19,128,9,168,176,7,
    129,184,0,154,132,128,60,20,192,4,212,60,1,224,202,0,38,162,137,1,224,160,0,77,69,18,3,193,64,0,154,138,
    36,7,130,128,1,53,20,72,15,5,0,2,106,40,144,30,10,0,4,212,81,32,60,20,0,9,168,162,64,120,40,0,19,81,68,
    128,240,80,0,38,162,137,1,224,160,0,77,69,18,3,193,64,0,154,138,36,7,130,128,1,53,20,72,15,5,0,2,106,40,
    144,30,10,0,4,212,81,64,60,54,0,9,168,162,74,5,138,0,252,0,77,69,18,160,199,221,15,14,7,160,1,53,20,72,
    227,29,142,99,129,232,0,77,69,18,29,138,224,126,0,38,162,137,9,10,12,112,61,0,9,168,162,65,45,14,135,135,
    3,208,0,154,138,36,20,117,8,120,112,61,0,9,168,162,65,97,112,31,128,9,168,162,64,196,1,240,0,154,138,36,
    25,224,15,64,2,106,40,144,108,176,102,0,19,81,68,128,188,1,96,0,154,138,36,25,80,11,32,2,106,40,144,102,
    64,20,0,9,168,162,64,209,0,112,0,38,162,137,3,84,1,32,0,154,138,36,26,80,10,64,2,106,40,144,106,64,50,0,
    9,168,162,65,173,0,172,0,38,160,120,49,0,168,0,38,160,120,103,128,218,0,19,80,60,54,64,54,0,9,168,30,10,
    32,53,128,4,212,15,3,16,26,128,2,106,7,134,92,6,144,0,154,129,225,155,0,212,0,38,160,120,52,192,52,0,9,
    168,30,13,112,25,128,2,106,7,134,156,6,80,0,154,129,225,171,0,92,0,77,64,240,215,128,110,0,38,160,120,54,
    192,104,0,19,80,60,54,224,8,0,19,80,60,21,96,23,0,19,80,60,21,224,28,0,77,64,240,101,128,224,2,106,7,130,
    156,4,0,19,80,60,13,224,80,1,53,3,192,158,8,0,77,64,240,88,134,0,38,160,120,21,198,0,38,160,120,45,64,
];
#[rustfmt::skip]
const G4_STREAM: &[u8] = &[
    35,129,224,206,28,17,227,12,60,48,240,195,195,15,12,60,138,37,255,255,255,255,255,255,195,225,21,4,88,52,
    120,97,160,71,116,8,195,248,97,164,227,248,99,16,151,134,202,128,200,224,122,236,66,40,114,135,253,132,16,
    255,226,16,66,15,196,53,225,135,225,131,240,97,248,97,248,97,248,97,248,97,248,97,248,97,248,97,226,24,120,
    97,225,135,134,30,24,120,97,225,135,134,30,24,120,97,225,135,134,30,24,120,97,225,135,134,30,24,120,97,225,
    135,134,30,24,120,97,225,134,0,32,2,
];

#[test]
fn test_g3_1d_matches_g4_for_same_image() {
    let g3 = decode(
        G3_1D_STREAM,
        &CcittParams {
            k: 0,
            columns: 128,
            rows: Some(64),
            end_of_line: true,
            ..Default::default()
        },
    )
    .unwrap();
    let g4 = decode(
        G4_STREAM,
        &CcittParams {
            k: -1,
            columns: 128,
            rows: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(g3.rows_decoded, 64);
    assert!(!g3.recovered_partial);
    assert_eq!(g3.data.len(), 16 * 64);
    // Both encode the identical bitmap; the trusted G4 path is the oracle.
    assert_eq!(g3.data, g4.data);
    // And it is not a degenerate all-white decode.
    assert!(g3.data.iter().any(|&b| b != 0));
}

#[test]
fn test_packed_output_buffer_rejects_size_overflow() {
    let result = packed_output_buffer(usize::MAX, Some(2));
    assert!(matches!(result, Err(Error::Decode(message)) if message.contains("size overflow")));
}

/// A run of no length leaves a row where it is. A row takes no more of them than
/// its width could need, and the rows after it are read from where it ends.
#[test]
fn test_a_row_of_runs_of_no_length_ends() {
    // White 0 and black 0, of 18 bits, and nothing else.
    let bits = "00110101 0000110111 ".repeat(4 * 1_000_000);
    let data = pack(&bits);
    for k in [0, 4, -1] {
        let params = CcittParams {
            k,
            columns: 8,
            rows: Some(2),
            ..Default::default()
        };
        let mut row = Vec::new();
        let started = crate::test_clock::thread_cpu();
        let _ = decode_row_g3_1d(&mut BitReader::new(&data), 8, &mut row);
        assert_eq!(row.len(), 19);
        let _ = decode(&data, &params);
        let taken = crate::test_clock::thread_cpu().saturating_sub(started);
        assert!(taken < std::time::Duration::from_secs(2), "{k}: {taken:?}");
    }

    // Horizontal mode with two such runs, over and over.
    let data = pack(&"001 00110101 0000110111 ".repeat(1_000_000));
    let mut row = Vec::new();
    let _ = decode_row_g4(&mut BitReader::new(&data), &[], 8, &mut row);
    assert_eq!(row.len(), 20);
}

/// The tables give for each window what its first matching code in the list does.
#[test]
fn test_the_run_tables_agree_with_their_code_lists() {
    for (lookup, codes) in [(&WHITE_LOOKUP, WHITE_CODES), (&BLACK_LOOKUP, BLACK_CODES)] {
        for window in 0..1u16 << MAX_RUN_CODE_BITS {
            let begins =
                |&&(len, code, _): &&(u8, u16, u16)| window >> (MAX_RUN_CODE_BITS - len) == code;
            let listed = codes.iter().find(begins);
            let listed = listed.map_or((0, 0), |&(len, _, run)| (len, run));
            assert_eq!(lookup[usize::from(window)], listed, "{window:013b}");
        }
    }
}

/// Up to sixteen bits are read from any place, and none where fewer are left.
#[test]
fn test_bits_are_peeked_at_any_place() {
    let data = [0xA5, 0x3C, 0xF0, 0x0F, 0x96];
    let all = data
        .iter()
        .fold(0u64, |bits, &byte| bits << 8 | u64::from(byte));
    for start in 0..=40 {
        let mut reader = BitReader::new(&data);
        reader.bit = start;
        for length in 1..=16u8 {
            let n = usize::from(length);
            let expected = (start + n <= 40).then(|| all >> (40 - start - n) & ((1 << n) - 1));
            assert_eq!(reader.peek(length).map(u64::from), expected, "{n} at {start}");
        }
    }
}

/// A code is read up to the last bit of the data, and one the end cuts short is not.
#[test]
fn test_runs_are_read_to_the_end_of_the_data() {
    // Black 1216 and black 2, with one bit left.
    let data = pack("0000001110111 11 0");
    let mut reader = BitReader::new(&data);
    assert_eq!(read_run(&mut reader, false), Some(1218));
    assert_eq!(reader.remaining(), 1);
    // The first eight of the eleven bits of 1792.
    let data = pack("00000001");
    for white in [true, false] {
        let mut reader = BitReader::new(&data);
        assert_eq!(read_run(&mut reader, white), None);
        assert_eq!(reader.bit, 0);
    }
}
