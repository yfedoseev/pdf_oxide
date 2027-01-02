use super::*;

/// A content stream of `n` tokens drawn from operators that move the
/// region start (`q`, `Q`, `cm`), text and XObject positions, and
/// padding, from a fixed seed: the same stream on every run.
fn stream(n: usize, seed: u64) -> Vec<u8> {
    let tokens: [&[u8]; 14] = [
        b"q ",
        b"Q ",
        b"1 0 0 1 5 5 cm ",
        b"BT ",
        b"ET ",
        b"/Fm0 Do ",
        b"0 0 m ",
        b"(x)Tj ",
        b"q\n",
        b"/BT",
        b"(BT",
        b"Q Q ",
        b"xq ",
        b"1 cm%",
    ];
    let mut state = seed;
    let mut out = Vec::new();
    for _ in 0..n {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let pick = (state >> 33) as usize % (tokens.len() + 3);
        match tokens.get(pick) {
            Some(t) => out.extend_from_slice(t),
            // Padding of varying length, so positions fall on either
            // side of the window edge.
            None => out.extend(std::iter::repeat_n(b' ', (state >> 40) as usize % 900)),
        }
    }
    out
}

/// The positions the prescan finds: `BT` and `Do` after a delimiter.
fn text_positions(data: &[u8]) -> Vec<usize> {
    let boundary = |b: u8| {
        b.is_ascii_whitespace()
            || matches!(b, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%')
    };
    (0..data.len().saturating_sub(1))
        .filter(|&i| {
            (data[i..].starts_with(b"BT") || data[i..].starts_with(b"Do"))
                && (i == 0 || boundary(data[i - 1]))
        })
        .collect()
}

/// The batched scan gives every position the answer the scan from that
/// position alone gives.
#[test]
fn test_region_starts_found_together_match_each_found_alone() {
    for seed in 0..40 {
        let data = stream(3_000, seed);
        let positions = text_positions(&data);
        let together = find_region_starts(&data, &positions);
        for (&pos, &got) in positions.iter().zip(&together) {
            assert_eq!(got, find_region_start(&data, pos), "seed {seed}, position {pos}");
        }
    }
}

/// Text positions a few bytes apart cost each byte one read, not one per
/// position whose window covers it, whatever surrounds them.
#[test]
fn test_region_starts_of_dense_text_positions_take_one_pass() {
    for unit in [&b"BT "[..], b"/BT", b"Q BT ", b"(BT"] {
        let data = unit.repeat(600_000 / unit.len());
        let positions = text_positions(&data);
        let start = crate::test_clock::thread_cpu();
        assert_eq!(find_region_starts(&data, &positions).len(), positions.len());
        assert!(
            crate::test_clock::thread_cpu().saturating_sub(start)
                < std::time::Duration::from_secs(2),
            "{:?}: {} positions took {:?}",
            String::from_utf8_lossy(unit),
            positions.len(),
            crate::test_clock::thread_cpu().saturating_sub(start)
        );
    }
    let data = b"BT ".repeat(200_000);
    let positions = text_positions(&data);
    let start = crate::test_clock::thread_cpu();
    let starts = find_region_starts(&data, &positions);
    assert_eq!(starts.len(), positions.len());
    assert!(
        crate::test_clock::thread_cpu().saturating_sub(start) < std::time::Duration::from_secs(5),
        "{} positions took {:?}",
        positions.len(),
        crate::test_clock::thread_cpu().saturating_sub(start)
    );
}

/// A name begins at the `/` before the operator, which ends the token before it too
/// (§7.2.2).
#[test]
fn test_the_name_before_an_operator_is_the_nearest() {
    let operand = |content: &'static str| {
        let at = content.rfind("Do").expect("the operator");
        &content[find_name_operand_start(content.as_bytes(), at)..]
    };
    assert_eq!(operand("q /Fm0 Do"), "/Fm0 Do");
    assert_eq!(operand("1 0 0 1 5 5 cm/Fm0 Do"), "/Fm0 Do");
    assert_eq!(operand("/Fm1/Fm0 Do"), "/Fm0 Do");
    assert_eq!(operand("/ Do"), "/ Do");
    assert_eq!(operand("(a)Do"), "Do");
    assert_eq!(operand("cm Do"), "Do");
}
