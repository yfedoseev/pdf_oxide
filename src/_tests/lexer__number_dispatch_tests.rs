use super::*;

/// Debug text tells `-0.0` from `0.0` and shows the exact remainder.
fn same<T: std::fmt::Debug>(a: &T, b: &T, input: &[u8]) {
    assert_eq!(format!("{a:?}"), format!("{b:?}"), "{:?}", String::from_utf8_lossy(input));
}

fn corpus() -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let alphabet: &[u8] = b"0159+-. e/R(<>[%\n\x00\xe9";
    for &a in alphabet {
        out.push(vec![a]);
        for &b in alphabet {
            out.push(vec![a, b]);
            for &c in alphabet {
                out.push(vec![a, b, c]);
            }
        }
    }
    let long_nines = "9".repeat(400);
    for s in [
        "",
        ".",
        "-",
        "+",
        "-.",
        "+.",
        "--1",
        "-+1",
        "1.2.3",
        "1e5",
        "1E-5",
        "inf",
        "NaN",
        "-0",
        "-0.0",
        "-.0",
        "0.",
        "00.00",
        "007",
        "1x",
        "12 34",
        "5.R",
        "3 0 R",
        ".5.5",
        "0.1",
        "0.1000000000000000055511151231257827",
        "123456789012345",
        "1234567890123456",
        "123456789012345.5",
        "12345678901234.56",
        "0.000000000000001",
        "0.0000000000000001",
        "123456789012345678901234567890",
        "-123456789012345678901234567890",
        "9223372036854775807",
        "9223372036854775808",
        "-9223372036854775808",
        "-9223372036854775809",
        "99999999999999999999.5",
        "340282350000000000000000000000000000000.0",
        "1.5 2.5",
        "-3.25]",
        "4.5/Name",
        "2.0(str)",
        "+7",
        "+7.25",
        "- 5",
    ] {
        out.push(s.as_bytes().to_vec());
    }
    out.push(format!("{long_nines}.0").into_bytes());
    out.push(format!("-{long_nines}.0").into_bytes());
    out.push(format!("0.{long_nines}").into_bytes());
    out.push(long_nines.clone().into_bytes());
    // Pseudo-random numbers of every shape, with trailing text.
    let mut r: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r
    };
    for _ in 0..20_000 {
        let v = next();
        let mut s = String::new();
        match v % 4 {
            0 => s.push('-'),
            1 => s.push('+'),
            _ => {},
        }
        let int_digits = (v >> 8) % 22;
        let frac_digits = (v >> 16) % 25;
        for _ in 0..int_digits {
            s.push(char::from(b'0' + u8::try_from(next() % 10).unwrap()));
        }
        if (v >> 24) % 5 != 0 {
            s.push('.');
            for _ in 0..frac_digits {
                s.push(char::from(b'0' + u8::try_from(next() % 10).unwrap()));
            }
        }
        match (v >> 32) % 6 {
            0 => s.push_str(" 7"),
            1 => s.push(']'),
            2 => s.push('x'),
            3 => s.push_str("e3"),
            _ => {},
        }
        out.push(s.into_bytes());
    }
    out
}

#[test]
fn test_number_reading_agrees_with_the_string_reader_on_every_shape() {
    for input in corpus() {
        same(&parse_number(&input), &reference::parse_number(&input), &input);
    }
}

#[test]
fn test_token_dispatch_agrees_with_trying_every_reader_in_turn() {
    for input in corpus() {
        same(&token(&input), &reference::token(&input), &input);
        same(&token_lenient(&input), &reference::token_lenient(&input), &input);
        let mut spaced = b"  % c\n\t".to_vec();
        spaced.extend_from_slice(&input);
        same(&token(&spaced), &reference::token(&spaced), &spaced);
        same(&token_lenient(&spaced), &reference::token_lenient(&spaced), &spaced);
    }
}

fn stream_of(tokens: usize, name: bool) -> Vec<u8> {
    let mut s = Vec::new();
    for i in 0..tokens {
        if name {
            s.extend_from_slice(format!("/F{i} ").as_bytes());
        } else if i % 2 == 0 {
            s.extend_from_slice(format!("{}.{} ", i, i % 97).as_bytes());
        } else {
            s.extend_from_slice(format!("-{i} ").as_bytes());
        }
    }
    s
}

fn work(input: &[u8]) -> (usize, usize, usize) {
    probe::take();
    let (_, toks) = tokens(input).unwrap();
    let (attempts, strings) = probe::take();
    (toks.len(), attempts, strings)
}

/// Work counted, not time: a number is read by one reader, with no
/// `String` built, and the work grows in step with the token count.
#[test]
fn test_a_number_is_read_by_one_reader_and_builds_no_string() {
    let (n, attempts, strings) = work(&stream_of(1_000, false));
    let (n4, attempts4, strings4) = work(&stream_of(4_000, false));
    assert_eq!((n, n4), (1_000, 4_000));
    // `tokens` ends with one failed attempt on the empty rest.
    assert!(attempts <= n + 3, "{attempts} reader attempts for {n} numbers");
    assert!(attempts4 <= n4 + 3, "{attempts4} reader attempts for {n4} numbers");
    assert_eq!((strings, strings4), (0, 0), "a number built a String");
}

#[test]
fn test_a_name_is_read_by_one_reader() {
    let (n, attempts, _) = work(&stream_of(1_000, true));
    assert!(attempts <= n + 3, "{attempts} reader attempts for {n} names");
}
