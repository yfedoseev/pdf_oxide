use super::synth::*;
use super::*;

/// `/lenIV -1` stores charstrings without encryption; 4 is the default,
/// and a declared count is used as it stands.
#[test]
fn test_len_iv_minus_one_is_charstrings_in_the_clear() {
    assert_eq!(Type1Program::len_iv(b"/Private 8 dict /lenIV -1 def /Subrs 0 array"), None);
    assert_eq!(Type1Program::len_iv(b"/Private 8 dict /lenIV 0 def"), Some(0));
    assert_eq!(Type1Program::len_iv(b"/Private 8 dict /Subrs 0 array"), Some(4));
    assert_eq!(charstring(&[1, 2, 3], None), vec![1, 2, 3]);
}

/// The `/CharStrings` count is the font's word, not a size to reserve:
/// declared as two billion over two glyphs, it reserved a map for two
/// billion entries and the allocation aborted the process.
#[test]
fn test_a_declared_charstring_count_is_not_a_reservation() {
    let pfa = build_pfa_declaring(
        &[("square", square_charstring()), (".notdef", vec![13, 14])],
        &[(65, "square")],
        2_000_000_000,
    );
    let font = Type1Program::parse(&pfa).expect("parses");
    assert_eq!(font.glyph_count(), 2);
}

#[test]
fn decrypt_inverts_encrypt() {
    let plain = b"hello charstring";
    let enc = encrypt(plain, CHARSTRING_KEY, 4);
    assert_eq!(decrypt(&enc, CHARSTRING_KEY, 4), plain.to_vec());
}

#[test]
fn a_square_charstring_becomes_a_closed_square() {
    let pfa =
        build_pfa(&[("square", square_charstring()), (".notdef", vec![13, 14])], &[(65, "square")]);
    let font = Type1Program::parse(&pfa).expect("parses");
    assert_eq!(font.builtin_encoding.get(&65).map(String::as_str), Some("square"));
    let g = font.glyph("square").expect("glyph");
    assert_eq!(g.advance, 600.0);
    assert_eq!(
        g.path,
        vec![
            PathOp::MoveTo(50.0, 0.0),
            PathOp::LineTo(550.0, 0.0),
            PathOp::LineTo(550.0, 500.0),
            PathOp::LineTo(50.0, 500.0),
            PathOp::Close,
        ]
    );
}

#[test]
fn pfb_segments_are_unwrapped() {
    let pfa = build_pfa(&[("square", square_charstring())], &[(65, "square")]);
    let eexec = find(&pfa, b"eexec", 0).unwrap() + 6;
    let (clear, rest) = pfa.split_at(eexec);
    let mut pfb = vec![0x80, 1];
    pfb.extend_from_slice(&(clear.len() as u32).to_le_bytes());
    pfb.extend_from_slice(clear);
    pfb.extend_from_slice(&[0x80, 2]);
    pfb.extend_from_slice(&(rest.len() as u32).to_le_bytes());
    pfb.extend_from_slice(rest);
    pfb.extend_from_slice(&[0x80, 3]);
    assert!(Type1Program::looks_like_type1(&pfb));
    let font = Type1Program::parse(&pfb).expect("parses PFB");
    assert!(font.has_glyph("square"));
}

/// The standard Subrs 0–3 that carry the Flex and hint-replacement
/// protocol, as every Type 1 font that uses Flex defines them.
fn standard_subrs() -> Vec<Vec<u8>> {
    // Subrs[0]: 3 0 callothersubr pop pop setcurrentpoint return
    let s0 = [num(3), num(0), vec![12, 16, 12, 17, 12, 17, 12, 33, 11]].concat();
    // Subrs[1]: 0 1 callothersubr return
    let s1 = [num(0), num(1), vec![12, 16, 11]].concat();
    // Subrs[2]: 0 2 callothersubr return
    let s2 = [num(0), num(2), vec![12, 16, 11]].concat();
    // Subrs[3]: return
    let s3 = vec![11];
    vec![s0, s1, s2, s3]
}

/// Build a PFA whose Subrs are the standard four plus `extra`.
fn build_pfa_with_subrs(glyphs: &[(&str, Vec<u8>)], subrs: &[Vec<u8>]) -> Vec<u8> {
    let mut clear = String::from(
        "%!PS-AdobeFont-1.0: TestFont\n/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n\
             /Encoding StandardEncoding def\ncurrentfile eexec\n",
    );
    let mut private =
        format!("dup /Private 8 dict dup begin\n/lenIV 4 def\n/Subrs {} array\n", subrs.len())
            .into_bytes();
    for (i, sub) in subrs.iter().enumerate() {
        let enc = encrypt(sub, CHARSTRING_KEY, 4);
        private.extend_from_slice(format!("dup {i} {} RD ", enc.len()).as_bytes());
        private.extend_from_slice(&enc);
        private.extend_from_slice(b" NP\n");
    }
    private.extend_from_slice(b"ND\nend\n");
    private.extend_from_slice(format!("/CharStrings {} dict dup begin\n", glyphs.len()).as_bytes());
    for (name, cs) in glyphs {
        let enc = encrypt(cs, CHARSTRING_KEY, 4);
        private.extend_from_slice(format!("/{name} {} RD ", enc.len()).as_bytes());
        private.extend_from_slice(&enc);
        private.extend_from_slice(b" ND\n");
    }
    private.extend_from_slice(b"end\nend\nmark currentfile closefile\n");
    let cipher = encrypt(&private, EEXEC_KEY, 4);
    clear.push_str(
        &cipher
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
    );
    clear.push_str("\n0000000000000000\ncleartomark\n");
    clear.into_bytes()
}

#[test]
fn flex_becomes_two_curves_ending_at_the_declared_point() {
    // hsbw; move to (100, 0); flex: reference point then six control /
    // end points, all relative; close.
    let mut cs = Vec::new();
    cs.extend(num(0));
    cs.extend(num(700));
    cs.push(13); // hsbw
    cs.extend(num(100));
    cs.extend(num(0));
    cs.push(21); // rmoveto (100, 0)
    cs.extend(num(1));
    cs.push(10); // 1 callsubr — flex begins
                 // reference point (+100, 0) → (200, 0)
    let pts: [(i32, i32); 7] = [
        (100, 0),   // reference (200, 0)
        (-50, 20),  // c1 (150, 20)
        (50, 30),   // c2 (200, 50)
        (50, 0),    // end1 (250, 50)
        (50, 0),    // c3 (300, 50)
        (50, -30),  // c4 (350, 20)
        (-50, -20), // end2 (300, 0)
    ];
    for (dx, dy) in pts {
        cs.extend(num(dx));
        cs.extend(num(dy));
        cs.push(21); // rmoveto
        cs.extend(num(2));
        cs.push(10); // 2 callsubr
    }
    cs.extend(num(50)); // flex depth
    cs.extend(num(300)); // end x
    cs.extend(num(0)); // end y
    cs.extend(num(0));
    cs.push(10); // 0 callsubr — flex ends
    cs.push(9); // closepath
    cs.push(14);
    let pfa = build_pfa_with_subrs(&[("f", cs)], &standard_subrs());
    let font = Type1Program::parse(&pfa).expect("parses");
    let g = font.glyph("f").expect("glyph");
    assert_eq!(
        g.path,
        vec![
            PathOp::MoveTo(100.0, 0.0),
            PathOp::CurveTo(150.0, 20.0, 200.0, 50.0, 250.0, 50.0),
            PathOp::CurveTo(300.0, 50.0, 350.0, 20.0, 300.0, 0.0),
            PathOp::Close,
        ]
    );
}

#[test]
fn seac_places_the_accent_over_the_base() {
    // `a` is a 400-wide box; `grave` a 100x100 box at the origin; `agrave`
    // composes them with the accent moved right by adx - asb and up by ady.
    let a = square_charstring(); // sbx 50, width 600, box 50..550 x 0..500
    let mut grave = Vec::new();
    grave.extend(num(0));
    grave.extend(num(300));
    grave.push(13);
    grave.extend(num(0));
    grave.extend(num(0));
    grave.push(21);
    grave.extend(num(100));
    grave.push(6);
    grave.extend(num(100));
    grave.push(7);
    grave.extend(num(-100));
    grave.push(6);
    grave.push(9);
    grave.push(14);
    // agrave: hsbw 50 600; seac asb=0 adx=200 ady=600 bchar='a'(97) achar=grave(193)
    let mut agrave = Vec::new();
    agrave.extend(num(50));
    agrave.extend(num(600));
    agrave.push(13);
    agrave.extend(num(0));
    agrave.extend(num(200));
    agrave.extend(num(600));
    agrave.extend(num(97));
    agrave.extend(num(193));
    agrave.extend([12, 6]); // seac
    let pfa =
        build_pfa_with_subrs(&[("a", a), ("grave", grave), ("agrave", agrave)], &standard_subrs());
    let font = Type1Program::parse(&pfa).expect("parses");
    let g = font.glyph("agrave").expect("glyph");
    assert_eq!(g.advance, 600.0);
    // Base square, then the accent box displaced by (50 - 0 + 200, 600).
    assert!(g.path.contains(&PathOp::MoveTo(50.0, 0.0)));
    assert!(g.path.contains(&PathOp::MoveTo(250.0, 600.0)), "{:?}", g.path);
    assert!(g.path.contains(&PathOp::LineTo(350.0, 700.0)));
}

#[test]
fn a_number_of_every_width_round_trips() {
    for v in [-1131, -500, -108, -107, 0, 107, 108, 1131, 5000, -70000] {
        let mut cs = num(v);
        cs.extend(num(0));
        cs.push(13); // hsbw with sbx = v, width 0
        cs.push(14);
        let pfa = build_pfa(&[("g", cs)], &[]);
        let font = Type1Program::parse(&pfa).unwrap();
        let g = font.glyph("g").unwrap();
        // hsbw sets x to sbx; a bare endchar leaves no path, so read it
        // back through a move.
        let _ = g;
        let mut it = Interp::new(&font);
        it.run(&font.charstrings.get("g").unwrap().bytes, 0);
        assert_eq!(it.sbx, v as f32, "value {v}");
    }
}
