//! The ZapfDingbats character set, ISO 32000-1:2008 Annex D.6.
//!
//! One row per glyph of the standard-14 ZapfDingbats font: its built-in code,
//! its glyph name, and the Unicode character that names the same symbol.
//! The codes and names are Annex D.6's table ("ZapfDingbats Set and
//! Encoding", `docs/spec/pdf.md`:42831); the characters are those the table
//! prints for each name, completed from the Adobe Glyph List's companion
//! ZapfDingbats list (`zapfdingbats.txt`, BSD-3-Clause) for the five whose
//! glyphs the vendored copy could not print. The fourteen bracket ornaments
//! `a85`–`a96`, `a205`, `a206` are not in Annex D.6; the font's AFM encodes
//! them at 128–141 and the glyph list names their characters.
//!
//! §9.6.6.4: a symbolic standard-14 font is decoded through its built-in
//! encoding, so [`unicode_for_code`] is the ZapfDingbats leg of that rule;
//! §9.6.6.2: a `/Differences` array names glyphs, so [`unicode_for_glyph_name`]
//! is how `/a109` becomes ♠ when the Adobe Glyph List proper has no such name.

/// `(built-in code, glyph name, character)`, in code order.
pub(crate) static ZAPF_DINGBATS: &[(u8, &str, char)] = &[
    (0x20, "space", '\u{0020}'), // space
    (0x21, "a1", '\u{2701}'),    // ✁ upper blade scissors
    (0x22, "a2", '\u{2702}'),    // ✂ black scissors
    (0x23, "a202", '\u{2703}'),  // ✃ lower blade scissors
    (0x24, "a3", '\u{2704}'),    // ✄ white scissors
    (0x25, "a4", '\u{260E}'),    // ☎ black telephone
    (0x26, "a5", '\u{2706}'),    // ✆ telephone location sign
    (0x27, "a119", '\u{2707}'),  // ✇ tape drive
    (0x28, "a118", '\u{2708}'),  // ✈ airplane
    (0x29, "a117", '\u{2709}'),  // ✉ envelope
    (0x2A, "a11", '\u{261B}'),   // ☛ black right pointing index
    (0x2B, "a12", '\u{261E}'),   // ☞ white right pointing index
    (0x2C, "a13", '\u{270C}'),   // ✌ victory hand
    (0x2D, "a14", '\u{270D}'),   // ✍ writing hand
    (0x2E, "a15", '\u{270E}'),   // ✎ lower right pencil
    (0x2F, "a16", '\u{270F}'),   // ✏ pencil
    (0x30, "a105", '\u{2710}'),  // ✐ upper right pencil
    (0x31, "a17", '\u{2711}'),   // ✑ white nib
    (0x32, "a18", '\u{2712}'),   // ✒ black nib
    (0x33, "a19", '\u{2713}'),   // ✓ check mark
    (0x34, "a20", '\u{2714}'),   // ✔ heavy check mark
    (0x35, "a21", '\u{2715}'),   // ✕ multiplication x
    (0x36, "a22", '\u{2716}'),   // ✖ heavy multiplication x
    (0x37, "a23", '\u{2717}'),   // ✗ ballot x
    (0x38, "a24", '\u{2718}'),   // ✘ heavy ballot x
    (0x39, "a25", '\u{2719}'),   // ✙ outlined greek cross
    (0x3A, "a26", '\u{271A}'),   // ✚ heavy greek cross
    (0x3B, "a27", '\u{271B}'),   // ✛ open centre cross
    (0x3C, "a28", '\u{271C}'),   // ✜ heavy open centre cross
    (0x3D, "a6", '\u{271D}'),    // ✝ latin cross
    (0x3E, "a7", '\u{271E}'),    // ✞ shadowed white latin cross
    (0x3F, "a8", '\u{271F}'),    // ✟ outlined latin cross
    (0x40, "a9", '\u{2720}'),    // ✠ maltese cross
    (0x41, "a10", '\u{2721}'),   // ✡ star of david
    (0x42, "a29", '\u{2722}'),   // ✢ four teardrop-spoked asterisk
    (0x43, "a30", '\u{2723}'),   // ✣ four balloon-spoked asterisk
    (0x44, "a31", '\u{2724}'),   // ✤ heavy four balloon-spoked asterisk
    (0x45, "a32", '\u{2725}'),   // ✥ four club-spoked asterisk
    (0x46, "a33", '\u{2726}'),   // ✦ black four pointed star
    (0x47, "a34", '\u{2727}'),   // ✧ white four pointed star
    (0x48, "a35", '\u{2605}'),   // ★ black star
    (0x49, "a36", '\u{2729}'),   // ✩ stress outlined white star
    (0x4A, "a37", '\u{272A}'),   // ✪ circled white star
    (0x4B, "a38", '\u{272B}'),   // ✫ open centre black star
    (0x4C, "a39", '\u{272C}'),   // ✬ black centre white star
    (0x4D, "a40", '\u{272D}'),   // ✭ outlined black star
    (0x4E, "a41", '\u{272E}'),   // ✮ heavy outlined black star
    (0x4F, "a42", '\u{272F}'),   // ✯ pinwheel star
    (0x50, "a43", '\u{2730}'),   // ✰ shadowed white star
    (0x51, "a44", '\u{2731}'),   // ✱ heavy asterisk
    (0x52, "a45", '\u{2732}'),   // ✲ open centre asterisk
    (0x53, "a46", '\u{2733}'),   // ✳ eight spoked asterisk
    (0x54, "a47", '\u{2734}'),   // ✴ eight pointed black star
    (0x55, "a48", '\u{2735}'),   // ✵ eight pointed pinwheel star
    (0x56, "a49", '\u{2736}'),   // ✶ six pointed black star
    (0x57, "a50", '\u{2737}'),   // ✷ eight pointed rectilinear black star
    (0x58, "a51", '\u{2738}'),   // ✸ heavy eight pointed rectilinear black star
    (0x59, "a52", '\u{2739}'),   // ✹ twelve pointed black star
    (0x5A, "a53", '\u{273A}'),   // ✺ sixteen pointed asterisk
    (0x5B, "a54", '\u{273B}'),   // ✻ teardrop-spoked asterisk
    (0x5C, "a55", '\u{273C}'),   // ✼ open centre teardrop-spoked asterisk
    (0x5D, "a56", '\u{273D}'),   // ✽ heavy teardrop-spoked asterisk
    (0x5E, "a57", '\u{273E}'),   // ✾ six petalled black and white florette
    (0x5F, "a58", '\u{273F}'),   // ✿ black florette
    (0x60, "a59", '\u{2740}'),   // ❀ white florette
    (0x61, "a60", '\u{2741}'),   // ❁ eight petalled outlined black florette
    (0x62, "a61", '\u{2742}'),   // ❂ circled open centre eight pointed star
    (0x63, "a62", '\u{2743}'),   // ❃ heavy teardrop-spoked pinwheel asterisk
    (0x64, "a63", '\u{2744}'),   // ❄ snowflake
    (0x65, "a64", '\u{2745}'),   // ❅ tight trifoliate snowflake
    (0x66, "a65", '\u{2746}'),   // ❆ heavy chevron snowflake
    (0x67, "a66", '\u{2747}'),   // ❇ sparkle
    (0x68, "a67", '\u{2748}'),   // ❈ heavy sparkle
    (0x69, "a68", '\u{2749}'),   // ❉ balloon-spoked asterisk
    (0x6A, "a69", '\u{274A}'),   // ❊ eight teardrop-spoked propeller asterisk
    (0x6B, "a70", '\u{274B}'),   // ❋ heavy eight teardrop-spoked propeller asterisk
    (0x6C, "a71", '\u{25CF}'),   // ● black circle
    (0x6D, "a72", '\u{274D}'),   // ❍ shadowed white circle
    (0x6E, "a73", '\u{25A0}'),   // ■ black square
    (0x6F, "a74", '\u{274F}'),   // ❏ lower right drop-shadowed white square
    (0x70, "a203", '\u{2750}'),  // ❐ upper right drop-shadowed white square
    (0x71, "a75", '\u{2751}'),   // ❑ lower right shadowed white square
    (0x72, "a204", '\u{2752}'),  // ❒ upper right shadowed white square
    (0x73, "a76", '\u{25B2}'),   // ▲ black up-pointing triangle
    (0x74, "a77", '\u{25BC}'),   // ▼ black down-pointing triangle
    (0x75, "a78", '\u{25C6}'),   // ◆ black diamond
    (0x76, "a79", '\u{2756}'),   // ❖ black diamond minus white x
    (0x77, "a81", '\u{25D7}'),   // ◗ right half black circle
    (0x78, "a82", '\u{2758}'),   // ❘ light vertical bar
    (0x79, "a83", '\u{2759}'),   // ❙ medium vertical bar
    (0x7A, "a84", '\u{275A}'),   // ❚ heavy vertical bar
    (0x7B, "a97", '\u{275B}'),   // ❛ heavy single turned comma quotation mark ornament
    (0x7C, "a98", '\u{275C}'),   // ❜ heavy single comma quotation mark ornament
    (0x7D, "a99", '\u{275D}'),   // ❝ heavy double turned comma quotation mark ornament
    (0x7E, "a100", '\u{275E}'),  // ❞ heavy double comma quotation mark ornament
    (0x80, "a89", '\u{2768}'),   // ❨ medium left parenthesis ornament
    (0x81, "a90", '\u{2769}'),   // ❩ medium right parenthesis ornament
    (0x82, "a93", '\u{276A}'),   // ❪ medium flattened left parenthesis ornament
    (0x83, "a94", '\u{276B}'),   // ❫ medium flattened right parenthesis ornament
    (0x84, "a91", '\u{276C}'),   // ❬ medium left-pointing angle bracket ornament
    (0x85, "a92", '\u{276D}'),   // ❭ medium right-pointing angle bracket ornament
    (0x86, "a205", '\u{276E}'),  // ❮ heavy left-pointing angle quotation mark ornament
    (0x87, "a85", '\u{276F}'),   // ❯ heavy right-pointing angle quotation mark ornament
    (0x88, "a206", '\u{2770}'),  // ❰ heavy left-pointing angle bracket ornament
    (0x89, "a86", '\u{2771}'),   // ❱ heavy right-pointing angle bracket ornament
    (0x8A, "a87", '\u{2772}'),   // ❲ light left tortoise shell bracket ornament
    (0x8B, "a88", '\u{2773}'),   // ❳ light right tortoise shell bracket ornament
    (0x8C, "a95", '\u{2774}'),   // ❴ medium left curly bracket ornament
    (0x8D, "a96", '\u{2775}'),   // ❵ medium right curly bracket ornament
    (0xA1, "a101", '\u{2761}'),  // ❡ curved stem paragraph sign ornament
    (0xA2, "a102", '\u{2762}'),  // ❢ heavy exclamation mark ornament
    (0xA3, "a103", '\u{2763}'),  // ❣ heavy heart exclamation mark ornament
    (0xA4, "a104", '\u{2764}'),  // ❤ heavy black heart
    (0xA5, "a106", '\u{2765}'),  // ❥ rotated heavy black heart bullet
    (0xA6, "a107", '\u{2766}'),  // ❦ floral heart
    (0xA7, "a108", '\u{2767}'),  // ❧ rotated floral heart bullet
    (0xA8, "a112", '\u{2663}'),  // ♣ black club suit
    (0xA9, "a111", '\u{2666}'),  // ♦ black diamond suit
    (0xAA, "a110", '\u{2665}'),  // ♥ black heart suit
    (0xAB, "a109", '\u{2660}'),  // ♠ black spade suit
    (0xAC, "a120", '\u{2460}'),  // ① circled digit one
    (0xAD, "a121", '\u{2461}'),  // ② circled digit two
    (0xAE, "a122", '\u{2462}'),  // ③ circled digit three
    (0xAF, "a123", '\u{2463}'),  // ④ circled digit four
    (0xB0, "a124", '\u{2464}'),  // ⑤ circled digit five
    (0xB1, "a125", '\u{2465}'),  // ⑥ circled digit six
    (0xB2, "a126", '\u{2466}'),  // ⑦ circled digit seven
    (0xB3, "a127", '\u{2467}'),  // ⑧ circled digit eight
    (0xB4, "a128", '\u{2468}'),  // ⑨ circled digit nine
    (0xB5, "a129", '\u{2469}'),  // ⑩ circled number ten
    (0xB6, "a130", '\u{2776}'),  // ❶ dingbat negative circled digit one
    (0xB7, "a131", '\u{2777}'),  // ❷ dingbat negative circled digit two
    (0xB8, "a132", '\u{2778}'),  // ❸ dingbat negative circled digit three
    (0xB9, "a133", '\u{2779}'),  // ❹ dingbat negative circled digit four
    (0xBA, "a134", '\u{277A}'),  // ❺ dingbat negative circled digit five
    (0xBB, "a135", '\u{277B}'),  // ❻ dingbat negative circled digit six
    (0xBC, "a136", '\u{277C}'),  // ❼ dingbat negative circled digit seven
    (0xBD, "a137", '\u{277D}'),  // ❽ dingbat negative circled digit eight
    (0xBE, "a138", '\u{277E}'),  // ❾ dingbat negative circled digit nine
    (0xBF, "a139", '\u{277F}'),  // ❿ dingbat negative circled number ten
    (0xC0, "a140", '\u{2780}'),  // ➀ dingbat circled sans-serif digit one
    (0xC1, "a141", '\u{2781}'),  // ➁ dingbat circled sans-serif digit two
    (0xC2, "a142", '\u{2782}'),  // ➂ dingbat circled sans-serif digit three
    (0xC3, "a143", '\u{2783}'),  // ➃ dingbat circled sans-serif digit four
    (0xC4, "a144", '\u{2784}'),  // ➄ dingbat circled sans-serif digit five
    (0xC5, "a145", '\u{2785}'),  // ➅ dingbat circled sans-serif digit six
    (0xC6, "a146", '\u{2786}'),  // ➆ dingbat circled sans-serif digit seven
    (0xC7, "a147", '\u{2787}'),  // ➇ dingbat circled sans-serif digit eight
    (0xC8, "a148", '\u{2788}'),  // ➈ dingbat circled sans-serif digit nine
    (0xC9, "a149", '\u{2789}'),  // ➉ dingbat circled sans-serif number ten
    (0xCA, "a150", '\u{278A}'),  // ➊ dingbat negative circled sans-serif digit one
    (0xCB, "a151", '\u{278B}'),  // ➋ dingbat negative circled sans-serif digit two
    (0xCC, "a152", '\u{278C}'),  // ➌ dingbat negative circled sans-serif digit three
    (0xCD, "a153", '\u{278D}'),  // ➍ dingbat negative circled sans-serif digit four
    (0xCE, "a154", '\u{278E}'),  // ➎ dingbat negative circled sans-serif digit five
    (0xCF, "a155", '\u{278F}'),  // ➏ dingbat negative circled sans-serif digit six
    (0xD0, "a156", '\u{2790}'),  // ➐ dingbat negative circled sans-serif digit seven
    (0xD1, "a157", '\u{2791}'),  // ➑ dingbat negative circled sans-serif digit eight
    (0xD2, "a158", '\u{2792}'),  // ➒ dingbat negative circled sans-serif digit nine
    (0xD3, "a159", '\u{2793}'),  // ➓ dingbat negative circled sans-serif number ten
    (0xD4, "a160", '\u{2794}'),  // ➔ heavy wide-headed rightwards arrow
    (0xD5, "a161", '\u{2192}'),  // → rightwards arrow
    (0xD6, "a163", '\u{2194}'),  // ↔ left right arrow
    (0xD7, "a164", '\u{2195}'),  // ↕ up down arrow
    (0xD8, "a196", '\u{2798}'),  // ➘ heavy south east arrow
    (0xD9, "a165", '\u{2799}'),  // ➙ heavy rightwards arrow
    (0xDA, "a192", '\u{279A}'),  // ➚ heavy north east arrow
    (0xDB, "a166", '\u{279B}'),  // ➛ drafting point rightwards arrow
    (0xDC, "a167", '\u{279C}'),  // ➜ heavy round-tipped rightwards arrow
    (0xDD, "a168", '\u{279D}'),  // ➝ triangle-headed rightwards arrow
    (0xDE, "a169", '\u{279E}'),  // ➞ heavy triangle-headed rightwards arrow
    (0xDF, "a170", '\u{279F}'),  // ➟ dashed triangle-headed rightwards arrow
    (0xE0, "a171", '\u{27A0}'),  // ➠ heavy dashed triangle-headed rightwards arrow
    (0xE1, "a172", '\u{27A1}'),  // ➡ black rightwards arrow
    (0xE2, "a173", '\u{27A2}'),  // ➢ three-d top-lighted rightwards arrowhead
    (0xE3, "a162", '\u{27A3}'),  // ➣ three-d bottom-lighted rightwards arrowhead
    (0xE4, "a174", '\u{27A4}'),  // ➤ black rightwards arrowhead
    (0xE5, "a175", '\u{27A5}'),  // ➥ heavy black curved downwards and rightwards arrow
    (0xE6, "a176", '\u{27A6}'),  // ➦ heavy black curved upwards and rightwards arrow
    (0xE7, "a177", '\u{27A7}'),  // ➧ squat black rightwards arrow
    (0xE8, "a178", '\u{27A8}'),  // ➨ heavy concave-pointed black rightwards arrow
    (0xE9, "a179", '\u{27A9}'),  // ➩ right-shaded white rightwards arrow
    (0xEA, "a193", '\u{27AA}'),  // ➪ left-shaded white rightwards arrow
    (0xEB, "a180", '\u{27AB}'),  // ➫ back-tilted shadowed white rightwards arrow
    (0xEC, "a199", '\u{27AC}'),  // ➬ front-tilted shadowed white rightwards arrow
    (0xED, "a181", '\u{27AD}'),  // ➭ heavy lower right-shadowed white rightwards arrow
    (0xEE, "a200", '\u{27AE}'),  // ➮ heavy upper right-shadowed white rightwards arrow
    (0xEF, "a182", '\u{27AF}'),  // ➯ notched lower right-shadowed white rightwards arrow
    (0xF1, "a201", '\u{27B1}'),  // ➱ notched upper right-shadowed white rightwards arrow
    (0xF2, "a183", '\u{27B2}'),  // ➲ circled heavy white rightwards arrow
    (0xF3, "a184", '\u{27B3}'),  // ➳ white-feathered rightwards arrow
    (0xF4, "a197", '\u{27B4}'),  // ➴ black-feathered south east arrow
    (0xF5, "a185", '\u{27B5}'),  // ➵ black-feathered rightwards arrow
    (0xF6, "a194", '\u{27B6}'),  // ➶ black-feathered north east arrow
    (0xF7, "a198", '\u{27B7}'),  // ➷ heavy black-feathered south east arrow
    (0xF8, "a186", '\u{27B8}'),  // ➸ heavy black-feathered rightwards arrow
    (0xF9, "a195", '\u{27B9}'),  // ➹ heavy black-feathered north east arrow
    (0xFA, "a187", '\u{27BA}'),  // ➺ teardrop-barbed rightwards arrow
    (0xFB, "a188", '\u{27BB}'),  // ➻ heavy teardrop-shanked rightwards arrow
    (0xFC, "a189", '\u{27BC}'),  // ➼ wedge-tailed rightwards arrow
    (0xFD, "a190", '\u{27BD}'),  // ➽ heavy wedge-tailed rightwards arrow
    (0xFE, "a191", '\u{27BE}'),  // ➾ open-outlined rightwards arrow
];

/// The character a ZapfDingbats built-in code denotes.
pub(crate) fn unicode_for_code(code: u8) -> Option<char> {
    ZAPF_DINGBATS
        .binary_search_by_key(&code, |&(c, _, _)| c)
        .ok()
        .map(|i| ZAPF_DINGBATS[i].2)
}

/// The character a ZapfDingbats glyph name (`a109`) denotes.
pub(crate) fn unicode_for_glyph_name(name: &str) -> Option<char> {
    ZAPF_DINGBATS
        .iter()
        .find(|&&(_, n, _)| n == name)
        .map(|&(_, _, ch)| ch)
}

/// The built-in code of a ZapfDingbats glyph name (`a109` is 0xAB), Annex D.6.
pub(crate) fn code_for_glyph_name(name: &str) -> Option<u8> {
    ZAPF_DINGBATS
        .iter()
        .find(|&&(_, n, _)| n == name)
        .map(|&(code, _, _)| code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_a_glyph_name_reads_back_to_its_built_in_code() {
        assert_eq!(code_for_glyph_name("a109"), Some(0xAB));
        assert_eq!(code_for_glyph_name("a112"), Some(0xA8));
        assert_eq!(code_for_glyph_name("a20"), Some(0x34));
        assert_eq!(code_for_glyph_name("alpha"), None);
        for &(code, name, _) in ZAPF_DINGBATS {
            assert_eq!(code_for_glyph_name(name), Some(code), "{name}");
        }
    }

    #[test]
    fn test_table_is_sorted_by_code_with_no_duplicate_code_or_name() {
        for w in ZAPF_DINGBATS.windows(2) {
            assert!(w[0].0 < w[1].0, "{:?} before {:?}", w[0], w[1]);
        }
        let mut names: Vec<&str> = ZAPF_DINGBATS.iter().map(|r| r.1).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ZAPF_DINGBATS.len());
    }

    #[test]
    fn test_annex_d6_spot_checks() {
        // ♠ a109 253, ① a120 254, ➾ a191 376, ✁ a1 041, ● a71 154.
        assert_eq!(unicode_for_code(0o253), Some('♠'));
        assert_eq!(unicode_for_code(0o254), Some('①'));
        assert_eq!(unicode_for_code(0o376), Some('➾'));
        assert_eq!(unicode_for_code(0o41), Some('✁'));
        assert_eq!(unicode_for_code(0o154), Some('●'));
        assert_eq!(unicode_for_code(0o360), None, "octal 360 is unencoded");
        assert_eq!(unicode_for_glyph_name("a109"), Some('♠'));
        assert_eq!(unicode_for_glyph_name("a112"), Some('♣'));
        assert_eq!(unicode_for_glyph_name("space"), Some(' '));
        assert_eq!(unicode_for_glyph_name("alpha"), None);
    }
}
