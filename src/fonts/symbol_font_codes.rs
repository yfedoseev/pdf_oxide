//! What the codes 0x80 to 0x9F show in the Wingdings fonts and Webdings.
//!
//! A program that writes such a font's text often copies its codes into
//! Unicode as they are, and these codes are C1 controls there, which show
//! nothing. Unicode has a character for each (ISO/IEC JTC1/SC2/WG2 N4384).

/// The character the font named `name` (without a subset tag) shows at `c`,
/// a code U+0080 to U+009F of its own; `None` for any other font.
pub(crate) fn wingdings_character(name: &str, c: char) -> Option<char> {
    let is = |family: &str| {
        name.split([',', '-', ' ', '_'])
            .any(|part| part.eq_ignore_ascii_case(family))
    };
    let table = if is("Wingdings2") || name.starts_with("Wingdings 2") {
        &WINGDINGS_2
    } else if is("Wingdings3") || name.starts_with("Wingdings 3") {
        &WINGDINGS_3
    } else if is("Wingdings") {
        &WINGDINGS
    } else if is("Webdings") {
        &WEBDINGS
    } else {
        return None;
    };
    let code = usize::try_from(u32::from(c)).ok()?.checked_sub(0x80)?;
    table.get(code).copied()
}

/// Its small round bullet is a middle dot, as the bullets of lists are.
#[rustfmt::skip]
const WINGDINGS: [char; 32] = [
    '\u{1F10B}', '\u{2780}', '\u{2781}', '\u{2782}', '\u{2783}', '\u{2784}', '\u{2785}', '\u{2786}',
    '\u{2787}', '\u{2788}', '\u{2789}', '\u{1F10C}', '\u{278A}', '\u{278B}', '\u{278C}', '\u{278D}',
    '\u{278E}', '\u{278F}', '\u{2790}', '\u{2791}', '\u{2792}', '\u{2793}', '\u{1F662}', '\u{1F660}',
    '\u{1F661}', '\u{1F663}', '\u{1F65E}', '\u{1F65C}', '\u{1F65D}', '\u{1F65F}', '\u{B7}', '\u{2022}',
];

#[rustfmt::skip]
const WINGDINGS_2: [char; 32] = [
    '\u{2609}', '\u{1F315}', '\u{263D}', '\u{263E}', '\u{2E3F}', '\u{271D}', '\u{1F547}', '\u{1F55C}',
    '\u{1F55D}', '\u{1F55E}', '\u{1F55F}', '\u{1F560}', '\u{1F561}', '\u{1F562}', '\u{1F563}', '\u{1F564}',
    '\u{1F565}', '\u{1F566}', '\u{1F567}', '\u{1F668}', '\u{1F669}', '\u{22C5}', '\u{1F784}', '\u{2981}',
    '\u{25CF}', '\u{25CB}', '\u{1F785}', '\u{1F787}', '\u{1F789}', '\u{2299}', '\u{29BF}', '\u{1F78C}',
];

#[rustfmt::skip]
const WINGDINGS_3: [char; 32] = [
    '\u{1F783}', '\u{2BC5}', '\u{2BC6}', '\u{2BC7}', '\u{2BC8}', '\u{2B9C}', '\u{2B9E}', '\u{2B9D}',
    '\u{2B9F}', '\u{1F810}', '\u{1F812}', '\u{1F811}', '\u{1F813}', '\u{1F814}', '\u{1F816}', '\u{1F815}',
    '\u{1F817}', '\u{1F818}', '\u{1F81A}', '\u{1F819}', '\u{1F81B}', '\u{1F81C}', '\u{1F81E}', '\u{1F81D}',
    '\u{1F81F}', '\u{1F800}', '\u{1F802}', '\u{1F801}', '\u{1F803}', '\u{1F804}', '\u{1F806}', '\u{1F805}',
];

#[rustfmt::skip]
const WEBDINGS: [char; 32] = [
    '\u{1F6B9}', '\u{1F6BA}', '\u{1F6C9}', '\u{1F6CA}', '\u{1F6BC}', '\u{1F47D}', '\u{1F3CB}', '\u{26F7}',
    '\u{1F3C2}', '\u{1F3CC}', '\u{1F3CA}', '\u{1F3C4}', '\u{1F3CD}', '\u{1F3CE}', '\u{1F698}', '\u{1F5E0}',
    '\u{1F6E2}', '\u{1F4B0}', '\u{1F3F7}', '\u{1F4B3}', '\u{1F46A}', '\u{1F5E1}', '\u{1F5E2}', '\u{1F5E3}',
    '\u{272F}', '\u{1F584}', '\u{1F585}', '\u{1F583}', '\u{1F586}', '\u{1F5B9}', '\u{1F5BA}', '\u{1F5BB}',
];
