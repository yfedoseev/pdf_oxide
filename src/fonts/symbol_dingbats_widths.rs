//! Advance widths of the standard 14 Symbol and ZapfDingbats fonts.
//!
//! ISO 32000-1:2008 §9.6.2.2: for a standard 14 font a conforming reader
//! supplies the font metrics, so `/Widths` may be omitted. These are the
//! advances of the Adobe Core 14 AFM files, by built-in code: Symbol's
//! encoding is Annex D.5, ZapfDingbats' Annex D.6 together with the fourteen
//! ornaments its AFM encodes at 128–141 (see `zapf_dingbats`). `0` marks a
//! code the encoding leaves undefined.

/// The Symbol AFM advance of built-in code `code`, in glyph-space units.
pub(crate) fn symbol_width(code: u8) -> Option<f32> {
    let w = SYMBOL[usize::from(code)];
    (w != 0).then_some(f32::from(w))
}

/// The ZapfDingbats AFM advance of built-in code `code`, in glyph-space
/// units.
pub(crate) fn zapf_dingbats_width(code: u8) -> Option<f32> {
    let w = ZAPF_DINGBATS[usize::from(code)];
    (w != 0).then_some(f32::from(w))
}

static SYMBOL: [u16; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    250, 333, 713, 500, 549, 833, 778, 439, 333, 333, 500, 549, 250, 549, 250, 278, 500, 500, 500,
    500, 500, 500, 500, 500, 500, 500, 278, 278, 549, 549, 549, 444, 549, 722, 667, 722, 612, 611,
    763, 603, 722, 333, 631, 722, 686, 889, 722, 722, 768, 741, 556, 592, 611, 690, 439, 768, 645,
    795, 611, 333, 863, 333, 658, 500, 500, 631, 549, 549, 494, 439, 521, 411, 603, 329, 603, 549,
    549, 576, 521, 549, 549, 521, 549, 603, 439, 576, 713, 686, 493, 686, 494, 480, 200, 480, 549,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 750, 620, 247, 549, 167, 713, 500, 753, 753, 753, 753, 1042, 987, 603, 987, 603, 400, 549,
    411, 549, 549, 713, 494, 460, 549, 549, 549, 549, 1000, 603, 1000, 658, 823, 686, 795, 987,
    768, 768, 823, 768, 768, 713, 713, 713, 713, 713, 713, 713, 768, 713, 790, 790, 890, 823, 549,
    250, 713, 603, 603, 1042, 987, 603, 987, 603, 494, 329, 790, 790, 786, 713, 384, 384, 384, 384,
    384, 384, 494, 494, 494, 494, 0, 329, 274, 686, 686, 686, 384, 384, 384, 384, 384, 384, 494,
    494, 494, 0,
];

static ZAPF_DINGBATS: [u16; 256] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    278, 974, 961, 974, 980, 719, 789, 790, 791, 690, 960, 939, 549, 855, 911, 933, 911, 945, 974,
    755, 846, 762, 761, 571, 677, 763, 760, 759, 754, 494, 552, 537, 577, 692, 786, 788, 788, 790,
    793, 794, 816, 823, 789, 841, 823, 833, 816, 831, 923, 744, 723, 749, 790, 792, 695, 776, 768,
    792, 759, 707, 708, 682, 701, 826, 815, 789, 789, 707, 687, 696, 689, 786, 787, 713, 791, 785,
    791, 873, 761, 762, 762, 759, 759, 892, 892, 788, 784, 438, 138, 277, 415, 392, 392, 668, 668,
    0, 390, 390, 317, 317, 276, 276, 509, 509, 410, 410, 234, 234, 334, 334, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 732, 544, 544, 910, 667, 760, 760, 776, 595, 694, 626, 788,
    788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788,
    788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788, 788,
    788, 894, 838, 1016, 458, 748, 924, 748, 918, 927, 928, 928, 834, 873, 828, 924, 924, 917, 930,
    931, 463, 883, 836, 836, 867, 867, 696, 696, 874, 0, 874, 760, 946, 771, 865, 771, 888, 967,
    888, 831, 873, 927, 970, 918, 0,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code of Annex D.5 and D.6 (and the fourteen ornaments) has an
    /// advance, and only those: 189 Symbol glyphs, 202 ZapfDingbats glyphs.
    #[test]
    fn test_tables_cover_the_built_in_encodings() {
        assert_eq!((0..=255u8).filter(|&c| symbol_width(c).is_some()).count(), 189);
        assert_eq!(
            (0..=255u8)
                .filter(|&c| zapf_dingbats_width(c).is_some())
                .count(),
            202
        );
    }

    #[test]
    fn test_sample_advances() {
        assert_eq!(symbol_width(b' '), Some(250.0));
        assert_eq!(symbol_width(b'a'), Some(631.0)); // alpha
        assert_eq!(symbol_width(b'b'), Some(549.0)); // beta
        assert_eq!(zapf_dingbats_width(b'!'), Some(974.0)); // a1
        assert_eq!(zapf_dingbats_width(b'"'), Some(961.0)); // a2
        assert_eq!(symbol_width(0x7F), None);
    }
}
