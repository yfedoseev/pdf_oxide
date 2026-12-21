use super::*;

#[test]
fn test_kangxi_radicals() {
    // Examples from an earlier report
    assert_eq!(kangxi_to_unified('⾮'), Some('非')); // U+2FAE → U+975E
    assert_eq!(kangxi_to_unified('⽴'), Some('立')); // U+2F74 → U+7ACB
    assert_eq!(kangxi_to_unified('⼀'), Some('一')); // U+2F00 → U+4E00
    assert_eq!(kangxi_to_unified('⽅'), Some('方')); // U+2F45 → U+65B9
    assert_eq!(kangxi_to_unified('⾼'), Some('高')); // U+2FBC → U+9AD8
    assert_eq!(kangxi_to_unified('⽋'), Some('欠')); // U+2F4B → U+6B20
}

#[test]
fn test_kangxi_supplement() {
    assert_eq!(kangxi_to_unified('⺬'), Some('示')); // U+2EAC → U+793A
}

#[test]
fn test_non_kangxi() {
    assert_eq!(kangxi_to_unified('A'), None);
    assert_eq!(kangxi_to_unified('非'), None); // Already unified
    assert_eq!(kangxi_to_unified('あ'), None); // Hiragana
}

#[test]
fn test_first_and_last_radical() {
    assert_eq!(kangxi_to_unified('\u{2F00}'), Some('一')); // First radical
    assert_eq!(kangxi_to_unified('\u{2FD5}'), Some('龠')); // Last radical
}

#[test]
fn test_full_text_normalization() {
    let input = "⾮完備の場合";
    let expected = "非完備の場合";
    let result: String = input
        .chars()
        .map(|c| kangxi_to_unified(c).unwrap_or(c))
        .collect();
    assert_eq!(result, expected);
}
