use super::*;

#[test]
fn test_digits_of_every_script_are_digits() {
    for c in ['7', '٧', '۷', '७', '๗', '７', '〇', '七', '十', '万'] {
        assert!(is_digit(c), "{c}");
    }
    for c in ['a', 'я', 'の', '河', '.', '%'] {
        assert!(!is_digit(c), "{c}");
    }
}

#[test]
fn test_digits_and_numerals_have_their_values() {
    for (c, v) in [
        ('7', 7),
        ('٧', 7),
        ('७', 7),
        ('๗', 7),
        ('７', 7),
        ('၇', 7),
        ('៧', 7),
    ] {
        assert_eq!(digit_value(c), Some(v), "{c}");
    }
    assert_eq!(digit_value('a'), None);
    for (t, v) in [
        ("三", 3),
        ("十", 10),
        ("十二", 12),
        ("二十", 20),
        ("二十三", 23),
    ] {
        assert_eq!(cjk_numeral_value(t), Some(v), "{t}");
    }
    for t in ["", "河", "十十", "三四"] {
        assert_eq!(cjk_numeral_value(t), None, "{t}");
    }
}

#[test]
fn test_figures_are_read_in_every_convention() {
    for t in [
        "12",
        "1234567",
        "12,345,678",
        "12,345.67",
        "1.234.567",
        "1.234,56",
        "1 234,5",
        "1'234.5",
        "2,50,000",
        "0.69",
        "٢٣",
        "١٢٣٬٤٥٦٫٧٨",
        "२,५०,०००",
        "一二三",
        "１２．５",
    ] {
        assert!(is_magnitude(t), "{t}");
    }
}

#[test]
fn test_words_and_identifiers_are_not_figures() {
    for t in [
        "",
        "abc",
        "12a",
        "12345678",
        "1,23,4",
        "1..2",
        ".5,",
        "12,34,567,89",
        "2023-01-05",
    ] {
        assert!(!is_magnitude(t), "{t}");
    }
}
