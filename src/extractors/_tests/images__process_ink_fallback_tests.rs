use super::*;

/// Every no-profile CMYK path is the one process-ink model: the buffer
/// conversion, the per-pixel helper and `color::cmyk_to_rgb` agree, and
/// 100% cyan and 100% black are the inks, not `#00FFFF` and `#000000`.
#[test]
fn test_cmyk_fallbacks_share_the_process_ink_model() {
    let samples: Vec<u8> = (0..=255u8).step_by(51).collect();
    let mut buf = Vec::new();
    for &c in &samples {
        for &k in &samples {
            buf.extend_from_slice(&[c, c / 2, 255 - c, k]);
        }
    }
    let rgb = cmyk_to_rgb(&buf);
    for (px, out) in buf.chunks(4).zip(rgb.chunks(3)) {
        let (r, g, b) = crate::color::cmyk_to_rgb(
            px[0] as f32 / 255.0,
            px[1] as f32 / 255.0,
            px[2] as f32 / 255.0,
            px[3] as f32 / 255.0,
        );
        let model = [r, g, b].map(|v| (v * 255.0).round() as u8);
        assert_eq!(out, model.as_slice(), "{px:?}");
        assert_eq!(cmyk_pixel_to_rgb(px[0], px[1], px[2], px[3]), model);
    }
    assert_eq!(cmyk_pixel_to_rgb(255, 0, 0, 0), [0x00, 0xAD, 0xEF]);
    assert_eq!(cmyk_pixel_to_rgb(0, 0, 0, 255), [0x23, 0x1F, 0x20]);
}
