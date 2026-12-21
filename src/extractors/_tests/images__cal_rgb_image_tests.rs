use super::*;

/// §8.6.5.3: a CalRGB image's samples go through `/Gamma` and `/Matrix`,
/// the conversion a CalRGB fill of the same values gets.
#[test]
fn cal_rgb_samples_convert_as_a_fill_does() {
    let cal = crate::color::CalRgb {
        gamma: [2.2, 2.2, 2.2],
        matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        white: crate::color::D65_WHITE,
        black: [0.0; 3],
    };
    let mut img = PdfImage::new(
        1,
        1,
        ColorSpace::CalRGB,
        8,
        ImageData::Raw {
            pixels: vec![128, 128, 128],
            format: PixelFormat::RGB,
        },
    );
    img.set_cal_rgb(cal);
    let px = img.to_dynamic_image().unwrap().to_rgb8().get_pixel(0, 0).0;
    let v = 128.0 / 255.0;
    let (x, y, z) = cal.to_xyz(v, v, v);
    let (r, g, b) = crate::color::xyz_to_srgb(x, y, z);
    let want = [r, g, b].map(|c| (c * 255.0).round() as i32);
    for (got, want) in px.iter().zip(want) {
        assert!((i32::from(*got) - want).abs() <= 1, "{px:?} vs {want:?}");
    }
    assert_ne!(px, [128, 128, 128], "the samples are converted, not passed through");
}
