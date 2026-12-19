//! Image extraction from PDF XObject resources.
//!
//! This module provides functionality to extract images from PDF documents,
//! including JPEG pass-through for DCT-encoded images and raw pixel decoding
//! for other image types.
//!
//! Phase 5

use crate::error::{Error, Result};
use crate::extractors::ccitt_bilevel;
use crate::geometry::Rect;
use crate::object::ObjectRef;
use std::cmp::min;
use std::path::Path;

/// A PDF image with metadata and pixel data.
///
/// Represents an image extracted from a PDF, including dimensions,
/// color space information, and the actual image data (either JPEG
/// or raw pixels).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PdfImage {
    /// Image width in pixels
    width: u32,
    /// Image height in pixels
    height: u32,
    /// Color space of the image
    color_space: ColorSpace,
    /// Bits per color component (typically 8)
    bits_per_component: u8,
    /// Image data (JPEG or raw pixels)
    #[serde(skip_serializing_if = "ImageData::is_empty")]
    data: ImageData,
    /// Optional bounding box in PDF user space (v0.3.14)
    bbox: Option<Rect>,
    /// Rotation in degrees (v0.3.14)
    rotation_degrees: i32,
    /// Transformation matrix (v0.3.14)
    matrix: [f32; 6],
    /// CCITT decompression parameters (for 1-bit bilevel images)
    #[serde(skip)]
    ccitt_params: Option<crate::decoders::CcittParams>,
    /// Embedded ICC profile associated with the image's colour space,
    /// if any. For a plain `/ICCBased` image this is the profile from
    /// the array; for an `Indexed` image with an `ICCBased` base this
    /// is the base profile. `None` when the document only used
    /// device-dependent colour. Consumed by `save_as_*` to drive the
    /// CMYK→sRGB conversion through the CMM instead of the process-ink
    /// fallback.
    #[serde(skip)]
    icc_profile: Option<std::sync::Arc<crate::color::IccProfile>>,
    /// Rendering intent from the image dictionary's `/Intent`, or the
    /// graphics-state default per ISO 32000-1:2008 §8.6.5.8.
    rendering_intent: crate::color::RenderingIntent,
    /// The `/Lab` space's parameters when `color_space` is `Lab`: the
    /// samples are L*, a*, b* bytes and are converted to sRGB through them
    /// by `to_dynamic_image` (§8.6.5.4, Table 90; an earlier report).
    #[serde(skip)]
    lab: Option<LabParams>,
    /// The `/CalRGB` space's parameters when `color_space` is `CalRGB`: the
    /// samples are A, B, C and are converted to sRGB through its `/Gamma` and
    /// `/Matrix` by `to_dynamic_image` (§8.6.5.3), as a CalRGB fill is.
    #[serde(skip)]
    cal_rgb: Option<crate::color::CalRgb>,
    /// The `/CalGray` space's parameters when `color_space` is `CalGray`:
    /// samples convert through its `/Gamma` and `/WhitePoint` (§8.6.5.2).
    #[serde(skip)]
    cal_gray: Option<crate::color::CalGray>,
    /// Whether `data` still holds the image's raw samples, i.e. the values
    /// the image dictionary's own entries are expressed in.
    ///
    /// Consumers that range-test stored samples against dictionary values —
    /// colour-key `/Mask` (§8.9.6.4) — are only meaningful in that space.
    /// Every rescale leaves it: mapping a non-default `/Decode` into the
    /// buffer, expanding an Indexed image to palette RGB, unpacking a
    /// sub-byte sample to the 8-bit range, and collapsing a 16-bit sample to
    /// its high byte. A CCITT buffer stays raw, with its `/Decode` polarity
    /// carried separately in `ccitt_params`.
    #[serde(skip)]
    samples_are_raw: bool,
    /// Whether a non-default `/Decode` array is already mapped into `data`.
    ///
    /// Strictly narrower than `!samples_are_raw`, and not interchangeable
    /// with it: unpacking a sub-byte sample, expanding an Indexed image and
    /// reducing 16-bit samples all leave the raw space *without* folding in
    /// `/Decode`. A consumer that applies `/Decode` itself — separation-plate
    /// routing — must read this one, or it drops a map the image is still
    /// owed (e.g. a `/Decode [1 0]` inversion) on every sub-byte image.
    #[serde(skip)]
    decode_folded_in: bool,
    /// The marked-content identifier (§14.7.4.2) of the innermost marked
    /// content the page drew the image in, which ties it to a structure
    /// element.
    /// A JPX image's own opacity channel, kept when `/SMaskInData` asks for
    /// it (Table 89), one byte a pixel.
    #[serde(skip)]
    jpx_alpha: Option<Vec<u8>>,
    mcid: Option<u32>,
    /// The `/Alt` of the innermost marked-content sequence the page drew the
    /// image in (§14.9.3), when its property list carries one.
    marked_alt: Option<String>,
}

impl PdfImage {
    /// The marked-content identifier the page drew this image under, which
    /// a tagged document's structure tree maps to a structure element
    /// (§14.7.4.2); `None` outside marked content with an `/MCID`.
    pub fn mcid(&self) -> Option<u32> {
        self.mcid
    }

    /// Record the marked-content identifier the image was drawn under.
    pub(crate) fn set_mcid(&mut self, mcid: Option<u32>) {
        self.mcid = mcid;
    }

    /// The `/Alt` of the marked-content sequence the page drew this image in
    /// (ISO 32000-1:2008 §14.9.3), `None` outside one that carries it.
    pub fn marked_content_alt(&self) -> Option<&str> {
        self.marked_alt.as_deref()
    }

    pub(crate) fn set_marked_content_alt(&mut self, alt: Option<String>) {
        self.marked_alt = alt;
    }

    /// Create a new PDF image.
    pub fn new(
        width: u32,
        height: u32,
        color_space: ColorSpace,
        bits_per_component: u8,
        data: ImageData,
    ) -> Self {
        Self {
            width,
            height,
            color_space,
            bits_per_component,
            data,
            bbox: None,
            rotation_degrees: 0,
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ccitt_params: None,
            icc_profile: None,
            rendering_intent: crate::color::RenderingIntent::default(),
            samples_are_raw: true,
            decode_folded_in: false,
            jpx_alpha: None,
            lab: None,
            cal_rgb: None,
            cal_gray: None,
            mcid: None,
            marked_alt: None,
        }
    }

    /// Whether the stored samples are still in the image's raw sample space
    /// (see the field docs for what leaves it).
    pub fn samples_are_raw(&self) -> bool {
        self.samples_are_raw
    }

    /// Record that the stored samples have been transformed out of the raw
    /// sample space.
    pub(crate) fn set_samples_are_raw(&mut self, raw: bool) {
        self.samples_are_raw = raw;
    }

    /// A JPX image's own opacity channel, when `/SMaskInData` is 1 or 2.
    #[cfg(feature = "rendering")]
    pub(crate) fn jpx_alpha(&self) -> Option<&[u8]> {
        self.jpx_alpha.as_deref()
    }

    /// Whether a non-default `/Decode` is already mapped into the stored
    /// samples, so a consumer that applies `/Decode` itself must not do so
    /// again. Do not substitute `!samples_are_raw()` — see the field docs.
    pub fn decode_folded_in(&self) -> bool {
        self.decode_folded_in
    }

    /// Record that a non-default `/Decode` has been mapped into the stored
    /// samples.
    pub(crate) fn set_decode_folded_in(&mut self, folded: bool) {
        self.decode_folded_in = folded;
    }

    /// Record the `/Lab` space the samples are expressed in.
    pub(crate) fn set_lab(&mut self, lab: LabParams) {
        self.lab = Some(lab);
    }

    /// Record the `/CalGray` space the samples are expressed in.
    pub(crate) fn set_cal_gray(&mut self, cal_gray: crate::color::CalGray) {
        self.cal_gray = Some(cal_gray);
    }

    /// Convert a decoded CalGray image's samples to sRGB through the space's
    /// `/Gamma` and `/WhitePoint` (§8.6.5.2), the conversion a CalGray fill
    /// gets; any other image is returned as it is.
    fn cal_gray_to_srgb(&self, img: image::DynamicImage) -> image::DynamicImage {
        let Some(cal) = &self.cal_gray else {
            return img;
        };
        let to_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let table: Vec<[u8; 3]> = (0..=255u8)
            .map(|b| {
                let (x, y, z) = cal.to_xyz(f32::from(b) / 255.0);
                let (r, g, bl) = crate::color::xyz_to_srgb(x, y, z);
                [to_byte(r), to_byte(g), to_byte(bl)]
            })
            .collect();
        let luma = img.to_luma8();
        let (w, h) = luma.dimensions();
        let mut rgb = image::RgbImage::new(w, h);
        for (dst, src) in rgb.pixels_mut().zip(luma.pixels()) {
            dst.0 = table[usize::from(src[0])];
        }
        image::DynamicImage::ImageRgb8(rgb)
    }

    /// Record the `/CalRGB` space the samples are expressed in.
    pub(crate) fn set_cal_rgb(&mut self, cal_rgb: crate::color::CalRgb) {
        self.cal_rgb = Some(cal_rgb);
    }

    /// Convert a decoded CalRGB image's samples to sRGB through the space's
    /// `/Gamma` and `/Matrix` (§8.6.5.3), the conversion a CalRGB fill gets;
    /// any other image is returned as it is.
    fn cal_rgb_to_srgb(&self, img: image::DynamicImage) -> image::DynamicImage {
        let Some(cal) = &self.cal_rgb else {
            return img;
        };
        let mut rgb = img.to_rgb8();
        // The gamma is per channel, so each channel's 256 decoded values are
        // computed once; the matrix mixes channels and runs per pixel, and
        // the sRGB transfer curve is read from a 4096-step table.
        let decode = |g: f32| -> [f32; 256] { std::array::from_fn(|i| (i as f32 / 255.0).powf(g)) };
        let (ta, tb, tc) = (decode(cal.gamma[0]), decode(cal.gamma[1]), decode(cal.gamma[2]));
        let curve: Vec<u8> = (0..4096)
            .map(|i| {
                let u = i as f32 / 4095.0;
                let v = if u <= 0.003_130_8 {
                    12.92 * u
                } else {
                    1.055 * u.powf(1.0 / 2.4) - 0.055
                };
                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            })
            .collect();
        let encode = |lin: f32| curve[(lin.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize];
        let m = &cal.matrix;
        for p in rgb.pixels_mut() {
            let (a, b, c) = (ta[p[0] as usize], tb[p[1] as usize], tc[p[2] as usize]);
            let x = m[0] * a + m[3] * b + m[6] * c;
            let y = m[1] * a + m[4] * b + m[7] * c;
            let z = m[2] * a + m[5] * b + m[8] * c;
            let (x, y, z) = crate::color::adapt_to_d65((x, y, z), cal.white);
            let (r, g, bl) = crate::color::xyz_to_linear_srgb(x, y, z);
            p.0 = [encode(r), encode(g), encode(bl)];
        }
        image::DynamicImage::ImageRgb8(rgb)
    }

    /// Convert a decoded Lab image's samples to sRGB; any other image is
    /// returned as it is.
    ///
    /// ISO 32000-1:2008 Table 90: an image in a `/Lab` space decodes through
    /// the default `/Decode [0 100 amin amax bmin bmax]`, so a sample byte is
    /// L* on 0–100 and a*, b* across the space's `/Range`; §8.6.5.4 takes
    /// them to XYZ against `/WhitePoint` and on to the output space. The
    /// bytes were painted as R, G, B before, so a Lab photograph came out
    /// green and pink.
    fn lab_to_srgb(&self, img: image::DynamicImage) -> image::DynamicImage {
        let Some(lab) = &self.lab else {
            return img;
        };
        let mut rgb = img.to_rgb8();
        for p in rgb.pixels_mut() {
            p.0 = lab_sample_to_rgb(p[0], p[1], p[2], lab);
        }
        image::DynamicImage::ImageRgb8(rgb)
    }

    /// Create a new PDF image with spatial metadata (v0.3.14).
    pub fn with_spatial(
        width: u32,
        height: u32,
        color_space: ColorSpace,
        bits_per_component: u8,
        data: ImageData,
        bbox: Rect,
        rotation: i32,
        matrix: [f32; 6],
    ) -> Self {
        Self {
            width,
            height,
            color_space,
            bits_per_component,
            data,
            bbox: Some(bbox),
            rotation_degrees: rotation,
            matrix,
            ccitt_params: None,
            icc_profile: None,
            rendering_intent: crate::color::RenderingIntent::default(),
            samples_are_raw: true,
            decode_folded_in: false,
            jpx_alpha: None,
            lab: None,
            cal_rgb: None,
            cal_gray: None,
            mcid: None,
            marked_alt: None,
        }
    }

    /// Create a new PDF image with a bounding box (v0.3.12, convenience wrapper).
    pub fn with_bbox(
        width: u32,
        height: u32,
        color_space: ColorSpace,
        bits_per_component: u8,
        data: ImageData,
        bbox: Rect,
    ) -> Self {
        Self::with_spatial(
            width,
            height,
            color_space,
            bits_per_component,
            data,
            bbox,
            0,
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )
    }

    /// Create a new PDF image with CCITT parameters.
    pub fn with_ccitt_params(
        width: u32,
        height: u32,
        color_space: ColorSpace,
        bits_per_component: u8,
        data: ImageData,
        ccitt_params: crate::decoders::CcittParams,
    ) -> Self {
        Self {
            width,
            height,
            color_space,
            bits_per_component,
            data,
            bbox: None,
            rotation_degrees: 0,
            matrix: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            ccitt_params: Some(ccitt_params),
            icc_profile: None,
            rendering_intent: crate::color::RenderingIntent::default(),
            samples_are_raw: true,
            decode_folded_in: false,
            jpx_alpha: None,
            lab: None,
            cal_rgb: None,
            cal_gray: None,
            mcid: None,
            marked_alt: None,
        }
    }

    /// Get the image width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Get the image height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Get the image color space.
    pub fn color_space(&self) -> &ColorSpace {
        &self.color_space
    }

    /// Get bits per component.
    pub fn bits_per_component(&self) -> u8 {
        self.bits_per_component
    }

    /// Get the image data.
    pub fn data(&self) -> &ImageData {
        &self.data
    }

    /// Get the bounding box if available.
    pub fn bbox(&self) -> Option<&Rect> {
        self.bbox.as_ref()
    }

    /// Set the bounding box for this image.
    pub fn set_bbox(&mut self, bbox: Rect) {
        self.bbox = Some(bbox);
    }

    /// Get rotation in degrees.
    pub fn rotation_degrees(&self) -> i32 {
        self.rotation_degrees
    }

    /// Set rotation in degrees.
    pub fn set_rotation_degrees(&mut self, rotation: i32) {
        self.rotation_degrees = rotation;
    }

    /// Get transformation matrix.
    pub fn matrix(&self) -> [f32; 6] {
        self.matrix
    }

    /// Set transformation matrix.
    pub fn set_matrix(&mut self, matrix: [f32; 6]) {
        self.matrix = matrix;
    }

    /// Set CCITT decompression parameters for this image.
    pub fn set_ccitt_params(&mut self, params: crate::decoders::CcittParams) {
        self.ccitt_params = Some(params);
    }

    /// Get CCITT decompression parameters if available.
    pub fn ccitt_params(&self) -> Option<&crate::decoders::CcittParams> {
        self.ccitt_params.as_ref()
    }

    /// Embedded ICC profile associated with the image, if any.
    pub fn icc_profile(&self) -> Option<&std::sync::Arc<crate::color::IccProfile>> {
        self.icc_profile.as_ref()
    }

    /// Attach an ICC profile (used by extractors; colour conversion
    /// picks it up automatically when present).
    pub fn set_icc_profile(&mut self, profile: std::sync::Arc<crate::color::IccProfile>) {
        self.icc_profile = Some(profile);
    }

    /// Rendering intent — ISO 32000-1:2008 §8.6.5.8, defaults to
    /// `RelativeColorimetric`.
    pub fn rendering_intent(&self) -> crate::color::RenderingIntent {
        self.rendering_intent
    }

    /// Set the rendering intent (used by extractors when they see an
    /// explicit `/Intent` entry on the image dictionary).
    pub fn set_rendering_intent(&mut self, intent: crate::color::RenderingIntent) {
        self.rendering_intent = intent;
    }

    /// Build the source→sRGB transform from this image's embedded ICC
    /// profile (if any). Returns `None` when the image uses purely
    /// device-dependent colour, or when no profile was resolved at
    /// extraction time.
    ///
    /// The resulting transform is component-agnostic: callers pick the
    /// matching `Transform::convert_{cmyk,rgb,gray}_*` method based on
    /// the source pixel format. Used by the `decode_cmyk_jpeg_to_rgb_…`,
    /// `cmyk_to_rgb_with_transform`, and `save_raw_as_*` paths.
    fn build_icc_transform(&self) -> Option<crate::color::Transform> {
        self.icc_profile
            .as_ref()
            .map(|p| crate::color::Transform::new_srgb_target(p.clone(), self.rendering_intent))
    }

    /// Save the image as PNG format.
    pub fn save_as_png(&self, path: impl AsRef<Path>) -> Result<()> {
        match &self.data {
            ImageData::Jpeg(jpeg_data) => {
                if self.color_space.components() == 4 {
                    let transform = self.build_icc_transform();
                    let rgb = decode_cmyk_jpeg_to_rgb_with_profile(jpeg_data, transform.as_ref())?;
                    let buf = image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(
                        self.width,
                        self.height,
                        rgb,
                    )
                    .ok_or_else(|| Error::Image("Invalid CMYK image dimensions".to_string()))?;
                    buf.save_with_format(path, image::ImageFormat::Png)
                        .map_err(|e| Error::Image(format!("Failed to save PNG: {}", e)))
                } else {
                    save_jpeg_as_png(jpeg_data, path)
                }
            },
            // A CCITT buffer is still coded: decode it, or fail with the
            // decoder's error, rather than write its bytes as pixels.
            ImageData::Raw { .. } if self.ccitt_params.is_some() => self
                .to_dynamic_image()?
                .save_with_format(path, image::ImageFormat::Png)
                .map_err(|e| Error::Image(format!("Failed to save PNG: {}", e))),
            ImageData::Raw { pixels, format } => {
                // Always build the transform if a profile is present; the
                // save helper picks the right convert_* method for the
                // pixel format. RGB/Gray ICCBased samples would otherwise
                // be written as-is, which is wrong when the profile is
                // wide-gamut (Adobe RGB, ProPhoto, …) or a calibrated
                // grayscale other than sRGB gamma.
                let transform = self.build_icc_transform();
                save_raw_as_png(pixels, self.width, self.height, *format, transform.as_ref(), path)
            },
        }
    }

    /// Save the image as JPEG format.
    pub fn save_as_jpeg(&self, path: impl AsRef<Path>) -> Result<()> {
        match &self.data {
            // Pass-through for RGB / grayscale JPEGs — viewers handle those
            // uniformly. CMYK JPEGs (4-channel ColorSpace such as DeviceCMYK
            // or ICCBased N=4) must be decoded and re-encoded as RGB because
            // most viewers either fail to open CMYK JPEGs or display them
            // with inverted or washed-out colors. `decode_cmyk_jpeg_to_rgb`
            // pulls CMYK samples via `jpeg-decoder`, inspects the APP14
            // Adobe marker to detect the inverted-channel convention
            // Photoshop / InDesign / WPS write, inverts when present, then
            // does a naive CMYK→RGB conversion (full ICC profile handling
            // is a follow-up).
            ImageData::Jpeg(jpeg_data) => {
                if self.color_space.components() == 4 {
                    let transform = self.build_icc_transform();
                    let rgb = decode_cmyk_jpeg_to_rgb_with_profile(jpeg_data, transform.as_ref())?;
                    let buf = image::ImageBuffer::<image::Rgb<u8>, _>::from_raw(
                        self.width,
                        self.height,
                        rgb,
                    )
                    .ok_or_else(|| Error::Image("Invalid CMYK image dimensions".to_string()))?;
                    buf.save_with_format(path, image::ImageFormat::Jpeg)
                        .map_err(|e| Error::Image(format!("Failed to save JPEG: {}", e)))
                } else {
                    std::fs::write(path, jpeg_data).map_err(Error::from)
                }
            },
            ImageData::Raw { pixels, format } => {
                let transform = self.build_icc_transform();
                save_raw_as_jpeg(pixels, self.width, self.height, *format, transform.as_ref(), path)
            },
        }
    }

    /// Convert image to PNG bytes in memory.
    pub fn to_png_bytes(&self) -> Result<Vec<u8>> {
        use image::codecs::png::{CompressionType, FilterType, PngEncoder};
        use image::ImageEncoder;
        use std::io::Cursor;

        let mut buffer = Cursor::new(Vec::new());
        // `Adaptive` per-scanline filtering (Sub/Up/Average/Paeth) is where PNG's
        // deflate win actually comes from on photographic / scanned content; with
        // `NoFilter` deflate cannot exploit smooth gradients and the stream stays
        // near-raw. This is purely a container-size choice - the decoded pixels
        // are byte-identical either way (PNG is lossless) - so it trades a little
        // encode CPU for large size reductions (measured ~40x on flat scans).
        let encoder = PngEncoder::new_with_quality(
            &mut buffer,
            CompressionType::Default,
            FilterType::Adaptive,
        );

        match &self.data {
            ImageData::Raw { pixels, format } => {
                // In `usize`: `width * height` in `u32` overflows at 65,536².
                let expected_gray = (self.width as usize)
                    .checked_mul(self.height as usize)
                    .ok_or_else(|| {
                        Error::Encode(format!(
                            "{}x{} image has more samples than can be addressed",
                            self.width, self.height
                        ))
                    })?;
                let expected_rgb = expected_gray.saturating_mul(3);

                // A CCITT buffer is still coded, whatever its length: it goes
                // through the decoder below.
                if *format == PixelFormat::Grayscale
                    && matches!(self.color_space, ColorSpace::DeviceGray | ColorSpace::CalGray)
                    && pixels.len() == expected_gray
                    && self.ccitt_params.is_none()
                {
                    // image 0.25 changed `write_image` to take
                    // `ExtendedColorType` — `ColorType::*` now converts
                    // through `Into`. API-only change, same semantics.
                    encoder
                        .write_image(pixels, self.width, self.height, image::ColorType::L8.into())
                        .map_err(|e| Error::Encode(format!("Failed to encode PNG: {}", e)))?;
                } else if *format == PixelFormat::RGB && pixels.len() == expected_rgb {
                    encoder
                        .write_image(pixels, self.width, self.height, image::ColorType::Rgb8.into())
                        .map_err(|e| Error::Encode(format!("Failed to encode PNG: {}", e)))?;
                } else {
                    let dynamic_image = self.to_dynamic_image()?;
                    let rgb = dynamic_image.to_rgb8();
                    // `ImageBuffer::from_raw` accepts a buffer at least as long
                    // as the image needs, so a mis-declared depth can leave the
                    // RGB buffer larger than width×height×3. Reject that here
                    // with a recoverable error instead of handing the encoder a
                    // mismatched buffer, which it asserts on (panicking through
                    // the FFI boundary where callers cannot catch it).
                    if rgb.as_raw().len() != expected_rgb {
                        return Err(Error::Encode(format!(
                            "image buffer length {} does not match {}x{} RGB image ({} expected)",
                            rgb.as_raw().len(),
                            self.width,
                            self.height,
                            expected_rgb
                        )));
                    }
                    encoder
                        .write_image(
                            rgb.as_raw(),
                            self.width,
                            self.height,
                            image::ColorType::Rgb8.into(),
                        )
                        .map_err(|e| Error::Encode(format!("Failed to encode PNG: {}", e)))?;
                }
            },
            ImageData::Jpeg(_) => {
                let dynamic_image = self.to_dynamic_image()?;
                let rgb = dynamic_image.to_rgb8();
                encoder
                    .write_image(
                        rgb.as_raw(),
                        self.width,
                        self.height,
                        image::ColorType::Rgb8.into(),
                    )
                    .map_err(|e| Error::Encode(format!("Failed to encode PNG: {}", e)))?;
            },
        }

        Ok(buffer.into_inner())
    }

    /// Convert image to a base64 data URI for embedding in HTML.
    pub fn to_base64_data_uri(&self) -> Result<String> {
        use base64::{engine::general_purpose::STANDARD, Engine};

        match &self.data {
            ImageData::Jpeg(jpeg_data) => {
                let base64_str = STANDARD.encode(jpeg_data);
                Ok(format!("data:image/jpeg;base64,{}", base64_str))
            },
            ImageData::Raw { .. } => {
                let png_bytes = self.to_png_bytes()?;
                let base64_str = STANDARD.encode(&png_bytes);
                Ok(format!("data:image/png;base64,{}", base64_str))
            },
        }
    }

    /// Convert this PDF image to a `DynamicImage`.
    pub fn to_dynamic_image(&self) -> Result<image::DynamicImage> {
        self.decode_to_dynamic_image()
            .map(|img| self.lab_to_srgb(img))
            .map(|img| self.cal_rgb_to_srgb(img))
            .map(|img| self.cal_gray_to_srgb(img))
    }

    /// A decoded one- or three-component image read through its ICC
    /// profile into sRGB (§8.6.5.5); unchanged when it has no profile of
    /// that many components.
    fn icc_samples_to_srgb(&self, img: image::DynamicImage) -> image::DynamicImage {
        let Some(transform) = self.build_icc_transform() else {
            return img;
        };
        let (w, h) = (img.width(), img.height());
        let rgb = match &img {
            image::DynamicImage::ImageRgb8(buf) if transform.source_n_components() == 3 => {
                transform.convert_rgb_buffer(buf.as_raw())
            },
            image::DynamicImage::ImageLuma8(buf) if transform.source_n_components() == 1 => {
                transform.convert_gray_buffer(buf.as_raw())
            },
            _ => return img,
        };
        image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(w, h, rgb)
            .map(image::DynamicImage::ImageRgb8)
            .unwrap_or(img)
    }

    /// `to_dynamic_image` before the colour-space conversion of Lab samples.
    fn decode_to_dynamic_image(&self) -> Result<image::DynamicImage> {
        match &self.data {
            ImageData::Jpeg(jpeg_data) => {
                if self.color_space.components() == 4 {
                    // 4-component (DeviceCMYK / ICCBased N=4) JPEGs must go
                    // through the Adobe-aware CMYK path. image::load_from_memory
                    // routes them through zune-jpeg's own CMYK->RGB, which does
                    // not honor the APP14 inversion and yields near-black output
                    // (see decode_cmyk_jpeg_to_rgb_with_profile).
                    let transform = self.build_icc_transform();
                    let rgb = decode_cmyk_jpeg_to_rgb_with_profile(jpeg_data, transform.as_ref())?;
                    let (w, h) = jpeg_frame_size(jpeg_data).unwrap_or((self.width, self.height));
                    return image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(w, h, rgb)
                        .ok_or_else(|| Error::Decode("Invalid CMYK image dimensions".to_string()))
                        .map(image::DynamicImage::ImageRgb8)
                        .and_then(|img| clip_to_sample_grid(img, self.width, self.height));
                }
                log::debug!(
                    "Decoding JPEG data ({} bytes), starts with: {:02X?}",
                    jpeg_data.len(),
                    &jpeg_data[..min(jpeg_data.len(), 16)]
                );
                image::load_from_memory(jpeg_data)
                    .map_err(|e| Error::Decode(format!("Failed to decode JPEG: {}", e)))
                    .and_then(|img| clip_to_sample_grid(img, self.width, self.height))
                    .map(|img| self.icc_samples_to_srgb(img))
            },
            ImageData::Raw { pixels, format } => {
                if self.bits_per_component == 1
                    && matches!(self.color_space, ColorSpace::DeviceGray)
                    && self.ccitt_params.is_some()
                {
                    // Only genuinely CCITT-filtered images reach here — see
                    // `extract_image_from_xobject`, which sets `ccitt_params`
                    // solely when the XObject's `/Filter` is CCITTFaxDecode.
                    let Some(params) = self.ccitt_params.clone() else {
                        unreachable!("guarded by ccitt_params.is_some() above")
                    };

                    let decompressed = ccitt_bilevel::decompress_ccitt(pixels, &params)?;
                    let grayscale = ccitt_bilevel::bilevel_to_grayscale(
                        &decompressed,
                        self.width,
                        self.height,
                    )?;

                    image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(
                        self.width,
                        self.height,
                        grayscale,
                    )
                    .ok_or_else(|| Error::Decode("Invalid image dimensions".to_string()))
                    .map(image::DynamicImage::ImageLuma8)
                } else if self.bits_per_component == 1
                    && matches!(self.color_space, ColorSpace::DeviceGray)
                {
                    // Packed 1-bit DeviceGray rows, `ceil(width / 8)` bytes
                    // each, MSB first. `extract_image_from_xobject` unpacks
                    // sub-byte images to 8-bit samples (with /Decode applied)
                    // before storing, so this branch only serves externally
                    // constructed images; it unpacks with the ISO 32000-1
                    // §8.9.5.2 Table 90 default semantics: sample bit 0 ->
                    // component 0.0 (black), bit 1 -> component 1.0 (white).
                    let row_bytes = (self.width as usize).div_ceil(8);
                    let mut grayscale = Vec::with_capacity(crate::limits::sample_buffer_len(
                        self.width,
                        self.height,
                        1,
                        "1-bit grey unpack",
                    )?);
                    for row in 0..self.height as usize {
                        let row_start = row * row_bytes;
                        for col in 0..self.width as usize {
                            let byte_idx = row_start + col / 8;
                            let bit = pixels
                                .get(byte_idx)
                                .map(|b| (b >> (7 - (col % 8))) & 1)
                                .unwrap_or(1);
                            grayscale.push(if bit == 0 { 0x00 } else { 0xFF });
                        }
                    }

                    image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(
                        self.width,
                        self.height,
                        grayscale,
                    )
                    .ok_or_else(|| Error::Decode("Invalid image dimensions".to_string()))
                    .map(image::DynamicImage::ImageLuma8)
                } else {
                    match (format, self.color_space) {
                        (PixelFormat::RGB, ColorSpace::DeviceRGB) => {
                            image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(
                                self.width,
                                self.height,
                                pixels.clone(),
                            )
                            .ok_or_else(|| Error::Decode("Invalid image dimensions".to_string()))
                            .map(image::DynamicImage::ImageRgb8)
                        },
                        (PixelFormat::Grayscale, ColorSpace::DeviceGray) => {
                            image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(
                                self.width,
                                self.height,
                                pixels.clone(),
                            )
                            .ok_or_else(|| Error::Decode("Invalid image dimensions".to_string()))
                            .map(image::DynamicImage::ImageLuma8)
                        },
                        _ => {
                            // §8.6.5.5: an ICCBased space's samples are read
                            // through its profile, whatever their count.
                            let transform = self.build_icc_transform();
                            let icc = icc_matches_format(transform.as_ref(), *format);
                            let rgb_pixels = match (format, icc) {
                                (PixelFormat::Grayscale, Some(t)) => t.convert_gray_buffer(pixels),
                                (PixelFormat::Grayscale, None) => {
                                    pixels.iter().flat_map(|&g| vec![g, g, g]).collect()
                                },
                                (PixelFormat::CMYK, _) => {
                                    cmyk_to_rgb_with_transform(pixels, transform.as_ref())
                                },
                                (PixelFormat::RGB, Some(t)) => t.convert_rgb_buffer(pixels),
                                (PixelFormat::RGB, None) => pixels.clone(),
                            };
                            image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(
                                self.width,
                                self.height,
                                rgb_pixels,
                            )
                            .ok_or_else(|| Error::Decode("Invalid image dimensions".to_string()))
                            .map(image::DynamicImage::ImageRgb8)
                        },
                    }
                }
            },
        }
    }
}

/// Image data representation.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(untagged)]
pub enum ImageData {
    /// JPEG-encoded image data.
    Jpeg(Vec<u8>),
    /// Raw pixel data with a specified format.
    Raw {
        /// Raw pixel bytes.
        pixels: Vec<u8>,
        /// Pixel format (RGB, Grayscale, CMYK).
        format: PixelFormat,
    },
}

impl ImageData {
    /// Returns true if the image data is empty.
    pub fn is_empty(&self) -> bool {
        match self {
            ImageData::Jpeg(data) => data.is_empty(),
            ImageData::Raw { pixels, .. } => pixels.is_empty(),
        }
    }
}

/// PDF color space types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum ColorSpace {
    /// RGB color space (3 components).
    DeviceRGB,
    /// Grayscale color space (1 component).
    DeviceGray,
    /// CMYK color space (4 components).
    DeviceCMYK,
    /// Indexed (palette-based) color space.
    Indexed,
    /// Calibrated grayscale.
    CalGray,
    /// Calibrated RGB.
    CalRGB,
    /// CIE L*a*b* color space.
    Lab,
    /// ICC profile-based color space with N components.
    ICCBased(usize),
    /// Separation (spot color) space.
    Separation,
    /// DeviceN (multi-ink) color space.
    DeviceN,
    /// Pattern color space.
    Pattern,
}

impl ColorSpace {
    /// Returns the number of color components for this color space.
    pub fn components(&self) -> usize {
        match self {
            ColorSpace::DeviceGray => 1,
            ColorSpace::DeviceRGB => 3,
            ColorSpace::DeviceCMYK => 4,
            ColorSpace::Indexed => 1,
            ColorSpace::CalGray => 1,
            ColorSpace::CalRGB => 3,
            ColorSpace::Lab => 3,
            ColorSpace::ICCBased(n) => *n,
            ColorSpace::Separation => 1,
            ColorSpace::DeviceN => 4,
            ColorSpace::Pattern => 0,
        }
    }
}

/// Pixel format for raw image data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[allow(clippy::upper_case_acronyms)]
pub enum PixelFormat {
    /// RGB format (3 bytes per pixel).
    RGB,
    /// Grayscale format (1 byte per pixel).
    Grayscale,
    /// CMYK format (4 bytes per pixel).
    CMYK,
}

impl PixelFormat {
    /// Returns the number of bytes per pixel for this format.
    pub fn bytes_per_pixel(&self) -> usize {
        match self {
            PixelFormat::Grayscale => 1,
            PixelFormat::RGB => 3,
            PixelFormat::CMYK => 4,
        }
    }
}

fn color_space_to_pixel_format(color_space: &ColorSpace) -> PixelFormat {
    match color_space {
        ColorSpace::DeviceGray => PixelFormat::Grayscale,
        ColorSpace::DeviceRGB => PixelFormat::RGB,
        ColorSpace::DeviceCMYK => PixelFormat::CMYK,
        ColorSpace::Indexed => PixelFormat::RGB,
        ColorSpace::CalGray => PixelFormat::Grayscale,
        ColorSpace::CalRGB => PixelFormat::RGB,
        ColorSpace::Lab => PixelFormat::RGB,
        ColorSpace::ICCBased(n) => match n {
            1 => PixelFormat::Grayscale,
            3 => PixelFormat::RGB,
            4 => PixelFormat::CMYK,
            _ => PixelFormat::RGB,
        },
        ColorSpace::Separation => PixelFormat::Grayscale,
        ColorSpace::DeviceN => PixelFormat::CMYK,
        ColorSpace::Pattern => PixelFormat::RGB,
    }
}

/// Parse a ColorSpace name from a PDF object.
pub fn parse_color_space(obj: &crate::object::Object) -> Result<ColorSpace> {
    use crate::object::Object;

    match obj {
        Object::Name(name) => match name.as_str() {
            "DeviceRGB" => Ok(ColorSpace::DeviceRGB),
            "DeviceGray" => Ok(ColorSpace::DeviceGray),
            "DeviceCMYK" => Ok(ColorSpace::DeviceCMYK),
            "Pattern" => Ok(ColorSpace::Pattern),
            other => Err(Error::Image(format!("Unsupported color space: {}", other))),
        },
        Object::Array(arr) if !arr.is_empty() => {
            if let Some(name) = arr[0].as_name() {
                match name {
                    // §8.6.3: a family with no parameters may be written as
                    // an array of its name alone, as `[/Pattern]` routinely
                    // is; `[/DeviceRGB]` is the DeviceRGB family.
                    "DeviceRGB" => Ok(ColorSpace::DeviceRGB),
                    "DeviceGray" => Ok(ColorSpace::DeviceGray),
                    "DeviceCMYK" => Ok(ColorSpace::DeviceCMYK),
                    "Indexed" => Ok(ColorSpace::Indexed),
                    "CalGray" => Ok(ColorSpace::CalGray),
                    "CalRGB" => Ok(ColorSpace::CalRGB),
                    // §8.6.5.1: CalCMYK is treated as DeviceCMYK.
                    "CalCMYK" => Ok(ColorSpace::DeviceCMYK),
                    "Lab" => Ok(ColorSpace::Lab),
                    "ICCBased" => {
                        let num_components = if arr.len() > 1 {
                            if let Some(stream_dict) = arr[1].as_dict() {
                                stream_dict
                                    .get("N")
                                    .and_then(|obj| match obj {
                                        Object::Integer(n) => Some(*n as usize),
                                        _ => None,
                                    })
                                    .unwrap_or(3)
                            } else {
                                3
                            }
                        } else {
                            3
                        };
                        Ok(ColorSpace::ICCBased(num_components))
                    },
                    "Separation" => Ok(ColorSpace::Separation),
                    "DeviceN" => Ok(ColorSpace::DeviceN),
                    "Pattern" => Ok(ColorSpace::Pattern),
                    other => Err(Error::Image(format!("Unsupported array color space: {}", other))),
                }
            } else {
                Err(Error::Image("Color space array must start with a name".to_string()))
            }
        },
        _ => Err(Error::Image(format!("Invalid color space object: {:?}", obj))),
    }
}

#[cfg(test)]
mod colour_space_form_tests {
    use super::*;
    use crate::object::Object;

    /// A device family written as a one-element array is that family, as
    /// its bare name is.
    #[test]
    fn test_a_one_element_device_family_array_is_the_family() {
        for (name, family) in [
            ("DeviceRGB", ColorSpace::DeviceRGB),
            ("DeviceGray", ColorSpace::DeviceGray),
            ("DeviceCMYK", ColorSpace::DeviceCMYK),
        ] {
            let array = Object::Array(vec![Object::Name(name.to_string())]);
            assert_eq!(parse_color_space(&array).expect(name), family, "[/{name}]");
            let bare = Object::Name(name.to_string());
            assert_eq!(parse_color_space(&bare).expect(name), family, "/{name}");
        }
    }

    /// A family name the reader does not know is still refused in either
    /// form.
    #[test]
    fn test_an_unknown_family_is_refused_in_either_form() {
        let array = Object::Array(vec![Object::Name("NoSuchSpace".to_string())]);
        assert!(parse_color_space(&array).is_err());
        assert!(parse_color_space(&Object::Name("NoSuchSpace".to_string())).is_err());
    }
}

/// True when a 1-bit image's `/Decode` array is `[1 0]` (inverted) rather
/// than the DeviceGray default `[0 1]`. ISO 32000-1:2008 8.9.5.2 Table 90:
/// for a 1-bit component the default Decode maps sample 0 -> black, 1 ->
/// white; `[1 0]` reverses that (0 -> white, 1 -> black). Absent, malformed,
/// or non-inverted arrays are treated as the default (no inversion).
fn decode_array_inverts_1bpc(decode: Option<&crate::object::Object>) -> bool {
    let arr = match decode.and_then(|o| o.as_array()) {
        Some(a) if a.len() == 2 => a,
        _ => return false,
    };
    let as_num =
        |o: &crate::object::Object| o.as_integer().map(|i| i as f64).or_else(|| o.as_real());
    matches!((as_num(&arr[0]), as_num(&arr[1])), (Some(lo), Some(hi)) if lo > hi)
}

/// Per-component `(Dmin, Dmax)` pairs from a `/Decode` array, or `None` when
/// the array is absent or does not hold `2 × ncomp` numbers.
/// The number of inks a `/DeviceN` colour space names (ISO 32000-1 §8.6.6.5,
/// `[/DeviceN names alternate tint]`), or `None` for any other space.
///
/// `ColorSpace::DeviceN` is a unit variant: the parser keeps the tag and drops
/// the name array, so `components()` can only answer a flat 4. Sample geometry
/// needs the true count, and 4 is merely the most common one.
/// The palette an Indexed image's raw samples address once its `/Decode`
/// applies (ISO 32000-1:2008 §8.9.5.2, Table 90): raw sample `r` names the
/// index `Dmin + r · (Dmax − Dmin) / (2^bpc − 1)`, rounded and held to the
/// palette, so entry `r` of the result is that index's entry. `None` when
/// `/Decode` is absent, malformed or the default `[0 2^bpc−1]`, or the depth
/// is not an Indexed one.
fn palette_under_decode(
    palette: &[u8],
    base_fmt: PixelFormat,
    bpc: u8,
    decode: Option<&crate::object::Object>,
) -> Option<Vec<u8>> {
    if !matches!(bpc, 1 | 2 | 4 | 8) {
        return None;
    }
    let max = (1u32 << bpc) - 1;
    let (lo, hi) = decode_ranges(decode, 1)?[0];
    if (lo, hi) == (0.0, max as f32) {
        return None;
    }
    let stride = base_fmt.bytes_per_pixel();
    let entries = palette.len() / stride;
    if entries == 0 {
        return None;
    }
    let mut out = Vec::with_capacity((max as usize + 1) * stride);
    for r in 0..=max {
        let index = (lo + r as f32 * (hi - lo) / max as f32).round();
        let index = (index.max(0.0) as usize).min(entries - 1);
        out.extend_from_slice(&palette[index * stride..(index + 1) * stride]);
    }
    Some(out)
}

/// `data` padded with zero bytes to the `height` rows of `width` samples of
/// `ncomp` components at `bpc` bits that the image declares, with a warning.
/// Left as it is when it is long enough, at a depth the spec does not define,
/// when the declared size is past the decode limit, or when the data is less
/// than a 1024th of it — the most a Deflate stream can expand — so a stream
/// of a few bytes cannot claim a buffer of hundreds of megabytes. The length
/// checks downstream then reject it as before.
/// The bytes of one stored row of samples (ISO 32000-1:2008 §8.9.3): `width` x
/// `ncomp` components x `bpc` bits, padded to a whole byte; `u32::MAX` past it.
fn stored_row_bytes(width: u32, ncomp: usize, bpc: u8) -> u32 {
    let bits = u64::from(width)
        .saturating_mul(ncomp.max(1) as u64)
        .saturating_mul(u64::from(bpc.max(1)));
    u32::try_from(bits.div_ceil(8)).unwrap_or(u32::MAX)
}

fn pad_short_samples(mut data: Vec<u8>, width: u32, height: u32, ncomp: usize, bpc: u8) -> Vec<u8> {
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
        return data;
    }
    let row_bits = (width as usize)
        .checked_mul(ncomp)
        .and_then(|n| n.checked_mul(usize::from(bpc)));
    let Some(row_bytes) = row_bits.map(|b| b.div_ceil(8)) else {
        return data;
    };
    let needed = match crate::limits::sample_buffer_len(row_bytes as u32, height, 1, "short image")
    {
        Ok(n) if u32::try_from(row_bytes).is_ok() => n,
        _ => return data,
    };
    if data.len().saturating_mul(1024) < needed {
        log::warn!(
            "image data is {} bytes, under a 1024th of the {needed} its {width}x{height} \
             samples need; not padding",
            data.len()
        );
    } else if data.len() < needed {
        log::warn!(
            "image data is {} bytes, short of the {needed} its {width}x{height} samples need; \
             padding with zeros",
            data.len()
        );
        data.resize(needed, 0);
    }
    data
}

fn devicen_ink_count(cs_obj: &crate::object::Object) -> Option<usize> {
    let arr = cs_obj.as_array()?;
    if !matches!(arr.first(), Some(crate::object::Object::Name(n)) if n == "DeviceN") {
        return None;
    }
    match arr.get(1)? {
        crate::object::Object::Array(names) if !names.is_empty() => Some(names.len()),
        _ => None,
    }
}

/// A `/Separation` or `/DeviceN` colour space resolved far enough to convert
/// image samples with it.
///
/// ISO 32000-1:2008 §8.6.6.4 for `/Separation` and §8.6.6.5 for `/DeviceN`
/// give both spaces the same shape — `[/Separation name alternate tint]`,
/// `[/DeviceN names alternate tint attributes?]` — and §8.6.6.5 says what the
/// tint transform is for (`docs/spec/pdf.md:11390`):
///
/// > tintTransform shall be a function ... During subsequent painting
/// > operations, an application calls this function to transform a tint value
/// > into colour component values in the alternate space.
///
/// So the samples of such an image are ink tints, not colour: painting them
/// directly is not an approximation of the colour, it is a different colour
/// space. This carries what is needed to do the transform.
struct TintTransform<'d> {
    /// Ink components each source sample carries: `names.len()` for
    /// `/DeviceN`, always 1 for `/Separation`.
    inks: usize,
    /// The space the transform maps into.
    alternate: ColorSpace,
    /// Stored layout for `alternate`, and so the output stride.
    alternate_format: PixelFormat,
    /// The tint transform, of any function type (Table 38), evaluated through
    /// the one function evaluator every other path uses.
    function: crate::object::Object,
    /// Its sample stream or program, decoded once for the whole image.
    prepared: crate::functions::pdf_function::PreparedFunction,
    doc: &'d crate::document::PdfDocument,
}

/// Distinct ink tuples evaluated before the conversion gives up.
///
/// The per-pixel loop is memoised on the ink tuple, so this caps the *work*
/// rather than the image size: a smooth 256×256 gradient evaluates tens of
/// thousands of distinct colours, while a 25-megapixel scan of a two-ink
/// duotone evaluates a few hundred. A photographic multi-ink image can exceed
/// it, and then the image is left alone — a slow correct render is not worth
/// an unbounded one, and the alternative is not a wrong colour but the
/// behaviour that shipped before.
///
/// An evaluation of a sampled transform reads up to 2^inks grid corners, so
/// past two inks the cap halves with each further ink, keeping the corner
/// reads per image bounded as well.
const MAX_TINT_EVALUATIONS: usize = 1 << 18;

/// Inks that fit in the `u64` memo key. A `/DeviceN` naming more than eight
/// colorants is not converted.
const MAX_MEMOISED_INKS: usize = 8;

/// Read `[/Separation name alternate tint]` or
/// `[/DeviceN names alternate tint …]` into a [`TintTransform`].
///
/// Returns `None` for any other colour space, for a malformed array, and for a
/// tint transform this path cannot evaluate. Every `None` means "leave the
/// image as it is"; none of them means "paint something else".
fn resolve_tint_transform<'d>(
    doc: Option<&'d crate::document::PdfDocument>,
    cs_obj: &crate::object::Object,
) -> Option<TintTransform<'d>> {
    use crate::object::Object;

    let arr = cs_obj.as_array()?;
    let inks = match arr.first()? {
        Object::Name(n) if n == "Separation" => 1,
        Object::Name(n) if n == "DeviceN" => match arr.get(1)? {
            Object::Array(names) if !names.is_empty() => names.len(),
            _ => return None,
        },
        _ => return None,
    };
    if inks > MAX_MEMOISED_INKS {
        return None;
    }

    let resolve = |obj: &Object| -> Option<Object> {
        match obj {
            Object::Reference(_) => doc.and_then(|d| d.resolve_object(obj).ok()),
            other => Some(other.clone()),
        }
    };

    // An `/ICCBased` alternate names its profile stream, which documents hold
    // at a reference; the profile's `/N` (§8.6.5.5) is in that stream's
    // dictionary, so it is read before the space is, or the count is taken
    // for three.
    let alternate = match resolve(arr.get(2)?)? {
        Object::Array(mut parts) if matches!(parts.first(), Some(Object::Name(n)) if n == "ICCBased") =>
        {
            if let Some(profile) = parts.get(1).and_then(&resolve) {
                parts[1] = profile;
            }
            Object::Array(parts)
        },
        other => other,
    };
    let alternate = parse_color_space(&alternate).ok()?;
    // `Pattern` has no components and `Indexed` needs a palette this path does
    // not carry; both are illegal as an alternate space (§8.6.6.4 requires a
    // device or CIE-based space) and neither has a sample layout to write into.
    let alternate_format = match alternate {
        ColorSpace::Pattern | ColorSpace::Indexed | ColorSpace::Lab => return None,
        other => color_space_to_pixel_format(&other),
    };

    let doc = doc?;
    let function = resolve(arr.get(3)?)?;
    let dict = function.as_dict()?;
    // §7.10.1: a function has as many inputs as /Domain has pairs. A tint
    // transform takes one per ink; any other count is malformed and the image
    // is left as it is.
    let domain_len = dict
        .get("Domain")
        .and_then(|d| doc.resolve_object(d).ok())
        .and_then(|d| d.as_array().map(Vec::len))?;
    if domain_len != 2 * inks {
        return None;
    }
    if !matches!(dict.get("FunctionType").and_then(|o| o.as_integer()), Some(0 | 2 | 3 | 4)) {
        return None;
    }
    // A transform gives one value per component of the alternate space
    // (§8.6.6.4). One whose /Range gives another count would be written into
    // the wrong components; it is left alone, and said so.
    let outputs = dict
        .get("Range")
        .and_then(|r| doc.resolve_object(r).ok())
        .and_then(|r| r.as_array().map(|a| a.len() / 2));
    if let Some(outputs) = outputs {
        if outputs != alternate_format.bytes_per_pixel() {
            log::warn!(
                "tint transform gives {outputs} components, its alternate space takes {}; \
                 the image is not converted",
                alternate_format.bytes_per_pixel()
            );
            return None;
        }
    }
    let prepared = crate::functions::pdf_function::prepare_function(&function, doc);

    Some(TintTransform {
        inks,
        alternate,
        alternate_format,
        function,
        prepared,
        doc,
    })
}

impl TintTransform<'_> {
    /// Map one ink tuple, each component in `0..=255`, to the alternate
    /// space's bytes. `None` when the function fails at run time.
    fn evaluate(&self, inks: &[u8]) -> Option<Vec<u8>> {
        let out_len = self.alternate_format.bytes_per_pixel();
        let tints: Vec<f32> = inks.iter().map(|&b| f32::from(b) / 255.0).collect();
        let values = crate::functions::pdf_function::eval_pdf_function(
            &self.function,
            self.doc,
            &tints,
            &self.prepared,
        )?;
        // A tint transform gives one value per component of its alternate
        // space. Fewer would have to be padded and more cut short, and either
        // invents a colour (four CMYK values cut to three are painted as RGB),
        // so the image is left alone instead. This holds for every function
        // type, with or without a /Range.
        if values.len() != out_len {
            return None;
        }
        Some(
            values
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                .collect(),
        )
    }
}

/// Convert interleaved ink samples into the alternate space.
///
/// `samples` must hold exactly `width × height × tint.inks` bytes — one 8-bit
/// byte per ink, which is the contract the unpacker upholds. Returns `None`
/// without touching anything when the buffer is not in that shape, when the
/// work cap fires, or when the function fails; the caller then keeps the
/// samples it had.
fn apply_tint_transform(
    samples: &[u8],
    width: u32,
    height: u32,
    tint: &TintTransform<'_>,
) -> Option<Vec<u8>> {
    let pixels = (width as usize).checked_mul(height as usize)?;
    if samples.len() != pixels.checked_mul(tint.inks)? {
        return None;
    }
    let out_len = tint.alternate_format.bytes_per_pixel();
    let mut out = Vec::with_capacity(pixels.checked_mul(out_len)?);
    let max_evaluations = MAX_TINT_EVALUATIONS >> tint.inks.saturating_sub(2);
    let mut memo: std::collections::HashMap<u64, Vec<u8>> = std::collections::HashMap::new();
    for chunk in samples.chunks_exact(tint.inks) {
        let key = chunk.iter().fold(0u64, |acc, &b| (acc << 8) | u64::from(b));
        if let Some(cached) = memo.get(&key) {
            out.extend_from_slice(cached);
            continue;
        }
        if memo.len() >= max_evaluations {
            return None;
        }
        let value = tint.evaluate(chunk)?;
        out.extend_from_slice(&value);
        memo.insert(key, value);
    }
    Some(out)
}

pub(crate) fn decode_ranges(
    decode: Option<&crate::object::Object>,
    ncomp: usize,
) -> Option<Vec<(f32, f32)>> {
    let arr = decode.and_then(|o| o.as_array())?;
    if arr.len() != ncomp * 2 {
        return None;
    }
    let as_num =
        |o: &crate::object::Object| o.as_integer().map(|i| i as f64).or_else(|| o.as_real());
    let mut out = Vec::with_capacity(ncomp);
    for pair in arr.as_chunks::<2>().0.iter() {
        out.push((as_num(&pair[0])? as f32, as_num(&pair[1])? as f32));
    }
    Some(out)
}

/// Interleaved image samples as one 8-bit byte per component with `/Decode`
/// applied (ISO 32000-1 §8.9.5.2): each raw sample maps through
/// `Dmin + raw · (Dmax − Dmin) / (2^bpc − 1)`, then scales to `0..=255`.
/// Sub-byte samples are unpacked from their MSB-first, byte-aligned rows, so
/// the result always holds `width × height × ncomp` bytes.
/// Returns `None` for a `/BitsPerComponent` outside the spec's {1, 2, 4, 8}
/// (Table 89) rather than trusting it as shift arithmetic: a malformed value
/// must surface as a recoverable decode error, never a panic.
fn samples_to_decoded_bytes(
    data: &[u8],
    width: u32,
    height: u32,
    ncomp: usize,
    bpc: u8,
    ranges: Option<&[(f32, f32)]>,
) -> Option<Vec<u8>> {
    if !matches!(bpc, 1 | 2 | 4 | 8) || ncomp == 0 {
        return None;
    }
    let bpc = usize::from(bpc);
    // Sizes come from /Width and /Height, which a hostile file controls, so
    // every product is checked: a wrapped `usize` (reachable on 32-bit wasm
    // with ordinary dimensions) would under-reserve and then grow until the
    // allocator aborts, and an allocation failure aborts the process rather
    // than returning an error.
    let samples_per_row = (width as usize).checked_mul(ncomp)?;
    let total = samples_per_row.checked_mul(height as usize)?;
    let row_bytes = samples_per_row.checked_mul(bpc)?.div_ceil(8);
    // A stream shorter than its declared size is padded, matching what the
    // packed path already did. Refusing it instead would drop the image back
    // to its packed bytes with `/Decode` never applied, which renders the
    // negative of the intended picture — a louder wrong answer than the
    // displaced one padding gives.
    //
    // Refusing was also what bounded this allocation, so bound it directly:
    // the same 256 MiB ceiling `expand_indexed_to_rgb_with_transform` uses.
    /// Hard cap on the unpacked output buffer (256 MiB), matching the
    /// Indexed expander. A legitimate image does not reach it; a hostile
    /// `/Width` × `/Height` does.
    const MAX_UNPACKED_OUTPUT_BYTES: usize = crate::limits::MAX_SAMPLE_BUFFER_BYTES;
    if total > MAX_UNPACKED_OUTPUT_BYTES {
        // Refusing here is the same fallback the short-stream case was moved
        // off: the caller keeps the packed bytes and any /Decode goes
        // unapplied, which renders the negative of the picture. Nothing in a
        // real corpus reaches this, so the trade is worth it against an
        // adversarial /Width × /Height — but say so rather than letting a
        // wrong-polarity image out silently.
        log::warn!(
            "Refusing to unpack a {total}-byte image buffer (cap {MAX_UNPACKED_OUTPUT_BYTES}); \
             samples stay packed and any /Decode is left unapplied"
        );
        return None;
    }

    // Per-component lookup instead of float arithmetic per sample: `2^bpc`
    // entries per component, so the inner loop is one table read. The
    // identity mapping stays exact (bpc 1/2/4/8 -> ×255/×85/×17/×1).
    let levels = 1usize << bpc;
    let max = (levels - 1) as f32;
    let lut: Vec<[u8; 256]> = (0..ncomp)
        .map(|comp| {
            let (lo, hi) = ranges.map_or((0.0, 1.0), |r| r[comp]);
            let mut table = [0u8; 256];
            for (raw, slot) in table.iter_mut().enumerate().take(levels) {
                let v = lo + (raw as f32) * (hi - lo) / max;
                *slot = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
            table
        })
        .collect();

    if bpc == 8 {
        return Some(
            data.iter()
                .enumerate()
                .map(|(i, &b)| lut[i % ncomp][b as usize])
                .collect(),
        );
    }
    let mask = (1u32 << bpc) - 1;
    let mut out = Vec::with_capacity(total);
    for row in 0..height as usize {
        let row_start = row * row_bytes;
        for s in 0..samples_per_row {
            let bit_offset = s * bpc;
            // Past the end of a short stream the sample reads as zero, which
            // is what the packed path produced before unpacking existed.
            let byte = data.get(row_start + bit_offset / 8).copied().unwrap_or(0);
            // Cannot underflow: bpc < 8 here (the bpc == 8 case returned
            // above) and `bit_offset % 8` is at most 8 - bpc for those depths.
            let shift = 8 - bpc - (bit_offset % 8);
            let raw = ((byte >> shift) as u32) & mask;
            out.push(lut[s % ncomp][raw as usize]);
        }
    }
    Some(out)
}

/// The one-bit samples of a fax-coded Indexed image, packed a row to whole
/// bytes, the leftmost sample in the high bit (§8.9.5.1): the stream decoded
/// under its filter's own /DecodeParms (§7.4.6, Table 11). The decoder
/// reports black as 1, and inverts its output under /BlackIs1 true; a PDF
/// sample is 0 for black under /BlackIs1 false and 1 under true. Either way a
/// sample is the decoder's bit inverted. /Decode is not folded in: for an
/// Indexed image it maps samples to indices, which the palette step does.
fn indexed_fax_samples(
    dict: &std::collections::HashMap<String, crate::object::Object>,
    doc: Option<&crate::document::PdfDocument>,
    coded: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let decode_parms = ccitt_or_jbig2_parms(dict, doc, &["CCITTFaxDecode", "CCF"]);
    let parms_dict = crate::object::ccitt_decode_parms_dict(decode_parms.as_ref());
    for (key, expected) in [("Columns", width), ("Rows", height)] {
        crate::object::validate_ccitt_dimension(parms_dict, key, expected, "image")?;
    }
    let mut params =
        crate::object::extract_ccitt_params_with_width(decode_parms.as_ref(), Some(width))
            .ok_or_else(|| {
                Error::Image("CCITTFaxDecode: no parameters for an Indexed image".to_string())
            })?;
    if params.rows.is_none() {
        params.rows = Some(height);
    }
    let bits = ccitt_bilevel::decompress_ccitt(coded, &params)?;
    Ok(bits.into_iter().map(|b| !b).collect())
}

/// Extract an image from an XObject stream.
pub fn extract_image_from_xobject(
    doc: Option<&crate::document::PdfDocument>,
    xobject: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    color_space_map: Option<&std::collections::HashMap<String, crate::object::Object>>,
) -> Result<PdfImage> {
    extract_image_from_xobject_at(doc, xobject, obj_ref, color_space_map, None)
}

/// Extract an image XObject, decoding no larger than `target` where the format
/// allows it.
///
/// JPEG 2000 stores successive resolution levels, so a caller that already
/// knows the image will be painted smaller than its stored size can have the
/// decoder stop early instead of producing full-resolution samples that are
/// immediately resampled away. Images "shall be mapped to the unit square in
/// user space (as are all images)" (`docs/spec/pdf.md`:23985) "regardless of
/// the number of samples in the image" (pdf.md:8475) — the stored sample count
/// does not determine the painted size, so decoding past what is painted buys
/// nothing.
///
/// It matters at the extremes: a real 12608 x 16806 JPX image peaks at 11.3 GB
/// decoded in full, which no browser tab or phone survives, to be painted into
/// a fraction of that.
///
/// `target` is a hint. Formats that cannot decode progressively ignore it, and
/// even JPEG 2000 returns the smallest resolution level that still *covers*
/// the target, so the result is never smaller than asked for. The returned
/// [`PdfImage`] always reports the geometry of the samples it actually holds,
/// which for a reduced decode is below the `/Width` and `/Height` of the
/// dictionary.
pub fn extract_image_from_xobject_at(
    doc: Option<&crate::document::PdfDocument>,
    xobject: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    color_space_map: Option<&std::collections::HashMap<String, crate::object::Object>>,
    target: Option<(u32, u32)>,
) -> Result<PdfImage> {
    extract_image_from_xobject_with(doc, xobject, obj_ref, color_space_map, target, false, None)
}

/// A soft mask's `/Matte` pre-blend to undo on an image's samples while they
/// are still in the image's own colour space (ISO 32000-1:2008 §11.6.5.3,
/// Table 146).
///
/// Table 146: the matte colour "shall be expressed in the colour space of the
/// parent image", and the stored colour is `c' = m + α(c − m)` on those
/// components. Undoing it after conversion to RGB is exact only when the
/// conversion is linear, so a CMYK, ICC-based or Separation image came out
/// wrong — a Separation's one-component Matte `[1]` (full ink) read as RGB
/// white inverted the un-blend.
pub(crate) struct MatteUnblend<'a> {
    /// The soft mask's samples, one byte per pixel, row-major.
    pub(crate) mask: &'a [u8],
    /// The soft mask's width and height; Table 146 requires them to equal
    /// the parent image's.
    pub(crate) mask_size: (u32, u32),
    /// The matte colour, one value per component of the image's colour space.
    pub(crate) matte: &'a [f32],
    /// Set by the extractor when it undid the pre-blend. Left clear when the
    /// samples never take a form it can work on (an encoded JPEG, JPEG 2000,
    /// JBIG2 or CCITT stream, an Indexed or Lab image, a mask of another
    /// size), so the caller knows the colours are still pre-blended.
    pub(crate) applied: bool,
}

/// [`extract_image_from_xobject_at`] that also undoes a soft mask's `/Matte`
/// pre-blend on the stored samples before any conversion out of the image's
/// colour space (a tint transform, CMYK, ICC, CalRGB). See [`MatteUnblend`].
#[cfg_attr(not(feature = "rendering"), allow(dead_code))]
pub(crate) fn extract_image_unblending_matte(
    doc: Option<&crate::document::PdfDocument>,
    xobject: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    color_space_map: Option<&std::collections::HashMap<String, crate::object::Object>>,
    target: Option<(u32, u32)>,
    matte: &mut MatteUnblend<'_>,
) -> Result<PdfImage> {
    extract_image_from_xobject_with(
        doc,
        xobject,
        obj_ref,
        color_space_map,
        target,
        false,
        Some(matte),
    )
}

/// Whether an image's stored samples are one byte per component with its
/// `/Decode` applied, the form a `/Matte` is undone in: unpacked (which folds
/// a non-default `/Decode` in), or 8-bit with the default `/Decode` to begin
/// with. An 8-bit image whose non-default `/Decode` the unpack refused (over
/// its size cap) still holds raw sample values, which a Matte — a colour in
/// the image's colour space — does not describe; nor does a buffer kept raw.
fn samples_are_decoded_bytes(
    keep_raw: bool,
    unpacked: bool,
    eight_bit: bool,
    non_default_decode: bool,
) -> bool {
    !keep_raw && (unpacked || (eight_bit && !non_default_decode))
}

/// Undo a `/Matte` pre-blend on 8-bit samples of `ncomp` components each:
/// `c = m + (c' − m) / α` wherever the mask's α is not zero (Table 146).
/// Samples are component values scaled to 0..=255; `matte` holds one value
/// per component in 0..=1. Returns `false`, leaving the samples alone, when
/// `matte` does not have `ncomp` values or there are fewer samples than mask
/// pixels.
pub(crate) fn unblend_matte_samples(
    samples: &mut [u8],
    ncomp: usize,
    mask: &[u8],
    matte: &[f32],
) -> bool {
    if ncomp == 0 || matte.len() != ncomp || samples.len() < mask.len() * ncomp {
        return false;
    }
    for (px, &a) in samples.chunks_exact_mut(ncomp).zip(mask) {
        if a == 0 {
            continue;
        }
        let alpha = f32::from(a) / 255.0;
        for (c, &m) in px.iter_mut().zip(matte) {
            let stored = f32::from(*c) / 255.0;
            *c = ((m + (stored - m) / alpha).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    true
}

/// [`extract_image_from_xobject`] for a consumer that wants a `/Separation`
/// or `/DeviceN` image's samples as the **ink tints** the stream holds, not
/// converted through the tint transform into the alternate space.
///
/// §8.6.6.5 makes the tint transform the way to paint such an image in
/// colour, and the composite renderer wants exactly that. An ink
/// separation renderer wants the opposite: each plate is one ink, and the
/// tint values *are* its coverage. Converting first turned a `/Separation`
/// image into CMYK, so the plate router saw a shape it does not route and
/// skipped the image — its plate rendered blank.
pub fn extract_image_ink_tints(
    doc: Option<&crate::document::PdfDocument>,
    xobject: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    color_space_map: Option<&std::collections::HashMap<String, crate::object::Object>>,
) -> Result<PdfImage> {
    extract_image_from_xobject_with(doc, xobject, obj_ref, color_space_map, None, true, None)
}

fn extract_image_from_xobject_with(
    doc: Option<&crate::document::PdfDocument>,
    xobject: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    color_space_map: Option<&std::collections::HashMap<String, crate::object::Object>>,
    target: Option<(u32, u32)>,
    keep_ink_tints: bool,
    matte: Option<&mut MatteUnblend<'_>>,
) -> Result<PdfImage> {
    use crate::object::Object;

    // Set by a decoder that honoured `target` and returned fewer samples than
    // the dictionary declares; `None` means the samples match its dimensions.
    let mut reduced_decode_dims: Option<(u32, u32)> = None;
    let mut jpx_alpha: Option<Vec<u8>> = None;

    let dict = xobject
        .as_dict()
        .ok_or_else(|| Error::Image("XObject is not a stream".to_string()))?;

    let subtype = dict
        .get("Subtype")
        .and_then(|obj| obj.as_name())
        .ok_or_else(|| Error::Image("XObject missing /Subtype".to_string()))?;

    if subtype != "Image" {
        return Err(Error::Image(format!("XObject subtype is not Image: {}", subtype)));
    }

    // /Width and /Height may be indirect references (ISO 32000-1 §7.3.10
    // permits any object entry to be an indirect reference); resolve them
    // the same way the /ColorSpace resolution just below does.
    let resolve_int = |obj: &Object| -> Option<i64> {
        if let (Some(d), Some(r)) = (doc, obj.as_reference()) {
            d.load_object(r).ok().and_then(|o| o.as_integer())
        } else {
            obj.as_integer()
        }
    };

    // A dimension is validated, not cast. ISO 32000-1:2008 §8.9.5.1 mandates
    // the image-to-user matrix `[1/w 0 0 -1/h 0 1]`, which is undefined at
    // zero, and Table 89 requires both entries to be positive integers — so a
    // negative or out-of-range value is invalid, not a number to truncate.
    // `as u32` turned `-1` into 4294967295 and `2^32` into 0, both of which
    // then flowed into allocation and sampling arithmetic; the stencil path's
    // `image_mask_layout` already rejects the same shapes with `try_from`.
    let dimension = |key: &str| -> Result<u32> {
        let value = dict
            .get(key)
            .and_then(resolve_int)
            .ok_or_else(|| Error::Image(format!("Image missing /{key}")))?;
        let dimension = u32::try_from(value)
            .map_err(|_| Error::Image(format!("Image /{key} must be a positive integer")))?;
        if dimension == 0 {
            return Err(Error::Image(format!("Image /{key} must be a positive integer")));
        }
        Ok(dimension)
    };

    let width = dimension("Width")?;
    let height = dimension("Height")?;

    let bits_per_component = dict
        .get("BitsPerComponent")
        .and_then(|obj| obj.as_integer())
        .unwrap_or(8) as u8;

    // ISO 32000-1:2008 Table 89, /ColorSpace: "Required for images, except
    // those that use the JPXDecode filter … If ColorSpace is absent, the
    // colour space specifications in the JPEG2000 data shall be used."
    //
    // So an absent /ColorSpace is legal on a JPX image, and erroring on it
    // rejected a valid file outright: a page whose only content was one such
    // image rendered completely blank, where MuPDF, pdfium, poppler and
    // Ghostscript all paint it and agree on its tone to within 0.81 of a grey
    // level. `decode_jpx_image` already ignores this value and derives the
    // pixel format from the codestream's own component count, so the
    // placeholder below is never read for that path — it exists only to
    // satisfy the shared prologue.
    let jpx_without_color_space = dict.get("ColorSpace").is_none()
        && match dict.get("Filter") {
            Some(Object::Name(n)) => n.eq_ignore_ascii_case("JPXDecode"),
            Some(Object::Array(fs)) => fs
                .iter()
                .filter_map(|f| f.as_name())
                .any(|n| n.eq_ignore_ascii_case("JPXDecode")),
            _ => false,
        };
    let device_rgb = Object::Name("DeviceRGB".to_string());
    let color_space_obj = match dict.get("ColorSpace") {
        Some(cs) => cs,
        None if jpx_without_color_space => &device_rgb,
        None => return Err(Error::Image("Image missing /ColorSpace".to_string())),
    };

    let resolved_color_space = if let Some(d) = doc {
        let res = if let Some(obj_ref) = color_space_obj.as_reference() {
            d.load_object(obj_ref)?
        } else {
            color_space_obj.clone()
        };
        if let Object::Name(ref name) = res {
            if let Some(map) = color_space_map {
                // Table 74: the device names never name a resource; §8.6.5.6
                // substitutes the current dictionary's Default space for the
                // device space an image selects.
                let default = match name.as_str() {
                    "DeviceGray" | "G" => Some("DefaultGray"),
                    "DeviceRGB" | "RGB" => Some("DefaultRGB"),
                    "DeviceCMYK" | "CMYK" => Some("DefaultCMYK"),
                    _ => None,
                };
                match default {
                    Some(key) => map
                        .get(key)
                        .map(|cs| match cs.as_reference() {
                            Some(r) => d.load_object(r).unwrap_or_else(|_| cs.clone()),
                            None => cs.clone(),
                        })
                        .unwrap_or(res),
                    None => map.get(name).cloned().unwrap_or(res),
                }
            } else {
                res
            }
        } else {
            res
        }
    } else {
        color_space_obj.clone()
    };

    // For array-form color spaces (e.g. [/ICCBased <ref>], [/Indexed <base> <hi> <palette_ref>])
    // the second element is commonly an indirect reference to the ICC profile
    // stream / palette. `parse_color_space` only inspects the immediate
    // `Object::Stream` dict, so an unresolved reference silently falls back to
    // `N = 3` and a CMYK (N = 4) image is labelled as RGB. Resolve the stream
    // reference here so the component count reflects the real profile.
    let resolved_color_space =
        if let (Some(doc_mut), Object::Array(arr)) = (doc, &resolved_color_space) {
            if arr.len() > 1 {
                if let Some(second_ref) = arr[1].as_reference() {
                    if let Ok(resolved_second) = doc_mut.load_object(second_ref) {
                        let mut new_arr = arr.clone();
                        new_arr[1] = resolved_second;
                        Object::Array(new_arr)
                    } else {
                        resolved_color_space
                    }
                } else {
                    resolved_color_space
                }
            } else {
                resolved_color_space
            }
        } else {
            resolved_color_space
        };

    let color_space = parse_color_space(&resolved_color_space)?;
    // Set when the samples were converted through a tint transform, so the
    // image reports the space its bytes are actually in.
    let mut tinted_color_space: Option<ColorSpace> = None;
    // For Indexed color spaces, resolve the base color space and palette now so we
    // can expand indices to RGB after decoding the stream. Without this, raw
    // Indexed pixel data (1 byte per pixel) is mislabelled as RGB (3 bytes per
    // pixel) and ImageBuffer::from_raw rejects the wrong length. Fail fast if
    // the palette cannot be resolved so the error points at the real root cause
    // instead of the downstream "Invalid RGB image dimensions" symptom.
    let indexed_resolution: Option<IndexedResolution> = if color_space == ColorSpace::Indexed {
        let resolved = resolve_indexed_palette(doc, &resolved_color_space)?;
        if resolved.is_none() {
            return Err(Error::Image("Unable to resolve Indexed color space palette".to_string()));
        }
        resolved
    } else {
        None
    };

    // For a plain (non-Indexed) `[/ICCBased <stream>]` colour space,
    // capture the profile bytes so the CMM can convert through the
    // document's actual source characterisation instead of the
    // process-ink fallback.
    //
    // When the image uses plain `/DeviceCMYK` with no ICC profile of
    // its own, fall back to the document's `/OutputIntents` CMYK
    // profile if one exists — the standard PDF/X assumption per
    // ISO 32000-1:2008 §14.11.5.
    let direct_icc_profile = if matches!(color_space, ColorSpace::ICCBased(_)) {
        resolve_icc_profile_from_obj(doc, &resolved_color_space)
    } else if color_space == ColorSpace::DeviceCMYK {
        doc.and_then(|d| d.output_intent_cmyk_profile())
    } else {
        None
    };

    // Per §8.6.5.8, an image dictionary may override the graphics-state
    // rendering intent via `/Intent`. Unrecognised names fall through
    // to `RelativeColorimetric`.
    let rendering_intent = dict
        .get("Intent")
        .and_then(|obj| obj.as_name())
        .map(crate::color::RenderingIntent::from_pdf_name)
        .unwrap_or_default();

    let filter_names = if let Some(filter_obj) = dict.get("Filter") {
        match filter_obj {
            Object::Name(name) => vec![name.clone()],
            Object::Array(filters) => filters
                .iter()
                .filter_map(|f| f.as_name().map(String::from))
                .collect(),
            _ => vec![],
        }
    } else {
        vec![]
    };

    let has_dct = filter_names.iter().any(|name| name == "DCTDecode");
    let is_jpeg_only = has_dct && filter_names.len() == 1;
    let is_jpeg_chain = has_dct && filter_names.len() > 1;

    let is_jbig2 = filter_names
        .iter()
        .any(|n| n.eq_ignore_ascii_case("JBIG2Decode"));

    let is_jpx = filter_names
        .iter()
        .any(|n| n.eq_ignore_ascii_case("JPXDecode"));

    let is_ccitt = filter_names
        .iter()
        .any(|n| n.eq_ignore_ascii_case("CCITTFaxDecode"));

    // Bit depth of the buffer actually stored: raised to 8 when a transform
    // below (sub-byte unpack, /Decode application, 16-bit reduction) rewrites
    // the samples as one byte per component.
    let mut stored_bpc = bits_per_component;
    // Cleared when a transform below moves the stored samples out of the raw
    // sample space, so consumers that range-test them against dictionary
    // values (colour-key /Mask) can tell.
    let mut samples_are_raw = true;
    // Set only when a non-default /Decode is actually folded into the stored
    // samples. Tracked apart from `samples_are_raw` because most transforms
    // below leave the raw space without applying /Decode, and a consumer that
    // applies it itself (plate routing) must still do so for those.
    let mut decode_folded_in = false;
    let data = if is_jbig2 {
        let decoded = decode_jbig2_image(xobject, obj_ref, dict, doc, width, height)?;
        // The JBIG2 decoder expands straight to 8-bit gray, bypassing the
        // packed-sample block below that is the only place /Decode is
        // otherwise honoured. ISO 32000-1 8.9.5.2 Table 90 applies to a JBIG2
        // image like any other, and Table 145 explicitly permits /Decode on a
        // soft-mask image -- 11.6.5.3 requires the alpha be derived with the
        // Decode transformation already performed. Scanners in the wild write
        // /Decode [1 0] to normalise the polarity their encoder emitted, so
        // dropping it inverts the mask exactly.
        if decode_array_inverts_1bpc(dict.get("Decode")) {
            decode_folded_in = true;
            match decoded {
                ImageData::Raw { mut pixels, format } => {
                    for b in &mut pixels {
                        *b = !*b;
                    }
                    ImageData::Raw { pixels, format }
                },
                other => other,
            }
        } else {
            decoded
        }
    } else if is_jpx {
        // Palette lookup replaces index samples with RGB, as it does on the
        // raw-sample path below; the buffer then no longer holds the values
        // the dictionary's entries describe.
        let indexed_transform = indexed_resolution.as_ref().and_then(|ir| {
            ir.base_profile
                .clone()
                .map(|p| crate::color::Transform::new_srgb_target(p, rendering_intent))
        });
        let indexed = indexed_resolution
            .as_ref()
            .map(|ir| (ir, indexed_transform.as_ref()));
        if indexed.is_some() {
            samples_are_raw = false;
        }
        let (data, dec_w, dec_h, alpha) =
            decode_jpx_image(xobject, obj_ref, doc, &color_space, indexed, target)?;
        reduced_decode_dims = Some((dec_w, dec_h));
        jpx_alpha = alpha;
        data
    } else if is_jpeg_only || is_jpeg_chain {
        let decoded = if let (Some(d), Some(ref_id)) = (doc.as_ref(), obj_ref) {
            d.decode_stream_with_encryption(xobject, ref_id)?
        } else {
            xobject.decode_stream_data()?
        };
        // Stop the decode at the painted footprint when there is one and the
        // image is much larger than it (see `reduced_dct_decode`). Held back
        // from three shapes, each for its own reason:
        //
        //  - an /Indexed image, whose samples are palette indices: averaging
        //    two indices names a third entry rather than a blend of two;
        //  - a 4-component (CMYK / ICCBased N=4) JPEG, which must travel the
        //    Adobe-aware inversion path in `to_dynamic_image`;
        //  - an image carrying a colour-key /Mask array, whose masking is a
        //    range test against sample values, and a downscale invents values
        //    that were never in the source.
        let colour_key_mask = matches!(dict.get("Mask"), Some(Object::Array(_)));
        // §8.9.5.2: /Decode applies to a DCT image like any other (JPX
        // alone is exempt). The JPEG is decoded to its samples, before any
        // colour conversion, and the mapping applied to those.
        let ncomp = color_space.components();
        let dct_decode = decode_ranges(dict.get("Decode"), ncomp)
            .filter(|r| r.iter().any(|&(lo, hi)| (lo, hi) != (0.0, 1.0)))
            .filter(|_| {
                indexed_resolution.is_none()
                    && matches!(
                        color_space,
                        ColorSpace::DeviceGray
                            | ColorSpace::DeviceRGB
                            | ColorSpace::DeviceCMYK
                            | ColorSpace::CalGray
                            | ColorSpace::CalRGB
                            | ColorSpace::ICCBased(1 | 3 | 4)
                    )
            });
        let transformed =
            apply_dct_color_transform(decoded, dct_color_transform(dict), (width, height));
        let decoded_samples = dct_decode.as_ref().and_then(|ranges| {
            let samples = match &transformed {
                // Samples decoded as three components serve only a space of
                // three; read under any other count they would be misread.
                DctSamples::Rgb(pixels) if ncomp == 3 => Some(pixels.clone()),
                DctSamples::Rgb(_) => {
                    log::warn!(
                        "DCTDecode: /Decode not applied: three decoded components for a \
                         space of {ncomp}"
                    );
                    None
                },
                DctSamples::Jpeg(jpeg) => match dct_samples(jpeg, ncomp) {
                    Ok((samples, w, h)) if (w, h) == (width, height) => Some(samples),
                    Ok((_, w, h)) => {
                        log::warn!(
                            "DCTDecode: /Decode not applied: the JPEG frame is {w}x{h}, \
                             the image {width}x{height}"
                        );
                        None
                    },
                    Err(e) => {
                        log::warn!("DCTDecode: /Decode not applied: {e}");
                        None
                    },
                },
            }?;
            samples_to_decoded_bytes(&samples, width, height, ncomp, 8, Some(ranges))
        });
        match (decoded_samples, transformed) {
            (Some(pixels), _) => {
                samples_are_raw = false;
                decode_folded_in = true;
                ImageData::Raw {
                    pixels,
                    format: color_space_to_pixel_format(&color_space),
                }
            },
            (None, DctSamples::Rgb(pixels)) => ImageData::Raw {
                pixels,
                format: PixelFormat::RGB,
            },
            (None, DctSamples::Jpeg(decoded)) => {
                let reduced = target
                    .filter(|_| {
                        indexed_resolution.is_none()
                            && color_space.components() != 4
                            && !colour_key_mask
                    })
                    .and_then(|t| reduced_dct_decode(&decoded, (width, height), t));
                match reduced {
                    Some((pixels, format, dec_w, dec_h)) => {
                        reduced_decode_dims = Some((dec_w, dec_h));
                        ImageData::Raw { pixels, format }
                    },
                    None => ImageData::Jpeg(decoded),
                }
            },
        }
    } else {
        // The declared size, before a sample stream is inflated: a Flate stream of zeros is
        // a few hundred kilobytes however many samples it expands to, so its length says
        // nothing of what decoding it takes. What the inflater produces is the stored
        // samples, packed as declared (§8.9.3: each row `/Width` x the components x
        // `/BitsPerComponent` bits, padded to a byte), and they stay packed here; an
        // image whose stored samples the inflater would stop at (its decompression
        // limit, 256 MiB unless `PDF_OXIDE_MAX_DECOMPRESS_MB` says otherwise) is refused
        // here, by name, from its dictionary. A 1-bit page scan of 20000 x 20000 is
        // 48 MiB stored, not 400 MiB. A JPEG or JPEG 2000 codestream is not inflated
        // into a sample buffer here and never reaches this branch.
        crate::limits::sample_buffer_len_within(
            stored_row_bytes(width, color_space.components(), bits_per_component),
            height,
            1,
            "image samples",
            usize::try_from(crate::decoders::decompression_limit()).unwrap_or(usize::MAX),
        )?;
        let decoded_data = if let (Some(d), Some(ref_id)) = (doc.as_ref(), obj_ref) {
            d.decode_stream_with_encryption(xobject, ref_id)?
        } else {
            xobject.decode_stream_data()?
        };
        // Data shorter than the image is padded with zero samples, as
        // readers do (MuPDF, pdf.js), rather than dropping the image. A CCITT
        // stream is still compressed here and is left alone.
        let decoded_data = if is_ccitt {
            decoded_data
        } else {
            let ncomp = if indexed_resolution.is_some() {
                1
            } else {
                devicen_ink_count(&resolved_color_space).unwrap_or_else(|| color_space.components())
            };
            pad_short_samples(decoded_data, width, height, ncomp, bits_per_component)
        };
        // An Indexed image's samples are indices (§8.6.6.3), and a fax stream
        // codes one-bit samples whatever the colour space (§7.4.6): the
        // stream is decoded to them before they index the palette. Left
        // coded, its bytes were read as indices, and the image was dropped
        // when they fell short of it.
        let decoded_data = match indexed_resolution.as_ref() {
            Some(_) if is_ccitt => indexed_fax_samples(dict, doc, &decoded_data, width, height)?,
            _ => decoded_data,
        };
        if let Some(ir) = indexed_resolution.as_ref() {
            // Build a Transform if the Indexed base has a profile so
            // palette entries render through the real CMM (when linked).
            let transform = ir
                .base_profile
                .clone()
                .map(|p| crate::color::Transform::new_srgb_target(p, rendering_intent));
            // §8.9.5.2: /Decode maps an Indexed image's samples to indices too.
            let decoded_palette = palette_under_decode(
                &ir.palette,
                ir.base_fmt,
                bits_per_component,
                dict.get("Decode"),
            );
            if decoded_palette.is_some() {
                decode_folded_in = true;
            }
            let expanded = expand_indexed_to_rgb_with_transform(
                &decoded_data,
                decoded_palette.as_deref().unwrap_or(&ir.palette),
                ir.base_fmt,
                width,
                height,
                bits_per_component,
                transform.as_ref(),
            )?;
            // Palette lookup replaces index samples with RGB, so the buffer
            // is no longer in the space the dictionary's entries describe.
            samples_are_raw = false;
            ImageData::Raw {
                pixels: expanded,
                format: PixelFormat::RGB,
            }
        } else {
            let pixel_format = color_space_to_pixel_format(&color_space);
            // ISO 32000-1 §8.9.5.2: BitsPerComponent 16 stores each colour
            // sample as a big-endian 16-bit value. The rest of the image
            // pipeline (and the render target, an 8-bit tiny_skia pixmap)
            // assumes 8-bit samples, so reduce each sample to 8 bits. Without
            // this the raw buffer is twice the expected length; the lenient
            // `ImageBuffer::from_raw` then builds an oversized image whose
            // buffer the PNG encoder rejects with a panic (`assertion
            // left == right failed: Invalid buffer length`).
            //
            // The reduction rounds `v * 255 / 65535` to the nearest 8-bit
            // value rather than dropping the low byte (`v >> 8`, i.e. floor):
            // truncation biases every sample downward by up to ~1 LSB, most
            // visibly darkening near-white highlights. Full u16 precision
            // through extraction is deferred (v0.3.72) — no current consumer
            // benefits, as both the PNG path and the rasteriser are 8-bit.
            let reduced: Vec<u8> = if bits_per_component == 16 {
                // Rescaling 0..65535 to 0..255 leaves the raw sample space
                // exactly as the sub-byte unpack does. The flag clears at the
                // `effective_bpc` check below, which owns the stored-versus-
                // declared depth rule for every codec. A colour-key /Mask
                // states its bounds in the file's 0..65535 space and must not
                // be range-tested against these bytes.
                decoded_data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|sample| reduce_16_to_8(sample[0], sample[1]))
                    .collect()
            } else {
                decoded_data
            };
            let bpc_after_reduce = if bits_per_component == 16 {
                8
            } else {
                bits_per_component
            };

            // `ColorSpace::DeviceN` does not carry its ink count — the parser
            // discards the name array and `components()` answers a flat 4 — so
            // read the real count here. It sets the unpacker's row geometry:
            // with the wrong value every row starts at the wrong offset, and a
            // stream sized for its true ink count runs out partway down, so
            // the tail of the image is padded with fabricated zeros.
            let ncomp = devicen_ink_count(&resolved_color_space)
                .unwrap_or_else(|| color_space.components());
            // The stored buffer is one byte per component at the stride
            // `PixelFormat` declares, and that stride is only ever 1, 3 or 4.
            // A colour space whose component count is anything else — a
            // 2- or 6-ink `/DeviceN`, an `/ICCBased` with N ∉ {1,3,4} — cannot
            // be expressed in it, so unpacking would have to write a buffer
            // whose length contradicts its own format. Leave the stream packed
            // instead: `bits_per_component` stays sub-byte, which is exactly
            // what every consumer already checks before reading samples.
            // A `/Separation` or `/DeviceN` whose tint transform can be
            // evaluated is converted into its alternate space below, so the
            // stride the buffer ends at is the *alternate's* and this space's
            // `PixelFormat` never describes it. Unpack at the ink count.
            let tint = if keep_ink_tints {
                None
            } else {
                resolve_tint_transform(doc, &resolved_color_space)
            };
            let representable = ncomp == pixel_format.bytes_per_pixel() || tint.is_some();
            // CCITT keeps its packed stream — decompression happens lazily
            // and /Decode is folded into `black_is_1` below. Lab samples are
            // not confined to [0, 1], so the linear-to-byte mapping does not
            // apply to them.
            let keep_raw = is_ccitt || color_space == ColorSpace::Lab || !representable;
            let ranges = decode_ranges(dict.get("Decode"), ncomp)
                .filter(|r| r.iter().any(|&(lo, hi)| (lo, hi) != (0.0, 1.0)));

            // The stored buffer contract is one 8-bit byte per component
            // (`PixelFormat::bytes_per_pixel`), so sub-byte samples are
            // unpacked here and a non-default /Decode is applied at
            // 1/2/4/8 bpc on this raw-sample path (ISO 32000-1 §8.9.5.2).
            // DCT- and JPX-coded images keep their encoded stream and do
            // not pass through here, so /Decode is not applied to them.
            // Distinguish "did not attempt the unpack" from "attempted it and
            // it was refused" — the None arm below must only act on the
            // second. A CCITT buffer deliberately stays raw with its /Decode
            // polarity carried in `ccitt_params`, so touching it here would
            // apply that mapping twice.
            let attempted_unpack = !(keep_raw || (bpc_after_reduce == 8 && ranges.is_none()));
            let unpacked = if !attempted_unpack {
                None
            } else {
                samples_to_decoded_bytes(
                    &reduced,
                    width,
                    height,
                    ncomp,
                    bpc_after_reduce,
                    ranges.as_deref(),
                )
            };
            // A `/BitsPerComponent` the spec does not define leaves the
            // stream untouched, so the existing length checks downstream
            // reject it as they did before.
            let unpacked_to_bytes = unpacked.is_some();
            let pixels = match unpacked {
                Some(samples) => {
                    stored_bpc = 8;
                    // This arm runs only when the buffer was rewritten — the
                    // identity case (8 bpc, no /Decode) took the `None` branch
                    // above — so the samples have left the raw space either by
                    // the ×255/×85/×17 sub-byte rescale or by /Decode itself.
                    // Colour-key /Mask (§8.9.6.4) range-tests against bounds
                    // stated in the original 0..2^bpc−1 space and reads this.
                    samples_are_raw = false;
                    // Plate routing applies /Decode itself, so it needs the
                    // narrower fact: only `ranges` actually folds one in.
                    decode_folded_in = ranges.is_some();
                    samples
                },
                None => {
                    // The unpack was refused — over the size cap, or a
                    // /BitsPerComponent the spec does not define — so the
                    // buffer stays packed and /Decode goes unapplied. For the
                    // one mapping where that is catastrophic rather than
                    // merely approximate, apply it here instead.
                    //
                    // A per-component `[1 0]` at 1 bpc is a pure inversion: on
                    // packed samples it is a byte-wise NOT, needing neither
                    // unpacking nor allocation. Leaving it unapplied renders
                    // the exact negative of the picture, which is what a large
                    // 1-bpc scan with /Decode [1 0] became once it crossed the
                    // cap — the byte-wise NOT handled it at any size before the
                    // unpacking path existed.
                    let mut reduced = reduced;
                    let inverts = ranges
                        .as_deref()
                        .is_some_and(|r| r.iter().all(|&(lo, hi)| lo == 1.0 && hi == 0.0));
                    if attempted_unpack && bpc_after_reduce == 1 && inverts {
                        for byte in &mut reduced {
                            *byte = !*byte;
                        }
                        // Values have left the raw sample space, and /Decode is
                        // now folded in — both facts consumers gate on.
                        samples_are_raw = false;
                        decode_folded_in = true;
                    }
                    reduced
                },
            };
            // Table 146: a soft mask's /Matte is in this image's colour space,
            // so the pre-blend is undone here, on the samples as the space
            // defines them, before a tint transform or a later CMYK, ICC or
            // CalRGB conversion moves them out of it.
            let mut pixels = pixels;
            if let Some(m) = matte {
                let one_byte_samples = samples_are_decoded_bytes(
                    keep_raw,
                    unpacked_to_bytes,
                    bpc_after_reduce == 8,
                    ranges.is_some(),
                );
                if one_byte_samples
                    && m.mask_size == (width, height)
                    && unblend_matte_samples(&mut pixels, ncomp, m.mask, m.matte)
                {
                    m.applied = true;
                }
            }
            // ISO 32000-1:2008 §8.6.6.5: the samples of a `/DeviceN` or
            // `/Separation` image are *ink tints*, and the tint transform is
            // what turns them into colour. Do it here, at decode time, and the
            // stride question disappears with it — a 3-ink `/DeviceN` over
            // `/DeviceRGB` becomes an ordinary RGB buffer.
            //
            // This is also why the ink count is read but `ColorSpace::DeviceN`
            // is left a unit variant. Giving it its count would make
            // `color_space_to_pixel_format` answer `RGB` for a 3-ink space,
            // which makes the samples `representable`, which paints the raw X,
            // Y and Z inks as literal red, green and blue. On
            // `colorspace_sin.pdf` the correct output is a grey sine pattern
            // (its transform ends `dup dup`, one value fanned to three), so
            // that change alone turns a blank page into a confidently wrong
            // one. The count matters for the unpacker's geometry; it must not
            // reach the pixel format.
            match tint.as_ref().and_then(|t| {
                apply_tint_transform(&pixels, width, height, t).map(|converted| (converted, t))
            }) {
                Some((converted, t)) => {
                    stored_bpc = 8;
                    samples_are_raw = false;
                    tinted_color_space = Some(t.alternate);
                    ImageData::Raw {
                        pixels: converted,
                        format: t.alternate_format,
                    }
                },
                None => ImageData::Raw {
                    pixels,
                    format: pixel_format,
                },
            }
        }
    };

    // JBIG2 decode produces 8-bit-per-channel pixels regardless of the
    // XObject's BitsPerComponent (which is 1).  Override to 8 so that
    // to_dynamic_image() does not try to CCITT-decompress the output.
    // 16-bit samples were collapsed to their high byte above (and an Indexed
    // base always expands to 8-bit RGB), so the stored pixels are 8-bit per
    // component in those cases too.
    let effective_bpc = if is_jbig2 || bits_per_component == 16 {
        8
    } else {
        stored_bpc
    };
    // A stored depth that no longer matches the declared /BitsPerComponent
    // means the samples left the space the dictionary describes: the 16-bit
    // reduce and the JBIG2 decoder's 8-bit output both land here. Cleared
    // centrally so a codec expansion cannot forget the flag — the JBIG2
    // branch did, and reported raw samples at 8 bpc against a declared 1.
    if i64::from(effective_bpc) != i64::from(bits_per_component) {
        samples_are_raw = false;
    }
    // A reduced-resolution decode holds fewer samples than the dictionary
    // advertises; the buffer's geometry is what the samples actually are.
    let (width, height) = reduced_decode_dims.unwrap_or((width, height));

    let color_space = tinted_color_space.unwrap_or(color_space);
    let mut image = PdfImage::new(width, height, color_space, effective_bpc, data);
    image.jpx_alpha = jpx_alpha;
    image.set_samples_are_raw(samples_are_raw);
    image.set_decode_folded_in(decode_folded_in);
    if color_space == ColorSpace::Lab {
        let mut lab = LabParams::from_color_space(&resolved_color_space);
        // §8.9.5.2: the image's own /Decode maps its samples (Table 90's
        // default is the space's ranges).
        lab.decode = decode_ranges(dict.get("Decode"), 3)
            .map(|r| [r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1].map(f64::from));
        image.set_lab(lab);
    }
    if color_space == ColorSpace::CalGray {
        let dict = resolved_color_space
            .as_array()
            .and_then(|a| a.get(1))
            .map(|d| match (d, doc) {
                (crate::object::Object::Reference(r), Some(doc)) => {
                    doc.load_object(*r).unwrap_or_else(|_| d.clone())
                },
                _ => d.clone(),
            });
        image.set_cal_gray(crate::color::CalGray::from_dict(
            dict.as_ref().and_then(|d| d.as_dict()),
        ));
    }
    if color_space == ColorSpace::CalRGB {
        let dict = resolved_color_space
            .as_array()
            .and_then(|a| a.get(1))
            .map(|d| match (d, doc) {
                (crate::object::Object::Reference(r), Some(doc)) => {
                    doc.load_object(*r).unwrap_or_else(|_| d.clone())
                },
                _ => d.clone(),
            });
        image.set_cal_rgb(crate::color::CalRgb::from_dict(dict.as_ref().and_then(|d| d.as_dict())));
    }

    // Attach the ICC profile if we found one — prefer the direct ICCBased
    // profile, then fall back to an Indexed base's profile so the CMM has
    // something to work with for palette-backed CMYK/Lab images too.
    if let Some(p) = direct_icc_profile {
        image.set_icc_profile(p);
    } else if let Some(ir) = indexed_resolution.as_ref() {
        if let Some(p) = ir.base_profile.clone() {
            image.set_icc_profile(p);
        }
    }
    image.set_rendering_intent(rendering_intent);

    if bits_per_component == 1 && image.color_space == ColorSpace::DeviceGray && is_ccitt {
        // §7.3.10: any object may be written as an indirect reference, and
        // `/DecodeParms` routinely is. `extract_ccitt_params_with_width` reads
        // a dictionary or an array and returns None for a reference, so an
        // unresolved one left `ccitt_params` unset — and with it unset,
        // `to_dynamic_image` skips CCITT decompression entirely and unpacks
        // the still-compressed bytes as though they were packed pixels. A
        // 221-byte codestream standing in for 12,341 bytes of 344x287 image
        // meant everything past the first ~1.8% of the page fell out of
        // bounds and defaulted to white: the page rendered nearly blank at
        // coverage 0.00988, where the ink derivable from the file is 0.07980
        // and all four reference renderers report 0.08004-0.08297.
        //
        // Table 5: a `/DecodeParms` array pairs with the filters by position,
        // so the CCITT filter's own entry is the one read (the entries may
        // be indirect too).
        let decode_parms = ccitt_or_jbig2_parms(dict, doc, &["CCITTFaxDecode", "CCF"]);
        // Cross-check the filter's dimensions against the image's own
        // before anything is sized from them. Table 11 calls /Columns "the
        // width of the image" and /Rows "the height of the image in scan
        // lines" — same quantities as /Width and /Height — so a disagreement
        // is a malformed file, and honouring it turned an 800-byte PDF into a
        // 1,493 MB allocation. The renderer has always rejected this for
        // /ImageMasks; this path is the other half of an earlier report's asymmetry.
        //
        // Rejecting is deliberate, and it is what the renderer already does.
        // Falling back to "no CCITT params" would be worse than the error: with
        // them unset, `to_dynamic_image` skips decompression and unpacks the
        // still-compressed codestream as though it were packed pixels, which
        // is the near-blank-page failure the comment above records.
        let decode_parms_dict = crate::object::ccitt_decode_parms_dict(decode_parms.as_ref());
        for (key, expected) in [("Columns", width), ("Rows", height)] {
            if let Err(error) =
                crate::object::validate_ccitt_dimension(decode_parms_dict, key, expected, "image")
            {
                // Report why, out of band. Without this the image is simply
                // absent from the extracted output and the caller cannot tell
                // a rejected one from a page that has none.
                if let Some(doc) = doc {
                    doc.push_structured_warning(crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::ImageRejected,
                        page: None,
                        message: format!("{error}"),
                        // Table 11, Optional parameters for the CCITTFaxDecode
                        // filter: /Columns is "the width of the image in
                        // pixels" and /Rows "the height of the image in scan
                        // lines".
                        spec_section: Some("7.4.6"),
                    });
                }
                return Err(error);
            }
        }
        if let Some(mut ccitt_params) =
            crate::object::extract_ccitt_params_with_width(decode_parms.as_ref(), Some(width))
        {
            if ccitt_params.rows.is_none() {
                ccitt_params.rows = Some(height);
            }
            // ISO 32000-1 7.4.6 /BlackIs1 and 8.9.5.2 Table 90 /Decode both
            // flip which sample bit means "black" for a 1-bit DeviceGray
            // image, and they are independent, composable mechanisms: a
            // producer that wants inverted polarity may set /BlackIs1 true
            // *or* write /Decode [1 0] on the image XObject instead (both
            // are seen in real-world scanned PDFs). Fold /Decode into the
            // same inversion flag decompress_ccitt already honors so either
            // one alone inverts and both together cancel out.
            if decode_array_inverts_1bpc(dict.get("Decode")) {
                ccitt_params.black_is_1 = !ccitt_params.black_is_1;
            }
            image.set_ccitt_params(ccitt_params);
        }
    }

    Ok(image)
}

/// The `/DecodeParms` dictionary of the first filter of `dict` named one of
/// `filters`, paired by position (ISO 32000-1:2008 Table 5) and with
/// indirect values resolved through `doc` (§7.3.10).
fn ccitt_or_jbig2_parms(
    dict: &std::collections::HashMap<String, crate::object::Object>,
    doc: Option<&crate::document::PdfDocument>,
    filters: &[&str],
) -> Option<crate::object::Object> {
    use crate::object::Object;
    let resolve = |o: &Object| match (o, doc) {
        (Object::Reference(_), Some(d)) => d.resolve_object(o).ok(),
        (Object::Reference(_), None) => None,
        _ => Some(o.clone()),
    };
    let mut direct = std::collections::HashMap::new();
    for key in ["Filter", "DecodeParms"] {
        let value = match resolve(dict.get(key)?)? {
            Object::Array(entries) => Object::Array(
                entries
                    .iter()
                    .map(|e| resolve(e).unwrap_or(Object::Null))
                    .collect(),
            ),
            other => other,
        };
        direct.insert(key.to_string(), value);
    }
    crate::object::decode_parms_for_filter(&direct, filters).map(|p| Object::Dictionary(p.clone()))
}

/// Extract and parse an `ICCBased` colour-space's profile stream.
///
/// Accepts either a fully-resolved `[/ICCBased <Stream>]` array (the
/// stream is an `Object::Stream` directly), or a `[/ICCBased <Ref>]`
/// array where the second element is a live reference — in that case
/// `doc` must be supplied so we can dereference.
///
/// Returns `None` if:
///   - `cs_obj` isn't an ICCBased array,
///   - the profile stream can't be decoded,
///   - the profile bytes fail ICC header validation, or
///   - the declared `/N` disagrees with the profile header's
///     colourSpace signature (PDF §8.6.5.5 mandates they match).
///
/// No error is returned — callers treat "no profile" as "fall back to
/// device colour space" per §8.6.5.5's /Alternate clause.
pub(crate) fn resolve_icc_profile_from_obj(
    doc: Option<&crate::document::PdfDocument>,
    cs_obj: &crate::object::Object,
) -> Option<std::sync::Arc<crate::color::IccProfile>> {
    use crate::object::Object;

    let Object::Array(arr) = cs_obj else {
        return None;
    };
    if arr.len() < 2 || arr[0].as_name() != Some("ICCBased") {
        return None;
    }

    // Second element should be a stream (already resolved by the caller
    // in the common path) or a reference we still need to dereference.
    let profile_obj = match (&arr[1], doc) {
        (Object::Stream { .. }, _) => arr[1].clone(),
        (Object::Reference(r), Some(d)) => match d.load_object(*r) {
            Ok(obj) => obj,
            Err(_) => return None,
        },
        _ => return None,
    };

    let Object::Stream { dict, .. } = &profile_obj else {
        return None;
    };
    // `N` is mandatory per PDF 32000-1 §8.6.5.5 Table 66.
    let n = dict
        .get("N")
        .and_then(|obj| obj.as_integer())
        .filter(|n| matches!(*n, 1 | 3 | 4))? as u8;

    let bytes = profile_obj.decode_stream_data().ok()?;
    let profile = crate::color::IccProfile::parse(bytes, n)?;
    Some(std::sync::Arc::new(profile))
}

/// Outcome of resolving an `[/Indexed base hival lookup]` colour space:
/// the palette in the base's pixel format, plus the base's ICC profile
/// when the base is `ICCBased`.
pub(crate) struct IndexedResolution {
    pub base_fmt: PixelFormat,
    pub palette: Vec<u8>,
    /// `None` for device-dependent bases or bases we already folded
    /// colourimetrically (e.g. Lab, whose palette is rewritten to RGB
    /// before being returned).
    pub base_profile: Option<std::sync::Arc<crate::color::IccProfile>>,
}

/// Resolve an Indexed color space's base color space and palette lookup bytes.
///
/// PDF Indexed color spaces are `[/Indexed base hival lookup]` where `lookup`
/// is either a byte string or a stream of `(hival + 1) * N` bytes (N = number
/// of components in the base color space).
fn resolve_indexed_palette(
    doc: Option<&crate::document::PdfDocument>,
    cs_obj: &crate::object::Object,
) -> Result<Option<IndexedResolution>> {
    use crate::object::Object;

    let Object::Array(arr) = cs_obj else {
        return Ok(None);
    };
    if arr.len() < 4 {
        return Ok(None);
    }

    // Resolve the base color-space object. When it's an array like
    // [/ICCBased <stream_ref>], resolve inner references so
    // parse_color_space can read /N from the ICC stream dict.
    let base_obj = if let Some(d) = doc {
        let outer = if let Some(r) = arr[1].as_reference() {
            d.load_object(r)?
        } else {
            arr[1].clone()
        };
        if let Object::Array(mut inner) = outer {
            for item in inner.iter_mut() {
                if let Some(r) = item.as_reference() {
                    if let Ok(resolved) = d.load_object(r) {
                        *item = resolved;
                    }
                }
            }
            Object::Array(inner)
        } else {
            outer
        }
    } else {
        arr[1].clone()
    };
    let base_cs = parse_color_space(&base_obj)?;
    let base_fmt = color_space_to_pixel_format(&base_cs);
    // §8.6.6.3: an entry holds one byte per base component. A Separation or
    // DeviceN base has one per colorant, and its colours are what its tint
    // transform makes of them (§8.6.6.4-5).
    let tint = if matches!(base_cs, ColorSpace::Separation | ColorSpace::DeviceN) {
        resolve_tint_transform(doc, &base_obj)
    } else {
        None
    };
    let n = tint.as_ref().map_or(base_fmt.bytes_per_pixel(), |t| t.inks);

    // When the base is `/ICCBased`, capture the profile bytes so the
    // extractor can later hand them to a CMM. Parse failures reduce to
    // `None` — the decoder then falls back to the process-ink model as
    // if no profile were present.
    let base_profile = if matches!(base_cs, ColorSpace::ICCBased(_)) {
        resolve_icc_profile_from_obj(doc, &base_obj)
    } else {
        None
    };

    // hival bounds the valid index range. Resolve via indirect reference if
    // needed; treat invalid / missing values as "unknown" and skip truncation.
    let hival_obj = if let Some(d) = doc {
        if let Some(r) = arr[2].as_reference() {
            d.load_object(r)?
        } else {
            arr[2].clone()
        }
    } else {
        arr[2].clone()
    };
    let hival: Option<usize> = hival_obj.as_integer().and_then(|i| {
        if (0..=255).contains(&i) {
            Some(i as usize)
        } else {
            None
        }
    });

    let lookup_obj = if let Some(d) = doc {
        if let Some(r) = arr[3].as_reference() {
            d.load_object(r)?
        } else {
            arr[3].clone()
        }
    } else {
        arr[3].clone()
    };
    let mut palette_bytes = match &lookup_obj {
        Object::String(s) => s.clone(),
        Object::Stream { .. } => lookup_obj.decode_stream_data()?,
        _ => return Ok(None),
    };
    if palette_bytes.is_empty() {
        return Ok(None);
    }

    // Truncate palette to the logical length implied by hival so that indices
    // greater than hival fall into the out-of-range branch of the expander.
    // Per PDF 32000-1:2008 §8.6.6.3 the lookup is exactly (hival + 1) * N bytes;
    // anything beyond that is stray data that must not be mapped to pixels.
    if let Some(h) = hival {
        let expected = (h + 1).saturating_mul(n);
        if expected > 0 && palette_bytes.len() > expected {
            palette_bytes.truncate(expected);
        }
    }

    // Device-independent colour-space palettes must be converted to
    // RGB before being handed to the expander, which assumes palette
    // bytes are already in the output colour space. Without this step
    // Lab triples are mis-interpreted as raw RGB and render with
    // perceptually wrong colours.
    if matches!(base_cs, ColorSpace::Lab) {
        let rgb_palette =
            lab_palette_to_rgb(&palette_bytes, &LabParams::from_color_space(&base_obj));
        // Lab palettes are now RGB; no base ICC profile to carry through.
        return Ok(Some(IndexedResolution {
            base_fmt: PixelFormat::RGB,
            palette: rgb_palette,
            base_profile: None,
        }));
    }

    if let Some(t) = &tint {
        let entries = (palette_bytes.len() / t.inks.max(1)) as u32;
        let whole = palette_bytes.len() - palette_bytes.len() % t.inks.max(1);
        if let Some(converted) = apply_tint_transform(&palette_bytes[..whole], entries, 1, t) {
            return Ok(Some(IndexedResolution {
                base_fmt: t.alternate_format,
                palette: converted,
                base_profile: None,
            }));
        }
    }

    // A CalGray base's entries are A, converted through its /Gamma and
    // /WhitePoint (§8.6.5.2) as a CalGray fill or image is.
    if matches!(base_cs, ColorSpace::CalGray) {
        let dict = base_obj
            .as_array()
            .and_then(|a| a.get(1))
            .map(|d| match (d, doc) {
                (Object::Reference(r), Some(doc)) => {
                    doc.load_object(*r).unwrap_or_else(|_| d.clone())
                },
                _ => d.clone(),
            });
        let cal = crate::color::CalGray::from_dict(dict.as_ref().and_then(|d| d.as_dict()));
        let to_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let rgb_palette = palette_bytes
            .iter()
            .flat_map(|&a| {
                let (x, y, z) = cal.to_xyz(f32::from(a) / 255.0);
                let (r, g, b) = crate::color::xyz_to_srgb(x, y, z);
                [to_byte(r), to_byte(g), to_byte(b)]
            })
            .collect();
        return Ok(Some(IndexedResolution {
            base_fmt: PixelFormat::RGB,
            palette: rgb_palette,
            base_profile: None,
        }));
    }

    // A CalRGB base's entries are A, B, C, converted through its /Gamma and
    // /Matrix (§8.6.5.3) as a CalRGB fill or image is.
    if matches!(base_cs, ColorSpace::CalRGB) {
        let dict = base_obj
            .as_array()
            .and_then(|a| a.get(1))
            .map(|d| match (d, doc) {
                (Object::Reference(r), Some(doc)) => {
                    doc.load_object(*r).unwrap_or_else(|_| d.clone())
                },
                _ => d.clone(),
            });
        let cal = crate::color::CalRgb::from_dict(dict.as_ref().and_then(|d| d.as_dict()));
        let to_byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let rgb_palette = palette_bytes
            .chunks(3)
            .flat_map(|e| {
                let f = |i: usize| f32::from(e.get(i).copied().unwrap_or(0)) / 255.0;
                let (x, y, z) = cal.to_xyz(f(0), f(1), f(2));
                let (r, g, b) = crate::color::xyz_to_srgb(x, y, z);
                [to_byte(r), to_byte(g), to_byte(b)]
            })
            .collect();
        return Ok(Some(IndexedResolution {
            base_fmt: PixelFormat::RGB,
            palette: rgb_palette,
            base_profile: None,
        }));
    }

    Ok(Some(IndexedResolution {
        base_fmt,
        palette: palette_bytes,
        base_profile,
    }))
}

/// Reduce a big-endian 16-bit colour sample (`hi`, `lo` bytes) to 8 bits,
/// rounding `v * 255 / 65535` to the nearest value. Preferred over the crude
/// high-byte drop (`v >> 8`), which floors and biases every sample downward by
/// up to ~1 LSB. `v == 0xFFFF` maps to `255` and `v == 0` to `0` exactly.
#[inline]
fn reduce_16_to_8(hi: u8, lo: u8) -> u8 {
    let v = u16::from_be_bytes([hi, lo]) as u32;
    ((v * 255 + 32_767) / 65_535) as u8
}

/// Expand packed Indexed image indices into RGB bytes using the palette.
///
/// Supports 1, 2, 4, and 8 bit-per-component index streams. Rows are padded
/// to byte boundaries per the PDF spec.
///
/// Returns `Err(Error::Image)` when the requested dimensions would require
/// more than `MAX_INDEXED_OUTPUT_BYTES` to decode, or when the `usize`
/// arithmetic on `width * height * channels` / `width * bpc` overflows,
/// or when the input `raw` buffer is too short to supply every row of the
/// requested height. This is an input-amplification guard for maliciously
/// crafted PDFs that pair tiny streams with extreme Indexed image
/// dimensions.
#[cfg(test)]
fn expand_indexed_to_rgb(
    raw: &[u8],
    palette: &[u8],
    base_fmt: PixelFormat,
    width: u32,
    height: u32,
    bpc: u8,
) -> Result<Vec<u8>> {
    expand_indexed_to_rgb_with_transform(raw, palette, base_fmt, width, height, bpc, None)
}

/// Like [`expand_indexed_to_rgb`] but routes CMYK palette entries
/// through an ICC transform when one is supplied. Used during image
/// extraction when the base colour space is `/ICCBased` with N=4.
fn expand_indexed_to_rgb_with_transform(
    raw: &[u8],
    palette: &[u8],
    base_fmt: PixelFormat,
    width: u32,
    height: u32,
    bpc: u8,
    transform: Option<&crate::color::Transform>,
) -> Result<Vec<u8>> {
    /// Hard cap on the decoded output buffer size (256 MiB). Legitimate
    /// Indexed images in real PDFs are several orders of magnitude below
    /// this — the cap only fires on pathological / adversarial inputs
    /// where `width * height` is billions of pixels.
    const MAX_INDEXED_OUTPUT_BYTES: usize = crate::limits::MAX_SAMPLE_BUFFER_BYTES;

    let w = width as usize;
    let h = height as usize;
    let n = base_fmt.bytes_per_pixel();

    // ISO 32000-2 §8.9.5.1 mandates bpc ∈ {1, 2, 4, 8} for Indexed color
    // spaces. Anything else (0, 3, 5, 6, 7, 9, 12, 16, …) used to be
    // accepted silently — bpc=0 was coerced to 1 and any other value fell
    // through the `read_index` `_ => 0` arm, producing a solid palette-
    // entry-0 image with no error. Reject up front so malformed input is
    // surfaced instead of decoded into nonsense pixels.
    if !matches!(bpc, 1 | 2 | 4 | 8) {
        return Err(Error::Image(format!(
            "Indexed image has invalid /BitsPerComponent {bpc} \
             (PDF spec requires 1, 2, 4, or 8)"
        )));
    }

    // Checked arithmetic for `bytes_per_row = ceil(w * bpc / 8)`.
    let bytes_per_row = w
        .checked_mul(bpc as usize)
        .map(|v| v.div_ceil(8))
        .ok_or_else(|| {
            Error::Image(format!("Indexed image row width overflow: {w} × {bpc} bpc exceeds usize"))
        })?;

    // Checked arithmetic for `w * h * 3` (output always written as RGB).
    let output_bytes = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| {
            Error::Image(format!("Indexed image output size overflow: {w} × {h} × 3 exceeds usize"))
        })?;

    if output_bytes > MAX_INDEXED_OUTPUT_BYTES {
        return Err(Error::Image(format!(
            "Indexed image decode would produce {output_bytes} bytes, \
             exceeds guard limit of {MAX_INDEXED_OUTPUT_BYTES} bytes \
             (width={w}, height={h})"
        )));
    }

    // The decoded index stream must cover every row of the image.
    // Truncated streams used to get silently zero-padded, which lets a
    // malicious PDF pair a 10-byte stream with a 10 000 × 10 000 image
    // and force a ~300 MiB allocation filled with default palette entry
    // 0. Reject that shape up front.
    let required_bytes = bytes_per_row.checked_mul(h).ok_or_else(|| {
        Error::Image(format!(
            "Indexed image required-input size overflow: {bytes_per_row} × {h} exceeds usize"
        ))
    })?;
    if raw.len() < required_bytes {
        return Err(Error::Image(format!(
            "Indexed image index stream truncated: {} bytes available, \
             {} required ({} bytes/row × {} rows)",
            raw.len(),
            required_bytes,
            bytes_per_row,
            h
        )));
    }

    let mut out = Vec::with_capacity(output_bytes);

    let read_index = |row: &[u8], x: usize| -> usize {
        match bpc {
            8 => row.get(x).copied().unwrap_or(0) as usize,
            4 => {
                let byte_idx = x / 2;
                let b = row.get(byte_idx).copied().unwrap_or(0);
                if x.is_multiple_of(2) {
                    (b >> 4) as usize
                } else {
                    (b & 0x0F) as usize
                }
            },
            2 => {
                let byte_idx = x / 4;
                let b = row.get(byte_idx).copied().unwrap_or(0);
                let shift = 6 - (x % 4) * 2;
                ((b >> shift) & 0x03) as usize
            },
            1 => {
                let byte_idx = x / 8;
                let b = row.get(byte_idx).copied().unwrap_or(0);
                let shift = 7 - (x % 8);
                ((b >> shift) & 0x01) as usize
            },
            // Unreachable: bpc is validated to be in {1, 2, 4, 8} above
            // before the closure is called, so this arm only exists to
            // satisfy exhaustiveness on `u8`.
            _ => unreachable!("bpc validated to {{1,2,4,8}} before read_index"),
        }
    };

    for y in 0..h {
        let row_start = y * bytes_per_row;
        let row_end = (row_start + bytes_per_row).min(raw.len());
        let row: &[u8] = if row_start < raw.len() {
            &raw[row_start..row_end]
        } else {
            &[]
        };
        // The palette defines the valid index range, so its last complete
        // entry is `hival` as far as this buffer is concerned.
        let last_entry = if n == 0 {
            0
        } else {
            (palette.len() / n).saturating_sub(1)
        };
        for x in 0..w {
            // ISO 32000-1:2008 §8.6.6.3 (`docs/spec/pdf.md`:11053-11054): the
            // index "should be an integer in the range 0 to hival … if it is
            // outside the range 0 to hival, it shall be adjusted to the
            // nearest value within that range."
            //
            // Adjusted to the nearest value, not treated as an error. Emitting
            // black for an out-of-range index — which is what this did — is a
            // colour the file never asked for, and it darkens the page: on the
            // file named for this case we rendered a mean tone of 222.34 where
            // four engines agree on 231.72–235.49.
            let idx = read_index(row, x).min(last_entry);
            let off = idx * n;
            if off + n > palette.len() {
                out.extend_from_slice(&[0, 0, 0]);
                continue;
            }
            match base_fmt {
                PixelFormat::RGB => out.extend_from_slice(&palette[off..off + 3]),
                PixelFormat::Grayscale => {
                    let g = palette[off];
                    out.push(g);
                    out.push(g);
                    out.push(g);
                },
                PixelFormat::CMYK => {
                    let c = palette[off];
                    let m = palette[off + 1];
                    let y_c = palette[off + 2];
                    let k = palette[off + 3];
                    let [r, g, b] = if let Some(t) = transform {
                        t.convert_cmyk_pixel(c, m, y_c, k)
                    } else {
                        cmyk_pixel_to_rgb(c, m, y_c, k)
                    };
                    out.push(r);
                    out.push(g);
                    out.push(b);
                },
            }
        }
    }
    Ok(out)
}

/// Convert a single DeviceCMYK pixel to RGB.
///
/// Shared conversion math used by both bulk CMYK->RGB and Indexed palette
/// expansion so the two paths cannot drift apart.
///
/// Uses the PROCESS-INK conversion (`color::cmyk_to_rgb`, tetralinear over the
/// 16 measured ink corners of the CMYK cube), NOT the naive additive-then-clamp
/// `R = 1 - min(1, C+K)`. The additive form treats the inks as pure subtractive
/// primaries and so renders 100% K as `#000000` and 100% cyan as `#00FFFF`;
/// DeviceCMYK is a *device* space, so the colour is what the inks look like -
/// 100% K is `#231F20`, 100% cyan `#00ADEF`. This is the same conversion the
/// text/vector paths already use, so a DeviceCMYK image now matches the colour
/// of DeviceCMYK text and fills on the same page. For `/ICCBased` CMYK a real
/// CMM (qcms / lcms2) still takes precedence when a profile is available; this
/// is the no-profile fallback.
pub(crate) fn cmyk_pixel_to_rgb(c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
    let (r, g, b) = crate::color::cmyk_to_rgb(
        c as f32 / 255.0,
        m as f32 / 255.0,
        y as f32 / 255.0,
        k as f32 / 255.0,
    );
    [
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    ]
}

/// The dictionary of a `[/Lab << … >>]` colour space.
fn lab_dict(
    cs_obj: &crate::object::Object,
) -> Option<&std::collections::HashMap<String, crate::object::Object>> {
    cs_obj.as_array()?.get(1)?.as_dict()
}

/// A `/Lab` colour space's parameters (§8.6.5.4, Table 67): the white point
/// and the `/Range` of a* and b*.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LabParams {
    pub white: [f64; 3],
    /// `/BlackPoint`, default `[0 0 0]` (Table 65).
    pub black: [f32; 3],
    /// `[amin amax bmin bmax]`, default `[-100 100 -100 100]`.
    pub range: [f64; 4],
    /// The image's `/Decode`, `[Lmin Lmax amin amax bmin bmax]`, when it has
    /// one; otherwise Table 90's default, L* 0–100 and a*, b* over `range`.
    pub decode: Option<[f64; 6]>,
}

impl LabParams {
    /// Read the parameters from a resolved `[/Lab << … >>]` colour space.
    pub(crate) fn from_color_space(cs_obj: &crate::object::Object) -> Self {
        let lab = crate::color::Lab::from_dict(lab_dict(cs_obj));
        Self {
            white: lab.white.map(f64::from),
            black: lab.black,
            range: lab.range.map(f64::from),
            decode: None,
        }
    }
}

/// One Lab image sample — L*, a*, b* bytes under the image's `/Decode`, or
/// Table 90's default — to sRGB.
fn lab_sample_to_rgb(l_byte: u8, a_byte: u8, b_byte: u8, lab: &LabParams) -> [u8; 3] {
    let [amin, amax, bmin, bmax] = lab.range;
    let [lo_l, hi_l, lo_a, hi_a, lo_b, hi_b] =
        lab.decode.unwrap_or([0.0, 100.0, amin, amax, bmin, bmax]);
    let map = |byte: u8, lo: f64, hi: f64| lo + f64::from(byte) / 255.0 * (hi - lo);
    let l_star = map(l_byte, lo_l, hi_l);
    let a_star = map(a_byte, lo_a, hi_a);
    let b_star = map(b_byte, lo_b, hi_b);
    lab_star_to_rgb(l_star, a_star, b_star, lab.white, lab.black)
}

/// Convert a Lab-encoded palette to sRGB.
///
/// Each entry is 3 bytes: L* (byte 0), a* (byte 1), b* (byte 2), each mapped
/// linearly onto its component's range (§8.6.6.3): L* onto 0–100, and a*
/// and b* onto the Lab space's `/Range` (Table 65, default
/// `[−100 100 −100 100]`), as a non-indexed Lab sample is.
///
/// Then Lab → XYZ (whitepoint-relative) → sRGB with standard gamma.
pub(crate) fn lab_palette_to_rgb(palette: &[u8], lab: &LabParams) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(palette.len());
    for chunk in palette.chunks(3) {
        if chunk.len() < 3 {
            rgb.extend_from_slice(&[0, 0, 0]);
            continue;
        }
        let [r, g, b] = lab_sample_to_rgb(chunk[0], chunk[1], chunk[2], lab);
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
    }
    rgb
}

/// CIE L*a*b* to 8-bit sRGB against the given white and black points
/// (§8.6.5.4), through [`crate::color::lab_to_srgb`], the conversion every Lab
/// colour takes.
pub(crate) fn lab_star_to_rgb(
    l_star: f64,
    a_star: f64,
    b_star: f64,
    white: [f64; 3],
    black: [f32; 3],
) -> [u8; 3] {
    let (r, g, b) = crate::color::lab_to_srgb(
        l_star as f32,
        a_star as f32,
        b_star as f32,
        white.map(|v| v as f32),
        black,
    );
    [r, g, b].map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
}

/// Convert a raw CMYK byte stream (4 bytes per pixel) to straight RGB bytes
/// (3 bytes per pixel) using the process-ink model per pixel.
///
/// This is a non-ICC conversion and does not handle Adobe-inverted JPEG CMYK;
/// for JPEG-encoded CMYK streams use `decode_adobe_cmyk_jpeg` instead.
pub fn cmyk_to_rgb(cmyk: &[u8]) -> Vec<u8> {
    cmyk_to_rgb_with_transform(cmyk, None)
}

/// Like [`cmyk_to_rgb`] but routes through an ICC transform when given,
/// and falls through to the process-ink model otherwise. Used by save_raw_as_* when
/// the source image carries an ICC profile.
pub fn cmyk_to_rgb_with_transform(
    cmyk: &[u8],
    transform: Option<&crate::color::Transform>,
) -> Vec<u8> {
    if let Some(t) = transform {
        return t.convert_cmyk_buffer(cmyk);
    }
    let mut rgb = Vec::with_capacity((cmyk.len() / 4) * 3);
    for chunk in cmyk.as_chunks::<4>().0 {
        let [r, g, b] = cmyk_pixel_to_rgb(chunk[0], chunk[1], chunk[2], chunk[3]);
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
    }
    rgb
}

/// Decode a CMYK-colourspace JPEG to straight RGB bytes, applying Adobe's
/// Thin wrapper that falls back to the intent-less, profile-less
/// variant — kept as the public, backwards-compatible entry point.
pub fn decode_cmyk_jpeg_to_rgb(jpeg_data: &[u8]) -> Result<Vec<u8>> {
    decode_cmyk_jpeg_to_rgb_with_profile(jpeg_data, None)
}

/// Decode a DeviceCMYK JPEG to raw 8-bpc CMYK samples (W*H*4 bytes,
/// channel order C, M, Y, K). Output is the raw DCT sample plane treated
/// as straight CMYK ink (0 = no ink, 255 = full coverage), matching how
/// poppler / Ghostscript render DCTDecode CMYK streams inside a PDF.
///
/// `jpeg-decoder` 0.3 applies Adobe's `255 - x` inversion to EVERY
/// 4-component JPEG that carries an Adobe APP14 marker
/// (`color_convert_line_cmyk` for `transform = 0`; `color_convert_line_ycck`
/// for `transform = 2`). PDF renderers do not do that inversion - they use
/// the raw DCT samples as the CMYK ink. So whenever an Adobe marker is
/// present, pdf_oxide must undo the decoder's inversion with a second
/// `255 - x` to recover the raw samples:
///
/// - `color_transform = 0` (plain CMYK, Photoshop / Distiller default) -
///   undo the decoder's `color_convert_line_cmyk` inversion.
/// - `color_transform = 2` (YCCK, Adobe Illustrator default) - the decoder
///   ran YCbCr->RGB plus `255 - K`; the same `255 - x` on all four channels
///   recovers the raw CMYK plane.
/// - no APP14 marker - the samples are used as-is (non-Adobe convention),
///   left unchanged to avoid disturbing non-Adobe JPEG handling.
///
/// The jpeg-decoder inversion contract is pinned by
/// `tests/test_jpeg_decoder_cmyk_contract.rs`; the Adobe decode path is
/// covered by `tests/test_cmyk_jpeg_adobe_inversion.rs`. If a future
/// jpeg-decoder release changes its inversion behaviour, those tests fire
/// before real fixtures regress.
///
/// Used by the separation pipeline to route CMYK image channels directly
/// to the matching ink plates without going through a colour-space
/// conversion to RGB and back. Only the rendering feature consumes this;
/// without it the function would be dead code under `-D warnings`.
#[cfg(feature = "rendering")]
pub(crate) fn decode_cmyk_jpeg_to_raw_cmyk(jpeg_data: &[u8]) -> Result<Vec<u8>> {
    if !jpeg_frame_within_ceiling(jpeg_data) {
        return Err(Error::Image(
            "CMYK JPEG: the frame declares more samples than the decode limit".to_string(),
        ));
    }
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg_data));
    let cmyk = decoder
        .decode()
        .map_err(|e| Error::Decode(format!("Failed to decode CMYK JPEG: {}", e)))?;
    let info = decoder
        .info()
        .ok_or_else(|| Error::Decode("JPEG info unavailable".to_string()))?;

    let pixel_count = (info.width as usize) * (info.height as usize);
    let expected = pixel_count * 4;
    if cmyk.len() < expected {
        return Err(Error::Decode(format!(
            "CMYK JPEG decoded {} bytes, expected {}",
            cmyk.len(),
            expected
        )));
    }

    let mut raw = cmyk;
    raw.truncate(expected);
    // jpeg-decoder has already applied a `255 - x` inversion; undo it to
    // recover the raw DCT samples poppler uses as straight CMYK ink.
    //
    // The undo used to run only when an Adobe APP14 marker was present, which
    // is wrong twice over. ISO 32000-1:2008 Table 13 (`docs/spec/pdf.md:2979`)
    // says that when the marker is absent "the default value of ColorTransform
    // shall be 1 if the image has three components and **0 otherwise**" — so
    // for four components, no marker *is* transform 0, the very case the undo
    // handles. And measurement settles it independently: `jpeg-decoder`
    // returns byte-identical samples for the same image with and without the
    // marker, pinned by `tests/test_cmyk_jpeg_without_app14_marker.rs`. A
    // marker-less 4-component JPEG therefore kept the decoder's inversion and
    // rendered as the complement of its ink.
    //
    // Only an explicit marker declaring some other transform opts out.
    if cmyk_jpeg_samples_are_inverted(jpeg_data) {
        for b in raw.iter_mut() {
            *b = 255 - *b;
        }
    }
    Ok(raw)
}

/// The DCT filter's `/ColorTransform` (ISO 32000-1:2008 Table 13), when the
/// stream dictionary sets one.
fn dct_color_transform(
    dict: &std::collections::HashMap<String, crate::object::Object>,
) -> Option<i64> {
    crate::object::decode_parms_for_filter(dict, &["DCTDecode", "DCT"])?
        .get("ColorTransform")?
        .as_integer()
}

/// A DCT stream after its `/ColorTransform` is applied.
enum DctSamples {
    /// The JPEG, to be decoded as its own markers say.
    Jpeg(Vec<u8>),
    /// Three-component samples decoded without conversion, as RGB.
    Rgb(Vec<u8>),
}

/// Whether a JPEG's frame is one a decode to samples may allocate for: at most the raw-sample
/// ceiling, or up to `limits::MAX_JPEG_FRAME_BYTES` when the stream is in proportion to it.
/// Read from the header alone, because the frame is two 16-bit sizes and a few hundred
/// bytes can declare 17 GB. Asked before the `/ColorTransform` conversion and the two
/// CMYK decodes; the plain RGB and grey decode of the `image` crate is bounded by that
/// crate's own allocation limit instead.
fn jpeg_frame_within_ceiling(jpeg: &[u8]) -> bool {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg));
    if decoder.read_info().is_err() {
        return true; // not a readable frame: the decode that follows reports it
    }
    let Some(info) = decoder.info() else {
        return true;
    };
    let components = match info.pixel_format {
        jpeg_decoder::PixelFormat::L8 => 1,
        jpeg_decoder::PixelFormat::L16 => 2,
        jpeg_decoder::PixelFormat::RGB24 => 3,
        jpeg_decoder::PixelFormat::CMYK32 => 4,
    };
    usize::from(info.width)
        .checked_mul(usize::from(info.height))
        .and_then(|n| n.checked_mul(components))
        .is_some_and(|n| {
            n <= crate::limits::MAX_SAMPLE_BUFFER_BYTES
                || (n <= crate::limits::MAX_JPEG_FRAME_BYTES
                    && jpeg.len() >= n / crate::limits::JPEG_MAX_SAMPLES_PER_BYTE)
        })
}

/// Apply a DCT stream's `/ColorTransform` to a JPEG that carries no Adobe
/// marker.
///
/// ISO 32000-1:2008 Table 13: a marker decides the conversion and the
/// parameter is then ignored; without one the parameter decides, and without
/// both the default is 1 for three components and 0 otherwise. The decoders
/// apply that default by themselves, so only the two values that depart from
/// it act here:
///
///  - three components under 0 hold RGB samples, decoded with no conversion;
///  - four components under 1 hold YCCK samples, marked so (Adobe transform
///    2) for the CMYK path, which reads the marker.
///
/// `declared` is the dictionary's /Width and /Height; a frame of another size
/// keeps the ordinary path, which fits it to them.
fn apply_dct_color_transform(
    jpeg: Vec<u8>,
    color_transform: Option<i64>,
    declared: (u32, u32),
) -> DctSamples {
    let Some(ct @ (0 | 1)) = color_transform else {
        return DctSamples::Jpeg(jpeg);
    };
    if scan_app14_color_transform(&jpeg).is_some() {
        return DctSamples::Jpeg(jpeg);
    }
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg.as_slice()));
    let Some(info) = decoder.read_info().ok().and_then(|()| decoder.info()) else {
        return DctSamples::Jpeg(jpeg);
    };
    if !jpeg_frame_within_ceiling(&jpeg) {
        // The JPEG is kept as it is; its colours follow the conversion its own
        // markers imply, not /ColorTransform, so the loss is said, not logged only.
        crate::extractors::warnings::report_content_skipped(
            "DCTDecode: /ColorTransform not applied: the JPEG frame is over the decode limit"
                .to_string(),
        );
        log::warn!(
            "DCTDecode: /ColorTransform not applied: the JPEG frame is over the decode limit"
        );
        return DctSamples::Jpeg(jpeg);
    }
    match (info.pixel_format, ct) {
        (jpeg_decoder::PixelFormat::RGB24, 0)
            if (u32::from(info.width), u32::from(info.height)) == declared =>
        {
            // `RGB` interleaves the samples as they are; `None` would write
            // each row one component after another.
            decoder.set_color_transform(jpeg_decoder::ColorTransform::RGB);
            match decoder.decode() {
                Ok(pixels) => DctSamples::Rgb(pixels),
                Err(e) => {
                    log::warn!(
                        "DCTDecode: /ColorTransform 0 samples did not decode ({e}); \
                         decoding with the conversion the JPEG's own markers imply"
                    );
                    DctSamples::Jpeg(jpeg)
                },
            }
        },
        (jpeg_decoder::PixelFormat::CMYK32, 1) if jpeg.starts_with(&[0xFF, 0xD8]) => {
            let mut marked = Vec::with_capacity(jpeg.len() + 16);
            marked.extend_from_slice(&jpeg[..2]);
            // APP14, length 14: "Adobe", version 100, two flag words, transform.
            marked.extend_from_slice(&[0xFF, 0xEE, 0x00, 0x0E]);
            marked.extend_from_slice(b"Adobe");
            marked.extend_from_slice(&[0x00, 0x64, 0x00, 0x00, 0x00, 0x00, 0x02]);
            marked.extend_from_slice(&jpeg[2..]);
            DctSamples::Jpeg(marked)
        },
        _ => DctSamples::Jpeg(jpeg),
    }
}

/// Whether `jpeg-decoder`'s output for this 4-component JPEG carries its
/// `255 - x` inversion, so the extractor must undo it.
///
/// True when there is no Adobe APP14 marker (Table 13 makes that
/// `ColorTransform 0` for four components) or when the marker declares
/// transform 0 (plain CMYK) or 2 (YCCK). An explicit marker declaring anything
/// else is taken at its word.
fn cmyk_jpeg_samples_are_inverted(jpeg_data: &[u8]) -> bool {
    matches!(scan_app14_color_transform(jpeg_data), None | Some(0) | Some(2))
}

/// Decode a DCT stream at the coarsest 1/2, 1/4 or 1/8 scale that still covers
/// `target` device pixels, or `None` to leave it to the full-size path.
///
/// ISO 32000-1:2008 §8.9.5.2 (`docs/spec/pdf.md`:8475) says an image "shall be
/// mapped to a region of the page by temporarily altering the CTM ...
/// regardless of the number of samples in the image". Samples finer than the
/// painted footprint therefore cannot reach the output: they are decoded,
/// stored, and then discarded by the resampler. JPEG is one of the formats
/// that can stop short — `jpeg-decoder` implements 1/8, 1/4 and 1/2 IDCT sizes
/// and picks the smallest that still covers the request — so the memory bound
/// Introduced can reach it, where before only JPEG 2000 could act on the
/// hint and every other format ignored it.
///
/// Returns the samples, their format, and the dimensions actually decoded.
/// The width and height the JPEG frame header declares, from the header
/// alone.
fn jpeg_frame_size(jpeg: &[u8]) -> Option<(u32, u32)> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg));
    decoder.read_info().ok()?;
    let info = decoder.info()?;
    Some((u32::from(info.width), u32::from(info.height)))
}

/// Fit a decoded codestream to the sample grid the image dictionary declares.
///
/// ISO 32000-1:2008 §8.9.5: `/Width` and `/Height` are the image's size in
/// samples, and the data is "a sequence of rows" of that width from the top
/// of the image down. A frame header that claims more is clipped — its
/// extra rows and columns are not part of the image — and one that
/// delivers less is padded with transparent samples, so the rows it never
/// carried are not painted. A pdfium fixture puts a 612 × 65535 progressive
/// JPEG under `/Height 792`; scaling the whole codestream into the unit
/// square painted 94% of a page that pdfium and poppler paint 2%.
fn clip_to_sample_grid(
    img: image::DynamicImage,
    width: u32,
    height: u32,
) -> Result<image::DynamicImage> {
    if width == 0 || height == 0 || (img.width() == width && img.height() == height) {
        return Ok(img);
    }
    log::warn!(
        "Image codestream is {}x{} but the dictionary declares {}x{}; \
         fitting it to the dictionary's sample grid (ISO 32000-1 §8.9.5)",
        img.width(),
        img.height(),
        width,
        height
    );
    let (w, h) = (img.width().min(width), img.height().min(height));
    let cropped = img.crop_imm(0, 0, w, h);
    if w == width && h == height {
        return Ok(cropped);
    }
    // The canvas is the dictionary's size, not the codestream's.
    crate::limits::sample_buffer_len(width, height, 4, "sample-grid padding")?;
    let mut padded = image::RgbaImage::from_pixel(width, height, image::Rgba([0, 0, 0, 0]));
    image::imageops::replace(&mut padded, &cropped.to_rgba8(), 0, 0);
    Ok(image::DynamicImage::ImageRgba8(padded))
}

fn reduced_dct_decode(
    jpeg: &[u8],
    declared: (u32, u32),
    target: (u32, u32),
) -> Option<(Vec<u8>, PixelFormat, u32, u32)> {
    let (tw, th) = target;
    if tw == 0 || th == 0 {
        return None;
    }
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg));
    decoder.read_info().ok()?;
    let full = decoder.info()?;
    // A frame header that disagrees with the dictionary's /Width and /Height
    // is clipped to them on the ordinary path (`to_dynamic_image`); a reduced
    // decode would scale the whole codestream instead.
    if (u32::from(full.width), u32::from(full.height)) != declared {
        return None;
    }
    // 1/2 is the coarsest reduction that still covers the footprint, so there
    // is nothing to save unless the source is at least twice the footprint in
    // both axes. Checking first keeps the ordinary path byte-identical for
    // every image that is painted at or near its own size.
    if u32::from(full.width) < tw.saturating_mul(2) || u32::from(full.height) < th.saturating_mul(2)
    {
        return None;
    }
    let (w, h) = decoder
        .scale(tw.min(u32::from(u16::MAX)) as u16, th.min(u32::from(u16::MAX)) as u16)
        .ok()?;
    if w >= full.width && h >= full.height {
        return None; // no reduction was chosen; leave the ordinary path alone
    }
    let pixels = decoder.decode().ok()?;
    let info = decoder.info()?;
    let format = match info.pixel_format {
        jpeg_decoder::PixelFormat::L8 => PixelFormat::Grayscale,
        jpeg_decoder::PixelFormat::RGB24 => PixelFormat::RGB,
        // L16 and CMYK32 keep their existing routes: the first is not one of
        // this enum's formats, and the second must go through the Adobe-aware
        // inversion in `decode_cmyk_jpeg_to_rgb_with_profile`.
        _ => return None,
    };
    Some((pixels, format, u32::from(info.width), u32::from(info.height)))
}

/// Like [`decode_cmyk_jpeg_to_rgb`] but applies the given ICC transform
/// when provided, falling back to the process-ink model otherwise. Used internally by
/// `PdfImage::save_as_*` when the source image carries an ICCBased
/// colour space (or when the document's `OutputIntents` supplied a
/// default CMYK profile).
///
/// APP14 handling matches `decode_cmyk_jpeg_to_raw_cmyk`: when an Adobe
/// marker is present (CMYK transform 0 or YCCK transform 2), jpeg-decoder's
/// `255 - x` inversion is undone to recover the raw DCT samples poppler
/// treats as straight CMYK; without a marker the samples pass through.
pub fn decode_cmyk_jpeg_to_rgb_with_profile(
    jpeg_data: &[u8],
    transform: Option<&crate::color::Transform>,
) -> Result<Vec<u8>> {
    let (straight_cmyk, _, _) = straight_cmyk_jpeg_samples(jpeg_data)?;
    Ok(cmyk_samples_to_rgb(&straight_cmyk, transform))
}

/// CMYK samples to RGB through `transform`, or the process-ink fallback.
fn cmyk_samples_to_rgb(
    straight_cmyk: &[u8],
    transform: Option<&crate::color::Transform>,
) -> Vec<u8> {
    if let Some(t) = transform {
        return t.convert_cmyk_buffer(straight_cmyk);
    }
    // Process-ink fallback.
    let mut rgb = Vec::with_capacity(straight_cmyk.len() / 4 * 3);
    for chunk in straight_cmyk.as_chunks::<4>().0 {
        let [r, g, b] = cmyk_pixel_to_rgb(chunk[0], chunk[1], chunk[2], chunk[3]);
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
    }
    rgb
}

/// A four-component JPEG's samples as straight CMYK ink, with its frame
/// width and height.
fn straight_cmyk_jpeg_samples(jpeg_data: &[u8]) -> Result<(Vec<u8>, u32, u32)> {
    if !jpeg_frame_within_ceiling(jpeg_data) {
        return Err(Error::Image(
            "CMYK JPEG: the frame declares more samples than the decode limit".to_string(),
        ));
    }
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg_data));
    let cmyk = decoder
        .decode()
        .map_err(|e| Error::Decode(format!("Failed to decode CMYK JPEG: {}", e)))?;
    let info = decoder
        .info()
        .ok_or_else(|| Error::Decode("JPEG info unavailable".to_string()))?;

    let pixel_count = (info.width as usize) * (info.height as usize);
    let expected = pixel_count * 4;
    if cmyk.len() < expected {
        return Err(Error::Decode(format!(
            "CMYK JPEG decoded {} bytes, expected {}",
            cmyk.len(),
            expected
        )));
    }

    // Undo jpeg-decoder's Adobe `255 - x` inversion (applied for any APP14
    // CMYK transform 0 or YCCK transform 2) to recover the raw DCT samples,
    // which poppler / Ghostscript render as straight CMYK ink. No marker ->
    // pass through unchanged.
    let straight_cmyk: Vec<u8> = if cmyk_jpeg_samples_are_inverted(jpeg_data) {
        cmyk[..expected].iter().map(|b| 255 - *b).collect()
    } else {
        cmyk[..expected].to_vec()
    };
    Ok((straight_cmyk, u32::from(info.width), u32::from(info.height)))
}

/// A JPEG's samples, one byte per component, as the colour space's `ncomp`
/// components (1, 3 or 4) — before any colour conversion, so `/Decode` and
/// a colour-key `/Mask` can address them (§8.9.5.2, §8.9.6.4) — with the
/// frame width and height.
/// A DCT stream's samples in its frame's own component count (§7.4.8), for
/// a stream with no image dictionary to say how many there are.
pub(crate) fn dct_stream_samples(jpeg_data: &[u8]) -> Result<Vec<u8>> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg_data));
    decoder
        .read_info()
        .map_err(|e| Error::Decode(format!("JPEG frame header unreadable: {e}")))?;
    let ncomp = match decoder.info().map(|i| i.pixel_format) {
        Some(jpeg_decoder::PixelFormat::CMYK32) => 4,
        Some(jpeg_decoder::PixelFormat::RGB24) => 3,
        _ => 1,
    };
    dct_samples(jpeg_data, ncomp).map(|(samples, _, _)| samples)
}

pub(crate) fn dct_samples(jpeg_data: &[u8], ncomp: usize) -> Result<(Vec<u8>, u32, u32)> {
    // The frame header is read first and its size held to the decode limit,
    // so a JPEG whose frame is far larger than its image cannot make the
    // decoder allocate it.
    let (w, h) = jpeg_frame_size(jpeg_data)
        .ok_or_else(|| Error::Decode("JPEG frame header unreadable".to_string()))?;
    crate::limits::sample_buffer_len(w, h, ncomp.max(1), "JPEG samples")?;
    match ncomp {
        4 => straight_cmyk_jpeg_samples(jpeg_data),
        1 | 3 => {
            let img = image::load_from_memory(jpeg_data)
                .map_err(|e| Error::Decode(format!("Failed to decode JPEG: {e}")))?;
            let (w, h) = (img.width(), img.height());
            let samples = if ncomp == 1 {
                img.to_luma8().into_raw()
            } else {
                img.to_rgb8().into_raw()
            };
            Ok((samples, w, h))
        },
        _ => Err(Error::Decode(format!("a JPEG of {ncomp} components"))),
    }
}

/// Walk the JPEG marker stream for an Adobe APP14 ("Adobe") segment and
/// return its `color_transform` byte. The byte is 0 for plain CMYK
/// (Photoshop), 1 for YCbCr (3-channel), 2 for YCCK (Adobe Illustrator).
fn scan_app14_color_transform(jpeg_data: &[u8]) -> Option<u8> {
    let mut i = 0;
    while i + 1 < jpeg_data.len() {
        if jpeg_data[i] != 0xFF {
            i += 1;
            continue;
        }
        let marker = jpeg_data[i + 1];
        i += 2;
        if marker == 0x00 || marker == 0xFF {
            continue;
        }
        if matches!(marker, 0xD0..=0xD9) || marker == 0x01 {
            continue;
        }
        if i + 1 >= jpeg_data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([jpeg_data[i], jpeg_data[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > jpeg_data.len() {
            break;
        }
        if marker == 0xEE && seg_len >= 14 {
            let payload = &jpeg_data[i + 2..i + seg_len];
            if payload.len() >= 12 && payload.starts_with(b"Adobe") {
                return Some(payload[11]);
            }
        }
        if marker == 0xDA {
            break;
        }
        i += seg_len;
    }
    None
}

fn save_jpeg_as_png(jpeg_data: &[u8], path: impl AsRef<Path>) -> Result<()> {
    use image::ImageFormat;
    let img = image::load_from_memory_with_format(jpeg_data, ImageFormat::Jpeg)
        .map_err(|e| Error::Image(format!("Failed to decode JPEG: {}", e)))?;
    img.save_with_format(path, ImageFormat::Png)
        .map_err(|e| Error::Image(format!("Failed to save PNG: {}", e)))
}

/// Decide whether a given ICC transform should actually be applied to a
/// buffer of the given pixel format. The transform was compiled for
/// whatever component count the profile advertised; applying it to a
/// mismatched buffer (e.g. a 4-component CMYK transform to a 3-channel
/// RGB buffer) would produce garbage. A `None` transform, or a
/// transform whose profile components disagree with `format`, is
/// suppressed so the caller falls through to identity / fallback math.
fn icc_matches_format(
    transform: Option<&crate::color::Transform>,
    format: PixelFormat,
) -> Option<&crate::color::Transform> {
    let t = transform?;
    let needed = match format {
        PixelFormat::RGB => 3,
        PixelFormat::Grayscale => 1,
        PixelFormat::CMYK => 4,
    };
    if t.source_n_components() == needed {
        Some(t)
    } else {
        None
    }
}

fn save_raw_as_png(
    pixels: &[u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    transform: Option<&crate::color::Transform>,
    path: impl AsRef<Path>,
) -> Result<()> {
    use image::{ImageBuffer, ImageFormat, Luma, Rgb};

    match format {
        PixelFormat::RGB => {
            // RGB source through an ICC profile (Adobe RGB, ProPhoto, wide-
            // gamut cameras) → convert to sRGB before writing. With no
            // profile the bytes are assumed sRGB already and passed through.
            let rgb = match icc_matches_format(transform, format) {
                Some(t) => t.convert_rgb_buffer(pixels),
                None => pixels.to_vec(),
            };
            let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
                .ok_or_else(|| Error::Image("Invalid RGB image dimensions".to_string()))?;
            img.save_with_format(path, ImageFormat::Png)
                .map_err(|e| Error::Image(format!("Failed to save PNG: {}", e)))
        },
        PixelFormat::Grayscale => {
            // A Gray ICC profile promotes to sRGB RGB; without one the
            // single channel is written as an L8 PNG.
            if let Some(t) = icc_matches_format(transform, format) {
                let rgb = t.convert_gray_buffer(pixels);
                let img =
                    ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb).ok_or_else(|| {
                        Error::Image("Invalid grayscale image dimensions".to_string())
                    })?;
                img.save_with_format(path, ImageFormat::Png)
                    .map_err(|e| Error::Image(format!("Failed to save PNG: {}", e)))
            } else {
                let img = ImageBuffer::<Luma<u8>, _>::from_raw(width, height, pixels.to_vec())
                    .ok_or_else(|| {
                        Error::Image("Invalid grayscale image dimensions".to_string())
                    })?;
                img.save_with_format(path, ImageFormat::Png)
                    .map_err(|e| Error::Image(format!("Failed to save PNG: {}", e)))
            }
        },
        PixelFormat::CMYK => {
            let rgb = cmyk_to_rgb_with_transform(pixels, icc_matches_format(transform, format));
            let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
                .ok_or_else(|| Error::Image("Invalid CMYK image dimensions".to_string()))?;
            img.save_with_format(path, ImageFormat::Png)
                .map_err(|e| Error::Image(format!("Failed to save PNG: {}", e)))
        },
    }
}

fn save_raw_as_jpeg(
    pixels: &[u8],
    width: u32,
    height: u32,
    format: PixelFormat,
    transform: Option<&crate::color::Transform>,
    path: impl AsRef<Path>,
) -> Result<()> {
    use image::{ImageBuffer, ImageFormat, Luma, Rgb};

    match format {
        PixelFormat::RGB => {
            let rgb = match icc_matches_format(transform, format) {
                Some(t) => t.convert_rgb_buffer(pixels),
                None => pixels.to_vec(),
            };
            let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
                .ok_or_else(|| Error::Image("Invalid RGB image dimensions".to_string()))?;
            img.save_with_format(path, ImageFormat::Jpeg)
                .map_err(|e| Error::Image(format!("Failed to save JPEG: {}", e)))
        },
        PixelFormat::Grayscale => {
            if let Some(t) = icc_matches_format(transform, format) {
                let rgb = t.convert_gray_buffer(pixels);
                let img =
                    ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb).ok_or_else(|| {
                        Error::Image("Invalid grayscale image dimensions".to_string())
                    })?;
                img.save_with_format(path, ImageFormat::Jpeg)
                    .map_err(|e| Error::Image(format!("Failed to save JPEG: {}", e)))
            } else {
                let img = ImageBuffer::<Luma<u8>, _>::from_raw(width, height, pixels.to_vec())
                    .ok_or_else(|| {
                        Error::Image("Invalid grayscale image dimensions".to_string())
                    })?;
                img.save_with_format(path, ImageFormat::Jpeg)
                    .map_err(|e| Error::Image(format!("Failed to save JPEG: {}", e)))
            }
        },
        PixelFormat::CMYK => {
            let rgb = cmyk_to_rgb_with_transform(pixels, icc_matches_format(transform, format));
            let img = ImageBuffer::<Rgb<u8>, _>::from_raw(width, height, rgb)
                .ok_or_else(|| Error::Image("Invalid CMYK image dimensions".to_string()))?;
            img.save_with_format(path, ImageFormat::Jpeg)
                .map_err(|e| Error::Image(format!("Failed to save JPEG: {}", e)))
        },
    }
}

/// Decode a JBIG2-compressed PDF image stream into raw grayscale pixels.
/// Decode a JBIG2 stencil into packed 1-bit rows in the PDF sample convention.
///
/// An explicit `/Mask` is an image mask, and §8.9.6.2 reads its *samples*: a
/// sample of 0 marks the page. Table 12's example writes a JBIG2 image as
/// `/DeviceGray /BitsPerComponent 1`, in which 0 is black — so a black JBIG2
/// pixel is sample 0 and marks the page, which for an explicit mask means the
/// base image shows through there.
///
/// Returns `((width + 7) / 8) * height` bytes, MSB first, which is the layout
/// the stencil loop indexes. Without this the compressed bitstream reached
/// that loop unchanged: almost every sample fell past the end of the buffer
/// and the mask was silently ignored, so a scanned page rendered as the raw
/// grey scan with no text knocked out.
#[cfg(feature = "rendering")]
pub(crate) fn decode_jbig2_stencil(
    stream: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    dict: &std::collections::HashMap<String, crate::object::Object>,
    doc: Option<&crate::document::PdfDocument>,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let ImageData::Raw { pixels, .. } =
        decode_jbig2_image(stream, obj_ref, dict, doc, width, height)?
    else {
        return Err(Error::Image("JBIG2 stencil decode returned no samples".to_string()));
    };

    let row_bytes = (width as usize).div_ceil(8);
    // 0xFF = every sample 1 = "leave the previous contents unchanged", so a
    // row the decoder did not reach masks nothing out rather than erasing the
    // base image. The packed mask is an eighth of the samples already
    // budgeted by the decode above.
    crate::limits::sample_buffer_len(width, height, 1, "JBIG2 stencil")?;
    let mut packed = vec![0xFFu8; row_bytes * height as usize];
    for y in 0..height as usize {
        for x in 0..width as usize {
            let Some(&g) = pixels.get(y * width as usize + x) else {
                continue;
            };
            if g < 128 {
                // black -> sample 0
                packed[y * row_bytes + x / 8] &= !(0x80 >> (x % 8));
            }
        }
    }
    Ok(packed)
}

#[cfg(feature = "rendering")]
fn decode_jbig2_image(
    xobject: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    dict: &std::collections::HashMap<String, crate::object::Object>,
    doc: Option<&crate::document::PdfDocument>,
    width: u32,
    height: u32,
) -> Result<ImageData> {
    // The Jbig2Decoder in src/decoders/jbig2.rs is a pass-through: it returns
    // the raw compressed bitstream unchanged, which is exactly what hayro-jbig2
    // needs as input.
    let jbig2_bytes: Vec<u8> = if let (Some(d), Some(ref_id)) = (doc.as_ref(), obj_ref) {
        d.decode_stream_with_encryption(xobject, ref_id)?
    } else {
        xobject.decode_stream_data()?
    };

    // Load optional JBIG2Globals (shared symbol dictionaries referenced by multiple
    // embedded JBIG2 streams in the same PDF).
    let globals: Option<Vec<u8>> = (|| -> Option<Vec<u8>> {
        let dp = ccitt_or_jbig2_parms(dict, doc, &["JBIG2Decode"])?;
        let globals_ref = dp.as_dict()?.get("JBIG2Globals")?.as_reference()?;
        let d = doc.as_ref()?;
        let globals_obj = d.load_object(globals_ref).ok()?;
        d.decode_stream_with_encryption(&globals_obj, globals_ref)
            .ok()
    })();

    // Not strict: a stream cut short, or a region that fails, keeps what was
    // decoded before it, as other readers show such an image (the decoder's
    // strict mode refuses the whole image instead).
    let settings = hayro_jbig2::DecodeSettings::default();
    let globals = globals
        .as_deref()
        .map(|g| hayro_jbig2::Globals::new(g, &settings))
        .transpose()
        .map_err(|e| Error::Image(format!("JBIG2 globals decode error: {e}")))?;
    let image = hayro_jbig2::Page::new_embedded(&jbig2_bytes, globals.as_ref(), &settings)
        .map_err(|e| Error::Image(format!("JBIG2 decode error: {e}")))?;

    struct PixelCollector {
        pixels: Vec<u8>,
        row_buf: Vec<u8>,
    }

    impl hayro_jbig2::Decoder for PixelCollector {
        fn push_pixel(&mut self, black: bool) {
            self.row_buf.push(if black { 0 } else { 255 });
        }

        // chunk_count is the number of 8-pixel groups, not individual pixels.
        fn push_pixel_chunk(&mut self, black: bool, chunk_count: u32) {
            let v = if black { 0u8 } else { 255u8 };
            let n = chunk_count as usize * 8;
            self.row_buf.extend(std::iter::repeat_n(v, n));
        }

        fn next_line(&mut self) {
            self.pixels.append(&mut self.row_buf);
        }
    }

    // The decoder fills the region its own page-information segment declares,
    // which need not be the dictionary's; both are budgeted before either
    // buffer is reserved.
    crate::limits::sample_buffer_len(image.width(), image.height(), 1, "JBIG2 region")?;
    let mut collector = PixelCollector {
        pixels: Vec::with_capacity(crate::limits::sample_buffer_len(
            width,
            height,
            1,
            "JBIG2 samples",
        )?),
        row_buf: Vec::with_capacity(width as usize),
    };

    image
        .decode(&mut collector)
        .map_err(|e| Error::Image(format!("JBIG2 pixel decode error: {e}")))?;

    Ok(ImageData::Raw {
        pixels: collector.pixels,
        format: PixelFormat::Grayscale,
    })
}

#[cfg(not(feature = "rendering"))]
fn decode_jbig2_image(
    _xobject: &crate::object::Object,
    _obj_ref: Option<ObjectRef>,
    _dict: &std::collections::HashMap<String, crate::object::Object>,
    _doc: Option<&crate::document::PdfDocument>,
    _width: u32,
    _height: u32,
) -> Result<ImageData> {
    Err(Error::UnsupportedFilter(
        "JBIG2Decode — rebuild with the `rendering` feature to decode".to_string(),
    ))
}

/// A JPEG 2000 image mask's samples as packed 1-bit rows, MSB first, in the
/// PDF sample convention.
///
/// §7.4.9: for an `/ImageMask` image "the JPEG2000 data shall provide a
/// single colour channel with 1-bit samples". The stream decoder passes the
/// codestream through, so the stencil's samples are decoded here: the first
/// channel, a non-zero sample being 1 (a decoder may widen a 1-bit sample).
#[cfg(all(feature = "rendering", feature = "jpeg2000"))]
pub(crate) fn decode_jpx_stencil(codestream: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let img = crate::decoders::jpx::decode_jpx_indices_at(codestream, None)?;
    if img.width != width || img.height != height {
        return Err(Error::Image(format!(
            "JPX image mask decodes to {}x{}, not its /Width x /Height {width}x{height}",
            img.width, img.height
        )));
    }
    let channels = usize::from(img.num_components.max(1));
    let (w, h) = (width as usize, height as usize);
    let row_bytes = w.div_ceil(8);
    let mut rows = vec![0u8; row_bytes * h];
    for y in 0..h {
        for x in 0..w {
            if img
                .samples
                .get((y * w + x) * channels)
                .is_some_and(|&v| v != 0)
            {
                rows[y * row_bytes + x / 8] |= 0x80 >> (x % 8);
            }
        }
    }
    Ok(rows)
}

/// Without the `jpeg2000` feature a JPX image mask cannot be decoded.
#[cfg(all(feature = "rendering", not(feature = "jpeg2000")))]
pub(crate) fn decode_jpx_stencil(_codestream: &[u8], _width: u32, _height: u32) -> Result<Vec<u8>> {
    Err(Error::UnsupportedFilter(
        "JPXDecode (JPEG 2000) — rebuild with the `jpeg2000` feature to decode".to_string(),
    ))
}

/// Decode a JPEG 2000 (`/JPXDecode`) image stream into raw interleaved samples.
///
/// `JpxDecoder` is a pass-through, so `decode_stream_*` yields the raw JPEG 2000
/// codestream, which OpenJPEG (`decoders::jpx::decode_jpx`) decodes to 8-bit
/// component-interleaved samples.
#[cfg(feature = "jpeg2000")]
fn decode_jpx_image(
    xobject: &crate::object::Object,
    obj_ref: Option<ObjectRef>,
    doc: Option<&crate::document::PdfDocument>,
    color_space: &ColorSpace,
    indexed: Option<(&IndexedResolution, Option<&crate::color::Transform>)>,
    target: Option<(u32, u32)>,
) -> Result<(ImageData, u32, u32, Option<Vec<u8>>)> {
    let codestream: Vec<u8> = if let (Some(d), Some(ref_id)) = (doc.as_ref(), obj_ref) {
        d.decode_stream_with_encryption(xobject, ref_id)?
    } else {
        xobject.decode_stream_data()?
    };

    // An /Indexed dictionary space makes the codestream's one component a
    // table index, and §7.4.9 (pdf.md:3143) has the dictionary decide how the
    // samples are read: "the colour space specifications in the JPEG2000 data
    // shall be ignored". A JP2 file can carry a palette of its own for those
    // indices; letting the decoder resolve it produced three colour
    // components for a space that declares one, and the red channel was then
    // taken as a grey level. The indices come back unscaled, one byte each,
    // so the dictionary's table is read at 8 bits per index whatever
    // /BitsPerComponent says the codestream packed them at.
    if let Some((ir, transform)) = indexed {
        let img = crate::decoders::jpx::decode_jpx_indices_at(&codestream, target)?;
        let expanded = expand_indexed_to_rgb_with_transform(
            &img.samples,
            &ir.palette,
            ir.base_fmt,
            img.width,
            img.height,
            8,
            transform,
        )?;
        return Ok((
            ImageData::Raw {
                pixels: expanded,
                format: PixelFormat::RGB,
            },
            img.width,
            img.height,
            None,
        ));
    }

    let img = crate::decoders::jpx::decode_jpx_at(&codestream, target)?;

    // A JPX codestream may carry an opacity channel alongside its colour
    // channels — a greyscale image decodes to two components, an RGB one to
    // four. Table 89's /SMaskInData entry (`docs/spec/pdf.md`:14527) governs
    // that channel and defaults to 0:
    //
    //   0  If present, encoded soft-mask image information shall be ignored.
    //
    // So unless the image asks otherwise, the extra channel is dropped and the
    // image is painted from its colour channels alone. Refusing to decode it —
    // which is what an unrecognised component count used to do — loses the
    // whole image: one real file is a single 551x337 grey+alpha JPX covering
    // the page, and rejecting it rendered the page blank.
    //
    // How many of the decoded components are colour comes from the dictionary
    // when it says, per the same table's /ColorSpace entry (pdf.md:14487):
    // "If ColorSpace is present, any colour space specifications in the
    // JPEG2000 data shall be ignored."
    // Table 89: with no /ColorSpace the codestream's own colour space says
    // which components are colour (the placeholder space the caller passed
    // says nothing).
    let declared = match xobject.as_dict().map(|d| d.contains_key("ColorSpace")) {
        Some(false) => usize::from(img.colour_channels),
        _ => color_space.components(),
    };
    let decoded = usize::from(img.num_components);
    let colour_components = if declared > 0 && declared <= decoded {
        declared
    } else {
        decoded
    };

    let format = match colour_components {
        1 => PixelFormat::Grayscale,
        3 => PixelFormat::RGB,
        4 => PixelFormat::CMYK,
        n => {
            return Err(Error::UnsupportedFilter(format!(
                "JPXDecode: unsupported JPEG 2000 component count {n}"
            )))
        },
    };

    // Table 89 /SMaskInData: 0 (the default) ignores an opacity channel; 1
    // and 2 use it as the image's soft mask (2: the colours were
    // premultiplied by it). An explicit /SMask, which the renderer reads
    // first, takes precedence.
    let smask_in_data = xobject
        .as_dict()
        .and_then(|d| d.get("SMaskInData"))
        .and_then(|o| o.as_integer())
        .unwrap_or(0);
    let (samples, alpha) =
        split_jpx_channels(img.samples, decoded, colour_components, smask_in_data != 0);

    // The decoder may have chosen a lower resolution level than the `/Width`
    // and `/Height` in the dictionary, so the caller must take the geometry
    // from what came back rather than from the dictionary.
    Ok((
        ImageData::Raw {
            pixels: samples,
            format,
        },
        img.width,
        img.height,
        alpha,
    ))
}

/// A JPX decode's interleaved samples split into the `colour` colour
/// components and, when `keep_alpha` and a component follows them, the first
/// such one as an opacity channel. Any further components are dropped.
#[cfg(feature = "jpeg2000")]
fn split_jpx_channels(
    samples: Vec<u8>,
    decoded: usize,
    colour: usize,
    keep_alpha: bool,
) -> (Vec<u8>, Option<Vec<u8>>) {
    if colour >= decoded || decoded == 0 {
        return (samples, None);
    }
    let px = samples.len() / decoded;
    let mut out = Vec::with_capacity(px * colour);
    let mut alpha = keep_alpha.then(|| Vec::with_capacity(px));
    for pixel in samples.chunks_exact(decoded) {
        out.extend_from_slice(&pixel[..colour]);
        if let Some(a) = alpha.as_mut() {
            a.push(pixel[colour]);
        }
    }
    if alpha.is_none() {
        log::debug!(
            "JPXDecode: {decoded} components decoded, {colour} are colour; \
             dropping the opacity channel per /SMaskInData 0"
        );
    }
    (out, alpha)
}

#[cfg(not(feature = "jpeg2000"))]
fn decode_jpx_image(
    _xobject: &crate::object::Object,
    _obj_ref: Option<ObjectRef>,
    _doc: Option<&crate::document::PdfDocument>,
    _color_space: &ColorSpace,
    _indexed: Option<(&IndexedResolution, Option<&crate::color::Transform>)>,
    _target: Option<(u32, u32)>,
) -> Result<(ImageData, u32, u32, Option<Vec<u8>>)> {
    Err(Error::UnsupportedFilter(
        "JPXDecode (JPEG 2000) — rebuild with the `jpeg2000` feature to decode".to_string(),
    ))
}

/// Expand an inline image's abbreviated dictionary (ISO 32000-1 §8.9.7 Table 93)
/// into the equivalent image XObject dictionary.
///
/// As well as expanding the abbreviations (`/W` → `/Width`, …) this supplies the
/// `/Subtype /Image` that an inline image never carries: §8.9.7 says an inline
/// image's dictionary holds "a subset of the entries in the image dictionary",
/// with the subtype implied by the `BI` operator rather than written out. Callers
/// hand the result to the image-XObject decoder, which *requires* `/Subtype` — so
/// without this the decoder rejects every inline image with "XObject missing
/// /Subtype", and the callers, which use `if let Ok(..)`, drop them SILENTLY.
pub fn expand_inline_image_dict(
    mut dict: std::collections::HashMap<String, crate::object::Object>,
) -> std::collections::HashMap<String, crate::object::Object> {
    use std::collections::HashMap;
    const KEY_ABBREVS: [(&str, &str); 9] = [
        ("W", "Width"),
        ("H", "Height"),
        ("CS", "ColorSpace"),
        ("BPC", "BitsPerComponent"),
        ("F", "Filter"),
        ("DP", "DecodeParms"),
        ("IM", "ImageMask"),
        ("I", "Interpolate"),
        ("D", "Decode"),
    ];
    let mut expanded = HashMap::new();
    // A dictionary carrying BOTH forms of one key (`/F` and `/Filter`) must
    // resolve the same way every run. Draining the abbreviations here makes the
    // precedence structural; deciding it inside a HashMap iteration made it
    // per-process hash-seed luck, and per-page image counts flapped between
    // runs. `content::parser` now drops the counterpart spelling at parse time,
    // where file order is still known, so a dictionary reaching this function
    // with both spellings is one assembled by a caller rather than one read
    // from a file.
    //
    // §7.3.9 (`docs/spec/pdf.md:2007`): a null value is "equivalent to omitting
    // the entry entirely". So `/DP null` alongside a real `/DecodeParms` does
    // not shadow it — there is no `/DP` entry to prefer, and the real value
    // applies. Reading the null as a present-but-empty value discarded the
    // caller's actual decode parameters; PDFBox gets this right.
    for (abbrev, full) in KEY_ABBREVS {
        let abbreviated = dict
            .remove(abbrev)
            .filter(|v| !matches!(v, crate::object::Object::Null));
        let spelled_out = dict
            .remove(full)
            .filter(|v| !matches!(v, crate::object::Object::Null));
        if let Some(v) = abbreviated.or(spelled_out) {
            expanded.insert(full.to_string(), v);
        }
    }
    #[expect(
        clippy::iter_over_hash_type,
        reason = "the keys are distinct, so each is written once"
    )]
    for (key, value) in dict {
        expanded.insert(key, value);
    }
    // §8.9.7 Table 94: inline images abbreviate the VALUES too, not just the
    // keys - `/CS /RGB`, `/F /Fl`. Expanding only the keys leaves the decoder
    // looking at a colour space called "RGB", which it does not know.
    for (key, map) in [
        ("ColorSpace", colorspace_abbrev as fn(&str) -> Option<&'static str>),
        ("Filter", filter_abbrev as fn(&str) -> Option<&'static str>),
    ] {
        if let Some(v) = expanded.remove(key) {
            expanded.insert(key.to_string(), expand_inline_abbrev(v, map));
        }
    }
    // §8.9.7: the subtype is implied by `BI`, never written in the dictionary.
    // The image-XObject decoder requires it, so supply it here. Do not clobber a
    // dictionary that somehow carries one already.
    expanded
        .entry("Subtype".to_string())
        .or_insert_with(|| crate::object::Object::Name("Image".to_string()));
    expanded
}

/// §8.9.7 Table 94 colour-space abbreviations. An unabbreviated name (or a name
/// we do not recognise, e.g. a `/Resources /ColorSpace` entry like `/CS0`) passes
/// through untouched.
fn colorspace_abbrev(name: &str) -> Option<&'static str> {
    match name {
        "G" => Some("DeviceGray"),
        "RGB" => Some("DeviceRGB"),
        "CMYK" => Some("DeviceCMYK"),
        "I" => Some("Indexed"),
        _ => None,
    }
}

/// §8.9.7 Table 94 filter abbreviations.
fn filter_abbrev(name: &str) -> Option<&'static str> {
    match name {
        "AHx" => Some("ASCIIHexDecode"),
        "A85" => Some("ASCII85Decode"),
        "LZW" => Some("LZWDecode"),
        "Fl" => Some("FlateDecode"),
        "RL" => Some("RunLengthDecode"),
        "CCF" => Some("CCITTFaxDecode"),
        "DCT" => Some("DCTDecode"),
        _ => None,
    }
}

/// Rewrite abbreviated names in an inline-image value. Handles a bare name, and
/// an array (a filter chain, or an `[/I /RGB 255 <lookup>]` indexed space, whose
/// BASE name is itself abbreviated).
fn expand_inline_abbrev(
    value: crate::object::Object,
    map: fn(&str) -> Option<&'static str>,
) -> crate::object::Object {
    use crate::object::Object;
    match value {
        Object::Name(n) => match map(&n) {
            Some(full) => Object::Name(full.to_string()),
            None => Object::Name(n),
        },
        Object::Array(items) => Object::Array(
            items
                .into_iter()
                .map(|item| expand_inline_abbrev(item, map))
                .collect(),
        ),
        other => other,
    }
}

#[cfg(all(test, feature = "rendering", feature = "jpeg2000"))]
mod jpx_stencil_tests {
    /// §7.4.9: a 1-bit single-channel JPX mask decodes to packed rows. The
    /// fixture's left half is 0 and its right half 1.
    #[test]
    fn test_jpx_mask_decodes_to_packed_rows() {
        let jp2 = include_bytes!("../../tests/fixtures/jpx/mask_1bit.jp2");
        let rows = super::decode_jpx_stencil(jp2, 16, 16).unwrap();
        assert_eq!(rows.len(), 32);
        assert!(rows.chunks(2).all(|r| r == [0x00, 0xFF]), "{rows:02X?}");
    }

    #[test]
    fn test_jpx_mask_of_the_wrong_size_is_refused() {
        let jp2 = include_bytes!("../../tests/fixtures/jpx/mask_1bit.jp2");
        assert!(super::decode_jpx_stencil(jp2, 8, 8).is_err());
    }
}

#[cfg(test)]
mod stored_row_tests {
    #[test]
    fn test_a_stored_row_is_its_packed_samples_padded_to_a_byte() {
        assert_eq!(super::stored_row_bytes(20_000, 1, 1), 2_500);
        assert_eq!(super::stored_row_bytes(9, 1, 1), 2);
        assert_eq!(super::stored_row_bytes(10, 3, 8), 30);
        assert_eq!(super::stored_row_bytes(10, 4, 16), 80);
        assert_eq!(super::stored_row_bytes(u32::MAX, 32, 16), u32::MAX);
    }
}

#[cfg(test)]
mod inline_image_dict_tests {
    use super::*;
    use crate::object::Object;
    use std::collections::HashMap;

    fn dict(pairs: &[(&str, Object)]) -> HashMap<String, Object> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    /// The decoder requires `/Subtype`, and an inline image never carries one
    /// (§8.9.7 - it is implied by `BI`). Without this every inline image was
    /// rejected with "XObject missing /Subtype" and silently dropped.
    #[test]
    fn supplies_the_implied_image_subtype() {
        let out = expand_inline_image_dict(dict(&[
            ("W", Object::Integer(26)),
            ("H", Object::Integer(1)),
        ]));
        assert_eq!(out.get("Subtype"), Some(&Object::Name("Image".to_string())));
        assert_eq!(out.get("Width"), Some(&Object::Integer(26)));
        assert_eq!(out.get("Height"), Some(&Object::Integer(1)));
    }

    /// §8.9.7 Table 94: inline images abbreviate the VALUES too. Expanding only
    /// the keys left the decoder looking at a colour space named "RGB".
    #[test]
    fn expands_abbreviated_colour_space_and_filter_values() {
        let out = expand_inline_image_dict(dict(&[
            ("CS", Object::Name("RGB".to_string())),
            ("F", Object::Name("Fl".to_string())),
        ]));
        assert_eq!(out.get("ColorSpace"), Some(&Object::Name("DeviceRGB".to_string())));
        assert_eq!(out.get("Filter"), Some(&Object::Name("FlateDecode".to_string())));
    }

    #[test]
    fn expands_every_table_92_abbreviation() {
        for (abbr, full) in [
            ("G", "DeviceGray"),
            ("RGB", "DeviceRGB"),
            ("CMYK", "DeviceCMYK"),
            ("I", "Indexed"),
        ] {
            let out = expand_inline_image_dict(dict(&[("CS", Object::Name(abbr.to_string()))]));
            assert_eq!(
                out.get("ColorSpace"),
                Some(&Object::Name(full.to_string())),
                "colour space /{abbr}"
            );
        }
        for (abbr, full) in [
            ("AHx", "ASCIIHexDecode"),
            ("A85", "ASCII85Decode"),
            ("LZW", "LZWDecode"),
            ("Fl", "FlateDecode"),
            ("RL", "RunLengthDecode"),
            ("CCF", "CCITTFaxDecode"),
            ("DCT", "DCTDecode"),
        ] {
            let out = expand_inline_image_dict(dict(&[("F", Object::Name(abbr.to_string()))]));
            assert_eq!(out.get("Filter"), Some(&Object::Name(full.to_string())), "filter /{abbr}");
        }
    }

    /// A filter CHAIN, and an indexed space whose base name is itself abbreviated.
    #[test]
    fn expands_abbreviations_inside_arrays() {
        let out = expand_inline_image_dict(dict(&[
            (
                "F",
                Object::Array(vec![
                    Object::Name("A85".to_string()),
                    Object::Name("Fl".to_string()),
                ]),
            ),
            (
                "CS",
                Object::Array(vec![
                    Object::Name("I".to_string()),
                    Object::Name("RGB".to_string()),
                    Object::Integer(255),
                ]),
            ),
        ]));
        assert_eq!(
            out.get("Filter"),
            Some(&Object::Array(vec![
                Object::Name("ASCII85Decode".to_string()),
                Object::Name("FlateDecode".to_string()),
            ]))
        );
        assert_eq!(
            out.get("ColorSpace"),
            Some(&Object::Array(vec![
                Object::Name("Indexed".to_string()),
                Object::Name("DeviceRGB".to_string()),
                Object::Integer(255),
            ]))
        );
    }

    /// A name we do not recognise (a `/Resources /ColorSpace` entry like `/CS0`,
    /// or an already-full name) must pass through untouched.
    #[test]
    fn leaves_unabbreviated_and_named_spaces_alone() {
        let out = expand_inline_image_dict(dict(&[("CS", Object::Name("CS0".to_string()))]));
        assert_eq!(out.get("ColorSpace"), Some(&Object::Name("CS0".to_string())));
        let out = expand_inline_image_dict(dict(&[("CS", Object::Name("DeviceGray".to_string()))]));
        assert_eq!(out.get("ColorSpace"), Some(&Object::Name("DeviceGray".to_string())));
    }

    /// Both forms of one key in a dictionary assembled by a caller: the
    /// abbreviated form wins, and deterministically. Before, the winner was
    /// HashMap iteration order — a fresh hash seed per process — and per-page
    /// image counts flapped between runs. A dictionary read from a *file* no
    /// longer reaches here with both spellings: `content::parser` folds them at
    /// parse time, where file order is still known.
    #[test]
    fn abbreviated_key_beats_its_full_twin() {
        let out = expand_inline_image_dict(dict(&[
            ("F", Object::Name("AHx".to_string())),
            ("Filter", Object::Name("A85".to_string())),
            ("W", Object::Integer(20)),
            ("Width", Object::Integer(999)),
        ]));
        assert_eq!(out.get("Filter"), Some(&Object::Name("ASCIIHexDecode".to_string())));
        assert_eq!(out.get("Width"), Some(&Object::Integer(20)));
    }

    /// §7.3.9 (`docs/spec/pdf.md:2007`): a null value is "equivalent to omitting
    /// the entry entirely".
    ///
    /// This test previously asserted the opposite — it fed `("DP", Null)`
    /// alongside a real `/DecodeParms` and pinned the result as `Null`, so the
    /// wrong behaviour was the committed contract. A null abbreviation is not a
    /// value to prefer; it is an absent entry, and the spelled-out one applies.
    #[test]
    fn test_null_abbreviated_key_is_treated_as_absent() {
        let out = expand_inline_image_dict(dict(&[
            ("DP", Object::Null),
            ("DecodeParms", Object::Integer(15)),
        ]));
        assert_eq!(
            out.get("DecodeParms"),
            Some(&Object::Integer(15)),
            "a null /DP is an absent entry, so the real /DecodeParms applies"
        );
    }

    /// The mirror case: a null in the *spelled-out* spelling must not shadow a
    /// real abbreviated value either. §7.3.9 does not distinguish the two.
    #[test]
    fn test_null_full_key_is_also_treated_as_absent() {
        let out = expand_inline_image_dict(dict(&[
            ("DP", Object::Integer(15)),
            ("DecodeParms", Object::Null),
        ]));
        assert_eq!(out.get("DecodeParms"), Some(&Object::Integer(15)));
    }

    /// Both spellings null means the entry really is absent — it must not come
    /// back as a present `Null`, which would leave the decoder reading a value
    /// where §7.3.9 says there is none.
    #[test]
    fn test_key_null_in_both_spellings_is_omitted() {
        let out =
            expand_inline_image_dict(dict(&[("DP", Object::Null), ("DecodeParms", Object::Null)]));
        assert_eq!(out.get("DecodeParms"), None);
    }

    /// The counter-case for all three: a null with no twin is still dropped
    /// rather than carried through, and an ordinary value is untouched.
    #[test]
    fn test_lone_null_is_dropped_and_a_real_value_survives() {
        let out = expand_inline_image_dict(dict(&[("DP", Object::Null)]));
        assert_eq!(out.get("DecodeParms"), None);

        let out = expand_inline_image_dict(dict(&[("DP", Object::Integer(7))]));
        assert_eq!(out.get("DecodeParms"), Some(&Object::Integer(7)));
    }
}

#[cfg(test)]
mod indexed_tests {
    use super::*;

    /// Table 89 /SMaskInData: the component after the colour ones is kept as
    /// an opacity channel when asked, dropped otherwise.
    #[cfg(feature = "jpeg2000")]
    #[test]
    fn test_split_jpx_channels_keeps_the_opacity_channel_on_request() {
        let grey_alpha = vec![10, 200, 20, 100];
        assert_eq!(
            split_jpx_channels(grey_alpha.clone(), 2, 1, true),
            (vec![10, 20], Some(vec![200, 100]))
        );
        assert_eq!(split_jpx_channels(grey_alpha, 2, 1, false), (vec![10, 20], None));
        let rgb = vec![1, 2, 3, 4, 5, 6];
        assert_eq!(split_jpx_channels(rgb.clone(), 3, 3, true), (rgb, None));
    }

    /// A JPEG's samples come back one byte per component, before any
    /// colour conversion, so /Decode and a colour key can address them.
    #[test]
    fn test_dct_samples_returns_the_unconverted_samples() {
        let mut jpeg = Vec::new();
        jpeg_encoder::Encoder::new(&mut jpeg, 100)
            .encode(&[30u8; 16 * 16], 16, 16, jpeg_encoder::ColorType::Luma)
            .unwrap();
        let (samples, w, h) = dct_samples(&jpeg, 1).unwrap();
        assert_eq!((w, h, samples.len()), (16, 16, 256));
        assert!(samples.iter().all(|&v| v.abs_diff(30) <= 2), "{:?}", &samples[..4]);
        assert!(dct_samples(&jpeg, 2).is_err());
        assert!(dct_samples(b"not a jpeg", 1).is_err());
    }

    /// §8.9.5.2: /Decode [1 0] at 1 bpc swaps a two-entry palette; the
    /// default and a malformed array leave it alone.
    #[test]
    fn test_palette_under_decode_remaps_the_entries() {
        let palette = [0u8, 0, 0, 255, 255, 255];
        use crate::object::Object;
        let num = |v: &[i64]| Object::Array(v.iter().map(|&x| Object::Integer(x)).collect());
        let swapped = palette_under_decode(&palette, PixelFormat::RGB, 1, Some(&num(&[1, 0])));
        assert_eq!(swapped, Some(vec![255, 255, 255, 0, 0, 0]));
        assert_eq!(palette_under_decode(&palette, PixelFormat::RGB, 1, Some(&num(&[0, 1]))), None);
        assert_eq!(palette_under_decode(&palette, PixelFormat::RGB, 1, Some(&num(&[0]))), None);
        assert_eq!(palette_under_decode(&palette, PixelFormat::RGB, 1, None), None);
        // At 8 bpc, [255 0] reverses the index order; an index past the
        // palette holds to its last entry.
        let reversed = palette_under_decode(&palette, PixelFormat::RGB, 8, Some(&num(&[255, 0])));
        let reversed = reversed.unwrap();
        assert_eq!(&reversed[..3], &[255, 255, 255]);
        assert_eq!(&reversed[255 * 3..], &[0, 0, 0]);
    }

    /// Data short of the declared samples is padded with zeros; data long
    /// enough, and a declared size past the decode limit, are left alone.
    #[test]
    fn test_pad_short_samples_pads_to_the_declared_rows() {
        assert_eq!(pad_short_samples(vec![7; 8], 4, 4, 1, 8), [vec![7; 8], vec![0; 8]].concat());
        // 1 bpc, 10 wide: two bytes a row.
        assert_eq!(pad_short_samples(vec![1], 10, 2, 1, 1), vec![1, 0, 0, 0]);
        assert_eq!(pad_short_samples(vec![9; 20], 4, 4, 1, 8), vec![9; 20]);
        assert_eq!(pad_short_samples(vec![], u32::MAX, u32::MAX, 4, 8), Vec::<u8>::new());
        assert_eq!(pad_short_samples(vec![5; 3], 8, 8, 1, 12), vec![5; 3]);
        // A few bytes cannot claim a buffer more than 1024 times their size.
        assert_eq!(pad_short_samples(vec![1; 2], 4096, 4096, 1, 8), vec![1; 2]);
    }

    #[test]
    fn expand_indexed_rgb_8bpc() {
        // 2x2 image, 4 palette entries, each RGB
        let palette = vec![
            0, 0, 0, // index 0 black
            255, 0, 0, // index 1 red
            0, 255, 0, // index 2 green
            0, 0, 255, // index 3 blue
        ];
        let raw = vec![0, 1, 2, 3];
        let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 2, 2, 8).unwrap();
        assert_eq!(out, vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn expand_indexed_gray_base_to_rgb() {
        // Base color space is Grayscale, palette is 1 byte per entry
        let palette = vec![10, 128, 255];
        let raw = vec![0, 1, 2];
        let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::Grayscale, 3, 1, 8).unwrap();
        assert_eq!(out, vec![10, 10, 10, 128, 128, 128, 255, 255, 255]);
    }

    #[test]
    fn expand_indexed_out_of_range_index_clamps_to_the_last_entry() {
        // ISO 32000-1:2008 §8.6.6.3 (`docs/spec/pdf.md`:11053-11054): an index
        // "outside the range 0 to hival … shall be adjusted to the nearest
        // value within that range". Adjusted, not zeroed — black is a colour
        // the file never named, and emitting it darkens the image.
        //
        // This previously asserted `[0, 0, 0]` for the out-of-range sample,
        // which pinned behaviour rather than a decision: the comment read only
        // "→ zeroed" and cited nothing.
        let palette = vec![10, 20, 30, 40, 50, 60];
        let raw = vec![0, 5];
        let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 2, 1, 8).unwrap();
        assert_eq!(out, vec![10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn resolve_indexed_palette_truncates_to_hival() {
        use crate::object::Object;
        // [/Indexed /DeviceRGB 1 <inline palette>] — hival = 1, so 2 entries * 3 = 6 bytes.
        // Provide an oversized 12-byte palette; the extra 6 bytes must be dropped so
        // that indices > hival cannot pick up stray lookup data.
        let cs = Object::Array(vec![
            Object::Name("Indexed".to_string()),
            Object::Name("DeviceRGB".to_string()),
            Object::Integer(1),
            Object::String(vec![
                10, 20, 30, // entry 0
                40, 50, 60, // entry 1
                70, 80, 90, // stray — beyond hival
                100, 110, 120,
            ]),
        ]);
        let ir = resolve_indexed_palette(None, &cs).unwrap().unwrap();
        assert_eq!(ir.base_fmt, PixelFormat::RGB);
        assert_eq!(ir.palette, vec![10, 20, 30, 40, 50, 60]);
        assert!(ir.base_profile.is_none(), "DeviceRGB base has no ICC profile");
        let (fmt, palette) = (ir.base_fmt, ir.palette);

        // Index 2 (> hival) must now be treated as out-of-range → black pixel.
        let raw = vec![0, 1, 2];
        let out = expand_indexed_to_rgb(&raw, &palette, fmt, 3, 1, 8).unwrap();
        // Truncated to hival = 1 (two entries), so index 2 clamps to entry 1
        // per §8.6.6.3 rather than being zeroed.
        assert_eq!(out, vec![10, 20, 30, 40, 50, 60, 40, 50, 60]);
    }

    #[test]
    fn expand_indexed_cmyk_base_matches_cmyk_to_rgb() {
        // Palette has a single CMYK entry; expansion must match the shared helper.
        let palette = vec![64, 128, 192, 32];
        let raw = vec![0];
        let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::CMYK, 1, 1, 8).unwrap();
        let expected = cmyk_pixel_to_rgb(64, 128, 192, 32);
        assert_eq!(out, expected.to_vec());
    }

    #[test]
    fn cmyk_pixel_uses_process_inks_not_additive() {
        // DeviceCMYK images convert via the process-ink corners (matching the
        // text/vector paths), NOT the naive additive `1 - min(1, C+K)`. 100% K is
        // the K ink #231F20 (not #000000); process cyan is #00ADEF (not #00FFFF).
        assert_eq!(cmyk_pixel_to_rgb(0, 0, 0, 255), [0x23, 0x1F, 0x20]);
        assert_eq!(cmyk_pixel_to_rgb(255, 0, 0, 0), [0x00, 0xAD, 0xEF]);
        // No ink at all is the paper.
        assert_eq!(cmyk_pixel_to_rgb(0, 0, 0, 0), [255, 255, 255]);
    }

    #[test]
    fn expand_indexed_1bpc_with_row_padding() {
        // 2-entry palette, 5x2 image at 1 bpc. 5 bits → 1 byte per row (3 bits padding).
        // Row 0 indices: 0,1,0,1,0 → top nibble 01010xxx = 0x50
        // Row 1 indices: 1,1,0,0,1 → top nibble 11001xxx = 0xC8
        let palette = vec![10, 20, 30, 200, 210, 220];
        let raw = vec![0x50, 0xC8];
        let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 5, 2, 1).unwrap();
        assert_eq!(
            out,
            vec![
                10, 20, 30, 200, 210, 220, 10, 20, 30, 200, 210, 220, 10, 20, 30, // row 0
                200, 210, 220, 200, 210, 220, 10, 20, 30, 10, 20, 30, 200, 210, 220, // row 1
            ]
        );
    }

    #[test]
    fn expand_indexed_2bpc_with_row_padding() {
        // 4-entry palette, 3x1 image at 2 bpc. 6 bits → 1 byte per row (2 bits padding).
        // indices 0,1,2 → 00 01 10 xx → 0x18
        let palette = vec![
            0, 0, 0, // 0
            10, 20, 30, // 1
            40, 50, 60, // 2
            70, 80, 90, // 3
        ];
        let raw = vec![0x18];
        let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 3, 1, 2).unwrap();
        assert_eq!(out, vec![0, 0, 0, 10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn expand_indexed_4bpc_packs_two_per_byte() {
        // 4x1 image, 4bpc: 2 indices per byte, high nibble first
        let palette = vec![
            0, 0, 0, // 0
            10, 20, 30, // 1
            40, 50, 60, // 2
            70, 80, 90, // 3
        ];
        // indices: 0,1,2,3 → packed: 0x01, 0x23
        let raw = vec![0x01, 0x23];
        let out = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 4, 1, 4).unwrap();
        assert_eq!(out, vec![0, 0, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);
    }

    // ---- DoS / hardening guards for an earlier report ----

    #[test]
    fn expand_indexed_rejects_overflow_dimensions() {
        // Dimensions that overflow usize when computing w * h * 3. Previously
        // Vec::with_capacity(w*h*3) would panic or reserve absurd amounts.
        let palette = vec![0, 0, 0, 255, 0, 0];
        let raw = vec![0, 1];
        let huge = u32::MAX / 2;
        let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, huge, huge, 8);
        assert!(result.is_err(), "overflow dimensions must be rejected");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("overflow") || err.contains("exceeds"),
            "expected overflow/limit error, got: {err}"
        );
    }

    #[test]
    fn expand_indexed_rejects_truncated_stream() {
        // 10x10 8bpc image requires 100 index bytes. Supplying 10 used to
        // silently zero-pad the remaining rows; now it's an error.
        let palette = vec![10, 20, 30, 40, 50, 60];
        let raw = vec![0; 10];
        let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 10, 10, 8);
        assert!(result.is_err(), "truncated stream must be rejected");
        let err = result.unwrap_err().to_string();
        assert!(err.contains("truncated"), "expected truncated error, got: {err}");
    }

    #[test]
    fn expand_indexed_rejects_output_over_cap() {
        // 12 000 × 12 000 × 3 = 432 MB > 256 MB guard. The MAX_INDEXED_OUTPUT_BYTES
        // check fires before we inspect `raw.len()`, so the test doesn't need to
        // allocate a 144 MB stream — an empty buffer is enough to prove the cap
        // rejects the request.
        let palette = vec![0, 0, 0];
        let raw: Vec<u8> = Vec::new();
        let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 12_000, 12_000, 8);
        assert!(result.is_err(), "oversized output must be rejected");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("guard limit") || err.contains("exceeds"),
            "expected output-size guard error, got: {err}"
        );
    }

    // ---- an earlier report: bpc validation per ISO 32000-2 §8.9.5.1 ----

    #[test]
    fn expand_indexed_rejects_bpc_zero() {
        // bpc = 0 used to be coerced to 1 by `bpc.max(1)`, silently
        // accepting a malformed PDF. Now it must be rejected.
        let palette = vec![0, 0, 0, 255, 0, 0];
        let raw = vec![0xFF];
        let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 1, 1, 0);
        assert!(result.is_err(), "bpc=0 must be rejected");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("BitsPerComponent") || err.contains("bpc"),
            "expected bpc error, got: {err}"
        );
    }

    #[test]
    fn expand_indexed_rejects_unsupported_bpc() {
        // 3, 5, 6, 7, 9, 12, 16, … are all invalid for Indexed. Previously
        // the `_ => 0` arm in `read_index` silently mapped every pixel to
        // palette entry 0, returning a solid-color image. Now they're
        // rejected up front.
        let palette = vec![0, 0, 0, 255, 0, 0];
        let raw = vec![0xFF];
        for bpc in [3u8, 5, 6, 7, 9, 12, 16] {
            let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 1, 1, bpc);
            assert!(result.is_err(), "bpc={bpc} must be rejected");
        }
    }

    #[test]
    fn expand_indexed_accepts_all_spec_bpc_values() {
        // Sanity: 1, 2, 4, 8 must still all work.
        let palette = vec![0, 0, 0, 255, 0, 0, 10, 20, 30, 40, 50, 60];
        let raw = vec![0xFF];
        for bpc in [1u8, 2, 4, 8] {
            let result = expand_indexed_to_rgb(&raw, &palette, PixelFormat::RGB, 1, 1, bpc);
            assert!(result.is_ok(), "bpc={bpc} must be accepted, got {result:?}");
        }
    }

    // Regression test for an earlier report. Per ISO 32000-1 §8.6.6.3, the lookup element of
    // `[/Indexed base hival lookup]` must be either a byte string or a stream.
    // Historical behaviour when it was neither: `resolve_indexed_palette` returned
    // `Ok(None)` and `extract_image_from_xobject` silently fell back to treating
    // the raw 1-byte/pixel index stream as 3-byte/pixel RGB, producing the
    // misleading "Invalid RGB image dimensions" error. The fix returns an
    // explicit `Error::Image("Unable to resolve Indexed color space palette")`.
    #[test]
    fn resolve_indexed_palette_array_lookup_returns_none() {
        use crate::object::Object;
        let cs = Object::Array(vec![
            Object::Name("Indexed".to_string()),
            Object::Name("DeviceRGB".to_string()),
            Object::Integer(1),
            // Lookup as Array-of-Array (not String or Stream) — unresolvable.
            Object::Array(vec![
                Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
                Object::Array(vec![
                    Object::Integer(255),
                    Object::Integer(255),
                    Object::Integer(255),
                ]),
            ]),
        ]);
        assert!(resolve_indexed_palette(None, &cs).unwrap().is_none());
    }

    #[test]
    fn extract_image_errors_when_indexed_lookup_is_array() {
        use crate::object::Object;
        use std::collections::HashMap;

        let mut dict = HashMap::new();
        dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
        dict.insert("Width".to_string(), Object::Integer(2));
        dict.insert("Height".to_string(), Object::Integer(1));
        dict.insert("BitsPerComponent".to_string(), Object::Integer(8));
        dict.insert(
            "ColorSpace".to_string(),
            Object::Array(vec![
                Object::Name("Indexed".to_string()),
                Object::Name("DeviceRGB".to_string()),
                Object::Integer(1),
                Object::Array(vec![Object::Integer(0), Object::Integer(0), Object::Integer(0)]),
            ]),
        );
        let xobject = Object::Stream {
            dict,
            data: bytes::Bytes::from_static(&[0, 1]),
        };

        let err = extract_image_from_xobject(None, &xobject, None, None)
            .expect_err("Indexed with Array lookup must error");
        let msg = format!("{err:?}");
        assert!(
            msg.contains("Unable to resolve Indexed color space palette"),
            "error message should identify palette-resolution failure, got: {msg}"
        );
        assert!(
            !msg.contains("Invalid RGB image dimensions"),
            "must not fall through to misleading RGB-dimension error, got: {msg}"
        );
    }

    // Lab→XYZ→sRGB conversion tests

    #[test]
    fn lab_pixel_mid_gray() {
        // Lab(50, 0, 0) = perceptual mid-gray → sRGB ~(119, 119, 119).
        // Byte encoding: L=128, a=128, b=128.
        let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
        let [r, g, b] = super::lab_star_to_rgb(128.0 / 255.0 * 100.0, 0.0, 0.0, d65, [0.0; 3]);
        for (label, v, expected) in [("R", r, 119), ("G", g, 119), ("B", b, 119)] {
            let diff = (v as i32 - expected).abs();
            assert!(diff <= 3, "Lab(50,0,0) {label}: expected ~{expected}, got {v} (Δ={diff})");
        }
    }

    #[test]
    fn lab_pixel_white() {
        // Lab(100, 0, 0) = white → sRGB ~(255, 255, 255).
        // Byte encoding: L=255, a=128, b=128.
        let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
        let [r, g, b] = super::lab_star_to_rgb(100.0, 0.0, 0.0, d65, [0.0; 3]);
        for (label, v) in [("R", r), ("G", g), ("B", b)] {
            assert!(v >= 250, "Lab(100,0,0) {label}: expected ~255, got {v}");
        }
    }

    #[test]
    fn lab_pixel_black() {
        // Lab(0, 0, 0) = black → sRGB ~(0, 0, 0).
        // Byte encoding: L=0, a=128, b=128.
        let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
        let [r, g, b] = super::lab_star_to_rgb(0.0, 0.0, 0.0, d65, [0.0; 3]);
        for (label, v) in [("R", r), ("G", g), ("B", b)] {
            assert!(v <= 5, "Lab(0,0,0) {label}: expected ~0, got {v}");
        }
    }

    #[test]
    fn lab_pixel_red_tint() {
        // Lab(50, 80, 0) has a strong red-magenta tint.
        // Byte encoding: L=128, a=208 (128+80), b=128.
        let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
        let [r, g, b] = super::lab_star_to_rgb(128.0 / 255.0 * 100.0, 80.0, 0.0, d65, [0.0; 3]);
        assert!(r > g + 50, "Lab(50,80,0) should have R >> G: R={r}, G={g}");
        assert!(r > b, "Lab(50,80,0) should have R > B: R={r}, B={b}");
    }

    /// §8.9.5.2: an image's `/Decode` maps a Lab sample; without one,
    /// Table 90's default (L* 0–100, a* and b* over the space's range).
    #[test]
    fn test_lab_sample_follows_the_image_decode() {
        let d65 = [0.9505, 1.0, 1.089];
        let mut lab = super::LabParams {
            decode: None,
            white: d65,
            black: [0.0; 3],
            range: [-100.0, 100.0, -100.0, 100.0],
        };
        let black = super::lab_sample_to_rgb(0, 128, 128, &lab);
        assert!(black.iter().all(|&c| c < 5), "{black:?}");
        lab.decode = Some([100.0, 0.0, -100.0, 100.0, -100.0, 100.0]);
        let white = super::lab_sample_to_rgb(0, 128, 128, &lab);
        assert!(white.iter().all(|&c| c > 250), "{white:?}");
    }

    #[test]
    fn lab_palette_round_trip() {
        // 3-entry Lab palette → RGB palette should have 9 bytes.
        let d65: [f64; 3] = [0.9505, 1.0, 1.0890];
        let palette: Vec<u8> = vec![
            0, 128, 128, // black
            128, 128, 128, // mid-gray
            255, 128, 128, // white
        ];
        let lab = super::LabParams {
            decode: None,
            white: d65,
            black: [0.0; 3],
            range: [-100.0, 100.0, -100.0, 100.0],
        };
        let rgb = super::lab_palette_to_rgb(&palette, &lab);
        assert_eq!(rgb.len(), 9, "3 Lab entries → 9 RGB bytes");
        // Black entry: all near 0
        assert!(rgb[0] <= 5 && rgb[1] <= 5 && rgb[2] <= 5);
        // White entry: all near 255
        assert!(rgb[6] >= 250 && rgb[7] >= 250 && rgb[8] >= 250);
    }

    /// Table 65: a Lab `/WhitePoint` is `[Xw 1 Zw]` with Xw and Zw positive. One
    /// that breaks that names no white, and the default D65 white is used, as
    /// a Lab fill uses it.
    #[test]
    fn test_a_lab_white_point_that_is_not_a_white_takes_the_default() {
        use crate::object::Object;
        let lab = |white: [f64; 3]| {
            Object::Array(vec![
                Object::Name("Lab".to_string()),
                Object::Dictionary(std::collections::HashMap::from([(
                    "WhitePoint".to_string(),
                    Object::Array(white.iter().map(|&v| Object::Real(v)).collect()),
                )])),
            ])
        };
        let d65 = LabParams::from_color_space(&lab([0.9505, 1.0, 1.089])).white;
        assert_eq!(LabParams::from_color_space(&lab([0.9505, 0.5, 1.089])).white, d65);
        assert_eq!(LabParams::from_color_space(&lab([-0.9, 1.0, 1.089])).white, d65);
        assert_ne!(LabParams::from_color_space(&lab([0.9642, 1.0, 0.8249])).white, d65);
    }

    #[test]
    fn extract_lab_whitepoint_d65() {
        use crate::object::Object;
        let cs = Object::Array(vec![
            Object::Name("Lab".to_string()),
            Object::Dictionary({
                let mut d = std::collections::HashMap::new();
                d.insert(
                    "WhitePoint".to_string(),
                    Object::Array(vec![
                        Object::Real(0.9505),
                        Object::Real(1.0),
                        Object::Real(1.0890),
                    ]),
                );
                d
            }),
        ]);
        let wp = LabParams::from_color_space(&cs).white;
        assert!((wp[0] - 0.9505).abs() < 1e-6);
        assert!((wp[1] - 1.0).abs() < 1e-6);
        assert!((wp[2] - 1.0890).abs() < 1e-6);
    }

    #[test]
    fn extract_lab_whitepoint_missing_falls_back_to_d65() {
        use crate::object::Object;
        let cs = Object::Name("Lab".to_string());
        let wp = LabParams::from_color_space(&cs).white;
        assert!((wp[0] - 0.9505).abs() < 1e-6);
    }
}

// ── Phase 1 / Phase 2 split: enumerate-then-materialize image API ─────────────

/// A PDF stream filter as stored in the `/Filter` key of an image XObject.
///
/// Knowing the filter chain lets callers decide whether to decode (e.g. skip
/// decompression for JPEG re-embed pipelines that only need `raw_compressed_bytes`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum PdfFilter {
    /// JPEG (DCTDecode) — compressed bytes are a valid JPEG file.
    DCTDecode,
    /// JPEG 2000 (JPXDecode).
    JPXDecode,
    /// Deflate/zlib (FlateDecode).
    FlateDecode,
    /// LZW compression (LZWDecode).
    LZWDecode,
    /// CCITT Group 3/4 fax (CCITTFaxDecode).
    CCITTFaxDecode,
    /// JBIG2 bi-level compression.
    JBIG2Decode,
    /// ASCII hex encoding (ASCIIHexDecode).
    ASCIIHexDecode,
    /// ASCII base-85 encoding (ASCII85Decode).
    ASCII85Decode,
    /// Run-length encoding (RunLengthDecode).
    RunLengthDecode,
    /// Crypt filter (used with encrypted streams).
    Crypt,
    /// Any filter not listed above; carries the raw PDF name.
    Other(String),
}

impl PdfFilter {
    /// Map a PDF filter name (or its abbreviated form) to a `PdfFilter` variant.
    pub fn from_name(name: &str) -> Self {
        match name {
            "DCTDecode" | "DCT" => PdfFilter::DCTDecode,
            "JPXDecode" => PdfFilter::JPXDecode,
            "FlateDecode" | "Fl" => PdfFilter::FlateDecode,
            "LZWDecode" | "LZW" => PdfFilter::LZWDecode,
            "CCITTFaxDecode" | "CCF" => PdfFilter::CCITTFaxDecode,
            "JBIG2Decode" => PdfFilter::JBIG2Decode,
            "ASCIIHexDecode" | "AHx" => PdfFilter::ASCIIHexDecode,
            "ASCII85Decode" | "A85" => PdfFilter::ASCII85Decode,
            "RunLengthDecode" | "RL" => PdfFilter::RunLengthDecode,
            "Crypt" => PdfFilter::Crypt,
            other => PdfFilter::Other(other.to_string()),
        }
    }
}

/// Parses the `/Filter` entry of an image dictionary into a `Vec<PdfFilter>`.
///
/// The spec allows either a single name (`/DCTDecode`) or an array of names
/// (`[/ASCII85Decode /FlateDecode]`).
///
/// `/Filter` and its entries may be indirect (§7.3.10); they are resolved
/// through `doc` when one is given. A leading `/Crypt` (§7.4.10) is left out:
/// the security handler, not a decoder, applies it, and the stored bytes a
/// handle returns are already decrypted.
pub(crate) fn parse_filter_chain(
    dict: &std::collections::HashMap<String, crate::object::Object>,
    doc: Option<&crate::document::PdfDocument>,
) -> Vec<PdfFilter> {
    use crate::object::Object;
    let resolve = |o: &Object| -> Object {
        match (o.as_reference(), doc) {
            (Some(r), Some(doc)) => doc.load_object(r).unwrap_or(Object::Null),
            _ => o.clone(),
        }
    };
    let mut chain: Vec<PdfFilter> = match dict.get("Filter").map(resolve) {
        Some(Object::Name(n)) => vec![PdfFilter::from_name(&n)],
        Some(Object::Array(arr)) => arr
            .iter()
            .map(resolve)
            .filter_map(|o| o.as_name().map(PdfFilter::from_name))
            .collect(),
        _ => vec![],
    };
    if chain.first() == Some(&PdfFilter::Crypt) {
        chain.remove(0);
    }
    chain
}

impl PdfFilter {
    /// Whether this filter is an image codec (§7.4.8–7.4.9, §7.4.6–7.4.7):
    /// its input is an encoded image a viewer or image tool can read as is.
    pub fn is_image_codec(&self) -> bool {
        matches!(
            self,
            PdfFilter::DCTDecode
                | PdfFilter::JPXDecode
                | PdfFilter::JBIG2Decode
                | PdfFilter::CCITTFaxDecode
        )
    }
}

/// An image's stream with every filter undone except a trailing image codec.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EncodedImageBytes {
    /// The bytes: the codec's input (a JPEG file for `DCTDecode`, a JPEG 2000
    /// codestream or file for `JPXDecode`, ...) when `codec` is set, and the
    /// fully decoded samples when it is not.
    pub data: Vec<u8>,
    /// The image codec still to apply to `data`, if the stream ends in one.
    pub codec: Option<PdfFilter>,
    /// The codec's `/DecodeParms` dictionary (for example `/ColorTransform`
    /// of `DCTDecode`, or the `CCITTFaxDecode` parameters needed to wrap its
    /// data), if it has one.
    pub codec_parms: Option<crate::object::Object>,
}

/// What an image dictionary says beyond its size and colour space, which a
/// caller needs to judge whether the stored codec data stands on its own.
fn image_dictionary_flags(
    dict: &std::collections::HashMap<String, crate::object::Object>,
    doc: Option<&crate::document::PdfDocument>,
) -> (Option<Vec<f32>>, bool, bool, bool) {
    use crate::object::Object;
    let resolve = |o: &Object| -> Object {
        match (o.as_reference(), doc) {
            (Some(r), Some(doc)) => doc.load_object(r).unwrap_or(Object::Null),
            _ => o.clone(),
        }
    };
    let decode = dict.get("Decode").map(resolve).and_then(|d| {
        d.as_array().map(|a| {
            a.iter()
                .map(|v| match resolve(v) {
                    Object::Integer(i) => i as f32,
                    Object::Real(r) => r as f32,
                    _ => f32::NAN,
                })
                .collect::<Vec<f32>>()
        })
    });
    let present = |key: &str| !matches!(dict.get(key).map(resolve), None | Some(Object::Null));
    let image_mask = matches!(dict.get("ImageMask").map(resolve), Some(Object::Boolean(true)));
    (decode, present("SMask"), present("Mask"), image_mask)
}

/// Internal image source stored inside a [`PdfImageHandle`].
#[derive(Clone)]
enum PdfImageSource {
    /// Indirect Image XObject reference; loaded on demand.
    XObject(ObjectRef),
    /// Inline image: pre-built `Object::Stream` plus the raw compressed bytes.
    Inline {
        /// Synthetic `Object::Stream` built from the inline dict + data —
        /// ready to pass directly to `extract_image_from_xobject`.
        stream_object: crate::object::Object,
        /// Raw compressed bytes as they appeared between `ID` and `EI`.
        /// Stored as `bytes::Bytes` (cheaply cloneable, refcounted) so that
        /// the same allocation can be shared with the Stream data field
        /// without duplicating a potentially large JPEG/JBIG2/etc payload.
        compressed_bytes: bytes::Bytes,
    },
}

/// A lightweight handle to a PDF image that has **not** been decoded yet.
///
/// Created by [`crate::PdfDocument::page_image_handles`], which walks the page content
/// stream and reads XObject dictionary metadata without decompressing any stream.
/// Callers can inspect the metadata fields to decide which images to materialise,
/// then call [`decode`](PdfImageHandle::decode) or
/// [`raw_compressed_bytes`](PdfImageHandle::raw_compressed_bytes) only on those
/// they actually need.
///
/// # Example
///
/// ```no_run
/// # use pdf_oxide::PdfDocument;
/// # let bytes = std::fs::read("page.pdf").unwrap();
/// let doc = PdfDocument::from_bytes(bytes).unwrap();
/// // Phase 1: enumerate without decompression
/// let handles = doc.page_image_handles(0).unwrap();
/// // Phase 2: decode only images larger than a thumbnail
/// let images: Vec<_> = handles
///     .into_iter()
///     .filter(|h| h.width >= 200 && h.height >= 200)
///     .map(|h| h.decode())
///     .collect::<Result<_, _>>()
///     .unwrap();
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub struct PdfImageHandle<'doc> {
    /// Image width in pixels (from XObject `/Width`).
    pub width: u32,
    /// Image height in pixels (from XObject `/Height`).
    pub height: u32,
    /// Colour space (from XObject `/ColorSpace`).
    pub color_space: ColorSpace,
    /// Bits per component (from XObject `/BitsPerComponent`).
    pub bits_per_component: u8,
    /// Compressed stream length in bytes (from XObject `/Length`, resolved
    /// when it is an indirect reference).
    ///
    /// For inline images this is `data.len()` as stored between `ID` and `EI`.
    pub byte_size_compressed: u64,
    /// Ordered list of filters applied to the stream (outermost first),
    /// read through indirect references. A leading `/Crypt` is not listed:
    /// [`raw_compressed_bytes`](Self::raw_compressed_bytes) returns the bytes
    /// already decrypted.
    pub filter_chain: Vec<PdfFilter>,
    /// `true` if the image is an inline image (embedded in the content stream).
    pub is_inline: bool,
    /// Zero-based index of this image among all images painted on the page,
    /// in content-stream paint order.
    pub paint_order: usize,
    /// Axis-aligned bounding box of this image in PDF user space, computed
    /// during Phase 1 by applying the current transformation matrix to the
    /// unit rectangle `[0,0,1,1]`.
    pub bbox: crate::geometry::Rect,
    /// Rotation angle in degrees (0, 90, 180, or 270), derived from the CTM
    /// during Phase 1.
    pub rotation_degrees: f32,
    /// The resource name of the page-level `Do` that paints this image, or of
    /// the form XObject whose content contains it. `None` for an inline image,
    /// which has no name.
    pub xobject_name: Option<String>,
    /// `true` when the image is painted by a form XObject the page paints,
    /// not by a `Do` of the page itself: then [`Self::xobject_name`] is the
    /// form's.
    pub inside_form: bool,
    /// The image's `/Decode` array (§8.9.5.2), if it has one. A decode array
    /// that is not the default changes the samples the codec data gives.
    pub decode_array: Option<Vec<f32>>,
    /// `true` when the image has a soft mask (`/SMask`, §11.6.5.3).
    pub has_smask: bool,
    /// `true` when the image has a `/Mask` (an explicit or colour-key mask,
    /// §8.9.6.3–4).
    pub has_mask: bool,
    /// `true` for a stencil mask (`/ImageMask true`, §8.9.6.2): one bit per
    /// sample, painted in the current fill colour, with no colour space of
    /// its own (reported as `DeviceGray`).
    pub image_mask: bool,

    // Internal fields
    ctm: crate::content::Matrix,
    doc: &'doc crate::document::PdfDocument,
    source: PdfImageSource,
    /// Active resource `/ColorSpace` subdictionary (name → resolved Object) for
    /// this image's scope, so `decode()` can resolve a resource-name
    /// `/ColorSpace` (e.g. `/CS0`) the same way the renderer does. Empty when the
    /// image's colour space needs no resource lookup (the common case), which
    /// preserves the original `color_space_map=None` decode path.
    color_space_resources: std::collections::HashMap<String, crate::object::Object>,
    /// For an Indexed image (`[/Indexed base hival lookup]`, §8.6.6.3), the
    /// resolved de-indexed *base* colour space; `None` for non-Indexed images.
    indexed_base: Option<ColorSpace>,
}

impl<'doc> PdfImageHandle<'doc> {
    /// The matrix that places the image: the CTM it is painted under,
    /// `[a, b, c, d, e, f]`, composed through any form XObjects around it.
    pub fn matrix(&self) -> [f32; 6] {
        [
            self.ctm.a, self.ctm.b, self.ctm.c, self.ctm.d, self.ctm.e, self.ctm.f,
        ]
    }

    /// Decode this image into a [`PdfImage`].
    ///
    /// This is the expensive operation: it decompresses the image stream,
    /// decodes pixels, and applies colour-space conversions as needed.
    ///
    /// Takes `&self` so a single handle supports a two-phase inspect → raw →
    /// decode flow ([`raw_compressed_bytes`](Self::raw_compressed_bytes) then
    /// `decode`) without re-enumerating the page.
    pub fn decode(&self) -> Result<PdfImage> {
        use crate::extractors::extract_image_from_xobject;

        let xobject_for_extract;
        let (obj, obj_ref) = match &self.source {
            PdfImageSource::XObject(obj_ref) => {
                xobject_for_extract = self.doc.load_object(*obj_ref)?;
                (&xobject_for_extract, Some(*obj_ref))
            },
            PdfImageSource::Inline { stream_object, .. } => (stream_object, None),
        };

        // Pass the active resource ColorSpace map so a resource-name
        // `/ColorSpace` (e.g. `/CS0`) resolves the same way the renderer does.
        // `None` when empty preserves the original decode path for the common
        // case where the image's colour space needs no resource lookup.
        // The Default* spaces (§8.6.5.6) are left out: they set how the page
        // shows a device-space image, while an extracted image keeps the
        // samples and space it was stored in.
        const DEFAULTS: [&str; 3] = ["DefaultGray", "DefaultRGB", "DefaultCMYK"];
        let without_defaults;
        let resources = if DEFAULTS
            .iter()
            .any(|k| self.color_space_resources.contains_key(*k))
        {
            without_defaults = self
                .color_space_resources
                .iter()
                .filter(|(k, _)| !DEFAULTS.contains(&k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<std::collections::HashMap<_, _>>();
            &without_defaults
        } else {
            &self.color_space_resources
        };
        let cs_map = if resources.is_empty() {
            None
        } else {
            Some(resources)
        };
        let mut image = extract_image_from_xobject(Some(self.doc), obj, obj_ref, cs_map)?;

        // Use pre-computed bbox and rotation from Phase 1 — no need to call
        // back into document.rs helpers here.
        image.set_bbox(self.bbox);
        image.set_matrix([
            self.ctm.a, self.ctm.b, self.ctm.c, self.ctm.d, self.ctm.e, self.ctm.f,
        ]);
        image.set_rotation_degrees(self.rotation_degrees as i32);

        Ok(image)
    }

    /// Return the stream's bytes as stored, **without** decoding them: the
    /// input to [`filter_chain`](Self::filter_chain).
    ///
    /// The bytes are decrypted first (§7.6.2), so on an encrypted document
    /// they are the same as on its unencrypted copy. For JPEG images
    /// (`filter_chain == [DCTDecode]`) they form a valid JPEG file; see
    /// [`encoded_bytes`](Self::encoded_bytes) for a stream whose image codec
    /// follows other filters. A stream kept in an external file is refused
    /// with `Error::Unsupported`, even when an external-stream resolver is set
    /// ([`decode`](Self::decode) reads such a stream through it). Inline
    /// image data is returned as it stands in the content stream, which is
    /// decrypted as a whole.
    ///
    /// Takes `&self` so it can be combined with [`decode`](Self::decode) on the
    /// same handle (inspect → raw → decode) without re-enumerating the page.
    pub fn raw_compressed_bytes(&self) -> Result<Vec<u8>> {
        match &self.source {
            PdfImageSource::XObject(obj_ref) => Ok(self.doc.stored_stream(*obj_ref)?.1),
            PdfImageSource::Inline {
                compressed_bytes, ..
            } => Ok(compressed_bytes.to_vec()),
        }
    }

    /// The image's data with every filter undone except a trailing image
    /// codec (`DCTDecode`, `JPXDecode`, `JBIG2Decode`, `CCITTFaxDecode`).
    ///
    /// For `[/FlateDecode /DCTDecode]` this is the JPEG file, with
    /// [`EncodedImageBytes::codec`] `DCTDecode`; for a stream that ends in no
    /// codec it is the decoded samples, with no codec. The bytes are what
    /// the codec reads: a JPEG whose `/Decode` array, colour transform or
    /// soft mask matters still needs those applied, which
    /// [`decode_array`](Self::decode_array), [`has_smask`](Self::has_smask)
    /// and [`EncodedImageBytes::codec_parms`] report. A `JBIG2Decode` stream
    /// may also need the separate `/JBIG2Globals` stream its parameters name.
    pub fn encoded_bytes(&self) -> Result<EncodedImageBytes> {
        use crate::object::Object;
        let (dict, data) = match &self.source {
            PdfImageSource::XObject(obj_ref) => self.doc.stored_stream(*obj_ref)?,
            PdfImageSource::Inline {
                stream_object: Object::Stream { dict, .. },
                compressed_bytes,
            } => (dict.clone(), compressed_bytes.to_vec()),
            PdfImageSource::Inline { .. } => {
                return Err(crate::error::Error::Image("inline image is not a stream".into()))
            },
        };
        let as_list = |o: Option<&Object>| -> Vec<Object> {
            match o {
                Some(Object::Array(a)) => a.clone(),
                Some(Object::Null) | None => Vec::new(),
                Some(other) => vec![other.clone()],
            }
        };
        let filters = as_list(dict.get("Filter"));
        // Pair each filter with its parameters as the stream decoder does: an
        // array by position, a single dictionary with the filter that takes
        // it (Flate or LZW for a predictor, else the last filter).
        let names: Vec<&str> = filters.iter().filter_map(|f| f.as_name()).collect();
        let parms: Vec<Object> = (0..filters.len())
            .map(|i| {
                crate::object::decode_parms_at(&dict, &names, i)
                    .map(|d| Object::Dictionary(d.clone()))
                    .unwrap_or(Object::Null)
            })
            .collect();
        let codec = filters
            .last()
            .and_then(|f| f.as_name())
            .map(PdfFilter::from_name)
            .filter(PdfFilter::is_image_codec);
        let prefix = if codec.is_some() {
            filters.len() - 1
        } else {
            filters.len()
        };
        let codec_parms = codec
            .as_ref()
            .and_then(|_| parms.last().cloned())
            .filter(|p| !matches!(p, Object::Null));
        if prefix == 0 {
            return Ok(EncodedImageBytes {
                data,
                codec,
                codec_parms,
            });
        }
        let mut prefix_dict = std::collections::HashMap::new();
        prefix_dict.insert("Filter".to_string(), Object::Array(filters[..prefix].to_vec()));
        prefix_dict.insert("DecodeParms".to_string(), Object::Array(parms[..prefix].to_vec()));
        prefix_dict.insert("Length".to_string(), Object::Integer(data.len() as i64));
        let decoded = Object::Stream {
            dict: prefix_dict,
            data: data.into(),
        }
        .decode_stream_data()?;
        Ok(EncodedImageBytes {
            data: decoded,
            codec,
            codec_parms,
        })
    }

    /// For an Indexed image, the de-indexed *base* colour space.
    ///
    /// When [`color_space`](Self::color_space) is [`ColorSpace::Indexed`] the
    /// image samples are single palette indices (`components() == 1`) into an
    /// `[/Indexed base hival lookup]` array (§8.6.6.3); this returns the resolved
    /// `base` colour space — the space in which the de-indexed output pixels are
    /// expressed. Returns `None` for every non-Indexed image (and only if an
    /// Indexed `base` could not be parsed at all).
    pub fn indexed_base(&self) -> Option<ColorSpace> {
        self.indexed_base
    }
}

impl std::fmt::Debug for PdfImageHandle<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdfImageHandle")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("color_space", &self.color_space)
            .field("bits_per_component", &self.bits_per_component)
            .field("byte_size_compressed", &self.byte_size_compressed)
            .field("filter_chain", &self.filter_chain)
            .field("is_inline", &self.is_inline)
            .field("paint_order", &self.paint_order)
            .field("bbox", &self.bbox)
            .field("rotation_degrees", &self.rotation_degrees)
            .field("color_space_resources", &self.color_space_resources)
            .field("indexed_base", &self.indexed_base)
            .finish_non_exhaustive()
    }
}

/// Derive a rotation angle in degrees from a transformation matrix.
///
/// Computes `atan2(b, a)` in degrees, wrapped into `[0, 360)`.
fn matrix_to_rotation(m: crate::content::Matrix) -> f32 {
    let normalized = m.rotation_degrees() % 360.0;
    if normalized < 0.0 {
        normalized + 360.0
    } else {
        normalized
    }
}

/// Transform an axis-aligned bounding rectangle by a CTM.
///
/// Transforms all four corners and returns the axis-aligned bounding box of the
/// result, which correctly handles rotation, shear, and negative scaling.
fn transform_bbox_with_ctm(
    rect: &crate::geometry::Rect,
    ctm: crate::content::Matrix,
) -> crate::geometry::Rect {
    let x0 = rect.x;
    let y0 = rect.y;
    let x1 = rect.x + rect.width;
    let y1 = rect.y + rect.height;

    let tx0 = ctm.a * x0 + ctm.c * y0 + ctm.e;
    let ty0 = ctm.b * x0 + ctm.d * y0 + ctm.f;

    let tx1 = ctm.a * x1 + ctm.c * y0 + ctm.e;
    let ty1 = ctm.b * x1 + ctm.d * y0 + ctm.f;

    let tx2 = ctm.a * x0 + ctm.c * y1 + ctm.e;
    let ty2 = ctm.b * x0 + ctm.d * y1 + ctm.f;

    let tx3 = ctm.a * x1 + ctm.c * y1 + ctm.e;
    let ty3 = ctm.b * x1 + ctm.d * y1 + ctm.f;

    let min_x = tx0.min(tx1).min(tx2).min(tx3);
    let max_x = tx0.max(tx1).max(tx2).max(tx3);
    let min_y = ty0.min(ty1).min(ty2).min(ty3);
    let max_y = ty0.max(ty1).max(ty2).max(ty3);

    crate::geometry::Rect {
        x: min_x,
        y: min_y,
        width: max_x - min_x,
        height: max_y - min_y,
    }
}

/// Resolve a handle's reported colour space from a raw `/ColorSpace` entry.
///
/// Shared by the XObject and inline handle builders so the two paths cannot
/// drift. Returns the `(color_space, indexed_base)` pair stored on the handle:
///
/// - **Resource-name resolution.** If `entry` is an `Object::Name` that is *not*
///   one of the standard device spaces (`DeviceGray`/`DeviceRGB`/`DeviceCMYK`/
///   `Pattern`, which "always identify the corresponding colour spaces directly"
///   and "never refer to resources", §8.6.3/§8.9.7), it is looked up in
///   `color_space_resources` (the active `/Resources/ColorSpace` subdictionary),
///   mirroring the renderer / `extract_image_from_xobject`.
/// - **Indirect-ref hop.** If the entry (or looked-up value) is a `Reference`,
///   one `load_object` hop is resolved via `doc`.
/// - **Indexed (§8.6.6.3).** When the resolved object is an
///   `[/Indexed base hival lookup]` array, returns `(ColorSpace::Indexed,
///   Some(base))` with the de-indexed `base` resolved (including an indirect
///   `base` ref and inner refs, e.g. `[/ICCBased <stream_ref>]`), reusing the
///   same base-resolution logic as `resolve_indexed_palette`. If the base cannot
///   be parsed, returns `(ColorSpace::Indexed, None)`.
/// - Otherwise returns `(parse_color_space(resolved)?, None)`, falling back to
///   `DeviceRGB` on parse failure.
fn resolve_color_space_for_handle(
    entry: &crate::object::Object,
    color_space_resources: &std::collections::HashMap<String, crate::object::Object>,
    doc: Option<&crate::document::PdfDocument>,
) -> (ColorSpace, Option<ColorSpace>) {
    use crate::object::Object;

    // (a) Resource-name → resolved Object (skip standard device names, which
    // always identify their space directly and never refer to resources).
    let after_name = match entry {
        Object::Name(name)
            if !matches!(name.as_str(), "DeviceGray" | "DeviceRGB" | "DeviceCMYK" | "Pattern") =>
        {
            color_space_resources
                .get(name)
                .cloned()
                .unwrap_or_else(|| entry.clone())
        },
        _ => entry.clone(),
    };

    // (b) Resolve one indirect-ref hop.
    let resolved = match (after_name.as_reference(), doc) {
        (Some(r), Some(d)) => d.load_object(r).unwrap_or(after_name),
        _ => after_name,
    };

    // (c) `[/Indexed base hival lookup]` (§8.6.6.3): report Indexed + base.
    if let Object::Array(arr) = &resolved {
        if arr.first().and_then(|o| o.as_name()) == Some("Indexed") && arr.len() >= 2 {
            // Resolve the base object, mirroring resolve_indexed_palette: an
            // indirect base ref, plus inner refs of an array base such as
            // [/ICCBased <stream_ref>] so parse_color_space can read /N.
            let base_obj = if let Some(d) = doc {
                let outer = if let Some(r) = arr[1].as_reference() {
                    d.load_object(r).unwrap_or_else(|_| arr[1].clone())
                } else {
                    arr[1].clone()
                };
                if let Object::Array(mut inner) = outer {
                    for item in inner.iter_mut() {
                        if let Some(r) = item.as_reference() {
                            if let Ok(resolved) = d.load_object(r) {
                                *item = resolved;
                            }
                        }
                    }
                    Object::Array(inner)
                } else {
                    outer
                }
            } else {
                arr[1].clone()
            };
            let base = parse_color_space(&base_obj).ok();
            return (ColorSpace::Indexed, base);
        }
    }

    // (d) Non-Indexed: parse directly, fall back to DeviceRGB.
    match parse_color_space(&resolved) {
        Ok(cs) => (cs, None),
        Err(_) => (ColorSpace::DeviceRGB, None),
    }
}

/// Build a `PdfImageHandle` from an Image XObject dictionary entry.
///
/// Returns `None` if the XObject reference cannot be resolved or the dict lacks
/// required fields (`Width`, `Height`), or if those fields contain non-positive
/// values.
pub(crate) fn image_handle_from_xobject<'doc>(
    doc: &'doc crate::document::PdfDocument,
    obj_ref: ObjectRef,
    xobject_dict: &std::collections::HashMap<String, crate::object::Object>,
    ctm: crate::content::Matrix,
    paint_order: usize,
    color_space_resources: &std::collections::HashMap<String, crate::object::Object>,
) -> Option<PdfImageHandle<'doc>> {
    // /Width and /Height may be indirect references (ISO 32000-1 §7.3.10);
    // resolve them the same way `extract_image_from_xobject` does.
    let resolve_int = |o: &crate::object::Object| -> Option<i64> {
        match o.as_reference() {
            Some(r) => doc.load_object(r).ok().and_then(|v| v.as_integer()),
            None => o.as_integer(),
        }
    };
    let w = xobject_dict
        .get("Width")
        .and_then(resolve_int)
        .filter(|&n| n > 0)
        .map(|n| n as u32)?;
    let h = xobject_dict
        .get("Height")
        .and_then(resolve_int)
        .filter(|&n| n > 0)
        .map(|n| n as u32)?;
    let (decode_array, has_smask, has_mask, image_mask) =
        image_dictionary_flags(xobject_dict, Some(doc));
    // §8.9.6.2: a stencil mask has one bit per sample; /BitsPerComponent is
    // optional for it.
    let bpc = xobject_dict
        .get("BitsPerComponent")
        .and_then(resolve_int)
        .unwrap_or(if image_mask { 1 } else { 8 }) as u8;
    let byte_size = xobject_dict
        .get("Length")
        .and_then(resolve_int)
        .filter(|&n| n >= 0)
        .map(|n| n as u64)
        .unwrap_or(0);
    let filter_chain = parse_filter_chain(xobject_dict, Some(doc));

    // Resolve the reported colour space via the shared helper: resource-name →
    // map entry, one indirect-ref hop, and `[/Indexed base ...]` (§8.6.6.3) →
    // `Indexed` + de-indexed base. A stencil mask has no colour space of its
    // own (§8.9.6.2) and is reported as DeviceGray; otherwise DeviceRGB is
    // the default when `/ColorSpace` is absent.
    let (color_space, indexed_base) = match xobject_dict.get("ColorSpace") {
        _ if image_mask => (ColorSpace::DeviceGray, None),
        Some(entry) => resolve_color_space_for_handle(entry, color_space_resources, Some(doc)),
        None => (ColorSpace::DeviceRGB, None),
    };

    // Compute bbox and rotation in Phase 1 while the CTM is in scope.
    let unit_rect = crate::geometry::Rect::new(0.0, 0.0, 1.0, 1.0);
    let bbox = transform_bbox_with_ctm(&unit_rect, ctm);
    let rotation_degrees = matrix_to_rotation(ctm);

    Some(PdfImageHandle {
        width: w,
        height: h,
        color_space,
        bits_per_component: bpc,
        byte_size_compressed: byte_size,
        filter_chain,
        is_inline: false,
        paint_order,
        bbox,
        rotation_degrees,
        xobject_name: None,
        inside_form: false,
        decode_array,
        has_smask,
        has_mask,
        image_mask,
        ctm,
        doc,
        source: PdfImageSource::XObject(obj_ref),
        color_space_resources: color_space_resources.clone(),
        indexed_base,
    })
}

/// Build a `PdfImageHandle` from an inline image (`BI`/`ID`/`EI` sequence).
pub(crate) fn image_handle_from_inline<'doc>(
    doc: &'doc crate::document::PdfDocument,
    dict: &std::collections::HashMap<String, crate::object::Object>,
    data: Vec<u8>,
    ctm: crate::content::Matrix,
    paint_order: usize,
    color_space_resources: &std::collections::HashMap<String, crate::object::Object>,
) -> Option<PdfImageHandle<'doc>> {
    use crate::object::Object;

    // Inline image dicts use abbreviated keys; expand them.
    let expanded = crate::extractors::expand_inline_image_dict(dict.clone());

    let w = expanded
        .get("Width")
        .and_then(|o| o.as_integer())
        .filter(|&n| n > 0)
        .map(|n| n as u32)?;
    let h = expanded
        .get("Height")
        .and_then(|o| o.as_integer())
        .filter(|&n| n > 0)
        .map(|n| n as u32)?;
    let (decode_array, has_smask, has_mask, image_mask) =
        image_dictionary_flags(&expanded, Some(doc));
    let bpc = expanded
        .get("BitsPerComponent")
        .and_then(|o| o.as_integer())
        .unwrap_or(if image_mask { 1 } else { 8 }) as u8;
    let byte_size = data.len() as u64;
    let filter_chain = parse_filter_chain(&expanded, Some(doc));

    // Resolve the reported colour space via the same shared helper as the
    // XObject path so the two agree. For inline images a resource-name
    // `/ColorSpace` into `/Resources/ColorSpace` is explicitly legal (§8.9.7),
    // and `[/Indexed base ...]` (§8.6.6.3) reports `Indexed` + de-indexed base.
    let (color_space, indexed_base) = match expanded.get("ColorSpace") {
        _ if image_mask => (ColorSpace::DeviceGray, None),
        Some(entry) => resolve_color_space_for_handle(entry, color_space_resources, Some(doc)),
        None => (ColorSpace::DeviceRGB, None),
    };

    // Compute bbox and rotation in Phase 1 while the CTM is in scope.
    let unit_rect = crate::geometry::Rect::new(0.0, 0.0, 1.0, 1.0);
    let bbox = transform_bbox_with_ctm(&unit_rect, ctm);
    let rotation_degrees = matrix_to_rotation(ctm);

    // Build a synthetic Object::Stream so decode() can call extract_image_from_xobject.
    // Share a single Bytes allocation between the Stream (for decode) and the
    // handle (for raw_compressed_bytes). Bytes is refcounted, so this avoids
    // duplicating potentially large image payloads (e.g. 10 MB JPEG → 20 MB RSS).
    let mut stream_dict = expanded;
    stream_dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
    let compressed_bytes = bytes::Bytes::from(data);
    let stream_object = Object::Stream {
        dict: stream_dict,
        data: compressed_bytes.clone(),
    };

    Some(PdfImageHandle {
        width: w,
        height: h,
        color_space,
        bits_per_component: bpc,
        byte_size_compressed: byte_size,
        filter_chain,
        is_inline: true,
        paint_order,
        bbox,
        rotation_degrees,
        xobject_name: None,
        inside_form: false,
        decode_array,
        has_smask,
        has_mask,
        image_mask,
        ctm,
        doc,
        source: PdfImageSource::Inline {
            stream_object,
            compressed_bytes,
        },
        color_space_resources: color_space_resources.clone(),
        indexed_base,
    })
}

#[cfg(test)]
mod handle_color_space_tests {
    use super::*;
    use crate::object::{Object, ObjectRef};
    use std::collections::HashMap;

    fn empty_map() -> HashMap<String, Object> {
        HashMap::new()
    }

    /// `[/Indexed /DeviceRGB 1 <00 00 00 FF FF FF>]` as a direct array.
    fn direct_indexed_rgb() -> Object {
        Object::Array(vec![
            Object::Name("Indexed".to_string()),
            Object::Name("DeviceRGB".to_string()),
            Object::Integer(1),
            Object::String(vec![0, 0, 0, 255, 255, 255]),
        ])
    }

    #[test]
    fn helper_direct_indexed_reports_indexed_with_rgb_base() {
        let entry = direct_indexed_rgb();
        let (cs, base) = resolve_color_space_for_handle(&entry, &empty_map(), None);
        assert_eq!(cs, ColorSpace::Indexed);
        assert_eq!(base, Some(ColorSpace::DeviceRGB));
    }

    #[test]
    fn helper_resource_name_resolves_to_device_gray() {
        // `/CS0` → /DeviceGray via the resource map (not a standard device name,
        // so it is looked up).
        let mut map = empty_map();
        map.insert("CS0".to_string(), Object::Name("DeviceGray".to_string()));
        let entry = Object::Name("CS0".to_string());
        let (cs, base) = resolve_color_space_for_handle(&entry, &map, None);
        assert_eq!(cs, ColorSpace::DeviceGray);
        assert_eq!(base, None);
    }

    #[test]
    fn helper_resource_name_resolves_to_indexed() {
        // `/CS0` → an Indexed array via the resource map: Indexed + base.
        let mut map = empty_map();
        map.insert("CS0".to_string(), direct_indexed_rgb());
        let entry = Object::Name("CS0".to_string());
        let (cs, base) = resolve_color_space_for_handle(&entry, &map, None);
        assert_eq!(cs, ColorSpace::Indexed);
        assert_eq!(base, Some(ColorSpace::DeviceRGB));
    }

    #[test]
    fn helper_standard_device_name_not_resource_resolved() {
        // A standard device name must resolve directly and never be looked up,
        // even if the map (incorrectly) shadows it.
        let mut map = empty_map();
        map.insert("DeviceRGB".to_string(), Object::Name("DeviceGray".to_string()));
        let entry = Object::Name("DeviceRGB".to_string());
        let (cs, base) = resolve_color_space_for_handle(&entry, &map, None);
        assert_eq!(cs, ColorSpace::DeviceRGB);
        assert_eq!(base, None);
    }

    /// Build a PDF whose object `99 0 obj` is the given colour-space object, so
    /// `resolve_color_space_for_handle(99 0 R, .., Some(doc))` can resolve the
    /// indirect-ref hop. The catalog/pages are minimal placeholders.
    fn pdf_with_cs_object(cs_body: &str) -> Vec<u8> {
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets: Vec<(u32, usize)> = Vec::new();

        offsets.push((1, pdf.len()));
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

        offsets.push((2, pdf.len()));
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

        offsets.push((3, pdf.len()));
        pdf.extend_from_slice(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1 1] >>\nendobj\n",
        );

        offsets.push((99, pdf.len()));
        pdf.extend_from_slice(format!("99 0 obj\n{}\nendobj\n", cs_body).as_bytes());

        let xref_off = pdf.len();
        // Emit a single contiguous xref subsection covering 0..=99 with most
        // entries free; only the objects we wrote are marked in-use.
        let max_id = 99u32;
        pdf.extend_from_slice(format!("xref\n0 {}\n", max_id + 1).as_bytes());
        pdf.extend_from_slice(b"0000000000 65535 f \n");
        for id in 1..=max_id {
            if let Some((_, off)) = offsets.iter().find(|(oid, _)| *oid == id) {
                pdf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
            } else {
                pdf.extend_from_slice(b"0000000000 65535 f \n");
            }
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
                max_id + 1,
                xref_off
            )
            .as_bytes(),
        );
        pdf
    }

    #[test]
    fn helper_indirect_indexed_array_de_indexed() {
        // `/ColorSpace 99 0 R` where 99 0 obj is `[/Indexed /DeviceRGB 1 <...>]`.
        let doc = crate::document::PdfDocument::from_bytes(pdf_with_cs_object(
            "[/Indexed /DeviceRGB 1 <000000FFFFFF>]",
        ))
        .expect("synthetic pdf parses");
        let entry = Object::Reference(ObjectRef::new(99, 0));
        let (cs, base) = resolve_color_space_for_handle(&entry, &empty_map(), Some(&doc));
        assert_eq!(cs, ColorSpace::Indexed);
        assert_eq!(base, Some(ColorSpace::DeviceRGB));
    }

    #[test]
    fn helper_indirect_plain_device_gray() {
        // `/ColorSpace 99 0 R` where 99 0 obj is `/DeviceGray`.
        let doc =
            crate::document::PdfDocument::from_bytes(pdf_with_cs_object("/DeviceGray")).unwrap();
        let entry = Object::Reference(ObjectRef::new(99, 0));
        let (cs, base) = resolve_color_space_for_handle(&entry, &empty_map(), Some(&doc));
        assert_eq!(cs, ColorSpace::DeviceGray);
        assert_eq!(base, None);
    }

    #[test]
    fn inline_indexed_consistent_with_xobject() {
        // The inline path uses the same helper, so a direct Indexed array must
        // report `Indexed` + DeviceRGB base — identical to the XObject contract.
        let entry = direct_indexed_rgb();
        let (xobj_cs, xobj_base) = resolve_color_space_for_handle(&entry, &empty_map(), None);
        // Inline path: same helper, same inputs.
        let (inline_cs, inline_base) = resolve_color_space_for_handle(&entry, &empty_map(), None);
        assert_eq!(xobj_cs, inline_cs);
        assert_eq!(xobj_base, inline_base);
        assert_eq!(inline_cs, ColorSpace::Indexed);
        assert_eq!(inline_base, Some(ColorSpace::DeviceRGB));
    }

    /// Build a PDF with an image XObject (object 99) so a handle can be built
    /// against a real document and `decode()` exercised. The image is a 1×1
    /// uncompressed sample; `cs_name` is written verbatim as its `/ColorSpace`.
    fn pdf_with_image_xobject(cs_name: &str, sample: &[u8]) -> Vec<u8> {
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets: Vec<(u32, usize)> = Vec::new();

        offsets.push((1, pdf.len()));
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets.push((2, pdf.len()));
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
        offsets.push((3, pdf.len()));
        pdf.extend_from_slice(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1 1] >>\nendobj\n",
        );

        offsets.push((99, pdf.len()));
        let header = format!(
            "99 0 obj\n<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
             /BitsPerComponent 8 /ColorSpace {} /Length {} >>\nstream\n",
            cs_name,
            sample.len()
        );
        pdf.extend_from_slice(header.as_bytes());
        pdf.extend_from_slice(sample);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");

        let xref_off = pdf.len();
        let max_id = 99u32;
        pdf.extend_from_slice(format!("xref\n0 {}\n", max_id + 1).as_bytes());
        pdf.extend_from_slice(b"0000000000 65535 f \n");
        for id in 1..=max_id {
            if let Some((_, off)) = offsets.iter().find(|(oid, _)| *oid == id) {
                pdf.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
            } else {
                pdf.extend_from_slice(b"0000000000 65535 f \n");
            }
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
                max_id + 1,
                xref_off
            )
            .as_bytes(),
        );
        pdf
    }

    #[test]
    fn decode_resolves_resource_name_cs() {
        // Image XObject with `/ColorSpace /CS0`; the page `/Resources/ColorSpace`
        // maps `/CS0 → /DeviceGray`. Before the fix, decode() failed with
        // "Unsupported color space: CS0"; now it succeeds.
        let doc = crate::document::PdfDocument::from_bytes(pdf_with_image_xobject("/CS0", &[128]))
            .unwrap();
        let obj_ref = ObjectRef::new(99, 0);
        let xobj = doc.load_object(obj_ref).unwrap();
        let dict = xobj.as_dict().expect("image xobject dict").clone();

        let mut map = empty_map();
        map.insert("CS0".to_string(), Object::Name("DeviceGray".to_string()));

        let handle = image_handle_from_xobject(
            &doc,
            obj_ref,
            &dict,
            crate::content::Matrix::identity(),
            0,
            &map,
        )
        .expect("handle builds");

        assert_eq!(handle.color_space, ColorSpace::DeviceGray);
        assert!(handle.indexed_base().is_none());
        // decode() must now resolve /CS0 via the stored resource map.
        let image = handle.decode().expect("decode resolves resource-name CS");
        assert_eq!(*image.color_space(), ColorSpace::DeviceGray);
    }

    #[test]
    fn xobject_direct_indexed_handle_reports_indexed_with_base() {
        let doc = crate::document::PdfDocument::from_bytes(pdf_with_image_xobject(
            "[/Indexed /DeviceRGB 1 <000000FFFFFF>]",
            &[0],
        ))
        .unwrap();
        let obj_ref = ObjectRef::new(99, 0);
        let dict = doc.load_object(obj_ref).unwrap().as_dict().unwrap().clone();
        let handle = image_handle_from_xobject(
            &doc,
            obj_ref,
            &dict,
            crate::content::Matrix::identity(),
            0,
            &empty_map(),
        )
        .unwrap();
        assert_eq!(handle.color_space, ColorSpace::Indexed);
        assert_eq!(handle.indexed_base(), Some(ColorSpace::DeviceRGB));
    }
}

#[cfg(test)]
mod png_bytes_panic_safety_tests {
    use super::*;

    /// A raw RGB buffer longer than width×height×3 (e.g. a 16-bit-per-component
    /// image whose samples were not collapsed to 8-bit) must NOT panic the PNG
    /// encoder — it must surface a recoverable `Error` that crosses the FFI
    /// boundary so Python/other callers can catch it. Regression for the
    /// `assertion left == right failed: Invalid buffer length` panic.
    #[test]
    fn to_png_bytes_rejects_oversized_rgb_buffer_without_panicking() {
        let (w, h) = (4u32, 2u32);
        // Twice the bytes a 4x2 RGB image needs (mimics undownsampled 16-bit).
        let pixels = vec![0u8; (w * h * 3 * 2) as usize];
        let img = PdfImage::new(
            w,
            h,
            ColorSpace::DeviceRGB,
            8,
            ImageData::Raw {
                pixels,
                format: PixelFormat::RGB,
            },
        );
        let result = img.to_png_bytes();
        assert!(
            result.is_err(),
            "oversized RGB buffer must yield a recoverable Err, not a panic"
        );
    }

    /// A correctly sized 8-bit RGB buffer (the shape produced after 16-bit
    /// samples are downsampled at parse time) encodes to a valid PNG.
    #[test]
    fn to_png_bytes_encodes_correctly_sized_rgb() {
        let (w, h) = (4u32, 2u32);
        let pixels = vec![128u8; (w * h * 3) as usize];
        let img = PdfImage::new(
            w,
            h,
            ColorSpace::DeviceRGB,
            8,
            ImageData::Raw {
                pixels,
                format: PixelFormat::RGB,
            },
        );
        let png = img.to_png_bytes().expect("correctly sized RGB must encode");
        assert!(png.starts_with(&[0x89, b'P', b'N', b'G']), "valid PNG signature");
    }

    /// The 16→8 reduction rounds `v*255/65535` to nearest and hits the endpoints
    /// exactly, rather than flooring via a high-byte drop (WS1.8b). The floor
    /// form `v >> 8` would map 0xFF80 → 0xFF (255) here too, but biases the
    /// mid-range and interior values downward; these anchors pin the rounding.
    #[test]
    fn reduce_16_to_8_rounds_to_nearest() {
        assert_eq!(reduce_16_to_8(0x00, 0x00), 0, "black stays black");
        assert_eq!(reduce_16_to_8(0xFF, 0xFF), 255, "white stays white");
        // 0x0080 = 128: 128*255/65535 = 0.498 → rounds to 0; high-byte drop also 0.
        assert_eq!(reduce_16_to_8(0x00, 0x80), 0);
        // 0x0100 = 256: 256*255/65535 = 0.996 → rounds to 1 (floor >> 8 = 1 too).
        assert_eq!(reduce_16_to_8(0x01, 0x00), 1);
        // 0x8080 = 32896: 32896*255/65535 = 127.998 → 128; floor >>8 = 0x80 = 128.
        assert_eq!(reduce_16_to_8(0x80, 0x80), 128);
        // 0xFF7F = 65407: 65407*255/65535 = 254.5 → rounds up to 255; >>8 = 255.
        assert_eq!(reduce_16_to_8(0xFF, 0x7F), 255);
        // Monotonic and full-range: every high-byte value round-trips near itself.
        for hi in 0u8..=255 {
            let out = reduce_16_to_8(hi, hi);
            assert!(
                out >= hi.saturating_sub(1) && out <= hi.saturating_add(1),
                "reduction stays within 1 LSB of the high byte for hi={hi}"
            );
        }
    }
}

#[cfg(test)]
mod ccitt_decode_array_polarity_tests {
    use super::*;
    use crate::object::Object;
    use std::collections::HashMap;

    /// Pack an MSB-first "0"/"1" bit string into bytes, zero-padding the
    /// final byte (same convention as the CCITT decoder's own hand-built
    /// codestream tests in `src/decoders/ccitt.rs`).
    fn pack_bits(bits: &str) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut acc = 0u8;
        let mut n = 0u8;
        for ch in bits.chars() {
            acc = (acc << 1) | (ch == '1') as u8;
            n += 1;
            if n == 8 {
                bytes.push(acc);
                acc = 0;
                n = 0;
            }
        }
        if n > 0 {
            bytes.push(acc << (8 - n));
        }
        bytes
    }

    /// Hand-built CCITT G4 (T.6) codestream for an 8x3 bilevel image whose
    /// *raw* decoded runs are black-majority: rows 0-1 solid black, row 2
    /// black with a 2-pixel-wide white notch at columns 3-4. Every run uses
    /// Horizontal mode ("001" + a Modified-Huffman white-run code + a
    /// black-run code from ITU-T T.4 - the same tables `decode_row_g4`
    /// reads), which is reference-line-independent, so each row's bits are
    /// self-contained and can be verified without tracing 2D prediction:
    ///   row 0/1: white-run 0 ("00110101"), black-run 8 ("000101")
    ///   row 2:   white-run 0, black-run 3 ("10"); white-run 2 ("0111"),
    ///            black-run 3
    /// This mirrors the real corpus defect (govdocs 00339_005342 page 0):
    /// some scanners emit a black-majority raw codestream and rely on the
    /// image's /Decode [1 0] to restore the true white-majority page.
    fn black_majority_g4_stream() -> Vec<u8> {
        let row_all_black = format!("001{}{}", "00110101", "000101");
        let row_notch = format!("001{}{}001{}{}", "00110101", "10", "0111", "10");
        pack_bits(&format!("{row_all_black}{row_all_black}{row_notch}"))
    }

    /// Build a minimal CCITTFaxDecode image XObject (8x3, K=-1) wrapping
    /// `black_majority_g4_stream`, with an optional `/Decode` override.
    fn ccitt_xobject(decode: Option<[i64; 2]>) -> Object {
        let mut decode_parms = HashMap::new();
        decode_parms.insert("K".to_string(), Object::Integer(-1));
        decode_parms.insert("Columns".to_string(), Object::Integer(8));
        decode_parms.insert("Rows".to_string(), Object::Integer(3));

        let mut dict = HashMap::new();
        dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
        dict.insert("Width".to_string(), Object::Integer(8));
        dict.insert("Height".to_string(), Object::Integer(3));
        dict.insert("BitsPerComponent".to_string(), Object::Integer(1));
        dict.insert("ColorSpace".to_string(), Object::Name("DeviceGray".to_string()));
        dict.insert("Filter".to_string(), Object::Name("CCITTFaxDecode".to_string()));
        dict.insert("DecodeParms".to_string(), Object::Dictionary(decode_parms));
        if let Some([lo, hi]) = decode {
            dict.insert(
                "Decode".to_string(),
                Object::Array(vec![Object::Integer(lo), Object::Integer(hi)]),
            );
        }

        Object::Stream {
            dict,
            data: bytes::Bytes::from(black_majority_g4_stream()),
        }
    }

    /// Decode `xobject` to a Luma8 image and count white (0xFF) vs black
    /// (0x00) pixels.
    fn white_black_counts(xobject: &Object) -> (u32, u32) {
        let img = extract_image_from_xobject(None, xobject, None, None)
            .expect("decode hand-built CCITT test image");
        let luma = img
            .to_dynamic_image()
            .expect("decode CCITT test image pixels")
            .into_luma8();
        let white = luma.iter().filter(|&&v| v == 0xFF).count() as u32;
        let black = luma.iter().filter(|&&v| v == 0x00).count() as u32;
        (white, black)
    }

    /// Baseline: no `/Decode` override (implicit default `[0 1]`), no
    /// `/BlackIs1`. The raw codestream is black-majority (22/24 px), so the
    /// correctly-decoded image must stay black-majority - this un-inverted
    /// case must keep working after the `/Decode` fix below.
    #[test]
    fn default_decode_keeps_raw_black_majority_polarity() {
        let (white, black) = white_black_counts(&ccitt_xobject(None));
        assert_eq!(white + black, 24);
        assert!(
            black > white,
            "expected black-majority (raw, no /Decode override), got white={white} black={black}"
        );
    }

    /// The corpus bug (govdocs 00339_005342 page 0): `/Decode [1 0]` on the
    /// image XObject must invert CCITT polarity, turning this same
    /// black-majority raw codestream into a white-majority image - a
    /// mostly-white page with a small black mark - matching poppler.
    /// Before the fix, `extract_image_from_xobject` never read `/Decode`
    /// for the CCITT path, so this asserted black-majority (the bug).
    #[test]
    fn decode_1_0_inverts_to_white_majority() {
        let (white, black) = white_black_counts(&ccitt_xobject(Some([1, 0])));
        assert_eq!(white + black, 24);
        assert!(
            white > black,
            "expected white-majority under /Decode [1 0], got white={white} black={black}"
        );
        assert_eq!(black, 2, "exactly the 2-pixel notch should render black (the 'mark')");
    }

    /// `/Decode [0 1]` written out explicitly is the non-inverted default
    /// and must behave identically to an absent `/Decode` entry.
    #[test]
    fn decode_0_1_is_a_no_op() {
        let (white, black) = white_black_counts(&ccitt_xobject(Some([0, 1])));
        assert_eq!((white, black), white_black_counts(&ccitt_xobject(None)));
    }
}

/// Regression coverage for the non-CCITT 1-bit `/DeviceGray` image path:
/// a raw packed-bit image (no `/Filter`, or `/Filter /FlateDecode`) used
/// to be unconditionally force-fed through the CCITT decompressor
/// (`to_dynamic_image`'s single `bits_per_component == 1 &&
/// DeviceGray` branch had no filter check), which fails to decode
/// already-unpacked bits as if they were CCITT-compressed data and drops
/// the image entirely. `/ImageMask` variants of the same filters were
/// unaffected (they go through the separate `render_image_mask` bit
/// unpacker), which is why the bug only showed on plain (non-mask)
/// images.
#[cfg(test)]
mod non_ccitt_1bpc_devicegray_tests {
    use super::*;
    use crate::object::Object;
    use std::collections::HashMap;

    /// 8x3 raw packed-bit image: rows 0-1 all-black, row 2 black with a
    /// 2-pixel-wide white notch at columns 3-4 (mirrors the CCITT
    /// polarity tests' pattern for an easy visual cross-check). Under the
    /// default `/Decode [0 1]`, sample bit 0 -> black, bit 1 -> white.
    fn black_majority_rows() -> [u8; 3] {
        [0x00, 0x00, 0x18]
    }

    /// Build a minimal 1-bit `/DeviceGray` image XObject wrapping
    /// `black_majority_rows`, either uncompressed or FlateDecode-filtered,
    /// with an optional `/Decode` override.
    fn devicegray_1bpc_xobject(flate: bool, decode: Option<[i64; 2]>) -> Object {
        let raw: Vec<u8> = black_majority_rows().to_vec();
        let (filter, data) = if flate {
            use flate2::write::ZlibEncoder;
            use flate2::Compression;
            use std::io::Write;
            let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(&raw).expect("flate-compress test bitmap");
            (Some("FlateDecode"), encoder.finish().expect("finish flate stream"))
        } else {
            (None, raw)
        };

        let mut dict = HashMap::new();
        dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
        dict.insert("Width".to_string(), Object::Integer(8));
        dict.insert("Height".to_string(), Object::Integer(3));
        dict.insert("BitsPerComponent".to_string(), Object::Integer(1));
        dict.insert("ColorSpace".to_string(), Object::Name("DeviceGray".to_string()));
        if let Some(f) = filter {
            dict.insert("Filter".to_string(), Object::Name(f.to_string()));
        }
        if let Some([lo, hi]) = decode {
            dict.insert(
                "Decode".to_string(),
                Object::Array(vec![Object::Integer(lo), Object::Integer(hi)]),
            );
        }

        Object::Stream {
            dict,
            data: bytes::Bytes::from(data),
        }
    }

    fn white_black_counts(xobject: &Object) -> (u32, u32) {
        let img = extract_image_from_xobject(None, xobject, None, None)
            .expect("decode hand-built non-CCITT 1bpc test image");
        let luma = img
            .to_dynamic_image()
            .expect("decode non-CCITT 1bpc test image pixels")
            .into_luma8();
        let white = luma.iter().filter(|&&v| v == 0xFF).count() as u32;
        let black = luma.iter().filter(|&&v| v == 0x00).count() as u32;
        (white, black)
    }

    /// Before the fix this failed outright (the CCITT decompressor
    /// rejects raw packed bits as malformed input), not just mis-decoded.
    #[test]
    fn uncompressed_1bpc_devicegray_decodes_without_ccitt() {
        let (white, black) = white_black_counts(&devicegray_1bpc_xobject(false, None));
        assert_eq!(white + black, 24);
        assert_eq!(black, 22, "22 of 24 pixels are black per the hand-built bitmap");
        assert_eq!(white, 2, "the 2-pixel notch at row 2 cols 3-4 is white");
    }

    #[test]
    fn flate_decoded_1bpc_devicegray_decodes_without_ccitt() {
        let (white, black) = white_black_counts(&devicegray_1bpc_xobject(true, None));
        assert_eq!(white + black, 24);
        assert_eq!(black, 22);
        assert_eq!(white, 2);
    }

    /// `/Decode [1 0]` inverts polarity for the non-CCITT path exactly
    /// like it does for CCITT (ISO 32000-1 §8.9.5.2 Table 90) — the
    /// bug's fallback path always produced a fully dropped image, so
    /// there was no polarity to even get wrong before this fix.
    #[test]
    fn decode_1_0_inverts_polarity_on_non_ccitt_path() {
        let (white, black) = white_black_counts(&devicegray_1bpc_xobject(true, Some([1, 0])));
        assert_eq!(white + black, 24);
        assert_eq!(white, 22, "polarity inverted: majority is now white");
        assert_eq!(black, 2, "the notch is now the black pixels");
    }
}

#[cfg(test)]
mod tint_transform_tests {
    use super::*;
    use crate::object::Object;
    use std::collections::HashMap;

    fn doc() -> crate::document::PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        crate::document::PdfDocument::from_bytes(pdf).unwrap()
    }

    fn nums(v: &[f64]) -> Object {
        Object::Array(v.iter().map(|&x| Object::Real(x)).collect())
    }

    fn dict(entries: Vec<(&str, Object)>) -> HashMap<String, Object> {
        entries
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    }

    fn space(inks: usize, alternate: &str, function: Object) -> Object {
        let head = if inks == 1 {
            vec![
                Object::Name("Separation".into()),
                Object::Name("Spot".into()),
            ]
        } else {
            vec![
                Object::Name("DeviceN".into()),
                Object::Array((0..inks).map(|i| Object::Name(format!("Ink{i}"))).collect()),
            ]
        };
        Object::Array([head, vec![Object::Name(alternate.into()), function]].concat())
    }

    fn type0(domain: &[f64], size: &[i64], outputs: usize, table: &[u8]) -> Object {
        Object::Stream {
            dict: dict(vec![
                ("FunctionType", Object::Integer(0)),
                ("Domain", nums(domain)),
                ("Range", nums(&[0.0, 1.0].repeat(outputs))),
                ("Size", Object::Array(size.iter().map(|&s| Object::Integer(s)).collect())),
                ("BitsPerSample", Object::Integer(8)),
            ]),
            data: bytes::Bytes::copy_from_slice(table),
        }
    }

    fn eval(cs: Object, inks: &[u8]) -> Option<Vec<u8>> {
        let doc = doc();
        let tint = resolve_tint_transform(Some(&doc), &cs)?;
        tint.evaluate(inks)
    }

    /// An ICC profile held at a reference, as a document stores it: the
    /// profile's `/N` is in the stream's dictionary, and the alternate
    /// `[/ICCBased 3 0 R]` names it only by reference.
    fn doc_with_cmyk_profile() -> crate::document::PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "<< /N 4 /Length 0 >>\nstream\n\nendstream",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        crate::document::PdfDocument::from_bytes(pdf).unwrap()
    }

    /// A one-ink space whose alternate is a four-component ICC profile held
    /// at a reference: the transform puts the tint on the fourth (black)
    /// component, and each sample becomes four, the profile's count, not the
    /// three an unread profile is taken for (which painted every tint as
    /// the RGB black of its first three zeros).
    #[test]
    fn test_a_tint_transform_into_a_referenced_icc_profile_takes_the_profiles_components() {
        let doc = doc_with_cmyk_profile();
        let f = Object::Stream {
            dict: dict(vec![
                ("FunctionType", Object::Integer(4)),
                ("Domain", nums(&[0.0, 1.0])),
                ("Range", nums(&[0.0, 1.0].repeat(4))),
            ]),
            data: bytes::Bytes::from_static(b"{ 0 0 0 4 -1 roll }"),
        };
        let cs = Object::Array(vec![
            Object::Name("DeviceN".into()),
            Object::Array(vec![Object::Name("Black".into())]),
            Object::Array(vec![
                Object::Name("ICCBased".into()),
                Object::Reference(crate::object::ObjectRef::new(3, 0)),
            ]),
            f,
        ]);
        let tint = resolve_tint_transform(Some(&doc), &cs).expect("a tint transform");
        assert_eq!(tint.alternate, ColorSpace::ICCBased(4));
        assert_eq!(tint.alternate_format, PixelFormat::CMYK);
        assert_eq!(tint.evaluate(&[64]), Some(vec![0, 0, 0, 64]));
    }

    #[test]
    fn test_sampled_tint_transform() {
        let cs = space(1, "DeviceRGB", type0(&[0.0, 1.0], &[2], 3, &[255, 255, 255, 0, 0, 255]));
        assert_eq!(eval(cs.clone(), &[0]), Some(vec![255, 255, 255]));
        assert_eq!(eval(cs.clone(), &[255]), Some(vec![0, 0, 255]));
        assert_eq!(eval(cs, &[51]), Some(vec![204, 204, 255]), "interpolated at 0.2");
    }

    #[test]
    fn test_exponential_tint_transform() {
        let f = Object::Dictionary(dict(vec![
            ("FunctionType", Object::Integer(2)),
            ("Domain", nums(&[0.0, 1.0])),
            ("C0", nums(&[0.0, 0.0, 0.0, 0.0])),
            ("C1", nums(&[0.0, 1.0, 1.0, 0.0])),
            ("N", Object::Integer(1)),
        ]));
        assert_eq!(eval(space(1, "DeviceCMYK", f), &[255]), Some(vec![0, 255, 255, 0]));
    }

    #[test]
    fn test_stitching_tint_transform() {
        let piece = |c0: &[f64], c1: &[f64]| {
            Object::Dictionary(dict(vec![
                ("FunctionType", Object::Integer(2)),
                ("Domain", nums(&[0.0, 1.0])),
                ("C0", nums(c0)),
                ("C1", nums(c1)),
                ("N", Object::Integer(1)),
            ]))
        };
        let f = Object::Dictionary(dict(vec![
            ("FunctionType", Object::Integer(3)),
            ("Domain", nums(&[0.0, 1.0])),
            ("Bounds", nums(&[0.5])),
            ("Encode", nums(&[0.0, 1.0, 0.0, 1.0])),
            ("Functions", Object::Array(vec![piece(&[1.0], &[0.5]), piece(&[0.5], &[0.0])])),
        ]));
        let cs = space(1, "DeviceGray", f);
        assert_eq!(eval(cs.clone(), &[0]), Some(vec![255]));
        assert_eq!(eval(cs, &[255]), Some(vec![0]));
    }

    #[test]
    fn test_calculator_tint_transform() {
        let f = Object::Stream {
            dict: dict(vec![
                ("FunctionType", Object::Integer(4)),
                ("Domain", nums(&[0.0, 1.0])),
                ("Range", nums(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0])),
            ]),
            data: bytes::Bytes::from_static(b"{ 1 exch sub dup dup }"),
        };
        assert_eq!(eval(space(1, "DeviceRGB", f), &[255]), Some(vec![0, 0, 0]));
    }

    /// A sampled transform of three inks: 2×2×2 corners, the first output
    /// the first ink, the second the third ink.
    #[test]
    fn test_three_ink_sampled_tint_transform() {
        let mut table = Vec::new();
        for c in 0..8u8 {
            let (a, _b, c3) = (c & 1, (c >> 1) & 1, (c >> 2) & 1);
            table.extend_from_slice(&[a * 255, c3 * 255]);
        }
        let f = type0(&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0], &[2, 2, 2], 2, &table);
        let doc = doc();
        // Two outputs for an RGB alternate is malformed: the transform is not
        // applied, and nothing is invented.
        assert!(resolve_tint_transform(Some(&doc), &space(3, "DeviceRGB", f.clone())).is_none());
        let prepared = crate::functions::pdf_function::prepare_function(&f, &doc);
        let values = crate::functions::pdf_function::eval_pdf_function(
            &f,
            &doc,
            &[1.0, 0.0, 1.0],
            &prepared,
        );
        assert_eq!(values, Some(vec![1.0, 1.0]));
    }

    /// An exponential transform carries no /Range, and its outputs are as
    /// many as its /C0 has: four, into an RGB alternate of three. Cut to
    /// three, the CMYK values would be painted as RGB; nothing is painted.
    #[test]
    fn test_a_transform_without_a_range_giving_more_values_than_its_space_takes_is_not_cut_short() {
        let f = Object::Dictionary(dict(vec![
            ("FunctionType", Object::Integer(2)),
            ("Domain", nums(&[0.0, 1.0])),
            ("C0", nums(&[0.0, 0.0, 0.0, 0.0])),
            ("C1", nums(&[0.0, 0.0, 0.0, 1.0])),
            ("N", Object::Integer(1)),
        ]));
        assert_eq!(eval(space(1, "DeviceRGB", f), &[128]), None);
    }

    /// A transform whose /Domain does not give one input per ink is
    /// malformed, and the image is left as it is.
    #[test]
    fn test_domain_that_does_not_match_the_inks_is_refused() {
        let cs = space(2, "DeviceRGB", type0(&[0.0, 1.0], &[2], 3, &[0; 6]));
        let doc = doc();
        assert!(resolve_tint_transform(Some(&doc), &cs).is_none());
    }
}

#[cfg(test)]
mod cal_rgb_image_tests {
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
}

#[cfg(test)]
mod indexed_tint_tests {
    use super::*;
    use crate::object::Object;

    /// A one-page document with nothing on it, for evaluating functions.
    fn doc() -> crate::document::PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        crate::document::PdfDocument::from_bytes(pdf).unwrap()
    }

    /// §8.6.6.3-4: a palette over a Separation base holds one tint byte per
    /// entry, and the tint transform turns it into the alternate colour.
    #[test]
    fn indexed_separation_palette_is_tint_transformed() {
        let doc = doc();
        let reals = |v: &[f64]| Object::Array(v.iter().map(|&x| Object::Real(x)).collect());
        let function = Object::Dictionary(std::collections::HashMap::from([
            ("FunctionType".to_string(), Object::Integer(2)),
            ("Domain".to_string(), reals(&[0.0, 1.0])),
            ("C0".to_string(), reals(&[1.0, 1.0, 1.0])),
            ("C1".to_string(), reals(&[1.0, 0.0, 0.0])),
            ("N".to_string(), Object::Integer(1)),
        ]));
        let cs = Object::Array(vec![
            Object::Name("Indexed".into()),
            Object::Array(vec![
                Object::Name("Separation".into()),
                Object::Name("Spot".into()),
                Object::Name("DeviceRGB".into()),
                function,
            ]),
            Object::Integer(1),
            Object::String(vec![0x00, 0xFF]),
        ]);
        let r = resolve_indexed_palette(Some(&doc), &cs).unwrap().unwrap();
        assert_eq!(r.base_fmt, PixelFormat::RGB);
        assert_eq!(r.palette, vec![255, 255, 255, 255, 0, 0]);
    }
}

#[cfg(test)]
mod dct_color_transform_tests {
    use super::*;

    fn jpeg(pixel: &[u8], color: jpeg_encoder::ColorType) -> Vec<u8> {
        let pixels: Vec<u8> = pixel
            .iter()
            .copied()
            .cycle()
            .take(8 * 8 * pixel.len())
            .collect();
        let mut out = Vec::new();
        jpeg_encoder::Encoder::new(&mut out, 100)
            .encode(&pixels, 8, 8, color)
            .expect("encode");
        out
    }

    #[test]
    fn test_zero_decodes_three_components_unconverted() {
        let stream = jpeg(&[200, 40, 90], jpeg_encoder::ColorType::Ycbcr);
        let DctSamples::Rgb(pixels) = apply_dct_color_transform(stream, Some(0), (8, 8)) else {
            panic!("expected unconverted samples");
        };
        assert!(pixels[..3]
            .iter()
            .zip([200u8, 40, 90])
            .all(|(a, b)| a.abs_diff(b) < 3));
    }

    #[test]
    fn test_default_and_one_leave_three_components_to_the_decoder() {
        for ct in [None, Some(1)] {
            let stream = jpeg(&[200, 40, 90], jpeg_encoder::ColorType::Ycbcr);
            assert!(matches!(apply_dct_color_transform(stream, ct, (8, 8)), DctSamples::Jpeg(_)));
        }
    }

    #[test]
    fn test_one_marks_four_components_as_ycck() {
        let mut stream = jpeg(&[255, 0, 0, 0], jpeg_encoder::ColorType::Cmyk);
        let app14 = stream
            .windows(2)
            .position(|w| w == [0xFF, 0xEE])
            .expect("marker");
        let len = u16::from_be_bytes([stream[app14 + 2], stream[app14 + 3]]) as usize;
        stream.drain(app14..app14 + 2 + len);
        let DctSamples::Jpeg(marked) = apply_dct_color_transform(stream, Some(1), (8, 8)) else {
            panic!("expected a JPEG");
        };
        assert_eq!(scan_app14_color_transform(&marked), Some(2));
    }

    #[test]
    fn test_an_existing_marker_wins() {
        let stream = jpeg(&[255, 0, 0, 0], jpeg_encoder::ColorType::Cmyk);
        let DctSamples::Jpeg(out) = apply_dct_color_transform(stream.clone(), Some(1), (8, 8))
        else {
            panic!("expected a JPEG");
        };
        assert_eq!(out, stream);
    }
}

#[cfg(test)]
mod process_ink_fallback_tests {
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
}

#[cfg(all(test, any(feature = "icc-qcms", feature = "icc-lcms2")))]
mod icc_sample_tests {
    use super::*;

    /// A v2 RGB → Lab LUT8 profile sending every input to Lab(50, 0, 0).
    fn constant_grey_rgb_profile() -> Vec<u8> {
        let mut lut = 0x6d66_7431u32.to_be_bytes().to_vec(); // 'mft1'
        lut.extend_from_slice(&[0, 0, 0, 0, 3, 3, 2, 0]);
        for v in [0x0001_0000i32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x0001_0000] {
            lut.extend_from_slice(&(v as u32).to_be_bytes());
        }
        let identity: Vec<u8> = (0..=255u8).collect();
        for _ in 0..3 {
            lut.extend_from_slice(&identity);
        }
        for _ in 0..8 {
            lut.extend_from_slice(&[128, 128, 128]);
        }
        for _ in 0..3 {
            lut.extend_from_slice(&identity);
        }
        let mut profile = vec![0u8; 128];
        profile[0..4].copy_from_slice(&(144 + lut.len() as u32).to_be_bytes());
        profile[8..12].copy_from_slice(&0x0240_0000u32.to_be_bytes());
        profile[12..16].copy_from_slice(b"prtr");
        profile[16..20].copy_from_slice(b"RGB ");
        profile[20..24].copy_from_slice(b"Lab ");
        profile[36..40].copy_from_slice(b"acsp");
        profile[68..72].copy_from_slice(&0x0000_F6D6u32.to_be_bytes());
        profile[72..76].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        profile[76..80].copy_from_slice(&0x0000_D32Du32.to_be_bytes());
        profile.extend_from_slice(&1u32.to_be_bytes());
        profile.extend_from_slice(b"A2B0");
        profile.extend_from_slice(&144u32.to_be_bytes());
        profile.extend_from_slice(&(lut.len() as u32).to_be_bytes());
        profile.extend_from_slice(&lut);
        profile
    }

    fn red(profiled: bool) -> PdfImage {
        let mut img = PdfImage::new(
            2,
            1,
            ColorSpace::ICCBased(3),
            8,
            ImageData::Raw {
                pixels: vec![255, 0, 0, 255, 0, 0],
                format: PixelFormat::RGB,
            },
        );
        if profiled {
            let profile =
                crate::color::IccProfile::parse(constant_grey_rgb_profile(), 3).expect("profile");
            img.set_icc_profile(std::sync::Arc::new(profile));
        }
        img
    }

    fn first_pixel(img: &image::DynamicImage) -> [u8; 3] {
        img.to_rgb8().get_pixel(0, 0).0
    }

    #[test]
    fn test_raw_rgb_samples_are_read_through_their_profile() {
        let px = first_pixel(&red(true).to_dynamic_image().unwrap());
        let spread = px.iter().max().unwrap() - px.iter().min().unwrap();
        assert!(spread <= 6 && (90..=160).contains(&px[0]), "{px:?}");
    }

    #[test]
    fn test_decoded_rgb_samples_are_read_through_their_profile() {
        let decoded = image::DynamicImage::ImageRgb8(
            image::RgbImage::from_raw(2, 1, vec![255, 0, 0, 255, 0, 0]).unwrap(),
        );
        let px = first_pixel(&red(true).icc_samples_to_srgb(decoded));
        let spread = px.iter().max().unwrap() - px.iter().min().unwrap();
        assert!(spread <= 6 && (90..=160).contains(&px[0]), "{px:?}");
    }

    /// A sample stream cut short mid-pixel is an error, not a panic in the
    /// CMM, which accepts only whole pixels.
    #[test]
    fn test_a_partial_pixel_is_an_error_not_a_panic() {
        let mut img = red(true);
        img.data = ImageData::Raw {
            pixels: vec![255, 0, 0, 255],
            format: PixelFormat::RGB,
        };
        assert!(img.to_dynamic_image().is_err());
        let transform = red(true).build_icc_transform().unwrap();
        assert_eq!(transform.convert_rgb_buffer(&[255, 0, 0, 255]).len(), 3);
    }

    #[test]
    fn test_samples_without_a_profile_are_unchanged() {
        assert_eq!(first_pixel(&red(false).to_dynamic_image().unwrap()), [255, 0, 0]);
    }
}

#[cfg(test)]
mod matte_tests {
    use super::*;
    use crate::object::Object;
    use std::collections::HashMap;

    fn doc() -> crate::document::PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        crate::document::PdfDocument::from_bytes(pdf).unwrap()
    }

    fn nums(v: &[f64]) -> Object {
        Object::Array(v.iter().map(|&x| Object::Real(x)).collect())
    }

    /// A 1 x 1 image in `[/Separation /Spot /DeviceRGB f]`, tint 0 white and
    /// tint 1 red, holding the one tint sample given.
    fn separation_image(tint: u8) -> Object {
        let mut f = HashMap::new();
        f.insert("FunctionType".to_string(), Object::Integer(2));
        f.insert("Domain".to_string(), nums(&[0.0, 1.0]));
        f.insert("C0".to_string(), nums(&[1.0, 1.0, 1.0]));
        f.insert("C1".to_string(), nums(&[1.0, 0.0, 0.0]));
        f.insert("N".to_string(), Object::Integer(1));
        let space = Object::Array(vec![
            Object::Name("Separation".into()),
            Object::Name("Spot".into()),
            Object::Name("DeviceRGB".into()),
            Object::Dictionary(f),
        ]);
        let mut d = HashMap::new();
        d.insert("Type".to_string(), Object::Name("XObject".into()));
        d.insert("Subtype".to_string(), Object::Name("Image".into()));
        d.insert("Width".to_string(), Object::Integer(1));
        d.insert("Height".to_string(), Object::Integer(1));
        d.insert("BitsPerComponent".to_string(), Object::Integer(8));
        d.insert("ColorSpace".to_string(), space);
        Object::Stream {
            dict: d,
            data: bytes::Bytes::copy_from_slice(&[tint]),
        }
    }

    #[test]
    fn test_unblend_matte_samples_works_on_each_component_of_the_image_space() {
        // One ink at α 128/255 pre-blended over full ink: stored 127 is tint 0.
        let mut tint = [127u8];
        assert!(unblend_matte_samples(&mut tint, 1, &[128], &[1.0]));
        assert_eq!(tint[0], 0);
        // Four CMYK components over a black-ink matte, α 0.5: C 0.2 stored as
        // 0.1, K 0.5 stored as 0.75.
        let mut cmyk = [26u8, 0, 0, 191];
        assert!(unblend_matte_samples(&mut cmyk, 4, &[128], &[0.0, 0.0, 0.0, 1.0]));
        assert!(cmyk[0].abs_diff(51) <= 1, "{cmyk:?}");
        assert!(cmyk[3].abs_diff(128) <= 1, "{cmyk:?}");
        // A pixel the mask hides entirely is left alone.
        let mut hidden = [200u8];
        assert!(unblend_matte_samples(&mut hidden, 1, &[0], &[1.0]));
        assert_eq!(hidden[0], 200);
        // A matte of another component count is refused, the samples untouched.
        let mut rgb = [10u8, 20, 30];
        assert!(!unblend_matte_samples(&mut rgb, 3, &[128], &[1.0]));
        assert_eq!(rgb, [10, 20, 30]);
    }

    #[test]
    fn test_a_separation_image_is_unblended_before_its_tint_transform() {
        let doc = doc();
        let image = separation_image(127);
        let mask = [128u8];
        let mut unblend = MatteUnblend {
            mask: &mask,
            mask_size: (1, 1),
            matte: &[1.0],
            applied: false,
        };
        let img =
            extract_image_unblending_matte(Some(&doc), &image, None, None, None, &mut unblend)
                .unwrap();
        assert!(unblend.applied);
        let rgb = img.to_dynamic_image().unwrap().to_rgb8();
        let px = rgb.get_pixel(0, 0).0;
        // Tint 0 is white; un-blending the converted RGB instead gives pink.
        assert!(px.iter().all(|&c| c >= 250), "got {px:?}, expected white");
    }

    #[test]
    fn test_a_matte_is_undone_only_on_decoded_one_byte_samples() {
        // Unpacked: /Decode folded in.
        assert!(samples_are_decoded_bytes(false, true, false, true));
        // 8-bit with the default /Decode, never unpacked.
        assert!(samples_are_decoded_bytes(false, false, true, false));
        // 8-bit whose non-default /Decode the unpack refused: raw values.
        assert!(!samples_are_decoded_bytes(false, false, true, true));
        // Sub-byte samples left packed, and a buffer kept raw.
        assert!(!samples_are_decoded_bytes(false, false, false, false));
        assert!(!samples_are_decoded_bytes(true, true, true, false));
    }

    #[test]
    fn test_a_mask_of_another_size_leaves_the_matte_to_the_caller() {
        let doc = doc();
        let image = separation_image(127);
        let mask = [128u8, 128];
        let mut unblend = MatteUnblend {
            mask: &mask,
            mask_size: (2, 1),
            matte: &[1.0],
            applied: false,
        };
        extract_image_unblending_matte(Some(&doc), &image, None, None, None, &mut unblend).unwrap();
        assert!(!unblend.applied);
    }
}

#[cfg(test)]
mod jpeg_frame_ceiling_tests {
    use super::jpeg_frame_within_ceiling;

    /// A tiny CMYK JPEG whose frame header (SOF0) is rewritten to `w` x `h`.
    fn cmyk_jpeg_declaring(w: u16, h: u16) -> Vec<u8> {
        let mut out = Vec::new();
        jpeg_encoder::Encoder::new(&mut out, 90)
            .encode(&[255u8, 0, 0, 0], 1, 1, jpeg_encoder::ColorType::Cmyk)
            .expect("encode cmyk jpeg");
        let sof = out
            .windows(2)
            .position(|p| p == [0xFF, 0xC0])
            .expect("baseline SOF0");
        // marker (2), length (2), precision (1), height (2), width (2)
        out[sof + 5..sof + 7].copy_from_slice(&h.to_be_bytes());
        out[sof + 7..sof + 9].copy_from_slice(&w.to_be_bytes());
        out
    }

    /// A real print-production scan is not refused: an A3 page at 600 dpi in CMYK is
    /// 7016 x 9921 x 4 = 278 MB, over the 256 MiB a raw sample stream may declare but
    /// a frame a decoder handles. Only a frame beyond any scan is refused.
    #[test]
    fn test_a_large_cmyk_scan_is_within_the_frame_ceiling_and_a_bomb_is_not() {
        // A scan that size is megabytes of compressed data, not a few hundred bytes.
        let mut scan = cmyk_jpeg_declaring(7016, 9921);
        scan.extend(std::iter::repeat_n(0u8, 2 * 1024 * 1024));
        assert!(jpeg_frame_within_ceiling(&scan));
        assert!(!jpeg_frame_within_ceiling(&cmyk_jpeg_declaring(65535, 65535)));
    }

    /// Past the raw-sample ceiling a frame must be backed by a compressed stream of
    /// plausible size (a block takes at least a few bits, so even a blank page is
    /// roughly 128:1): a few hundred bytes declaring 278 MB are a header, not a scan,
    /// and the decoder would allocate its planes for them before reading further.
    #[test]
    fn test_a_frame_over_the_sample_ceiling_needs_a_stream_in_proportion() {
        assert!(!jpeg_frame_within_ceiling(&cmyk_jpeg_declaring(7016, 9921)));
        // Under the raw-sample ceiling the stream's size is not asked about.
        assert!(jpeg_frame_within_ceiling(&cmyk_jpeg_declaring(4000, 4000)));
    }
}

#[cfg(test)]
mod stored_image_metadata_tests {
    use super::{image_dictionary_flags, parse_filter_chain, PdfFilter};
    use crate::object::Object;
    use std::collections::HashMap;

    fn dict(entries: &[(&str, Object)]) -> HashMap<String, Object> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    fn name(n: &str) -> Object {
        Object::Name(n.to_string())
    }

    #[test]
    fn test_only_the_four_image_codecs_are_codecs() {
        for f in [
            PdfFilter::DCTDecode,
            PdfFilter::JPXDecode,
            PdfFilter::JBIG2Decode,
            PdfFilter::CCITTFaxDecode,
        ] {
            assert!(f.is_image_codec(), "{f:?}");
        }
        for f in [
            PdfFilter::FlateDecode,
            PdfFilter::LZWDecode,
            PdfFilter::ASCII85Decode,
            PdfFilter::ASCIIHexDecode,
            PdfFilter::RunLengthDecode,
            PdfFilter::Crypt,
            PdfFilter::Other("X".into()),
        ] {
            assert!(!f.is_image_codec(), "{f:?}");
        }
    }

    #[test]
    fn test_a_leading_crypt_filter_is_left_out_of_the_chain() {
        let d = dict(&[(
            "Filter",
            Object::Array(vec![name("Crypt"), name("FlateDecode"), name("DCTDecode")]),
        )]);
        assert_eq!(
            parse_filter_chain(&d, None),
            vec![PdfFilter::FlateDecode, PdfFilter::DCTDecode]
        );
        let single = dict(&[("Filter", name("DCTDecode"))]);
        assert_eq!(parse_filter_chain(&single, None), vec![PdfFilter::DCTDecode]);
        assert!(parse_filter_chain(&dict(&[]), None).is_empty());
    }

    #[test]
    fn test_decode_and_mask_entries_are_read_from_the_dictionary() {
        let d = dict(&[
            ("Decode", Object::Array(vec![Object::Integer(1), Object::Real(0.0)])),
            ("SMask", Object::Reference(crate::object::ObjectRef::new(9, 0))),
            ("ImageMask", Object::Boolean(true)),
        ]);
        let (decode, has_smask, has_mask, image_mask) = image_dictionary_flags(&d, None);
        assert_eq!(decode, Some(vec![1.0, 0.0]));
        assert!(has_smask && !has_mask && image_mask);

        let null_smask = dict(&[("SMask", Object::Null), ("Mask", Object::Array(vec![]))]);
        let (decode, has_smask, has_mask, image_mask) = image_dictionary_flags(&null_smask, None);
        assert_eq!(decode, None);
        assert!(!has_smask && has_mask && !image_mask);
    }
}
