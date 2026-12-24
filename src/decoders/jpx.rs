//! JPEG 2000 (`/JPXDecode`) image decoding via hayro-jpeg2000.
//!
//! ISO 32000-1 §7.4.9: a `/JPXDecode` stream is a JPEG 2000 codestream — either a
//! raw J2K codestream or a JP2-boxed file. hayro-jpeg2000 handles both. This decodes
//! the codestream to interleaved 8-bit-per-component samples; the caller maps the
//! component count to a colour space and applies `/Decode`, `/SMask`, etc.
//!
//! Feature-gated (`jpeg2000`): when the feature is off the call site returns the
//! existing `UnsupportedFilter` error rather than panicking.

#[cfg(feature = "jpeg2000")]
use crate::error::Error;
use crate::error::Result;

/// Pass-through filter for `/JPXDecode`.
///
/// Like `DCTDecode`/`JBIG2Decode`, the JPEG 2000 codestream is not decompressed
/// by the generic filter pipeline — it is handed to the image extractor, which
/// decodes it with hayro-jpeg2000 (`decode_jpx`). So this decoder returns its input
/// unchanged. It is always available (even without the `jpeg2000` feature) so the
/// pipeline can surface the codestream; the extractor's feature-gated path then
/// either decodes it or returns a typed `UnsupportedFilter` error.
pub struct JpxDecoder;

impl super::StreamDecoder for JpxDecoder {
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>> {
        Ok(input.to_vec())
    }

    fn name(&self) -> &str {
        "JPXDecode"
    }
}

/// A decoded JPEG 2000 image: interleaved 8-bit samples plus component count.
#[cfg(feature = "jpeg2000")]
pub struct JpxImage {
    /// `width * height * num_components` bytes, component-interleaved (row-major).
    pub samples: Vec<u8>,
    pub num_components: u8,
    /// How many of the components are colour, by the codestream's own colour
    /// space (its JP2 colour box, or the component count of a raw
    /// codestream); the rest are opacity. Used when the image dictionary
    /// declares no `/ColorSpace` (Table 89).
    pub colour_channels: u8,
    /// Dimensions of the samples actually decoded. When `decode_jpx_at` was
    /// given a target resolution these may be smaller than the `/Width` and
    /// `/Height` of the image dictionary, so callers must take the geometry
    /// from here rather than from the dictionary.
    pub width: u32,
    pub height: u32,
}

/// Decode a JP2/J2K codestream to interleaved 8-bit-per-component samples.
///
/// hayro-jpeg2000 yields one f32 plane per component (normalized to the component's
/// bit depth); `DecodedImage::data_u8()` interleaves these to 8-bit samples.
/// Components are assumed to share the image dimensions (no chroma subsampling) —
/// the common case for PDF image XObjects; a subsampled component is rejected with a
/// typed error rather than producing misaligned output.
#[cfg(feature = "jpeg2000")]
/// Decode a JP2/J2K codestream, optionally at no more than `target` resolution.
///
/// JPEG 2000 is inherently multi-resolution: the codestream stores successive
/// resolution levels, so a smaller image can be produced by decoding fewer of
/// them rather than by decoding everything and shrinking afterwards. When the
/// caller knows the image will be drawn smaller than its stored size — which
/// on a page it usually is — this avoids materialising the full-resolution
/// samples at all.
///
/// That difference is not marginal. One page in the wild carries a
/// 12608 x 16806 JPX image; decoding it at full resolution peaks at 11.3 GB,
/// which no browser tab or phone will survive, for a picture that is painted
/// into a fraction of that.
///
/// `target` is a hint: the decoder picks the smallest resolution level that
/// still covers it, so the result is never smaller than requested and may be
/// larger.
pub fn decode_jpx_at(bytes: &[u8], target: Option<(u32, u32)>) -> Result<JpxImage> {
    decode_jpx_with(bytes, target, true)
}

/// Decode a JP2/J2K codestream to its palette *indices*, one byte per pixel.
///
/// For an image whose dictionary declares an `/Indexed` colour space, the
/// codestream's single component is an index into the dictionary's lookup
/// table, and §7.4.9 (`docs/spec/pdf.md`:3143) has the dictionary win: "If
/// present, it shall determine how the image samples are interpreted, and
/// the colour space specifications in the JPEG2000 data shall be ignored". A JP2 file may carry a palette box of its own for
/// the same indices; resolving through it yields three colour components
/// where the dictionary expects one, and the first of them — the red
/// channel — then stands in for the whole pixel. That is how a page whose
/// palette is four shades of blue came out `R = G = B`.
///
/// The samples are the raw index values, not rescaled to 8 bits, so they can
/// be looked up in the dictionary's table directly. Indices wider than a byte
/// are refused: an `/Indexed` table is indexed by 0..`hival` and "`hival`
/// shall be no greater than 255" (§8.6.6.3, pdf.md:10992), so a component
/// deeper than 8 bits cannot be one.
#[cfg(feature = "jpeg2000")]
pub fn decode_jpx_indices_at(bytes: &[u8], target: Option<(u32, u32)>) -> Result<JpxImage> {
    decode_jpx_with(bytes, target, false)
}

#[cfg(feature = "jpeg2000")]
fn decode_jpx_with(
    bytes: &[u8],
    target: Option<(u32, u32)>,
    resolve_palette_indices: bool,
) -> Result<JpxImage> {
    use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};

    let settings = DecodeSettings {
        target_resolution: target,
        resolve_palette_indices,
        ..DecodeSettings::default()
    };

    // The decoder holds one tile's coefficients at full resolution, as `f32`,
    // for every component, whatever resolution level it is asked for, so a
    // single-tile image as large as the SIZ marker allows (60,000 on a side)
    // asks for tens of gigabytes before a lower level can help. The tile is
    // budgeted from the header, the only place its size is visible.
    check_tile_budget(bytes)?;

    let open = |settings: &DecodeSettings| {
        Image::new(bytes, settings).map_err(|e| {
            Error::UnsupportedFilter(format!("JPXDecode: JPEG 2000 decode failed: {e:?}"))
        })
    };
    let mut image = open(&settings)?;

    // The decoder allocates its sample planes from the SIZ marker's size before
    // a sample is read, so the budget is asked here, not after `decode`. Over
    // it, a lower resolution level is decoded instead — the codestream carries
    // those levels, so this is the image at a coarser scale, reported at its
    // real size — and only a stream with too few levels to fit is refused.
    let channels = |image: &Image| {
        usize::from(image.color_space().num_channels()) + usize::from(image.has_alpha())
    };
    if crate::limits::sample_buffer_len(image.width(), image.height(), channels(&image), "JPX")
        .is_err()
    {
        let (full_w, full_h) = (image.width(), image.height());
        let mut factor = 2u32;
        while factor < 1 << 16
            && crate::limits::sample_buffer_len(
                full_w.div_ceil(factor),
                full_h.div_ceil(factor),
                channels(&image),
                "JPX",
            )
            .is_err()
        {
            factor *= 2;
        }
        let reduced = DecodeSettings {
            target_resolution: Some((
                full_w.div_ceil(factor).max(1),
                full_h.div_ceil(factor).max(1),
            )),
            ..settings
        };
        image = open(&reduced)?;
        crate::limits::sample_buffer_len(image.width(), image.height(), channels(&image), "JPX")?;
        log::warn!(
            "JPXDecode: a {full_w}x{full_h} image is over the decode limit; \
             decoded at the {}x{} resolution level",
            image.width(),
            image.height()
        );
    }

    let width = image.width();
    let height = image.height();
    let npix = width as usize * height as usize;

    // A raw codestream carries no colour specification and no channel
    // definition, so nothing marks a component as opacity: one or two
    // components are grey (the second dropped as the decoder's alpha), three
    // RGB, four CMYK. A JP2 file says, through its boxes.
    let raw_codestream = bytes.starts_with(&[0xFF, 0x4F, 0xFF, 0x51]);
    let colour_channels = if raw_codestream {
        match image.color_space().num_channels() + u8::from(image.has_alpha()) {
            0..=2 => 1,
            n => n.min(4),
        }
    } else {
        image.color_space().num_channels()
    };
    let mut ctx = DecoderContext::default();
    let decoded = image.decode(&mut ctx).map_err(|e| {
        Error::UnsupportedFilter(format!("JPXDecode: JPEG 2000 decode failed: {e:?}"))
    })?;

    let comps = decoded.components();
    if comps.is_empty() {
        return Err(Error::UnsupportedFilter(
            "JPXDecode: JPEG 2000 image has no components".to_string(),
        ));
    }
    let num_components = comps.len();

    // Palette indices are wanted as they are: the decoder's own interleave
    // would rescale a 4-bit index to the 8-bit range (0..15 → 0..255), and a
    // lookup table cannot be read with that.
    if !resolve_palette_indices {
        let comp = &comps[0];
        if comp.bit_depth() > 8 {
            return Err(Error::UnsupportedFilter(format!(
                "JPXDecode: a {}-bit component cannot index a colour table",
                comp.bit_depth()
            )));
        }
        let s = comp.samples();
        if s.len() != npix {
            return Err(Error::UnsupportedFilter(format!(
                "JPXDecode: index component holds {} samples for a {width}x{height} image",
                s.len()
            )));
        }
        let samples = s
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        return Ok(JpxImage {
            samples,
            num_components: 1,
            colour_channels: 1,
            width,
            height,
        });
    }

    // Fast path: every component is full-resolution (the common case) → use the
    // decoder's own interleave.
    if comps.iter().all(|c| c.samples().len() == npix) {
        return Ok(JpxImage {
            samples: decoded.data_u8().map_err(|e| {
                Error::UnsupportedFilter(format!("JPXDecode: JPEG 2000 decode failed: {e:?}"))
            })?,
            num_components: num_components as u8,
            colour_channels,
            width,
            height,
        });
    }

    // Chroma-subsampled path (WS1.7). hayro-jpeg2000 0.4 does not expose
    // per-component dimensions, so only the unambiguous 2×2 (4:2:0) case is
    // recovered: a component with ⌈w/2⌉·⌈h/2⌉ samples is nearest-upsampled to
    // full resolution; any other ratio (or non-8-bit depth, where the f32→u8
    // scaling would differ) stays unsupported rather than guessing. Components
    // are then interleaved manually since `data_u8` assumes equal plane sizes.
    let (w, h) = (width as usize, height as usize);
    let (sw, sh) = (width.div_ceil(2) as usize, height.div_ceil(2) as usize);
    let mut planes: Vec<Vec<u8>> = Vec::with_capacity(num_components);
    for (ci, comp) in comps.iter().enumerate() {
        if comp.bit_depth() != 8 {
            return Err(Error::UnsupportedFilter(format!(
                "JPXDecode: subsampled component {ci} with {}-bit depth not supported",
                comp.bit_depth()
            )));
        }
        let s = comp.samples();
        let plane = if s.len() == npix {
            s.iter()
                .map(|&v| v.round().clamp(0.0, 255.0) as u8)
                .collect()
        } else if s.len() == sw * sh {
            upsample_nearest_u8(s, sw, sh, w, h)
        } else {
            return Err(Error::UnsupportedFilter(format!(
                "JPXDecode: subsampled component {ci} ({} samples) — only 2×2 (4:2:0) \
                 subsampling of a {width}×{height} image is supported",
                s.len()
            )));
        };
        planes.push(plane);
    }

    let mut samples = vec![0u8; npix * num_components];
    for (ci, plane) in planes.iter().enumerate() {
        for (i, &px) in plane.iter().enumerate() {
            samples[i * num_components + ci] = px;
        }
    }
    Ok(JpxImage {
        samples,
        width,
        height,
        num_components: num_components as u8,
        colour_channels,
    })
}

/// Coefficients one tile may hold across its components: 2^30, 4 GiB as `f32`.
///
/// Far above the image sample budget, because it is a working buffer the
/// decoder needs whatever resolution level is asked for, and real files have
/// single tiles that large: a scanned page of 12,608 × 16,806 RGB in one tile
/// is 635 million coefficients, and renders. The bound is for the header that
/// declares 60,000 × 60,000 × 3 — 10.8 billion, 43 GB — which aborts.
#[cfg(feature = "jpeg2000")]
const MAX_TILE_COEFFICIENTS: u64 = 1 << 30;

/// Coefficients a tile may declare per byte of its codestream. The decoder's
/// work follows the declared size, not the data, so a header declaring a
/// billion coefficients over a few hundred bytes cost minutes. No image
/// compresses past this; one declaring more is not the image it claims to be.
#[cfg(feature = "jpeg2000")]
const MAX_COEFFICIENTS_PER_BYTE: u64 = 1 << 16;

/// Refuse a codestream whose largest tile is over [`MAX_TILE_COEFFICIENTS`],
/// or over [`MAX_COEFFICIENTS_PER_BYTE`] for the codestream's length.
#[cfg(feature = "jpeg2000")]
fn check_tile_budget(bytes: &[u8]) -> Result<()> {
    // Every tile has a tile-part of its own (ISO/IEC 15444-1 A.4.2: a start
    // of tile marker segment of 12 bytes, then the start of data marker), so a
    // codestream cannot hold more tiles than it has bytes. A header declaring
    // a million tiles over a few dozen bytes is not an image, and the
    // decoder's work follows the tile count.
    if let Some(tiles) = declared_tile_count(bytes) {
        if tiles > bytes.len() as u64 {
            return Err(Error::Image(format!(
                "JPXDecode: {tiles} tiles declared in a {}-byte codestream; it is not decoded",
                bytes.len()
            )));
        }
    }
    let per_bytes = (bytes.len() as u64).saturating_mul(MAX_COEFFICIENTS_PER_BYTE);
    match largest_tile_coefficients(bytes) {
        Some(n) if n > MAX_TILE_COEFFICIENTS => Err(Error::Image(format!(
            "JPXDecode: a tile of {n} coefficients is over the decode limit"
        ))),
        Some(n) if n > per_bytes => Err(Error::Image(format!(
            "JPXDecode: a tile of {n} coefficients in a {}-byte codestream is more than any \
             image compresses to; it is not decoded",
            bytes.len()
        ))),
        _ => Ok(()),
    }
}

/// The number of tiles the SIZ marker declares (ISO/IEC 15444-1 B.3), or
/// `None` when no SIZ is found.
#[cfg(feature = "jpeg2000")]
fn declared_tile_count(bytes: &[u8]) -> Option<u64> {
    let at = bytes
        .windows(4)
        .position(|w| w == [0xFF, 0x4F, 0xFF, 0x51])?
        + 4;
    let siz = bytes.get(at..at + 40)?;
    let u32_at =
        |o: usize| u64::from(u32::from_be_bytes([siz[o], siz[o + 1], siz[o + 2], siz[o + 3]]));
    let (xsiz, ysiz) = (u32_at(4), u32_at(8));
    let (xtsiz, ytsiz, xtosiz, ytosiz) = (u32_at(20), u32_at(24), u32_at(28), u32_at(32));
    if xtsiz == 0 || ytsiz == 0 {
        return None;
    }
    let across = xsiz.saturating_sub(xtosiz).div_ceil(xtsiz);
    let down = ysiz.saturating_sub(ytosiz).div_ceil(ytsiz);
    Some(across.saturating_mul(down))
}

/// The number of coefficients the largest tile holds across its components,
/// read from the SIZ marker (ISO/IEC 15444-1 A.5.1), which immediately follows
/// the start-of-codestream marker, or `None` when no SIZ is found.
#[cfg(feature = "jpeg2000")]
fn largest_tile_coefficients(bytes: &[u8]) -> Option<u64> {
    let at = bytes
        .windows(4)
        .position(|w| w == [0xFF, 0x4F, 0xFF, 0x51])?
        + 4;
    let siz = bytes.get(at..at + 40)?;
    let u32_at =
        |o: usize| u64::from(u32::from_be_bytes([siz[o], siz[o + 1], siz[o + 2], siz[o + 3]]));
    // Lsiz(2) Rsiz(2) Xsiz Ysiz XOsiz YOsiz XTsiz YTsiz XTOsiz YTOsiz Csiz(2)
    let (xsiz, ysiz, xosiz, yosiz) = (u32_at(4), u32_at(8), u32_at(12), u32_at(16));
    let (xtsiz, ytsiz, xtosiz, ytosiz) = (u32_at(20), u32_at(24), u32_at(28), u32_at(32));
    let csiz = u64::from(u16::from_be_bytes([siz[36], siz[37]]));
    let tile_w = xtsiz.min(xsiz.saturating_sub(xosiz.max(xtosiz)));
    let tile_h = ytsiz.min(ysiz.saturating_sub(yosiz.max(ytosiz)));
    Some(tile_w.saturating_mul(tile_h).saturating_mul(csiz))
}

/// Nearest-neighbour upsample of an `sw×sh` f32 sample plane to `fw×fh` u8.
#[cfg(feature = "jpeg2000")]
fn upsample_nearest_u8(sub: &[f32], sw: usize, sh: usize, fw: usize, fh: usize) -> Vec<u8> {
    let mut out = vec![0u8; fw * fh];
    for y in 0..fh {
        let sy = (y * sh / fh).min(sh.saturating_sub(1));
        for x in 0..fw {
            let sx = (x * sw / fw).min(sw.saturating_sub(1));
            out[y * fw + x] = sub[sy * sw + sx].round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(all(test, feature = "jpeg2000"))]
mod tests {
    use super::{decode_jpx_at, upsample_nearest_u8};

    /// Grayscale JP2 codestream from the minimal repro (816x1056 DeviceGray).
    const SAMPLE_JP2: &[u8] = include_bytes!("../../tests/fixtures/jpx/sample_gray.jp2");

    /// A raw codestream has no channel definition, so four components are
    /// CMYK, all colour; none is taken for opacity.
    #[test]
    fn test_raw_four_component_codestream_is_all_colour() {
        // 1x1 CMYK (255, 0, 0, 0), lossless, written by Pillow (OpenJPEG).
        let cmyk: &[u8] = &[
            0xFF, 0x4F, 0xFF, 0x51, 0x00, 0x32, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04,
            0x07, 0x01, 0x01, 0x07, 0x01, 0x01, 0x07, 0x01, 0x01, 0x07, 0x01, 0x01, 0xFF, 0x52,
            0x00, 0x0C, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x04, 0x04, 0x00, 0x01, 0xFF, 0x5C,
            0x00, 0x04, 0x40, 0x40, 0xFF, 0x64, 0x00, 0x25, 0x00, 0x01, 0x43, 0x72, 0x65, 0x61,
            0x74, 0x65, 0x64, 0x20, 0x62, 0x79, 0x20, 0x4F, 0x70, 0x65, 0x6E, 0x4A, 0x50, 0x45,
            0x47, 0x20, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6F, 0x6E, 0x20, 0x32, 0x2E, 0x35, 0x2E,
            0x34, 0xFF, 0x90, 0x00, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1E, 0x00, 0x01, 0xFF,
            0x93, 0xCF, 0xB4, 0x04, 0x00, 0xDF, 0x80, 0x08, 0x07, 0xDF, 0x80, 0x08, 0x07, 0xDF,
            0x80, 0x08, 0x07, 0xFF, 0xD9,
        ];
        let img = decode_jpx_at(cmyk, None).unwrap();
        assert_eq!((img.num_components, img.colour_channels), (4, 4));
        assert_eq!(img.samples, vec![255, 0, 0, 0]);
    }

    /// WS1.7: nearest-neighbour upsample of a 2×2 subsampled plane to 4×4 —
    /// each source sample fills its 2×2 output block.
    #[test]
    fn upsample_nearest_2x2_to_4x4() {
        // 2×2 plane: [10 20 / 30 40]
        let sub = [10.0f32, 20.0, 30.0, 40.0];
        let out = upsample_nearest_u8(&sub, 2, 2, 4, 4);
        assert_eq!(
            out,
            vec![
                10, 10, 20, 20, //
                10, 10, 20, 20, //
                30, 30, 40, 40, //
                30, 30, 40, 40,
            ]
        );
    }

    /// Odd full dimensions (⌈w/2⌉ source): upsample 2×2 → 3×3 clamps at edges.
    #[test]
    fn upsample_nearest_2x2_to_3x3() {
        let sub = [1.0f32, 2.0, 3.0, 4.0];
        let out = upsample_nearest_u8(&sub, 2, 2, 3, 3);
        assert_eq!(out.len(), 9);
        assert_eq!(out[0], 1); // (0,0)
        assert_eq!(out[8], 4); // (2,2) → source (1,1)
    }

    /// A target resolution decodes fewer levels, and the reported geometry
    /// follows the samples rather than the codestream's full size.
    ///
    /// This is what keeps an oversized image affordable: decoding a
    /// 12608 x 16806 JPX in full peaks at 11.0 GB, which no browser tab or
    /// phone survives, for a picture painted into a fraction of that.
    #[test]
    fn test_target_resolution_decodes_a_smaller_image() {
        let full = decode_jpx_at(SAMPLE_JP2, None).expect("decode at full size");
        assert_eq!((full.width, full.height), (816, 1056), "test premise");

        let small =
            decode_jpx_at(SAMPLE_JP2, Some((200, 260))).expect("decode at a reduced resolution");

        // Never smaller than asked for — the decoder picks the smallest level
        // that still covers the target ...
        assert!(
            small.width >= 200 && small.height >= 260,
            "reduced decode {}x{} is below the requested 200x260",
            small.width,
            small.height
        );
        // ... but genuinely smaller than the full image, which is the point:
        // without this the full-resolution samples are always materialised.
        assert!(
            small.width < full.width && small.height < full.height,
            "target resolution had no effect: still {}x{}",
            small.width,
            small.height
        );
        // The geometry must describe the samples actually returned, or the
        // caller reads the buffer with the wrong row stride.
        assert_eq!(
            small.samples.len(),
            small.width as usize * small.height as usize * usize::from(small.num_components),
            "reported geometry does not match the sample count"
        );
    }

    #[test]
    fn decode_jpx_grayscale() {
        let img = decode_jpx_at(SAMPLE_JP2, None).expect("decode JP2 codestream");

        assert_eq!(img.num_components, 1);
        assert_eq!(img.samples.len(), 816 * 1056);

        // A scanned page is not one flat value.
        let first = img.samples[0];
        assert!(
            img.samples.iter().any(|&b| b != first),
            "decoded image is uniformly flat — decode likely failed"
        );
    }
}

/// A JPEG 2000 header cannot size the decoder's sample planes: the decoder
/// allocates them from the SIZ marker before reading a packet. hayro caps each
/// side at 60,000, which still admits 60,000 × 60,000 × 3 samples — tens of
/// gigabytes, an allocation that aborts the process.
#[cfg(all(test, feature = "jpeg2000"))]
mod declared_size_tests {
    use super::decode_jpx_at;

    /// A single-tile J2K main header (SIZ, COD, QCD) with `comps` 8-bit
    /// components and `levels` decomposition levels, and one empty tile.
    fn j2k(width: u32, height: u32, comps: u16, levels: u8) -> Vec<u8> {
        j2k_tiled(width, height, width, height, comps, levels)
    }

    /// As [`j2k`], with `tile_w` × `tile_h` tiles; only tile 0 is present.
    fn j2k_tiled(
        width: u32,
        height: u32,
        tile_w: u32,
        tile_h: u32,
        comps: u16,
        levels: u8,
    ) -> Vec<u8> {
        let mut c = vec![0xFF, 0x4F];
        let lsiz = 38 + 3 * comps;
        c.extend([0xFF, 0x51]);
        c.extend(lsiz.to_be_bytes());
        c.extend([0x00, 0x00]);
        for v in [width, height, 0, 0, tile_w, tile_h, 0, 0] {
            c.extend(v.to_be_bytes());
        }
        c.extend(comps.to_be_bytes());
        for _ in 0..comps {
            c.extend([0x07, 0x01, 0x01]);
        }
        c.extend([
            0xFF, 0x52, 0x00, 12, 0x00, 0x00, 0x00, 0x01, 0x00, levels, 4, 4, 0, 1,
        ]);
        let bands = 3 * u16::from(levels) + 1;
        c.extend([0xFF, 0x5C]);
        c.extend((3 + bands).to_be_bytes());
        c.push(0x40);
        c.extend(std::iter::repeat_n(0x48, usize::from(bands)));
        c.extend([0xFF, 0x90, 0x00, 10, 0x00, 0x00, 0, 0, 0, 0, 0x00, 0x01]);
        c.extend([0xFF, 0x93, 0xFF, 0xD9]);
        c
    }

    /// Small tiles: each tile fits, and the image as a whole is decoded at the
    /// largest resolution level whose planes fit.
    #[test]
    fn test_a_tiled_image_over_the_budget_decodes_at_a_level_that_fits() {
        let img = decode_jpx_at(&j2k_tiled(10_000, 10_000, 1024, 1024, 3, 5), None)
            .expect("a lower resolution level fits the budget");
        assert!(img.width < 10_000 && img.height < 10_000, "{}x{}", img.width, img.height);
    }

    /// One tile the size of the image: the decoder would hold all of it at
    /// full resolution whatever level it decoded, so it is refused.
    #[test]
    fn test_a_single_tile_over_the_budget_is_refused() {
        assert!(decode_jpx_at(&j2k(60_000, 60_000, 3, 5), None).is_err());
    }

    /// Small tiles but no lower level to decode: refused.
    #[test]
    fn test_a_tiled_image_with_no_level_that_fits_is_refused() {
        assert!(decode_jpx_at(&j2k_tiled(30_000, 30_000, 1024, 1024, 3, 0), None).is_err());
    }

    /// A real scanned page is one 12,608 × 16,806 RGB tile, 635 million
    /// coefficients, and renders; the tile bound must admit it. Its
    /// codestream is megabytes; a few hundred kilobytes stand for it here.
    #[test]
    fn test_a_large_real_single_tile_is_within_the_tile_budget() {
        let mut real = j2k(12_608, 16_806, 3, 5);
        real.extend(std::iter::repeat_n(0u8, 256 * 1024));
        assert!(super::check_tile_budget(&real).is_ok());
        assert!(super::check_tile_budget(&j2k(60_000, 60_000, 3, 5)).is_err());
    }

    /// A tile declaring a billion coefficients in a codestream of a few
    /// hundred bytes is under the tile bound, and the decoder spent minutes
    /// on it. No image compresses past one byte per 65,536 coefficients; a
    /// tile claiming more than that is refused before it is decoded.
    #[test]
    fn test_a_tile_far_larger_than_its_codestream_is_refused() {
        let bomb = j2k(32_768, 32_768, 1, 5);
        assert!(bomb.len() < 1024);
        assert!(super::check_tile_budget(&bomb).is_err());
    }

    /// A header declaring a million 8 x 8 tiles over a codestream of a few
    /// dozen bytes: each tile is a tile-part of at least 12 bytes, so the
    /// stream cannot hold them, and the decoder's work follows the count.
    #[test]
    fn test_more_tiles_than_the_codestream_has_bytes_are_refused() {
        let many_tiles = j2k_tiled(8, 1_000_000, 8, 8, 1, 0);
        assert!(many_tiles.len() < 128);
        assert!(super::check_tile_budget(&many_tiles).is_err());
    }

    /// **The control.** A small image of the same shape decodes at full size.
    #[test]
    fn test_a_small_codestream_decodes_at_full_size() {
        let img = decode_jpx_at(&j2k(64, 64, 3, 5), None).expect("decodes");
        assert_eq!((img.width, img.height), (64, 64));
    }
}
