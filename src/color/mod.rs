//! Colour management for PDF rendering and image extraction.
//!
//! PDF (ISO 32000-1:2008) permits colour to be specified in a variety of
//! colour spaces — device-dependent (`DeviceGray`, `DeviceRGB`,
//! `DeviceCMYK`) and device-independent (`CalGray`, `CalRGB`, `Lab`,
//! `ICCBased`). Per §8.6.5.5 a conforming reader *shall* support the
//! ICC specification version required by the PDF version it claims to
//! accept (PDF 1.7 requires ICC.1:2004-10) and process embedded ICC
//! profiles rather than falling back to the `/Alternate` colour space
//! when the profile is understandable.
//!
//! The module is structured in four layers:
//!
//! 1. **Header parsing** — pure Rust, no dependencies. Extracts just
//!    enough from the 128-byte ICC header to decide whether we can
//!    handle a profile (version, device class, input colour space,
//!    profile connection space).
//! 2. **Rendering intent** — PDF-spec names → CMM-friendly enum. Used
//!    everywhere a colour conversion is performed (images, text, vector
//!    rendering). Default per §8.6.5.8 is `RelativeColorimetric`.
//! 3. **Backend abstraction** — see [`backend`]. Two CMMs ship behind
//!    feature flags: `icc-qcms` (pure-Rust default) and `icc-lcms2`
//!    (press-grade, opt-in C dep). Call sites in this module dispatch
//!    through [`backend::ActiveIccBackend`] so the rest of the codebase
//!    never imports qcms or lcms2 directly.
//! 4. **Transforms** — [`Transform`] (source-profile → sRGB) and
//!    [`CmykRetargetTransform`] (CMYK → CMYK retargeting via the
//!    destination profile's BToA, when the active backend supports
//!    it). The `convert_*` methods on `Transform` fall back to the
//!    process-ink model ([`cmyk_to_rgb`]) when no CMM is linked in, so
//!    downstream callers invoke the same surface regardless of build
//!    configuration.

#![forbid(unsafe_code)]

pub mod backend;
#[cfg(feature = "icc-qcms")]
pub(crate) mod cmyk_grid;
pub mod devicen;
#[cfg(feature = "icc-qcms")]
pub(crate) mod press;
pub(crate) mod space;

use std::sync::Arc;

#[allow(unused_imports)]
use backend::{ActiveIccBackend, IccBackend, TransformFlags};

/// PDF rendering intents, per ISO 32000-1:2008 §8.6.5.8 Table 70.
///
/// Specified on image XObjects (`/Intent`), in the graphics state
/// (`/RI` or via the `ri` operator), and implicitly wherever CIE-based
/// colour values must be reconciled with an output device's gamut.
///
/// Per §8.6.5.8: "If a conforming reader does not recognize the
/// specified name, it shall use the RelativeColorimetric intent by
/// default."
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize)]
pub enum RenderingIntent {
    /// Preserve perceptual relationships; may modify in-gamut colours
    /// to maintain their relationship with out-of-gamut colours.
    Perceptual,
    /// Default per ISO 32000-1:2008 §8.6.5.8. Map source white to
    /// destination white; preserve in-gamut colours exactly, clip
    /// out-of-gamut.
    #[default]
    RelativeColorimetric,
    /// Preserve colour saturation over precise colourimetric values.
    Saturation,
    /// No white-point adaptation; preserve absolute colourimetric
    /// values across source and destination.
    AbsoluteColorimetric,
}

impl RenderingIntent {
    /// Resolve a PDF intent name to the enum, applying the spec's
    /// "unrecognised → RelativeColorimetric" fallback rule.
    pub fn from_pdf_name(name: &str) -> Self {
        match name {
            "Perceptual" => Self::Perceptual,
            "Saturation" => Self::Saturation,
            "AbsoluteColorimetric" => Self::AbsoluteColorimetric,
            // §8.6.5.8: unrecognized names fall through to RelativeColorimetric.
            _ => Self::RelativeColorimetric,
        }
    }
}

/// ICC profile header (first 128 bytes, per ICC.1:2004-10 §7.2).
///
/// We parse a minimal subset — enough to decide whether a profile is
/// usable and what colour space it expects on input/output. The rest
/// of the profile (tag table, curves, LUTs) is handed verbatim to the
/// CMM when one is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IccHeader {
    /// Profile format version, packed major.minor.bugfix from header bytes 8-11.
    pub version: u32,
    /// `deviceClass` signature (header bytes 12-15) —
    /// 'scnr', 'mntr', 'prtr', 'link', 'spac', 'abst', 'nmcl'.
    pub device_class: [u8; 4],
    /// `colorSpace` signature (header bytes 16-19) —
    /// 'GRAY', 'RGB ', 'CMYK', 'Lab ', 'XYZ ', …
    pub color_space: [u8; 4],
    /// Profile connection space (header bytes 20-23) — typically
    /// 'XYZ ' or 'Lab '.
    pub pcs: [u8; 4],
}

impl IccHeader {
    /// The ICC signature at bytes 36-39 must be 'acsp' for a valid profile.
    const ACSP: [u8; 4] = *b"acsp";

    /// Parse the 128-byte ICC header. Returns `None` if the input is
    /// too short or the `acsp` signature is missing.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 128 {
            return None;
        }
        // Validate the ICC signature — without this almost any random
        // byte sequence would be accepted as a "profile".
        let sig = [bytes[36], bytes[37], bytes[38], bytes[39]];
        if sig != Self::ACSP {
            return None;
        }
        let version = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let device_class = [bytes[12], bytes[13], bytes[14], bytes[15]];
        let color_space = [bytes[16], bytes[17], bytes[18], bytes[19]];
        let pcs = [bytes[20], bytes[21], bytes[22], bytes[23]];
        Some(Self {
            version,
            device_class,
            color_space,
            pcs,
        })
    }

    /// Number of components implied by the input colour space
    /// signature. Returns `None` for signatures we don't recognise —
    /// callers should then cross-check against the `/N` entry the PDF
    /// dictionary advertised and reject the profile if they disagree.
    pub fn input_components(&self) -> Option<u8> {
        match &self.color_space {
            b"GRAY" => Some(1),
            b"RGB " => Some(3),
            b"Lab " | b"XYZ " => Some(3),
            b"CMYK" => Some(4),
            _ => None,
        }
    }
}

/// An embedded ICC profile, ready to be handed to a colour management
/// module. The raw bytes are retained so the CMM can build its own
/// compiled transform from them; `header` is the eagerly-parsed
/// 128-byte prefix for cheap interrogation without re-parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IccProfile {
    /// Full profile bytes (post-FlateDecode). May be many hundreds of
    /// KiB for real CMYK production profiles.
    bytes: Arc<Vec<u8>>,
    /// Number of input components from the colour-space dictionary's
    /// `/N` entry. The spec mandates this match the profile header's
    /// colour-space signature; we treat the dict as authoritative when
    /// they disagree so malformed profiles can't resize downstream
    /// buffers unexpectedly.
    n_components: u8,
    header: IccHeader,
    /// [`Self::content_hash`], computed once: a transform cache looks it up
    /// for every colour converted, and hashing a profile of hundreds of KiB
    /// each time cost more than the conversion.
    hash: u64,
}

impl IccProfile {
    /// Parse profile bytes, cross-checking the dictionary's declared
    /// component count against the header's colour-space signature.
    /// Returns `None` if the header is invalid or the component counts
    /// contradict each other.
    pub fn parse(bytes: Vec<u8>, declared_n: u8) -> Option<Self> {
        let header = IccHeader::parse(&bytes)?;
        // Cross-check: the header's colorSpace signature must imply the
        // same component count the PDF dict said. PDF 32000-1 §8.6.5.5:
        // "N shall match the number of components actually in the ICC
        // profile." Reject mismatches instead of guessing.
        if let Some(hdr_n) = header.input_components() {
            if hdr_n != declared_n {
                return None;
            }
        }
        let hash = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            bytes.hash(&mut h);
            h.finish()
        };
        Some(Self {
            bytes: Arc::new(bytes),
            n_components: declared_n,
            header,
            hash,
        })
    }

    /// Raw profile bytes, post-decompression. The CMM layer consumes
    /// these directly when building a compiled transform.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Input component count (1, 3, or 4) as declared by the PDF
    /// dictionary and cross-checked against the profile header.
    pub fn n_components(&self) -> u8 {
        self.n_components
    }

    /// Parsed 128-byte ICC header — cheap to access, no re-parsing cost.
    pub fn header(&self) -> &IccHeader {
        &self.header
    }

    /// Hash the profile bytes for use as a transform-cache key. Two
    /// profiles with identical bytes produce identical compiled
    /// transforms, so this is sufficient.
    pub fn content_hash(&self) -> u64 {
        self.hash
    }
}

/// A compiled source-profile → sRGB transform for a given intent.
///
/// Inner representation is whatever [`backend::ActiveIccBackend`]
/// resolves to at compile time: real qcms or lcms2 work when the
/// matching feature is enabled, otherwise the transform is a thin
/// wrapper around the process-ink model ([`cmyk_to_rgb`]) so
/// the API stays the same whether or not a CMM is linked in.
pub struct Transform {
    /// The profile we compiled from (kept for diagnostics / re-use).
    source_profile: Arc<IccProfile>,
    intent: RenderingIntent,
    /// Cached source-component count, so the no-CMM fallback path
    /// doesn't dereference `source_profile.n_components()` on every
    /// per-pixel call.
    source_components: u8,
    inner: Option<<ActiveIccBackend as IccBackend>::SrgbTransform>,
}

impl Transform {
    /// Build a source→sRGB transform for the given profile and intent.
    /// When a backend is linked in (qcms or lcms2), the embedded
    /// profile is compiled into a real colourimetric transform;
    /// otherwise the transform is a thin wrapper around the process-ink
    /// fallback ([`cmyk_to_rgb`]).
    ///
    /// Per-page caching of the compiled transform lives on
    /// `crate::rendering::resolution::IccTransformCache`; this method
    /// is the underlying builder the cache calls into on a miss.
    pub fn new_srgb_target(profile: Arc<IccProfile>, intent: RenderingIntent) -> Self {
        let n = profile.n_components();
        let inner = <ActiveIccBackend as IccBackend>::build_srgb_transform(
            &profile,
            intent,
            TransformFlags::press_default(),
        );
        Self {
            source_profile: profile,
            intent,
            source_components: n,
            inner,
        }
    }

    /// Convert one CMYK sample to RGB. With a real CMM transform
    /// available this runs the CMM; otherwise it falls back to the
    /// process-ink model ([`cmyk_to_rgb`]).
    pub fn convert_cmyk_pixel(&self, c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
        if let Some(holder) = &self.inner {
            if self.source_components == 4 {
                if let Some(rgb) =
                    <ActiveIccBackend as IccBackend>::convert_cmyk_pixel(holder, [c, m, y, k])
                {
                    return rgb;
                }
            }
        }
        crate::extractors::images::cmyk_pixel_to_rgb(c, m, y, k)
    }

    /// Convert a packed CMYK byte slice to RGB. When the CMM is
    /// available this is a single batched call; otherwise it falls
    /// back to the per-pixel process-ink model.
    pub fn convert_cmyk_buffer(&self, cmyk: &[u8]) -> Vec<u8> {
        if let Some(holder) = &self.inner {
            if self.source_components == 4 {
                if let Some(out) =
                    <ActiveIccBackend as IccBackend>::convert_cmyk_buffer(holder, cmyk)
                {
                    return out;
                }
            }
        }
        let mut out = Vec::with_capacity((cmyk.len() / 4) * 3);
        for ch in cmyk.as_chunks::<4>().0 {
            let rgb = self.convert_cmyk_pixel(ch[0], ch[1], ch[2], ch[3]);
            out.extend_from_slice(&rgb);
        }
        out
    }

    /// Convert a packed RGB byte slice through the source profile to
    /// sRGB. Useful for `/ICCBased` N=3 colour spaces (Adobe RGB,
    /// ProPhoto, wide-gamut cameras …). When no CMM is available or
    /// the profile isn't RGB, returns the input unchanged (the input
    /// is already assumed to be sRGB-like).
    pub fn convert_rgb_buffer(&self, rgb: &[u8]) -> Vec<u8> {
        if let Some(holder) = &self.inner {
            if self.source_components == 3 {
                if let Some(out) = <ActiveIccBackend as IccBackend>::convert_rgb_buffer(holder, rgb)
                {
                    return out;
                }
            }
        }
        rgb.to_vec()
    }

    /// Convert a packed grayscale byte slice through the source profile
    /// to sRGB (outputs 3 bytes per input byte). When no CMM is
    /// available or the profile isn't Gray, replicates the grayscale
    /// channel into RGB.
    pub fn convert_gray_buffer(&self, gray: &[u8]) -> Vec<u8> {
        if let Some(holder) = &self.inner {
            if self.source_components == 1 {
                if let Some(out) =
                    <ActiveIccBackend as IccBackend>::convert_gray_buffer(holder, gray)
                {
                    return out;
                }
            }
        }
        let mut out = Vec::with_capacity(gray.len() * 3);
        for &g in gray {
            out.extend_from_slice(&[g, g, g]);
        }
        out
    }

    /// Component count the source profile accepts (1, 3, or 4). Callers
    /// use this to pick the matching `convert_*_buffer` method for a
    /// given pixel format and to suppress mismatched transforms.
    pub fn source_n_components(&self) -> u8 {
        self.source_components
    }

    /// Whether a real ICC transform is in play (vs the process-ink fallback).
    pub fn has_cmm(&self) -> bool {
        self.inner.is_some()
    }

    /// How many CMYK colours the source profile has been evaluated at to
    /// build this transform and convert through it so far; `None` with no
    /// CMM or one that does not tell. Test support only.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn cmyk_profile_evaluations(&self) -> Option<usize> {
        <ActiveIccBackend as IccBackend>::cmyk_profile_evaluations(self.inner.as_ref()?)
    }
}

impl std::fmt::Debug for Transform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Transform")
            .field("intent", &self.intent)
            .field("profile_bytes", &self.source_profile.bytes.len())
            .field("n_components", &self.source_components)
            .field("cmm_live", &self.has_cmm())
            .field("backend", &backend::active_backend_name())
            .finish()
    }
}

/// A compiled CMYK → CMYK retargeting transform.
///
/// Used by the DeviceN /Process /ICCBased path when the embedded
/// process profile is genuinely different from the document
/// OutputIntent profile. The transform flows source CMYK through the
/// source profile's AToB → Lab PCS → destination profile's BToA →
/// destination CMYK, honouring rendering intent and (when configured)
/// Black Point Compensation. The output is the same colour the press
/// would produce if the press were the destination profile.
///
/// The `icc-lcms2` backend builds it with Little CMS; the qcms default,
/// which has no CMYK output path, with the library's own reading of the
/// two profiles (`press`), so a build without C has it too. Without
/// either feature the constructor returns `None` and
/// `extract_process_paint_cmyk` falls through to the "natural form"
/// reading.
pub struct CmykRetargetTransform {
    /// Source and destination profiles, kept for the cache key /
    /// diagnostics surface.
    #[allow(dead_code)]
    src_profile: Arc<IccProfile>,
    #[allow(dead_code)]
    dst_profile: Arc<IccProfile>,
    intent: RenderingIntent,
    inner: <ActiveIccBackend as IccBackend>::CmykRetarget,
}

impl CmykRetargetTransform {
    /// Build a CMYK→CMYK retarget transform. Returns `None` when the
    /// active backend can't compile the transform (no CMYK-out path,
    /// malformed profile bytes, or non-CMYK profiles). The press
    /// default — relative-colorimetric intent + BPC on — is applied;
    /// callers that need a different intent override via
    /// [`Self::new_with_flags`].
    pub fn new(
        src_profile: Arc<IccProfile>,
        dst_profile: Arc<IccProfile>,
        intent: RenderingIntent,
    ) -> Option<Self> {
        Self::new_with_flags(src_profile, dst_profile, intent, TransformFlags::press_default())
    }

    /// Build a CMYK→CMYK retarget transform with explicit flags.
    /// Mainly used by probes that want to pin BPC behaviour
    /// independently of the press default.
    pub fn new_with_flags(
        src_profile: Arc<IccProfile>,
        dst_profile: Arc<IccProfile>,
        intent: RenderingIntent,
        flags: TransformFlags,
    ) -> Option<Self> {
        let inner = <ActiveIccBackend as IccBackend>::build_cmyk_retarget(
            &src_profile,
            &dst_profile,
            intent,
            flags,
        )?;
        Some(Self {
            src_profile,
            dst_profile,
            intent,
            inner,
        })
    }

    /// Retarget a single CMYK quadruple. Inputs and outputs are
    /// unit-interval f32 (channel order C, M, Y, K). The caller is
    /// responsible for any further 8-bit quantisation at the storage
    /// boundary.
    pub fn retarget_pixel(&self, cmyk: [f32; 4]) -> [f32; 4] {
        <ActiveIccBackend as IccBackend>::retarget_cmyk_pixel(&self.inner, cmyk)
    }

    /// The rendering intent the transform was built for.
    pub fn intent(&self) -> RenderingIntent {
        self.intent
    }
}

impl std::fmt::Debug for CmykRetargetTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CmykRetargetTransform")
            .field("intent", &self.intent)
            .field("src_bytes", &self.src_profile.bytes.len())
            .field("dst_bytes", &self.dst_profile.bytes.len())
            .field("backend", &backend::active_backend_name())
            .finish()
    }
}

/// Whether the active backend supports CMYK→CMYK retargeting. The
/// gap-closure path in `extract_process_paint_cmyk` consults this to
/// decide between full retargeting and the round-5 "natural form"
/// fallback. Compile-time constant so dead-code elimination keeps the
/// qcms-only build's hot path inlined.
pub const fn active_backend_supports_cmyk_retarget() -> bool {
    cfg!(any(feature = "icc-lcms2", feature = "icc-qcms"))
}

/// A compiled sRGB → destination-CMYK transform.
///
/// Used by the transparency sidecar's RGB-paint mirror path to convert
/// the rasterised sRGB composite into the document's OutputIntent CMYK
/// space so subsequent transparent CMYK paints over an RGB backdrop
/// composite against the converted backdrop per ISO 32000-1 §11.3.4 +
/// §11.4.5.1 (§11.4.5.1 defines the group's /CS as the single blend
/// colour space; §11.3.4 is the per-pixel compositing computation that
/// runs inside it).
///
/// `icc-lcms2` builds construct it with Little CMS and `icc-qcms` builds
/// with the library's own reading of the profile (`press`). A build
/// with neither returns `None`; the
/// call site at `mirror_rgb_paint_into_sidecar` falls through to the
/// §10.3.4 inverse `(C, M, Y) = (1-R, 1-G, 1-B)` with `K = 0`. The
/// fallback loses ink-coverage information in dark areas (no K
/// component) but is colorimetrically sound for the common case where
/// the press recovers K via the same press's GCR/UCR after composition.
pub struct SrgbToCmykTransform {
    /// Destination profile kept for diagnostics + cache key.
    #[allow(dead_code)]
    dst_profile: Arc<IccProfile>,
    intent: RenderingIntent,
    inner: <ActiveIccBackend as IccBackend>::SrgbToCmykTransform,
}

impl SrgbToCmykTransform {
    /// Build an sRGB→destination-CMYK transform using the press
    /// default (relative-colorimetric intent + BPC on). Returns `None`
    /// when the backend can't compile the transform — qcms / no-CMM
    /// builds, or destination profiles that aren't valid CMYK printer
    /// profiles.
    pub fn new(dst_profile: Arc<IccProfile>, intent: RenderingIntent) -> Option<Self> {
        Self::new_with_flags(dst_profile, intent, TransformFlags::press_default())
    }

    /// Build an sRGB→destination-CMYK transform with explicit flags.
    /// The destination profile must declare CMYK by header signature.
    pub fn new_with_flags(
        dst_profile: Arc<IccProfile>,
        intent: RenderingIntent,
        flags: TransformFlags,
    ) -> Option<Self> {
        let inner =
            <ActiveIccBackend as IccBackend>::build_srgb_to_cmyk(&dst_profile, intent, flags)?;
        Some(Self {
            dst_profile,
            intent,
            inner,
        })
    }

    /// Convert a single sRGB pixel to the destination CMYK profile.
    /// Inputs and outputs are unit-interval f32. Caller quantises to
    /// 8-bit at the storage boundary.
    pub fn convert_pixel(&self, rgb: [f32; 3]) -> [f32; 4] {
        <ActiveIccBackend as IccBackend>::convert_srgb_to_cmyk_pixel(&self.inner, rgb)
    }

    /// The rendering intent the transform was built for.
    pub fn intent(&self) -> RenderingIntent {
        self.intent
    }
}

impl std::fmt::Debug for SrgbToCmykTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SrgbToCmykTransform")
            .field("intent", &self.intent)
            .field("dst_bytes", &self.dst_profile.bytes.len())
            .field("backend", &backend::active_backend_name())
            .finish()
    }
}

/// Whether the active backend supports sRGB → destination-CMYK
/// conversion through a real CMM transform (vs the §10.3.4 inverse
/// fallback). Compile-time constant so the rendering hot path can be
/// branched at the call site without a runtime check.
pub const fn active_backend_supports_srgb_to_cmyk() -> bool {
    cfg!(any(feature = "icc-lcms2", feature = "icc-qcms"))
}

/// The library's own CMYK→CMYK transform (`press`), whichever backend is
/// active: for tests that compare it with Little CMS in a build that links
/// both. `None` where [`CmykRetargetTransform::new_with_flags`] would give
/// none.
#[cfg(all(feature = "icc-qcms", any(test, feature = "test-support")))]
pub fn own_cmyk_retarget(
    src: &IccProfile,
    dst: &IccProfile,
    intent: RenderingIntent,
    flags: TransformFlags,
) -> Option<impl Fn([f32; 4]) -> [f32; 4]> {
    let t = press::CmykToCmyk::new(src, dst, intent, flags.black_point_compensation).ok()?;
    Some(move |c| t.convert(c))
}

/// The library's own sRGB→CMYK transform (`press`), whichever backend is
/// active; see [`own_cmyk_retarget`].
#[cfg(all(feature = "icc-qcms", any(test, feature = "test-support")))]
pub fn own_srgb_to_cmyk(
    dst: &IccProfile,
    intent: RenderingIntent,
    flags: TransformFlags,
) -> Option<impl Fn([f32; 3]) -> [f32; 4]> {
    let t = press::SrgbToCmyk::new(dst, intent, flags.black_point_compensation).ok()?;
    Some(move |c| t.convert(c))
}

/// sRGB of each corner of the DeviceCMYK unit cube, indexed `c<<3 | m<<2 | y<<1 | k`.
///
/// DeviceCMYK is a *device* space (ISO 32000-1 s8.6.4.4): it names ink coverages, and the
/// colour is what those inks actually look like. 100% cyan is `#00ADEF`, not `#00FFFF`;
/// 100% K is `#231F20`, not `#000000`. The naive complement (and the cruder additive
/// `1-(c+k)`) assume mathematically pure subtractive primaries, which no real ink is.
const CMYK_CORNERS: [[f32; 3]; 16] = [
    [1.0, 1.0, 1.0],          // 0000 paper
    [0.1373, 0.1216, 0.1255], // 000K
    [1.0, 0.9490, 0.0],       // 00Y0 yellow
    [0.1098, 0.1020, 0.0],    // 00YK
    [0.9255, 0.0, 0.5490],    // 0M00 magenta
    [0.1412, 0.0, 0.0],       // 0M0K
    [0.9294, 0.1098, 0.1412], // 0MY0 red
    [0.1333, 0.0, 0.0],       // 0MYK
    [0.0, 0.6784, 0.9373],    // C000 cyan
    [0.0, 0.0588, 0.1412],    // C00K
    [0.0, 0.6510, 0.3137],    // C0Y0 green
    [0.0, 0.0745, 0.0],       // C0YK
    [0.1804, 0.1922, 0.5725], // CM00 blue
    [0.0, 0.0, 0.0078],       // CM0K
    [0.2118, 0.2118, 0.2235], // CMY0 composite black
    [0.0, 0.0, 0.0],          // CMYK registration
];

/// A CalRGB colour space's `/Gamma` and `/Matrix` (ISO 32000-1:2008
/// §8.6.5.3, Table 64), their defaults filled in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CalRgb {
    /// `[GR GG GB]`, default `[1 1 1]`.
    pub gamma: [f32; 3],
    /// `[XA YA ZA XB YB ZB XC YC ZC]`, default the identity.
    pub matrix: [f32; 9],
    /// `/WhitePoint` `[XW YW ZW]` (required; D65 when it cannot be read).
    pub white: [f32; 3],
    /// `/BlackPoint` `[XB YB ZB]`, default `[0 0 0]`.
    pub black: [f32; 3],
}

impl CalRgb {
    /// Read the parameters from a CalRGB dictionary; a missing or malformed
    /// entry takes its default.
    pub(crate) fn from_dict(
        dict: Option<&std::collections::HashMap<String, crate::object::Object>>,
    ) -> Self {
        fn nums<const N: usize>(
            dict: Option<&std::collections::HashMap<String, crate::object::Object>>,
            key: &str,
        ) -> Option<[f32; N]> {
            let v: Vec<f32> = dict?
                .get(key)?
                .as_array()?
                .iter()
                .filter_map(|o| {
                    o.as_real()
                        .map(|r| r as f32)
                        .or_else(|| o.as_integer().map(|i| i as f32))
                })
                .collect();
            v.try_into().ok()
        }
        Self {
            gamma: nums(dict, "Gamma").unwrap_or([1.0; 3]),
            matrix: nums(dict, "Matrix").unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            white: nums(dict, "WhitePoint")
                .filter(|w: &[f32; 3]| w.iter().all(|v| v.is_finite() && *v > 0.0))
                .unwrap_or(D65_WHITE),
            black: black_point(dict),
        }
    }

    /// §8.6.5.3: A = a^GR, B = b^GG, C = c^GB, then the matrix takes A, B, C
    /// to X, Y, Z relative to the space's white point, which is carried to
    /// D65, sRGB's white, so the space's white paints white.
    pub(crate) fn to_xyz(&self, a: f32, b: f32, c: f32) -> (f32, f32, f32) {
        let ag = a.max(0.0).powf(self.gamma[0]);
        let bg = b.max(0.0).powf(self.gamma[1]);
        let cg = c.max(0.0).powf(self.gamma[2]);
        let m = &self.matrix;
        let xyz = (
            m[0] * ag + m[3] * bg + m[6] * cg,
            m[1] * ag + m[4] * bg + m[7] * cg,
            m[2] * ag + m[5] * bg + m[8] * cg,
        );
        adapt_to_d65(compensate_black_point(xyz, self.black, self.white), self.white)
    }
}

/// A CalGray colour space's `/Gamma` and `/WhitePoint` (ISO 32000-1:2008
/// §8.6.5.2, Table 63), their defaults filled in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CalGray {
    /// `/Gamma`, default 1.
    pub gamma: f32,
    /// `/WhitePoint` `[XW YW ZW]` (required; D65 when it cannot be read).
    pub white: [f32; 3],
    /// `/BlackPoint` `[XB YB ZB]`, default `[0 0 0]`.
    pub black: [f32; 3],
}

impl CalGray {
    /// Read the parameters from a CalGray dictionary.
    pub(crate) fn from_dict(
        dict: Option<&std::collections::HashMap<String, crate::object::Object>>,
    ) -> Self {
        let num = |o: &crate::object::Object| {
            o.as_real()
                .map(|r| r as f32)
                .or_else(|| o.as_integer().map(|i| i as f32))
        };
        let gamma = dict
            .and_then(|d| d.get("Gamma"))
            .and_then(num)
            .filter(|g| g.is_finite() && *g > 0.0)
            .unwrap_or(1.0);
        let white = dict
            .and_then(|d| d.get("WhitePoint"))
            .and_then(|w| w.as_array())
            .and_then(|a| {
                let v: Vec<f32> = a.iter().filter_map(num).collect();
                <[f32; 3]>::try_from(v).ok()
            })
            .filter(|w| w.iter().all(|v| v.is_finite() && *v > 0.0))
            .unwrap_or(D65_WHITE);
        Self {
            gamma,
            white,
            black: black_point(dict),
        }
    }

    /// §8.6.5.2: X = XW · A^G, Y = YW · A^G, Z = ZW · A^G, carried to D65.
    pub(crate) fn to_xyz(&self, a: f32) -> (f32, f32, f32) {
        let ag = a.clamp(0.0, 1.0).powf(self.gamma);
        let [xw, yw, zw] = self.white;
        let xyz = compensate_black_point((xw * ag, yw * ag, zw * ag), self.black, self.white);
        adapt_to_d65(xyz, self.white)
    }
}

/// The default `/WhitePoint` a Lab space takes when its own is unusable
/// (D65, Table 65's customary white).
pub(crate) const LAB_DEFAULT_WHITE: [f32; 3] = [0.9505, 1.0, 1.0890];

/// A Lab colour space's parameters (§8.6.5.4, Table 65): its white and black
/// points and the `/Range` of a* and b*. Every reader of a Lab colour — a
/// fill, a text or path colour, an image sample, an Indexed palette entry —
/// converts it through this one struct.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Lab {
    pub white: [f32; 3],
    pub black: [f32; 3],
    /// `[amin amax bmin bmax]`, default `[-100 100 -100 100]`.
    pub range: [f32; 4],
}

impl Lab {
    /// Read the parameters from a Lab dictionary; absent or unusable entries
    /// take their defaults (an unusable white point is reported).
    pub(crate) fn from_dict(
        dict: Option<&std::collections::HashMap<String, crate::object::Object>>,
    ) -> Self {
        Self {
            white: lab_white_point(dict),
            black: black_point(dict),
            range: lab_range(dict),
        }
    }

    /// The sRGB colour of `L* a* b*` in this space. §8.6.5.1: components
    /// outside their ranges — L* 0 to 100, a* and b* the `/Range` — are
    /// "adjusted to the nearest valid value without error indication".
    pub(crate) fn to_srgb(&self, l: f32, a: f32, b: f32) -> (f32, f32, f32) {
        let [amin, amax, bmin, bmax] = self.range;
        lab_to_srgb(
            l.clamp(0.0, 100.0),
            a.clamp(amin, amax),
            b.clamp(bmin, bmax),
            self.white,
            self.black,
        )
    }
}

/// CIE L*a*b* to sRGB against `white` (§8.6.5.4): `M = (L* + 16) / 116`,
/// `L_X = M + a*/500`, `L_Z = M − b*/200` through the inverse of the CIE
/// lightness function, scaled by the white point, black-point compensated,
/// carried from the space's white to sRGB's D65 (Bradford) and encoded.
/// The components are taken as given; [`Lab::to_srgb`] clips them first.
pub(crate) fn lab_to_srgb(
    l: f32,
    a: f32,
    b: f32,
    white: [f32; 3],
    black: [f32; 3],
) -> (f32, f32, f32) {
    fn inv_f(t: f32) -> f32 {
        let cutoff = 6.0_f32 / 29.0;
        if t > cutoff {
            t * t * t
        } else {
            3.0 * cutoff * cutoff * (t - 4.0 / 29.0)
        }
    }
    let m = (l + 16.0) / 116.0;
    let l_x = m + a / 500.0;
    let l_z = m - b / 200.0;
    let xyz = (white[0] * inv_f(l_x), white[1] * inv_f(m), white[2] * inv_f(l_z));
    let (x, y, z) = adapt_to_d65(compensate_black_point(xyz, black, white), white);
    xyz_to_srgb(x, y, z)
}

/// The `/WhitePoint` of a Lab dictionary (Table 65): `[Xw Yw Zw]` with
/// Xw > 0, Yw = 1 and Zw > 0, all required.
///
/// An entry that is missing, is not three numbers or breaks those bounds
/// cannot name a white, so [`LAB_DEFAULT_WHITE`] is used in its place and a
/// structured warning says so (once per distinct entry).
pub(crate) fn lab_white_point(
    dict: Option<&std::collections::HashMap<String, crate::object::Object>>,
) -> [f32; 3] {
    use crate::object::Object;
    let num = |o: &Object| {
        o.as_real()
            .map(|r| r as f32)
            .or_else(|| o.as_integer().map(|i| i as f32))
    };
    let entry = dict.and_then(|d| d.get("WhitePoint"));
    let parsed = entry
        .and_then(|o| o.as_array())
        .filter(|a| a.len() == 3)
        .and_then(|a| Some([num(&a[0])?, num(&a[1])?, num(&a[2])?]));
    match parsed {
        Some([xw, yw, zw]) if xw > 0.0 && zw > 0.0 && (yw - 1.0).abs() < 1e-4 => [xw, yw, zw],
        _ => {
            // Sampled per pixel by a Lab shading, so the message is built and
            // logged once per distinct white point until the sink is drained.
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            match entry {
                None => 0u8.hash(&mut hasher),
                Some(Object::Array(items)) => {
                    1u8.hash(&mut hasher);
                    items.len().hash(&mut hasher);
                    for item in items.iter().take(8) {
                        num(item).map(f32::to_bits).hash(&mut hasher);
                    }
                },
                Some(_) => 2u8.hash(&mut hasher),
            }
            crate::extractors::warnings::push_global_warning_once(hasher.finish(), || {
                let message = format!(
                    "a Lab colour space's /WhitePoint {entry:?} is not [Xw 1 Zw] with Xw and Zw \
                     positive; the default D65 white is used"
                );
                log::warn!("{message}");
                crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::SpecViolation,
                    page: None,
                    message,
                    spec_section: Some("8.6.5.4"),
                }
            });
            LAB_DEFAULT_WHITE
        },
    }
}

/// Table 65's `/Range` for a Lab dictionary: `[amin amax bmin bmax]`,
/// "Default value: [-100 100 -100 100]". Each pair is a range only when both
/// ends are finite and ordered; one that is not (`[10 -10]`, a NaN) is as
/// unusable as a missing entry and takes its default, so that clamping to it
/// cannot panic.
pub(crate) fn lab_range(
    dict: Option<&std::collections::HashMap<String, crate::object::Object>>,
) -> [f32; 4] {
    use crate::object::Object;
    const DEFAULT: [f32; 4] = [-100.0, 100.0, -100.0, 100.0];
    let Some(arr) = dict
        .and_then(|d| d.get("Range"))
        .and_then(|o| o.as_array())
        .filter(|a| a.len() >= 4)
    else {
        return DEFAULT;
    };
    let v = |i: usize| -> Option<f32> {
        match &arr[i] {
            Object::Integer(n) => Some(*n as f32),
            Object::Real(r) => Some(*r as f32),
            _ => None,
        }
    };
    let pair = |lo: Option<f32>, hi: Option<f32>, fallback: [f32; 2]| match (lo, hi) {
        (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() && lo <= hi => [lo, hi],
        _ => fallback,
    };
    let [amin, amax] = pair(v(0), v(1), [DEFAULT[0], DEFAULT[1]]);
    let [bmin, bmax] = pair(v(2), v(3), [DEFAULT[2], DEFAULT[3]]);
    [amin, amax, bmin, bmax]
}

/// A CalGray, CalRGB or Lab dictionary's `/BlackPoint` (Tables 63–65),
/// default `[0 0 0]`; an entry that is not three non-negative numbers is the
/// default.
pub(crate) fn black_point(
    dict: Option<&std::collections::HashMap<String, crate::object::Object>>,
) -> [f32; 3] {
    dict.and_then(|d| d.get("BlackPoint"))
        .and_then(|b| b.as_array())
        .and_then(|a| {
            let v: Vec<f32> = a
                .iter()
                .filter_map(|o| {
                    o.as_real()
                        .map(|r| r as f32)
                        .or_else(|| o.as_integer().map(|i| i as f32))
                })
                .collect();
            <[f32; 3]>::try_from(v).ok()
        })
        .filter(|b| b.iter().all(|v| v.is_finite() && *v >= 0.0))
        .unwrap_or([0.0; 3])
}

/// Tables 63–65: the space's diffuse black point `black` is the output's
/// black. Each tristimulus value is scaled so the black point goes to zero
/// and the white point stays put: X' = (X − XB) · XW / (XW − XB). A black
/// point not below the white in every component cannot be mapped and is
/// ignored, as is the default `[0 0 0]`.
pub(crate) fn compensate_black_point(
    (x, y, z): (f32, f32, f32),
    black: [f32; 3],
    white: [f32; 3],
) -> (f32, f32, f32) {
    if black == [0.0; 3] || (0..3).any(|i| black[i] >= white[i]) {
        return (x, y, z);
    }
    let scale = |v: f32, i: usize| (v - black[i]) * white[i] / (white[i] - black[i]);
    (scale(x, 0), scale(y, 1), scale(z, 2))
}

/// The D65 white point, sRGB's reference white, in CIE XYZ.
pub(crate) const D65_WHITE: [f32; 3] = [0.950_47, 1.0, 1.088_83];

/// Carry a colour from the white point `white` to D65 (Bradford chromatic
/// adaptation): the cone responses are scaled by the ratio of the two
/// whites'. The identity when `white` is D65.
pub(crate) fn adapt_to_d65((x, y, z): (f32, f32, f32), white: [f32; 3]) -> (f32, f32, f32) {
    const M: [[f32; 3]; 3] = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const M_INV: [[f32; 3]; 3] = [
        [0.986_993, -0.147_054, 0.159_963],
        [0.432_305, 0.518_360, 0.049_291],
        [-0.008_529, 0.040_043, 0.968_487],
    ];
    if white == D65_WHITE {
        return (x, y, z);
    }
    let mul = |m: &[[f32; 3]; 3], v: [f32; 3]| {
        [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
    };
    let src = mul(&M, white);
    let dst = mul(&M, D65_WHITE);
    if src.iter().any(|v| v.abs() < 1e-6) {
        return (x, y, z);
    }
    let cone = mul(&M, [x, y, z]);
    let scaled = [0, 1, 2].map(|i| cone[i] * dst[i] / src[i]);
    let [x, y, z] = mul(&M_INV, scaled);
    (x, y, z)
}

/// CIE XYZ to linear sRGB (D65 primaries), before the transfer curve.
pub(crate) fn xyz_to_linear_srgb(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    (
        3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
        -0.969_266 * x + 1.8760108 * y + 0.041_556 * z,
        0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
    )
}

/// CIE XYZ to sRGB (D65 primaries, the sRGB transfer curve), each channel
/// clamped to 0..1.
pub(crate) fn xyz_to_srgb(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
    let (r, g, b) = xyz_to_linear_srgb(x, y, z);
    fn gamma_compress(u: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        if u <= 0.0031308 {
            12.92 * u
        } else {
            1.055 * u.powf(1.0 / 2.4) - 0.055
        }
    }
    (gamma_compress(r), gamma_compress(g), gamma_compress(b))
}

/// Convert a DeviceCMYK colour to sRGB, by tetralinear interpolation between the
/// process-ink corners of the CMYK cube.
///
/// Each component is an ink coverage in `0.0..=1.0`; values outside that range are
/// clamped. The returned `(r, g, b)` are likewise in `0.0..=1.0`.
///
/// This replaces the `1 - (c + k)` approximation, which treats the inks as
/// mathematically pure subtractive primaries and so renders 100% K as pure black and
/// 100% cyan as `#00FFFF`. Verified against a rendered swatch set - single-ink ramps,
/// the K ramp and interior mixes - to within 1/255 across the gamut.
///
/// **A deliberate departure from ISO 32000-1:2008 §10.3.5**, which gives that
/// formula (`red = 1.0 − min(1.0, cyan + black)`). It is the conversion between
/// device spaces a reader performs for an output device, and §10.3.1 leaves the
/// device's colour reproduction to the reader; on a display it paints process
/// colours no press produces. Displaying readers do not use it either: pdf.js
/// fits a polynomial to a press profile, pdfium interpolates a measured table,
/// and MuPDF converts through a CMYK ICC profile. This model is the one
/// conversion for every DeviceCMYK path without a CMM — fills, strokes, text,
/// shadings and images — so a colour reads the same wherever it is drawn.
///
/// ```
/// use pdf_oxide::color::cmyk_to_rgb;
///
/// // The K ink is #231F20, not #000000 - the case that matters most, since print
/// // PDFs set body text with `0 0 0 1 k`.
/// let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 1.0);
/// assert_eq!(
///     [
///         (r * 255.0).round() as u8,
///         (g * 255.0).round() as u8,
///         (b * 255.0).round() as u8
///     ],
///     [0x23, 0x1F, 0x20]
/// );
///
/// // No ink at all is the paper.
/// let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 0.0);
/// assert_eq!((r, g, b), (1.0, 1.0, 1.0));
/// ```
pub fn cmyk_to_rgb(c: f32, m: f32, y: f32, k: f32) -> (f32, f32, f32) {
    let (c, m, y, k) = (c.clamp(0.0, 1.0), m.clamp(0.0, 1.0), y.clamp(0.0, 1.0), k.clamp(0.0, 1.0));
    let mut acc = [0.0f32; 3];
    for (i, corner) in CMYK_CORNERS.iter().enumerate() {
        let w = if i & 8 != 0 { c } else { 1.0 - c }
            * if i & 4 != 0 { m } else { 1.0 - m }
            * if i & 2 != 0 { y } else { 1.0 - y }
            * if i & 1 != 0 { k } else { 1.0 - k };
        if w == 0.0 {
            continue;
        }
        for j in 0..3 {
            acc[j] += w * corner[j];
        }
    }
    (acc[0].clamp(0.0, 1.0), acc[1].clamp(0.0, 1.0), acc[2].clamp(0.0, 1.0))
}

/// Whether a text colour is the document's "black" — the case a converter
/// treats as *no explicit colour*, so the destination document's theme applies.
///
/// Exact `(0, 0, 0)` is RGB black. **CMYK black is not `(0, 0, 0)`.** Text
/// painted `0 0 0 1 k` converts through the process-ink model to the measured
/// 000K corner, approximately `(0.137, 0.122, 0.126)` — a dark grey. Converters
/// testing only for exact zero therefore stamped a hard-coded dark grey into
/// DOCX/PPTX/XLSX output for every print-origin PDF, instead of leaving the
/// run's colour unset for the theme to supply. A word-level corpus diff cannot
/// see it: the text is identical and only the colour attribute changed.
///
/// This recognises the specific value the CMYK conversion produces rather than
/// applying a blanket tolerance, so genuinely dark-grey text — an author's
/// deliberate choice — still carries its colour through.
pub fn is_document_black(r: f32, g: f32, b: f32) -> bool {
    /// Tight enough that only the conversion's own output matches, loose
    /// enough to absorb the f32 round trip through 8-bit and back.
    const EPS: f32 = 0.01;
    let exact_rgb_black = r == 0.0 && g == 0.0 && b == 0.0;
    let (kr, kg, kb) = cmyk_to_rgb(0.0, 0.0, 0.0, 1.0);
    let process_black = (r - kr).abs() < EPS && (g - kg).abs() < EPS && (b - kb).abs() < EPS;
    exact_rgb_black || process_black
}

/// Solve the 3x3 linear system `a * x = b` by Cramer's rule. `None` when the
/// matrix is (near-)singular.
fn solve3(a: [[f32; 3]; 3], b: [f32; 3]) -> Option<[f32; 3]> {
    let det3 = |m: [[f32; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let det = det3(a);
    if det.abs() < 1e-9 {
        return None;
    }
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let mut m = a;
        for r in 0..3 {
            m[r][i] = b[r];
        }
        out[i] = det3(m) / det;
    }
    Some(out)
}

/// Process-ink DeviceRGB -> DeviceCMYK separation: the (approximate) inverse of
/// [`cmyk_to_rgb`].
///
/// Used to mirror a pure-RGB paint into the CMYK overprint sidecar so that
/// RGB -> CMYK -> RGB round-trips as closely as the process gamut allows
/// (ISO 32000-1 s11.7.4.3). Uses `K = 0` (no black generation) and solves for
/// the `(C, M, Y)` whose process-ink forward reproduces `(r, g, b)`, by Newton
/// iteration with a finite-difference Jacobian.
///
/// The process gamut is SMALLER than sRGB, so an out-of-gamut RGB (e.g. sRGB
/// primary blue) cannot be reproduced by any CMY mix - it maps to the nearest
/// in-gamut CMY (each ink clamped to `0..=1`). Called ONCE PER PAINT (not per
/// pixel), so the handful of forward evaluations is negligible. It starts from,
/// and never returns worse than, the additive complement `(1-r, 1-g, 1-b, 0)`
/// (the legacy inverse), so it can only tighten the round-trip.
pub fn rgb_to_cmyk(r: f32, g: f32, b: f32) -> (f32, f32, f32, f32) {
    let target = [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)];
    let fwd = |x: [f32; 3]| {
        let (fr, fg, fb) = cmyk_to_rgb(x[0], x[1], x[2], 0.0);
        [fr, fg, fb]
    };
    let resid = |x: [f32; 3]| {
        let f = fwd(x);
        (target[0] - f[0]).abs() + (target[1] - f[1]).abs() + (target[2] - f[2]).abs()
    };
    // Start from the additive complement: a good first guess AND the safe floor.
    let mut x = [1.0 - target[0], 1.0 - target[1], 1.0 - target[2]];
    let mut best_x = x;
    let mut best_r = resid(x);
    const EPS: f32 = 1e-3;
    for _ in 0..16 {
        if best_r < 1.0 / 255.0 {
            break;
        }
        let f0 = fwd(x);
        let res = [target[0] - f0[0], target[1] - f0[1], target[2] - f0[2]];
        // Jacobian J[i][j] = d fwd_i / d x_j by one-sided finite differences,
        // stepping inward when x_j is on the [0,1] boundary.
        let mut j = [[0.0f32; 3]; 3];
        for c in 0..3 {
            let step = if x[c] + EPS <= 1.0 { EPS } else { -EPS };
            let mut xp = x;
            xp[c] += step;
            let fp = fwd(xp);
            for (row, jr) in j.iter_mut().enumerate() {
                jr[c] = (fp[row] - f0[row]) / step;
            }
        }
        let Some(delta) = solve3(j, res) else { break };
        for (k, xk) in x.iter_mut().enumerate() {
            *xk = (*xk + delta[k]).clamp(0.0, 1.0);
        }
        let rr = resid(x);
        if rr < best_r {
            best_r = rr;
            best_x = x;
        }
    }
    (best_x[0], best_x[1], best_x[2], 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tables 63–65: the black point goes to zero, the white point stays.
    #[test]
    fn black_point_maps_to_zero_and_white_stays_white() {
        let white = D65_WHITE;
        let black = white.map(|w| w * 0.2);
        let (x, y, z) = compensate_black_point((black[0], black[1], black[2]), black, white);
        assert!(x.abs() < 1e-6 && y.abs() < 1e-6 && z.abs() < 1e-6);
        let (x, y, z) = compensate_black_point((white[0], white[1], white[2]), black, white);
        assert!(
            (x - white[0]).abs() < 1e-6 && (y - 1.0).abs() < 1e-6 && (z - white[2]).abs() < 1e-6
        );
        let (_, y, _) = compensate_black_point((0.0, 0.5, 0.0), black, white);
        assert!((y - 0.375).abs() < 1e-6);
    }

    #[test]
    fn black_point_not_below_the_white_is_ignored() {
        let v = (0.3, 0.5, 0.2);
        assert_eq!(compensate_black_point(v, [0.0; 3], D65_WHITE), v);
        assert_eq!(compensate_black_point(v, [1.0, 0.1, 0.1], D65_WHITE), v);
    }

    #[test]
    fn black_point_is_read_from_the_dictionary() {
        use crate::object::Object;
        let dict = std::collections::HashMap::from([(
            "BlackPoint".to_string(),
            Object::Array(vec![Object::Real(0.1), Object::Integer(0), Object::Real(0.2)]),
        )]);
        assert_eq!(black_point(Some(&dict)), [0.1, 0.0, 0.2]);
        assert_eq!(CalGray::from_dict(Some(&dict)).black, [0.1, 0.0, 0.2]);
        assert_eq!(CalRgb::from_dict(Some(&dict)).black, [0.1, 0.0, 0.2]);
        let negative = std::collections::HashMap::from([(
            "BlackPoint".to_string(),
            Object::Array(vec![Object::Real(-0.1), Object::Integer(0), Object::Integer(0)]),
        )]);
        assert_eq!(black_point(Some(&negative)), [0.0; 3]);
        assert_eq!(black_point(None), [0.0; 3]);
    }

    /// Table 64 defaults, and §8.6.5.3's gamma then matrix.
    #[test]
    fn cal_rgb_reads_its_parameters_with_defaults() {
        let d = CalRgb::from_dict(None);
        assert_eq!(d.gamma, [1.0; 3]);
        assert_eq!(d.to_xyz(0.5, 0.25, 1.0), (0.5, 0.25, 1.0));
        let dict = std::collections::HashMap::from([(
            "Gamma".to_string(),
            crate::object::Object::Array(vec![crate::object::Object::Integer(2); 3]),
        )]);
        let c = CalRgb::from_dict(Some(&dict));
        assert_eq!(c.to_xyz(0.5, 0.5, 0.5), (0.25, 0.25, 0.25));
    }

    /// §8.6.5.2: CalGray's gamma, and its white mapped to D65's white.
    #[test]
    fn cal_gray_applies_gamma_and_maps_white_to_d65() {
        let dict = std::collections::HashMap::from([
            ("Gamma".to_string(), crate::object::Object::Integer(2)),
            (
                "WhitePoint".to_string(),
                crate::object::Object::Array(vec![
                    crate::object::Object::Real(0.9642),
                    crate::object::Object::Integer(1),
                    crate::object::Object::Real(0.82491),
                ]),
            ),
        ]);
        let c = CalGray::from_dict(Some(&dict));
        let (_, y, _) = c.to_xyz(0.5);
        assert!((y - 0.25).abs() < 2e-3, "{y}");
        let (x, y, z) = c.to_xyz(1.0);
        for (got, want) in [x, y, z].iter().zip(D65_WHITE) {
            assert!((got - want).abs() < 2e-3);
        }
    }

    /// A space's white point is carried to D65: D50 white becomes D65 white,
    /// and D65 is left alone.
    #[test]
    fn adapt_to_d65_carries_the_white_point() {
        let d50 = [0.9642, 1.0, 0.82491];
        let (x, y, z) = adapt_to_d65((d50[0], d50[1], d50[2]), d50);
        for (got, want) in [x, y, z].iter().zip(D65_WHITE) {
            assert!((got - want).abs() < 2e-3, "{:?}", (x, y, z));
        }
        let (x, y, z) = adapt_to_d65((0.3, 0.4, 0.5), D65_WHITE);
        assert!((x - 0.3).abs() < 1e-3 && (y - 0.4).abs() < 1e-3 && (z - 0.5).abs() < 1e-3);
    }

    #[test]
    fn cmyk_black_is_recognised_as_document_black() {
        // 0 0 0 1 k does not convert to (0,0,0): it lands on the measured
        // 000K process-ink corner. A converter testing for exact zero stamps
        // that dark grey into its output instead of leaving the run's colour
        // unset for the destination theme.
        let (r, g, b) = cmyk_to_rgb(0.0, 0.0, 0.0, 1.0);
        assert!(
            r > 0.0 || g > 0.0 || b > 0.0,
            "precondition: CMYK black is not exact RGB black, else this rule is moot"
        );
        assert!(
            is_document_black(r, g, b),
            "CMYK black {r},{g},{b} should count as the document's black"
        );
    }

    #[test]
    fn rgb_black_is_recognised_as_document_black() {
        assert!(is_document_black(0.0, 0.0, 0.0));
    }

    #[test]
    fn test_deliberate_dark_grey_is_not_document_black() {
        // The rule recognises the conversion's own output, not "anything
        // dark" — an author's dark grey must keep its colour.
        assert!(!is_document_black(0.2, 0.2, 0.2));
        assert!(!is_document_black(0.35, 0.35, 0.35));
    }

    #[test]
    fn ordinary_colours_are_not_document_black() {
        assert!(!is_document_black(1.0, 0.0, 0.0));
        assert!(!is_document_black(1.0, 1.0, 1.0));
        assert!(!is_document_black(0.0, 0.0, 1.0));
    }

    #[test]
    fn rgb_to_cmyk_round_trips_in_gamut_and_stays_in_range() {
        let q = |v: f32| (v * 255.0).round() as i32;
        // Any colour reachable by a K=0 CMY mix must round-trip
        // RGB -> CMYK -> RGB to within a couple of 8-bit steps.
        for &(c0, m0, y0) in &[
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.5, 0.2, 0.0),
            (0.3, 0.3, 0.3),
            (0.8, 0.4, 0.1),
            (1.0, 1.0, 1.0),
        ] {
            let (r, g, b) = cmyk_to_rgb(c0, m0, y0, 0.0);
            let (c, m, y, k) = rgb_to_cmyk(r, g, b);
            assert_eq!(k, 0.0, "separation uses K=0");
            let (rr, gg, bb) = cmyk_to_rgb(c, m, y, k);
            for (got, want) in [(rr, r), (gg, g), (bb, b)] {
                assert!(
                    (q(got) - q(want)).abs() <= 3,
                    "in-gamut round-trip off: cmy ({c0},{m0},{y0}) rgb ({r},{g},{b}) -> ({rr},{gg},{bb})"
                );
            }
        }
        // Out-of-gamut sRGB primary blue cannot be reproduced by any process CMY
        // mix; it must map to a valid in-range CMYK (nearest in-gamut), not diverge.
        let (c, m, y, k) = rgb_to_cmyk(0.0, 0.0, 1.0);
        for v in [c, m, y, k] {
            assert!((0.0..=1.0).contains(&v), "out-of-gamut CMYK stays in range");
        }
    }

    #[test]
    fn cmyk_uses_process_inks_not_the_naive_complement() {
        let q = |v: f32| (v * 255.0).round() as u8;
        let rgb = |c, m, y, k| {
            let (r, g, b) = cmyk_to_rgb(c, m, y, k);
            [q(r), q(g), q(b)]
        };
        // K ink is #231F20, NOT #000000 - the case that matters most, since print
        // PDFs set body text with `0 0 0 1 k`.
        assert_eq!(rgb(0.0, 0.0, 0.0, 1.0), [35, 31, 32]);
        // Process cyan / magenta / yellow.
        assert_eq!(rgb(1.0, 0.0, 0.0, 0.0), [0, 173, 239]);
        assert_eq!(rgb(0.0, 1.0, 0.0, 0.0), [236, 0, 140]);
        assert_eq!(rgb(0.0, 0.0, 1.0, 0.0), [255, 242, 0]);
        // Paper and registration are still the extremes.
        assert_eq!(rgb(0.0, 0.0, 0.0, 0.0), [255, 255, 255]);
        assert_eq!(rgb(1.0, 1.0, 1.0, 1.0), [0, 0, 0]);
        // An interior mix interpolates.
        assert_eq!(rgb(0.669, 0.0, 0.381, 0.0), [84, 197, 172]);
    }

    /// Minimal valid ICC header — just enough to satisfy `parse`.
    /// Bytes 0-3: size; 4-7: CMM; 8-11: version (4.2.0.0); 12-15: devClass;
    /// 16-19: colour space; 20-23: PCS; … 36-39: 'acsp'. Remaining bytes
    /// unused for this test.
    fn minimal_header(cs: &[u8; 4], n_bytes: usize) -> Vec<u8> {
        let mut v = vec![0u8; n_bytes.max(128)];
        v[8..12].copy_from_slice(&0x04200000u32.to_be_bytes());
        v[12..16].copy_from_slice(b"prtr");
        v[16..20].copy_from_slice(cs);
        v[20..24].copy_from_slice(b"Lab ");
        v[36..40].copy_from_slice(b"acsp");
        v
    }

    #[test]
    fn header_parse_requires_acsp_signature() {
        let mut bytes = minimal_header(b"CMYK", 128);
        bytes[36..40].copy_from_slice(b"xxxx");
        assert!(IccHeader::parse(&bytes).is_none());
    }

    #[test]
    fn header_parse_rejects_short_input() {
        let bytes = vec![0u8; 127];
        assert!(IccHeader::parse(&bytes).is_none());
    }

    #[test]
    fn header_identifies_cmyk_as_4_components() {
        let bytes = minimal_header(b"CMYK", 128);
        let h = IccHeader::parse(&bytes).expect("valid header");
        assert_eq!(h.input_components(), Some(4));
        assert_eq!(&h.color_space, b"CMYK");
        assert_eq!(&h.device_class, b"prtr");
    }

    #[test]
    fn profile_parse_rejects_n_mismatch() {
        // Header advertises CMYK (4 components) but dictionary declares N=3.
        // PDF §8.6.5.5 requires these to agree.
        let bytes = minimal_header(b"CMYK", 128);
        assert!(IccProfile::parse(bytes, 3).is_none());
    }

    #[test]
    fn profile_parse_accepts_matching_n() {
        let bytes = minimal_header(b"CMYK", 128);
        let p = IccProfile::parse(bytes, 4).expect("should parse");
        assert_eq!(p.n_components(), 4);
    }

    #[test]
    fn intent_default_is_relative_colorimetric() {
        assert_eq!(RenderingIntent::default(), RenderingIntent::RelativeColorimetric);
    }

    #[test]
    fn intent_from_pdf_name_falls_back_to_relative_colorimetric() {
        // §8.6.5.8: unrecognized names fall through.
        assert_eq!(
            RenderingIntent::from_pdf_name("WhateverNotReal"),
            RenderingIntent::RelativeColorimetric,
        );
        assert_eq!(RenderingIntent::from_pdf_name("Perceptual"), RenderingIntent::Perceptual,);
        assert_eq!(RenderingIntent::from_pdf_name("Saturation"), RenderingIntent::Saturation,);
        assert_eq!(
            RenderingIntent::from_pdf_name("AbsoluteColorimetric"),
            RenderingIntent::AbsoluteColorimetric,
        );
    }

    #[test]
    fn phase1_transform_preserves_srgb_white() {
        let bytes = minimal_header(b"CMYK", 128);
        let p = Arc::new(IccProfile::parse(bytes, 4).unwrap());
        let t = Transform::new_srgb_target(p, RenderingIntent::RelativeColorimetric);
        // CMYK(0,0,0,0) → sRGB white under any sensible transform.
        assert_eq!(t.convert_cmyk_pixel(0, 0, 0, 0), [255, 255, 255]);
        // CMYK(255,255,255,255) → sRGB black under the process-ink fallback.
        assert_eq!(t.convert_cmyk_pixel(255, 255, 255, 255), [0, 0, 0]);
    }

    /// Converting one colour through a CMYK profile's lookup table
    /// evaluates the profile at the eight grid colours around it at most,
    /// not at every colour of a table built in advance.
    #[cfg(all(feature = "icc-qcms", not(feature = "icc-lcms2")))]
    #[test]
    fn test_one_cmyk_colour_evaluates_the_profile_at_eight_colours_at_most() {
        let bytes = crate::color::space::tests::constant_cmyk_profile();
        let p = Arc::new(IccProfile::parse(bytes, 4).unwrap());
        let t = Transform::new_srgb_target(p, RenderingIntent::RelativeColorimetric);
        let _ = t.convert_cmyk_pixel(40, 90, 200, 70);
        let evaluations = t.cmyk_profile_evaluations().expect("the CMM tells");
        assert!((1..=8).contains(&evaluations), "{evaluations} profile evaluations");
    }

    /// An image's run of one CMYK colour is interpolated once, not once per
    /// pixel: a scan or a chart has long runs, and the run costs one copy
    /// per pixel instead of a conversion.
    #[cfg(all(feature = "icc-qcms", not(feature = "icc-lcms2")))]
    #[test]
    fn test_a_run_of_one_cmyk_colour_is_converted_once() {
        let bytes = crate::color::space::tests::constant_cmyk_profile();
        let p = Arc::new(IccProfile::parse(bytes, 4).unwrap());
        let t = Transform::new_srgb_target(p, RenderingIntent::RelativeColorimetric);
        let mut buffer = [40u8, 90, 200, 70].repeat(10_000);
        buffer.extend_from_slice(&[0, 0, 0, 0]);
        crate::color::cmyk_grid::CONVERSIONS.with(|n| n.set(0));
        let out = t.convert_cmyk_buffer(&buffer);
        assert_eq!(out.len(), 10_001 * 3);
        assert_eq!(out[..3], out[3..6]);
        assert_eq!(crate::color::cmyk_grid::CONVERSIONS.with(std::cell::Cell::get), 2);
    }

    #[test]
    fn active_backend_retarget_capability_matches_feature() {
        let cap = active_backend_supports_cmyk_retarget();
        // Little CMS, or the library's own transform under qcms.
        #[cfg(any(feature = "icc-lcms2", feature = "icc-qcms"))]
        assert!(cap, "an ICC build must report retarget capable");
        #[cfg(not(any(feature = "icc-lcms2", feature = "icc-qcms")))]
        assert!(!cap, "a build without ICC must report retarget uncapable");
        assert_eq!(cap, active_backend_supports_srgb_to_cmyk());
    }
}
