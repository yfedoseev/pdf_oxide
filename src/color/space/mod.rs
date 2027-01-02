//! Colour-space resolution (ISO 32000-1:2008 §8.6): the colour a set of
//! components gives in a colour space.
//!
//! One engine for every reader of a colour — the renderer's fills, strokes
//! and shadings (`rendering::resolution::color`) and the colours reported for
//! text spans and paths (`extractors::text_color`) — so a colour is reported
//! as it is painted. It covers every family §8.6.3 defines: the device
//! families and their `/Default*` substitutes (§8.6.5.6), CalGray, CalRGB and
//! Lab (§8.6.5.2–4), ICCBased through its embedded profile when a CMM can use
//! it and its `/Alternate` otherwise (§8.6.5.5), Indexed palettes (§8.6.6.3),
//! and Separation and DeviceN tint transforms (§8.6.6.4–5) through the shared
//! function evaluator. CMYK is converted through the document's CMYK output
//! intent when it has one (§14.11.5), else the process-ink model.
//!
//! A colour the engine cannot resolve exactly — a profile, palette or tint
//! transform it cannot read, a family §8.6.3 does not define — is drawn in an
//! approximate colour and reported, the same approximation on every path.

mod context;

pub(crate) use context::{
    IccTransformCache, NamedSpaces, ResolutionContext, SharedSpaces, TintProgramCache,
};

use crate::object::Object;

/// How deep colour spaces may nest — an Indexed base, a Separation
/// alternate, an ICCBased alternate, a Default* substitute — before
/// resolution gives up. Legitimate nesting is two or three deep; the bound
/// stops a space that names itself.
const MAX_SPACE_DEPTH: usize = 8;

/// The colour a set of components gives in a colour space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SpaceColor {
    /// An sRGB colour.
    Rgb { r: f32, g: f32, b: f32 },
    /// A colour given as DeviceCMYK, or in an ICCBased CMYK space whose
    /// profile no CMM could use: the four channels, for a reader that keeps
    /// them, and to convert through [`cmyk_to_rgb_via_intent`].
    Cmyk { c: f32, m: f32, y: f32, k: f32 },
    #[cfg_attr(
        not(any(feature = "icc-qcms", feature = "icc-lcms2")),
        allow(dead_code)
    )] // a CMM
    /// An ICCBased CMYK colour converted through its embedded profile: the
    /// profile's sRGB and the channels it was given as.
    IccCmyk {
        r: f32,
        g: f32,
        b: f32,
        c: f32,
        m: f32,
        y: f32,
        k: f32,
    },
    /// Nothing is painted: a Separation of the colorant `/None` or a DeviceN
    /// of only `/None` colorants (§8.6.6.4, §8.6.6.5).
    Discard,
}

/// The colour `components` give in `space`, a colour space object (a name or
/// an array, references inside it resolved as they are reached).
pub(crate) fn resolve_space(
    space: &Object,
    components: &[f32],
    ctx: &ResolutionContext,
) -> SpaceColor {
    resolve_at(space, components, ctx, 0)
}

/// Resolve a Default* colour space standing in for a device family
/// (§8.6.5.6). Inside it, a device family is that family: the substitution is
/// not applied again, so `/DefaultRGB [/DeviceRGB]` or an Indexed space over
/// DeviceRGB does not substitute itself.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // bare device paint
pub(crate) fn resolve_substitute(
    space: &Object,
    components: &[f32],
    ctx: &ResolutionContext,
) -> SpaceColor {
    substitute_at(space, components, ctx, 0)
}

fn substitute_at(
    space: &Object,
    components: &[f32],
    ctx: &ResolutionContext,
    depth: usize,
) -> SpaceColor {
    let inner = ResolutionContext {
        default_gray: None,
        default_rgb: None,
        default_cmyk: None,
        ..*ctx
    };
    resolve_at(space, components, &inner, depth + 1)
}

fn resolve_at(
    space: &Object,
    components: &[f32],
    ctx: &ResolutionContext,
    depth: usize,
) -> SpaceColor {
    if depth >= MAX_SPACE_DEPTH {
        report_unresolved(ctx, "nested", "nesting");
        return first_as_gray(components);
    }
    // A `Name` here is a device family (or a Table 93 abbreviation of one).
    if let Some(name) = space.as_name() {
        if let Some(substitute) = device_default(name, ctx) {
            return substitute_at(substitute, components, ctx, depth);
        }
        return resolve_device_alias(name, components, ctx);
    }
    let Some(arr) = space.as_array() else {
        report_undefined_space(ctx, &format!("{space:?}"));
        return first_as_gray(components);
    };
    let Some(type_name) = arr.first().and_then(|o| o.as_name()) else {
        report_undefined_space(ctx, &format!("{space:?}"));
        return first_as_gray(components);
    };
    // §8.6.5.6: an array naming a device family, `[/DeviceRGB]`, is that
    // family and takes its Default* too.
    if arr.len() == 1 {
        if let Some(substitute) = device_default(type_name, ctx) {
            return substitute_at(substitute, components, ctx, depth);
        }
    }
    match type_name {
        "DeviceGray" | "G" => first_as_gray(components),
        "CalGray" => resolve_calgray(arr, components, ctx),
        "DeviceRGB" | "RGB" => three_as_rgb(components),
        "CalRGB" => resolve_calrgb(arr, components, ctx),
        "Lab" => resolve_lab(arr, components, ctx),
        // §8.6.5.1: CalCMYK is reserved and treated as DeviceCMYK.
        "DeviceCMYK" | "CMYK" | "CalCMYK" => four_as_cmyk_native(components),
        "ICCBased" => resolve_iccbased(arr, components, ctx, depth),
        "Separation" | "DeviceN" => resolve_separation_or_devicen(arr, components, ctx, depth),
        "Indexed" => resolve_indexed(arr, components, ctx, depth),
        // A pattern is painted by the pattern machinery, not resolved here.
        "Pattern" => first_as_gray(components),
        other => {
            report_undefined_space(ctx, other);
            first_as_gray(components)
        },
    }
}

/// An ICCBased colour (§8.6.5.5): through the embedded profile when a CMM can
/// use it, else in the `/Alternate` space, else in the device family of the
/// profile's component count, the components clamped to the stream's
/// `/Range` either way.
fn resolve_iccbased(
    arr: &[Object],
    components: &[f32],
    ctx: &ResolutionContext,
    depth: usize,
) -> SpaceColor {
    // The profile's dictionary, read without its data where it can be: a
    // reader who does not read the value needs no more of the profile, and
    // its data (often hundreds of kilobytes) is loaded only for a colour
    // converted through it. A profile whose dictionary reads but whose data
    // does not load is then reported only where a colour is converted.
    let head = arr
        .get(1)
        .and_then(Object::as_reference)
        .and_then(|r| ctx.doc.profile_dictionary_head(r));
    let loaded = match head {
        Some(_) => None,
        None => {
            let Some(stream) = arr.get(1).and_then(|o| ctx.doc.resolve_shared(o).ok()) else {
                report_unresolved(ctx, "ICCBased", "profile stream");
                return first_as_gray(components);
            };
            Some(stream)
        },
    };
    let Some(dict) = head
        .as_deref()
        .or_else(|| loaded.as_deref().and_then(Object::as_dict))
    else {
        report_unresolved(ctx, "ICCBased", "profile stream");
        return first_as_gray(components);
    };
    let n = dict.get("N").and_then(|o| o.as_integer()).unwrap_or(3);

    // A reader who does not read the value need not have the profile's
    // transform built. Skipped only where every outcome is silent: the profile
    // gives a colour, or the fallback to a device family does.
    if let Some(unread) = ctx.colour_values_unread {
        let enough =
            usize::try_from(n).is_ok_and(|n| matches!(n, 1 | 3 | 4) && components.len() >= n);
        let silent_alternate = match dict.get("Alternate") {
            None => true,
            Some(alternate) => ctx
                .doc
                .resolve_shared(alternate)
                .ok()
                .as_deref()
                .and_then(Object::as_name)
                .is_some_and(|name| matches!(name, "DeviceGray" | "DeviceRGB" | "DeviceCMYK")),
        };
        if enough && silent_alternate {
            unread.set(true);
            return SpaceColor::Rgb {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            };
        }
    }

    // §8.6.5.5: the embedded profile is the space. The document's output
    // intent only stands in when no CMM can use it, which the device-family
    // path below does for CMYK. The CMYK result carries its channels too,
    // so a per-plate reader still sees them.
    #[cfg(any(feature = "icc-qcms", feature = "icc-lcms2"))]
    {
        let reloaded;
        let resolved_stream = match &loaded {
            Some(stream) => stream,
            None => {
                let Some(stream) = arr.get(1).and_then(|o| ctx.doc.resolve_shared(o).ok()) else {
                    report_unresolved(ctx, "ICCBased", "profile stream");
                    return first_as_gray(components);
                };
                reloaded = stream;
                &reloaded
            },
        };
        if let Some(color) = through_embedded_profile(arr, resolved_stream, n, components, ctx) {
            return color;
        }
    }

    // No usable embedded profile. §8.6.5.5: the colour is then in the
    // /Alternate space, its components clamped to /Range — an /Alternate
    // Lab reads L* a* b*, not RGB by /N. Without an /Alternate the default
    // for /N is the device family. Sized by the operands given, never by /N,
    // which a file can set to anything (Table 66 allows 1, 3 or 4).
    let ranges = iccbased_ranges(dict, components.len());
    let clamped: Vec<f32> = components
        .iter()
        .zip(ranges.iter().copied().chain(std::iter::repeat((0.0, 1.0))))
        .map(|(&v, (lo, hi))| v.clamp(lo.min(hi), hi.max(lo)))
        .collect();
    if let Some(alternate) = dict.get("Alternate") {
        let alternate = resolved_or_itself(alternate, ctx);
        // A device family named as the alternate is that family itself:
        // §8.6.5.6 substitutes Default* where a device space is selected,
        // and an ICCBased space's fallback is not such a selection. It is
        // also what a /DefaultCMYK [/ICCBased …] whose profile cannot be
        // used falls back to, which substituting would send round again.
        if let Some(name) = alternate.as_name() {
            return resolve_device_alias(name, &clamped, ctx);
        }
        return resolve_at(&alternate, &clamped, ctx, depth + 1);
    }
    match n {
        1 => first_as_gray(&clamped),
        3 => three_as_rgb(&clamped),
        4 => four_as_cmyk_native(&clamped),
        _ => first_as_gray(&clamped),
    }
}

/// An ICCBased colour through its embedded profile and the context's CMM,
/// for a gray, RGB or CMYK profile with as many components as it takes;
/// `None` when the profile cannot be parsed or no CMM can use it. The
/// compiled transform is shared through the context's cache, and the
/// parsed profile too: an indirect stream's by its reference, a direct one by
/// its content.
#[cfg(any(feature = "icc-qcms", feature = "icc-lcms2"))]
fn through_embedded_profile(
    arr: &[Object],
    stream: &Object,
    n: i64,
    components: &[f32],
    ctx: &ResolutionContext,
) -> Option<SpaceColor> {
    let n = u8::try_from(n).ok().filter(|n| matches!(n, 1 | 3 | 4))?;
    if components.len() < usize::from(n) {
        return None;
    }
    let parse = || {
        #[cfg(test)]
        tests::PROFILE_PARSES.with(|n| n.set(n.get() + 1));
        let stated = arr.get(1).filter(|stated| stated.as_reference().is_some());
        let bytes = ctx.doc.stream_data_at(stated.unwrap_or(stream)).ok()?;
        crate::color::IccProfile::parse(bytes, n).map(std::sync::Arc::new)
    };
    let profile = match (ctx.icc_transform_cache, arr.get(1).and_then(Object::as_reference)) {
        (Some(cache), Some(key)) => cache.profile(key, n, parse)?,
        (Some(cache), None) => cache.direct_profile(stream, n, parse)?,
        (None, _) => parse()?,
    };
    let transform: std::sync::Arc<crate::color::Transform> = match ctx.icc_transform_cache {
        Some(cache) => cache.get_or_build(&profile, ctx.rendering_intent),
        None => std::sync::Arc::new(crate::color::Transform::new_srgb_target(
            std::sync::Arc::clone(&profile),
            ctx.rendering_intent,
        )),
    };
    if !transform.has_cmm() {
        return None;
    }
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    let unit = |v: u8| f32::from(v) / 255.0;
    match n {
        4 => {
            let [c, m, y, k] = [0, 1, 2, 3].map(|i| components[i].clamp(0.0, 1.0));
            let rgb = transform.convert_cmyk_pixel(q(c), q(m), q(y), q(k));
            Some(SpaceColor::IccCmyk {
                r: unit(rgb[0]),
                g: unit(rgb[1]),
                b: unit(rgb[2]),
                c,
                m,
                y,
                k,
            })
        },
        3 => {
            let rgb = transform.convert_rgb_buffer(&[
                q(components[0]),
                q(components[1]),
                q(components[2]),
            ]);
            (rgb.len() >= 3).then(|| SpaceColor::Rgb {
                r: unit(rgb[0]),
                g: unit(rgb[1]),
                b: unit(rgb[2]),
            })
        },
        _ => {
            let rgb = transform.convert_gray_buffer(&[q(components[0])]);
            (rgb.len() >= 3).then(|| SpaceColor::Rgb {
                r: unit(rgb[0]),
                g: unit(rgb[1]),
                b: unit(rgb[2]),
            })
        },
    }
}

/// Whether every colorant name in a `/Separation` or `/DeviceN` array is
/// the reserved name `/None`.
///
/// `/Separation` carries one name at index 1; `/DeviceN` carries an array of
/// names there. Both are answered here because §8.6.6.5 says they are the
/// same case: a DeviceN whose names are *all* None "shall always discard its
/// output, just the same as a Separation colour space for None".
///
/// An **empty** `/DeviceN` name array returns false. "All of nothing" is
/// vacuously true and would discard the paint, but the clause's own next
/// sentence — "Reversion shall occur only if at least one colour component
/// (other than None) is specified" — is written about arrays that have
/// components. An empty array is malformed rather than all-None.
pub(crate) fn colorant_names_are_all_none(names: &Object) -> bool {
    match names {
        Object::Name(n) => n == "None",
        Object::Array(names) => {
            !names.is_empty()
                && names
                    .iter()
                    .all(|o| o.as_name().is_some_and(|n| n == "None"))
        },
        _ => false,
    }
}

/// A Separation or DeviceN colour (§8.6.6.4, §8.6.6.5): the tints through the
/// tint transform into the alternate space. The colorant `/None` — every
/// colorant `/None`, for DeviceN — paints nothing and never reverts to the
/// alternate. A space without an alternate or a usable tint transform is
/// drawn as the grey `1 − tint` ("more ink is darker") and reported.
fn resolve_separation_or_devicen(
    arr: &[Object],
    components: &[f32],
    ctx: &ResolutionContext,
    depth: usize,
) -> SpaceColor {
    if components.is_empty() {
        return SpaceColor::Rgb {
            r: 0.0,
            g: 0.0,
            b: 0.0,
        };
    }
    // §7.3.10: the names may be an indirect object. They are not copied: this is asked for
    // each colour of a shading, and the file may name any number.
    let names = arr.get(1).and_then(|o| ctx.doc.resolve_shared(o).ok());
    let names = names.as_deref();
    let count = names.and_then(Object::as_array).map_or(1, Vec::len);
    let is_within_limits = count <= crate::limits::MAX_COLOUR_COMPONENTS;
    if is_within_limits && names.is_some_and(colorant_names_are_all_none) {
        return SpaceColor::Discard;
    }
    let family = arr
        .first()
        .and_then(|o| o.as_name())
        .unwrap_or("Separation");
    let invert_tint_fallback = |components: &[f32]| -> SpaceColor {
        report_unresolved(ctx, family, "tint transform or alternate space");
        let t = components.first().copied().unwrap_or(0.0);
        let g = (1.0 - t).clamp(0.0, 1.0);
        SpaceColor::Rgb { r: g, g, b: g }
    };
    // §8.6.6.5: a colour in a DeviceN space gives one tint per colorant.
    // Fewer leave colorants with no tint, and the colour is not the space's.
    let colorants = match family {
        "DeviceN" => count,
        _ => 1,
    };
    if components.len() < colorants || !is_within_limits {
        return invert_tint_fallback(components);
    }
    let (Some(alt_cs_obj), Some(func_obj)) = (arr.get(2), arr.get(3)) else {
        return invert_tint_fallback(components);
    };
    // The alternate colour space may itself be an indirect reference.
    let Ok(alt_cs_resolved) = ctx.doc.resolve_shared(alt_cs_obj) else {
        return invert_tint_fallback(components);
    };
    let Some(altspace_values) = eval_tint_transform(func_obj, components, ctx) else {
        return invert_tint_fallback(components);
    };
    let alt_cs_name = alt_cs_resolved.as_name();
    // §8.6.5.6: a device-family alternate takes the current Default*.
    if let Some(substitute) = alt_cs_name.and_then(|n| device_default(n, ctx)) {
        return substitute_at(substitute, &altspace_values, ctx, depth);
    }
    // The composite colour is the alternate-space value converted (§8.6.6.4):
    // a CMYK alternate goes to RGB here, through the output intent, so the
    // alternate's channels are not taken for the source's own.
    match alt_cs_name {
        Some("DeviceCMYK") | Some("CMYK") if altspace_values.len() >= 4 => {
            four_as_cmyk(&altspace_values, ctx)
        },
        Some("DeviceRGB") | Some("RGB") if altspace_values.len() >= 3 => {
            three_as_rgb(&altspace_values)
        },
        Some("DeviceGray") | Some("G") if !altspace_values.is_empty() => {
            first_as_gray(&altspace_values)
        },
        _ => {
            if let Object::Array(_) = &*alt_cs_resolved {
                resolve_at(&alt_cs_resolved, &altspace_values, ctx, depth + 1)
            } else {
                first_as_gray(&altspace_values)
            }
        },
    }
}

/// `object`, or the object it refers to, without a copy: a colour is asked for often. A
/// reference that does not load stands for itself.
fn resolved_or_itself<'a>(
    object: &'a Object,
    ctx: &ResolutionContext,
) -> crate::document::Resolved<'a> {
    let resolved = ctx.doc.resolve_shared(object);
    resolved.unwrap_or(crate::document::Resolved::Borrowed(object))
}

/// The palette of an Indexed space whose lookup table is the stream `lookup` is or refers
/// to, decoded once for the context's cache. `None` where it cannot be read.
fn palette_of_stream(lookup: &Object, ctx: &ResolutionContext) -> Option<std::sync::Arc<[u8]>> {
    // §8.6.6.3: 256 entries at most, each of a byte per component.
    const MAX_PALETTE_BYTES: usize = 256 * crate::limits::MAX_COLOUR_COMPONENTS;
    let read = || {
        #[cfg(test)]
        PALETTES_READ.with(|n| n.set(n.get() + 1));
        let mut bytes = ctx.doc.stream_data_at(lookup).ok()?;
        bytes.truncate(MAX_PALETTE_BYTES);
        Some(bytes.into())
    };
    match (ctx.tint_program_cache, lookup.as_reference()) {
        (Some(cache), Some(key)) => cache.palette(key, read),
        _ => read(),
    }
}

/// An Indexed colour (§8.6.6.3): the palette entry at the index, rounded and
/// clamped to `0..=hival`, each byte scaled to its base component's range,
/// in the base space.
fn resolve_indexed(
    arr: &[Object],
    components: &[f32],
    ctx: &ResolutionContext,
    depth: usize,
) -> SpaceColor {
    if components.is_empty() {
        return SpaceColor::Rgb {
            r: 0.0,
            g: 0.0,
            b: 0.0,
        };
    }
    if arr.len() < 4 {
        report_unresolved(ctx, "Indexed", "palette");
        return first_as_gray(components);
    }
    let base = resolved_or_itself(&arr[1], ctx);
    let hival = resolved_or_itself(&arr[2], ctx)
        .as_integer()
        .unwrap_or(0)
        .clamp(0, 255) as usize;
    // §8.6.6.3: the index "should be an integer in the range 0 to hival. If
    // the value is a real number, it shall be rounded to the nearest
    // integer; if it is outside the range 0 to hival, it shall be adjusted
    // to the nearest value within that range."
    let idx = (components[0].round().max(0.0) as usize).min(hival);
    let lookup = resolved_or_itself(&arr[3], ctx);
    let of_stream;
    let palette: &[u8] = match &*lookup {
        Object::String(bytes) => bytes,
        Object::Stream { .. } => match palette_of_stream(&arr[3], ctx) {
            Some(bytes) => {
                of_stream = bytes;
                &of_stream
            },
            None => {
                report_unresolved(ctx, "Indexed", "palette");
                return first_as_gray(components);
            },
        },
        _ => {
            report_unresolved(ctx, "Indexed", "palette");
            return first_as_gray(components);
        },
    };
    let n = base_component_count(&base, ctx);
    if n == 0 {
        report_unresolved(ctx, "Indexed", "palette");
        return first_as_gray(components);
    }
    // §8.6.6.3: the lookup holds m × (hival + 1) bytes. An entry past a
    // short palette reads its missing bytes as zeros, as pdf.js does,
    // rather than a grey taken from the index.
    let off = idx * n;
    let entry: Vec<u8> = (off..off + n)
        .map(|i| palette.get(i).copied().unwrap_or(0))
        .collect();
    // §8.6.6.3: "Each byte shall be an unsigned integer in the range 0 to
    // 255 that shall be scaled to the range of the corresponding colour
    // component in the base colour space".
    let ranges = base_component_ranges(&base, ctx, n);
    let base_components: Vec<f32> = entry
        .iter()
        .zip(ranges)
        .map(|(b, (lo, hi))| lo + f32::from(*b) / 255.0 * (hi - lo))
        .collect();
    resolve_at(&base, &base_components, ctx, depth + 1)
}

/// §8.6.5.2: a CalGray component A is A^Gamma times the /WhitePoint in XYZ,
/// converted to sRGB.
fn resolve_calgray(arr: &[Object], components: &[f32], ctx: &ResolutionContext) -> SpaceColor {
    let dict = arr.get(1).and_then(|d| ctx.doc.resolve_shared(d).ok());
    let Some(dict) = dict.as_deref().and_then(Object::as_dict) else {
        return first_as_gray(components);
    };
    let g = components.first().copied().unwrap_or(0.0);
    let (x, y, z) = crate::color::CalGray::from_dict(Some(dict)).to_xyz(g);
    let (r, g, b) = crate::color::xyz_to_srgb(x, y, z);
    clamped_rgb(r, g, b)
}

/// §8.6.5.3 CalRGB: `/Gamma`, then `/Matrix`, then XYZ to sRGB.
fn resolve_calrgb(arr: &[Object], components: &[f32], ctx: &ResolutionContext) -> SpaceColor {
    let [a, b, c] = match components {
        [a, b, c, ..] => [*a, *b, *c],
        _ => return first_as_gray(components),
    };
    let dict = arr.get(1).map(|o| resolved_or_itself(o, ctx));
    // Table 64 defaults: Gamma [1 1 1], Matrix the identity.
    let (x, y, z) =
        crate::color::CalRgb::from_dict(dict.as_deref().and_then(Object::as_dict)).to_xyz(a, b, c);
    let (r, g, b) = crate::color::xyz_to_srgb(x, y, z);
    clamped_rgb(r, g, b)
}

/// §8.6.5.4 Lab through [`crate::color::Lab`], components clipped to their
/// ranges.
fn resolve_lab(arr: &[Object], components: &[f32], ctx: &ResolutionContext) -> SpaceColor {
    // §7.3.10: the dictionary may be an indirect object.
    let dict = arr.get(1).and_then(|d| ctx.doc.resolve_shared(d).ok());
    let (Some(dict), [l, a, b, ..]) = (dict.as_deref().and_then(Object::as_dict), components)
    else {
        return first_as_gray(components);
    };
    let (r, g, b) = crate::color::Lab::from_dict(Some(dict)).to_srgb(*l, *a, *b);
    SpaceColor::Rgb { r, g, b }
}

/// The `(min, max)` range of each component of an `/Indexed` base space, which
/// is what §8.6.6.3 scales a palette byte into: Lab's L* 0..100 and a*, b*
/// over its `/Range`, an ICCBased stream's `/Range`, 0..1 otherwise.
fn base_component_ranges(base: &Object, ctx: &ResolutionContext, n: usize) -> Vec<(f32, f32)> {
    let family = base.as_name().or_else(|| {
        base.as_array()
            .and_then(|a| a.first())
            .and_then(|o| o.as_name())
    });
    let param = || {
        base.as_array()
            .and_then(|a| a.get(1))
            .map(|o| resolved_or_itself(o, ctx))
    };
    match family {
        Some("Lab") if n == 3 => {
            let dict = param();
            let [amin, amax, bmin, bmax] =
                crate::color::lab_range(dict.as_deref().and_then(Object::as_dict));
            // §8.6.5.4: "The range of the first (L*) component shall be 0 to 100".
            vec![(0.0, 100.0), (amin, amax), (bmin, bmax)]
        },
        Some("ICCBased") if base.as_array().is_some() => {
            match param().as_deref().and_then(Object::as_dict) {
                Some(dict) => iccbased_ranges(dict, n),
                None => vec![(0.0, 1.0); n],
            }
        },
        _ => vec![(0.0, 1.0); n],
    }
}

/// An ICCBased stream's `/Range` (§8.6.5.5, Table 66): `[min0 max0 …]`, one
/// pair per component, default 0..1 for each. `n` is capped at the 32
/// components the colour operators can carry, since a caller may take it
/// from a file's `/N`.
pub(crate) fn iccbased_ranges(
    dict: &std::collections::HashMap<String, Object>,
    n: usize,
) -> Vec<(f32, f32)> {
    let n = n.min(32);
    let num = |o: &Object| match o {
        Object::Integer(i) => Some(*i as f32),
        Object::Real(r) => Some(*r as f32),
        _ => None,
    };
    let values: Option<Vec<f32>> = dict
        .get("Range")
        .and_then(|o| o.as_array())
        .filter(|a| a.len() == 2 * n)
        .and_then(|a| a.iter().map(num).collect());
    match values {
        Some(v) if v.iter().all(|x| x.is_finite()) => v
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[lo, hi]| (lo, hi))
            .collect(),
        _ => vec![(0.0, 1.0); n],
    }
}

/// Number of colour components the base of an `/Indexed` space takes.
///
/// Only the families a palette base may legally be (§8.6.6.3 excludes
/// `/Pattern` and another `/Indexed`); anything unrecognised answers 0 so the
/// caller can fall back rather than index a palette with the wrong stride.
fn base_component_count(base: &Object, ctx: &ResolutionContext) -> usize {
    if let Some(name) = base.as_name() {
        return match name {
            "DeviceGray" | "G" | "CalGray" => 1,
            "DeviceRGB" | "RGB" | "CalRGB" | "Lab" => 3,
            "DeviceCMYK" | "CMYK" => 4,
            _ => 0,
        };
    }
    let Some(arr) = base.as_array() else {
        return 0;
    };
    match arr.first().and_then(|o| o.as_name()) {
        Some("DeviceGray" | "G" | "CalGray") => 1,
        Some("DeviceRGB" | "RGB" | "CalRGB" | "Lab") => 3,
        Some("DeviceCMYK" | "CMYK" | "CalCMYK") => 4,
        Some("ICCBased") => arr
            .get(1)
            .map(|o| resolved_or_itself(o, ctx))
            .and_then(|st| {
                st.as_dict()
                    .and_then(|d| d.get("N").and_then(|n| n.as_integer()))
            })
            .map(|n| n.clamp(0, 4) as usize)
            .unwrap_or(0),
        Some("Separation") => 1,
        // §7.3.10: the names array may be indirect.
        Some("DeviceN") => arr
            .get(1)
            .and_then(|o| ctx.doc.resolve_shared(o).ok())
            .and_then(|o| o.as_array().map(Vec::len))
            .filter(|&colorants| colorants <= crate::limits::MAX_COLOUR_COMPONENTS)
            .unwrap_or(0),
        _ => 0,
    }
}

/// The current resource dictionary's Default* space for a device family
/// named where a colour space is selected — an Indexed base, a Separation or
/// DeviceN alternate, a Pattern's underlying space, an `SCN` space (ISO
/// 32000-1:2008 §8.6.5.6). Only an array counts: an entry that is itself a
/// device name (`/DefaultGray /DeviceGray`) is the family it would replace.
pub(crate) fn device_default<'a>(name: &str, ctx: &ResolutionContext<'a>) -> Option<&'a Object> {
    let substitute = match name {
        "DeviceGray" | "G" => ctx.default_gray,
        "DeviceRGB" | "RGB" => ctx.default_rgb,
        "DeviceCMYK" | "CMYK" => ctx.default_cmyk,
        _ => None,
    }?;
    substitute.as_array().map(|_| substitute)
}

/// A device family (or abbreviation) named directly, by its arity. A name
/// that is no family is reported and drawn as grey from its first component.
pub(crate) fn resolve_device_alias(
    name: &str,
    components: &[f32],
    ctx: &ResolutionContext,
) -> SpaceColor {
    match name {
        "DeviceGray" | "G" | "CalGray" => first_as_gray(components),
        "DeviceRGB" | "RGB" | "CalRGB" => three_as_rgb(components),
        "DeviceCMYK" | "CMYK" => four_as_cmyk_native(components),
        // A pattern is painted by the pattern machinery, not resolved here.
        "Pattern" => first_as_gray(components),
        other => {
            report_undefined_space(ctx, other);
            first_as_gray(components)
        },
    }
}

/// A colour space the file defines but no reader can resolve exactly — its
/// ICC profile, tint transform or palette — is drawn in an approximate colour
/// so the page still renders, and reported: the colour drawn is not the
/// file's. One message per kind of failure, so a page painting it a thousand
/// times raises it once.
///
/// A caller that asked to be told ([`ResolutionContext::with_approximation_flag`])
/// is told instead, and reports in its own terms.
fn report_unresolved(ctx: &ResolutionContext, space: &str, part: &str) {
    if let Some(flag) = ctx.approximated {
        flag.set(true);
        return;
    }
    crate::extractors::warnings::report_content_skipped(format!(
        "{space} colour space whose {part} could not be read; its paint is drawn in an \
         approximate colour"
    ));
}

/// Report a colour space that is not one §8.6.3 defines — a family it does
/// not name, or an entry that is not a colour space at all — whose paint is
/// therefore drawn as the first component in grey. Repeats collapse in the
/// sink.
fn report_undefined_space(ctx: &ResolutionContext, what: &str) {
    if let Some(flag) = ctx.approximated {
        flag.set(true);
        return;
    }
    crate::extractors::warnings::report_content_skipped(format!(
        "colour space {what} is not one ISO 32000-1:2008 §8.6.3 defines; its paint is drawn as \
         grey from the first component instead"
    ));
}

fn clamped_rgb(r: f32, g: f32, b: f32) -> SpaceColor {
    SpaceColor::Rgb {
        r: r.clamp(0.0, 1.0),
        g: g.clamp(0.0, 1.0),
        b: b.clamp(0.0, 1.0),
    }
}

/// The first component as a grey, the approximation for a colour that cannot
/// be resolved in its own space.
pub(crate) fn first_as_gray(components: &[f32]) -> SpaceColor {
    let g = components.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
    SpaceColor::Rgb { r: g, g, b: g }
}

/// The first three components as RGB, degrading to [`first_as_gray`] when
/// the operand supplies fewer.
///
/// The arity check lives here rather than at the call sites because the
/// declared family of a colour space and the operand count the content
/// stream supplies are independent: a page may declare
/// `/DefaultGray [/DeviceCMYK]` and then paint with a one-operand `g`.
pub(crate) fn three_as_rgb(components: &[f32]) -> SpaceColor {
    match components {
        [r, g, b, ..] => clamped_rgb(*r, *g, *b),
        _ => first_as_gray(components),
    }
}

/// A 4-component CMYK alternate converted to RGB through the context: the
/// document's `/OutputIntents` CMYK profile when present, otherwise the
/// process-ink conversion. Used by the Separation / DeviceN alternate-CMYK
/// projection, whose channels are not the source's own.
fn four_as_cmyk(components: &[f32], ctx: &ResolutionContext) -> SpaceColor {
    let (r, g, b) =
        cmyk_to_rgb_via_intent(components[0], components[1], components[2], components[3], ctx);
    SpaceColor::Rgb { r, g, b }
}

/// A native CMYK colour, degrading to [`first_as_gray`] when the operand
/// supplies fewer than four components. See [`three_as_rgb`] for why the
/// arity check belongs to the helper and not to its callers.
pub(crate) fn four_as_cmyk_native(components: &[f32]) -> SpaceColor {
    match components {
        [c, m, y, k, ..] => SpaceColor::Cmyk {
            c: c.clamp(0.0, 1.0),
            m: m.clamp(0.0, 1.0),
            y: y.clamp(0.0, 1.0),
            k: k.clamp(0.0, 1.0),
        },
        _ => first_as_gray(components),
    }
}

/// CMYK to sRGB through the context: the document's `/OutputIntents` CMYK
/// profile when it has one (§14.11.5), converted by the CMM at the active
/// rendering intent with the compiled transform shared through the cache;
/// otherwise the process-ink model ([`crate::color::cmyk_to_rgb`]), the same
/// conversion the renderer, image and extraction paths use, so a CMYK colour
/// resolves identically everywhere.
///
/// An embedded ICCBased CMYK profile takes precedence and is applied before
/// this ([`resolve_space`]); a page's `/DefaultCMYK` replaces a device CMYK
/// colour before it reaches here.
pub(crate) fn cmyk_to_rgb_via_intent(
    c: f32,
    m: f32,
    y: f32,
    k: f32,
    ctx: &ResolutionContext<'_>,
) -> (f32, f32, f32) {
    // A reader who will not read the value needs to know only that a profile
    // would convert it, not the profile: it is not decoded or parsed for
    // that.
    if let (Some(unread), true) = (ctx.colour_values_unread, ctx.has_output_intent()) {
        unread.set(true);
        return (0.0, 0.0, 0.0);
    }
    #[cfg(any(feature = "icc-qcms", feature = "icc-lcms2"))]
    if let Some(profile) = ctx.output_intent() {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let rgb = match ctx.icc_transform_cache {
            Some(cache) => cache
                .get_or_build(profile, ctx.rendering_intent)
                .convert_cmyk_pixel(q(c), q(m), q(y), q(k)),
            None => crate::color::Transform::new_srgb_target(
                std::sync::Arc::clone(profile),
                ctx.rendering_intent,
            )
            .convert_cmyk_pixel(q(c), q(m), q(y), q(k)),
        };
        return (f32::from(rgb[0]) / 255.0, f32::from(rgb[1]) / 255.0, f32::from(rgb[2]) / 255.0);
    }
    let _ = ctx;
    crate::color::cmyk_to_rgb(c, m, y, k)
}

/// The sRGB of a resolved colour: CMYK through [`cmyk_to_rgb_via_intent`],
/// `None` for a colour that paints nothing.
pub(crate) fn space_color_rgb(
    color: SpaceColor,
    ctx: &ResolutionContext,
) -> Option<(f32, f32, f32)> {
    match color {
        SpaceColor::Rgb { r, g, b } | SpaceColor::IccCmyk { r, g, b, .. } => Some((r, g, b)),
        SpaceColor::Cmyk { c, m, y, k } => Some(cmyk_to_rgb_via_intent(c, m, y, k, ctx)),
        SpaceColor::Discard => None,
    }
}

#[cfg(test)]
thread_local! {
    static TINT_EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Palettes this thread has read from a stream.
    static PALETTES_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_tint_evaluations() {
    TINT_EVALUATIONS.with(|n| n.set(0));
}

/// Tint transforms this thread has evaluated since the last reset.
#[cfg(test)]
pub(crate) fn tint_evaluations() -> usize {
    TINT_EVALUATIONS.with(std::cell::Cell::get)
}

/// Evaluate the tint transform `function` of a Separation or DeviceN space at
/// `tints` (§8.6.6.4, §8.6.6.5) through the shared function evaluator.
///
/// The function is prepared once per cache: kept whole by its object
/// reference when it is indirect, as a sampled function's stream must be,
/// or, for a calculator stream given directly, by its program's text.
/// Without a cache it is prepared per call. An indirect function's result is
/// kept for each tint, as a page sets the same few again and again: the result
/// depends on nothing but the function and the tints. `None` when the function
/// cannot be evaluated; the caller reports and falls back.
pub(crate) fn eval_tint_transform(
    function: &Object,
    tints: &[f32],
    ctx: &ResolutionContext,
) -> Option<Vec<f32>> {
    use crate::functions::pdf_function::{
        eval_pdf_function, prepare_named, PreparedFunction, Room,
    };
    if let (Some(cache), Some(key)) = (ctx.tint_program_cache, function.as_reference()) {
        if let Some(known) = cache.evaluated(key, tints) {
            return Some(known);
        }
    }
    #[cfg(test)]
    TINT_EVALUATIONS.with(|n| n.set(n.get() + 1));
    let resolved = ctx.doc.resolve_shared(function).ok()?;
    let prepare = || -> PreparedFunction {
        let calculator = ctx.tint_program_cache.and_then(|cache| {
            let dict = resolved.as_dict()?;
            if dict.get("FunctionType").and_then(Object::as_integer) != Some(4) {
                return None;
            }
            let bytes = ctx.doc.stream_data_at(function).ok()?;
            cache.get_or_compile(&bytes)
        });
        match calculator {
            Some(program) => PreparedFunction::Calculator(program),
            // What is prepared for a reference is kept; for a function given
            // directly it is not.
            None => match (ctx.tint_program_cache, function.as_reference()) {
                (Some(cache), Some(_)) => prepare_named(function, ctx.doc, cache.room()),
                _ => prepare_named(function, ctx.doc, &Room::default()),
            },
        }
    };
    match (ctx.tint_program_cache, function.as_reference()) {
        (Some(cache), Some(key)) => {
            let prepared = cache.prepared(key, prepare);
            let out = eval_pdf_function(&resolved, ctx.doc, tints, &prepared)?;
            cache.keep_evaluated(key, tints, &out);
            Some(out)
        },
        _ => eval_pdf_function(&resolved, ctx.doc, tints, &prepare()),
    }
}

/// The components of a space's initial colour, which `cs`/`CS` set (§8.6.8,
/// Table 74's `cs` row): 0.0 for every component of DeviceGray, DeviceRGB,
/// CalGray and CalRGB; `[0 0 0 1]` for DeviceCMYK; 0.0 for a Lab or ICCBased
/// component unless that falls outside the space's `/Range`, in which case
/// the nearest valid value — except an ICCBased CMYK space, which starts at
/// black like DeviceCMYK; index 0 for Indexed; tint 1.0 for every colorant
/// of a Separation or DeviceN space. `None` for a space whose components
/// cannot be counted, and for Pattern, whose initial colour paints nothing.
pub(crate) fn initial_components(space: &Object, ctx: &ResolutionContext) -> Option<Vec<f32>> {
    let nearest_to_zero = |(lo, hi): (f32, f32)| 0.0f32.max(lo.min(hi)).min(hi.max(lo));
    if let Some(name) = space.as_name() {
        return match name {
            "DeviceGray" | "G" | "CalGray" => Some(vec![0.0]),
            "DeviceRGB" | "RGB" | "CalRGB" => Some(vec![0.0; 3]),
            "DeviceCMYK" | "CMYK" => Some(vec![0.0, 0.0, 0.0, 1.0]),
            _ => None,
        };
    }
    let arr = space.as_array()?;
    let param = |i: usize| arr.get(i).map(|o| resolved_or_itself(o, ctx));
    match arr.first()?.as_name()? {
        "DeviceGray" | "G" | "CalGray" | "Indexed" => Some(vec![0.0]),
        "DeviceRGB" | "RGB" | "CalRGB" => Some(vec![0.0; 3]),
        "DeviceCMYK" | "CMYK" | "CalCMYK" => Some(vec![0.0, 0.0, 0.0, 1.0]),
        "Lab" => {
            let dict = param(1);
            let [amin, amax, bmin, bmax] =
                crate::color::lab_range(dict.as_deref().and_then(Object::as_dict));
            Some(vec![
                0.0,
                nearest_to_zero((amin, amax)),
                nearest_to_zero((bmin, bmax)),
            ])
        },
        "ICCBased" => {
            // The profile's dictionary says how many components it takes and
            // their ranges; its data (often hundreds of kilobytes) is read
            // only where a colour is converted through it.
            let head = arr
                .get(1)
                .and_then(Object::as_reference)
                .and_then(|r| ctx.doc.profile_dictionary_head(r));
            let stream;
            let dict = match &head {
                Some(dict) => dict.as_ref(),
                None => {
                    stream = param(1)?;
                    stream.as_dict()?
                },
            };
            let n = usize::try_from(dict.get("N")?.as_integer()?)
                .ok()
                .filter(|n| (1..=32).contains(n))?;
            // A CMYK profile starts at black, as DeviceCMYK does, the reading
            // pdf.js and MuPDF give it; Table 74's all-zero start would be
            // the paper colour.
            if n == 4 {
                return Some(vec![0.0, 0.0, 0.0, 1.0]);
            }
            Some(
                iccbased_ranges(dict, n)
                    .into_iter()
                    .map(nearest_to_zero)
                    .collect(),
            )
        },
        "Separation" => Some(vec![1.0]),
        "DeviceN" => {
            let n = param(1)?.as_array()?.len();
            (1..=32).contains(&n).then(|| vec![1.0; n])
        },
        _ => None,
    }
}

#[cfg(test)]
#[path = "_tests/mod__tests.rs"]
pub(crate) mod tests;
