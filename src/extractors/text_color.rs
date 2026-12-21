//! The colour a text span reports, for a colour set in any colour space.
//!
//! ISO 32000-1:2008 §8.6.3 and §8.6.8: `cs`/`CS` name either a device space or
//! a resource in the current `/ColorSpace` dictionary (§7.8.3), and `sc`/`scn`
//! give components in that space. A span's colour is reported in sRGB through
//! the colour-space engine the renderer paints with ([`crate::color::space`]):
//! a tint through the Separation or DeviceN tint transform into the alternate
//! space (§8.6.6.4, §8.6.6.5), an index through the Indexed palette into the
//! base space (§8.6.6.3), Lab and the calibrated spaces through CIE XYZ
//! (§8.6.5), an ICCBased space through its embedded profile, or its
//! `/Alternate` when no CMM can use the profile (§8.6.5.5), a device space
//! named inside another through the page's Default* space (§8.6.5.6), and
//! CMYK through the document's output intent. So the colour reported for a
//! span is the colour it is painted in. A Pattern space, and the `/None`
//! colorant, have no colour of their own to report.
//!
//! A space is resolved once per name into a [`ColorSpacePlan`], which keeps
//! the caches its colours share: a tint transform prepared (a sampled
//! function's stream decoded, a calculator program compiled), an embedded
//! profile parsed and its transform built. Each `sc`/`scn` then only
//! converts, so a stream of colour operators costs no decoding per operator.

use crate::color::space::{IccTransformCache, ResolutionContext, SpaceColor, TintProgramCache};
use crate::document::PdfDocument;
use crate::object::Object;

/// A colour converted for reporting: sRGB, and the CMYK it was given as when
/// it was given as CMYK.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReportedColor {
    pub rgb: (f32, f32, f32),
    pub cmyk: Option<(f32, f32, f32, f32)>,
}

/// A colour space resolved for converting components to a reported colour.
pub(crate) enum ColorSpacePlan {
    /// A space whose colours the shared engine resolves.
    Space(Box<SpacePlan>),
    /// A space with no colour to report: Pattern, or only `/None` colorants.
    NoColour,
}

/// A colour space and what its colours share.
pub(crate) struct SpacePlan {
    /// The space, its reference (if it was one) resolved.
    space: Object,
    /// How many components a colour in it has, when that can be told.
    components: Option<usize>,
    /// The page's `/DefaultGray`, `/DefaultRGB` and `/DefaultCMYK` spaces
    /// (§8.6.5.6), for a device family named inside this one.
    defaults: [Option<Object>; 3],
    /// The document's CMYK output intent profile (§14.11.5), read the first
    /// time a colour in this space needs it.
    output_intent: std::sync::OnceLock<Option<std::sync::Arc<crate::color::IccProfile>>>,
    /// The document's shared caches; see [`TextColourCaches`].
    caches: std::sync::Arc<TextColourCaches>,
    /// The space's initial colour, converted on first need: every `cs`
    /// that sets the space sets this colour (§8.6.8), and a stream may set
    /// one space many times.
    initial: std::sync::OnceLock<Option<ReportedColor>>,
}

/// The compiled ICC transforms and tint programs of one document's text
/// colours, shared by every [`ColorSpacePlan`] built for it.
#[derive(Default)]
pub(crate) struct TextColourCaches {
    icc: IccTransformCache,
    functions: TintProgramCache,
}

impl TextColourCaches {
    /// The compiled transform of `profile`, built once for the document.
    pub(crate) fn transform_of(
        &self,
        profile: &std::sync::Arc<crate::color::IccProfile>,
        intent: crate::color::RenderingIntent,
    ) -> std::sync::Arc<crate::color::Transform> {
        self.icc.get_or_build(profile, intent)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl TextColourCaches {
    /// How many ICC transforms the document's text colours have built.
    pub(crate) fn icc_build_count(&self) -> usize {
        self.icc.build_count()
    }

    /// How many CMYK colours the profiles of the document's text colours
    /// have been evaluated at; `None` when the CMM does not tell.
    pub(crate) fn icc_cmyk_profile_evaluations(&self) -> Option<usize> {
        self.icc.cmyk_profile_evaluations()
    }

    /// How many times the document's text colours asked for an ICC
    /// transform, built or found.
    pub(crate) fn icc_lookup_count(&self) -> usize {
        self.icc.lookup_count()
    }
}

impl std::fmt::Debug for ColorSpacePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Space(plan) => write!(f, "Space({:?})", plan.space),
            Self::NoColour => f.write_str("NoColour"),
        }
    }
}

/// A document with no objects, to resolve a space in for a caller that has
/// none (a content stream read without its file): the space's own direct
/// entries are read, and a reference inside it resolves to nothing.
fn no_document() -> &'static PdfDocument {
    static DOC: std::sync::OnceLock<PdfDocument> = std::sync::OnceLock::new();
    DOC.get_or_init(|| {
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let catalog = pdf.len();
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let pages = pdf.len();
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!(
                "xref\n0 3\n0000000000 65535 f \n{catalog:010} 00000 n \n{pages:010} 00000 n \n\
                 trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            )
            .as_bytes(),
        );
        PdfDocument::from_bytes(pdf).expect("an empty document parses")
    })
}

fn resolve(doc: &PdfDocument, obj: &Object) -> Object {
    match obj.as_reference() {
        Some(r) => doc.load_object(r).unwrap_or_else(|_| obj.clone()),
        None => obj.clone(),
    }
}

impl ColorSpacePlan {
    /// Resolve `space`, a colour space object, into a plan, with no Default*
    /// spaces in force. `None` when `space` is not a name or an array; the
    /// caller keeps its fallback.
    pub(crate) fn build(doc: Option<&PdfDocument>, space: &Object) -> Option<Self> {
        Self::build_in(doc, space, Default::default())
    }

    /// [`Self::build`] with the page's `/DefaultGray`, `/DefaultRGB` and
    /// `/DefaultCMYK` colour spaces, each resolved, in force (§8.6.5.6).
    pub(crate) fn build_in(
        doc: Option<&PdfDocument>,
        space: &Object,
        defaults: [Option<Object>; 3],
    ) -> Option<Self> {
        let doc: &PdfDocument = match doc {
            Some(d) => d,
            None => no_document(),
        };
        let space = resolve(doc, space);
        let (family, names) = match &space {
            Object::Name(n) => (n.as_str(), None),
            Object::Array(a) => (a.first()?.as_name()?, a.get(1)),
            _ => return None,
        };
        // A pattern paints by its own machinery; the colorant /None — every
        // colorant /None, for DeviceN — paints nothing (§8.6.6.4, §8.6.6.5).
        let discards = matches!(family, "Separation" | "DeviceN")
            && names.is_some_and(|n| {
                crate::color::space::colorant_names_are_all_none(&resolve(doc, n))
            });
        if family == "Pattern" || discards {
            return Some(Self::NoColour);
        }
        let spaces = std::collections::HashMap::new();
        let components =
            crate::color::space::initial_components(&space, &ResolutionContext::new(doc, &spaces))
                .map(|c| c.len());
        Some(Self::Space(Box::new(SpacePlan {
            space,
            components,
            defaults,
            output_intent: std::sync::OnceLock::new(),
            caches: doc.text_colour_caches(),
            initial: std::sync::OnceLock::new(),
        })))
    }

    /// The colour `c` gives in this space; `None` when it has no colour, when
    /// `c` has fewer components than the space takes, and when the engine
    /// could only approximate it (a profile, palette or tint transform it
    /// cannot read) — the reported colour is never a guess.
    pub(crate) fn convert(&self, doc: Option<&PdfDocument>, c: &[f32]) -> Option<ReportedColor> {
        self.convert_of(doc, c, None)
    }

    /// [`Self::convert`] for a reader who does not read the value when
    /// `unread` is given: a colour that needs a colour transform built and
    /// can report nothing comes back as black, and `unread` is raised. A
    /// colour that could fail or report still goes the whole way, so what is
    /// said about it and whether it is `None` do not change.
    pub(crate) fn convert_of(
        &self,
        doc: Option<&PdfDocument>,
        c: &[f32],
        unread: Option<&std::cell::Cell<bool>>,
    ) -> Option<ReportedColor> {
        let Self::Space(plan) = self else {
            return None;
        };
        if plan.components.is_some_and(|n| c.len() < n) {
            return None;
        }
        let doc: &PdfDocument = match doc {
            Some(d) => d,
            None => no_document(),
        };
        let spaces = std::collections::HashMap::new();
        let approximated = std::cell::Cell::new(false);
        let [gray, rgb, cmyk] = &plan.defaults;
        let ctx = ResolutionContext::new(doc, &spaces)
            .with_output_intent_on_demand(&plan.output_intent)
            .with_defaults(gray.as_ref(), rgb.as_ref(), cmyk.as_ref())
            .with_icc_transform_cache(Some(&plan.caches.icc))
            .with_tint_program_cache(Some(&plan.caches.functions))
            .with_approximation_flag(&approximated)
            .with_colour_values_unread(unread);
        let color = crate::color::space::resolve_space(&plan.space, c, &ctx);
        if approximated.get() {
            return None;
        }
        let rgb = crate::color::space::space_color_rgb(color, &ctx)?;
        let rgb = (rgb.0.clamp(0.0, 1.0), rgb.1.clamp(0.0, 1.0), rgb.2.clamp(0.0, 1.0));
        let cmyk = match color {
            SpaceColor::Cmyk { c, m, y, k } | SpaceColor::IccCmyk { c, m, y, k, .. } => {
                Some((c, m, y, k))
            },
            SpaceColor::Rgb { .. } | SpaceColor::Discard => None,
        };
        Some(ReportedColor { rgb, cmyk })
    }

    /// The initial colour of this space (§8.6.8, Table 74's `cs` row): black
    /// in a device or calibrated space, the full tint of every colorant in a
    /// Separation or DeviceN space, index 0 in an Indexed space, and the
    /// value nearest 0.0 inside a Lab or ICCBased space's ranges. Converted
    /// once for the plan, however often the space is set: a plan is built
    /// for one document, and its colours depend on nothing else.
    pub(crate) fn initial(&self, doc: Option<&PdfDocument>) -> Option<ReportedColor> {
        self.initial_of(doc, None)
    }

    /// [`Self::initial`] for a reader who does not read the value when
    /// `unread` is given (see [`Self::convert_of`]). A value left unworked out
    /// is not kept as the plan's initial colour.
    pub(crate) fn initial_of(
        &self,
        doc: Option<&PdfDocument>,
        unread: Option<&std::cell::Cell<bool>>,
    ) -> Option<ReportedColor> {
        let Self::Space(plan) = self else {
            return None;
        };
        if let (Some(_), None) = (unread, plan.initial.get()) {
            let spaces = std::collections::HashMap::new();
            let resolver: &PdfDocument = match doc {
                Some(d) => d,
                None => no_document(),
            };
            let ctx = ResolutionContext::new(resolver, &spaces);
            let comps = crate::color::space::initial_components(&plan.space, &ctx)?;
            let initial = self.convert_of(doc, &comps, unread);
            if unread.is_none_or(|flag| !flag.get()) {
                let _ = plan.initial.set(initial);
            }
            return initial;
        }
        *plan.initial.get_or_init(|| {
            let spaces = std::collections::HashMap::new();
            let resolver: &PdfDocument = match doc {
                Some(d) => d,
                None => no_document(),
            };
            let ctx = ResolutionContext::new(resolver, &spaces);
            let comps = crate::color::space::initial_components(&plan.space, &ctx)?;
            self.convert(doc, &comps)
        })
    }
}

#[cfg(test)]
#[path = "_tests/text_color__tests.rs"]
mod tests;
