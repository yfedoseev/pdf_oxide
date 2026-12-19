//! PDF functions (ISO 32000-1:2008 §7.10): one evaluator for every function
//! type — 0 (sampled), 2 (exponential), 3 (stitching) and 4 (PostScript
//! calculator) — and for arrays of functions.
//!
//! Shadings, soft-mask transfer functions and backdrops, and the tint
//! transforms of Separation and DeviceN colour spaces all evaluate through
//! it, so every function type works on every path.

use crate::document::PdfDocument;
use crate::object::Object;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Numeric coercion for `Object` (Integer or Real → f32; else 0).
fn num(o: &Object) -> f32 {
    o.as_real()
        .map(|v| v as f32)
        .or_else(|| o.as_integer().map(|i| i as f32))
        .unwrap_or(0.0)
}

// ===========================================================================
// PDF function evaluation (Types 0, 2, 3, 4) — used by `/Function`-driven
// mesh colours and by Type 1 function-based shadings.
// ===========================================================================

/// Everything about a `/Function` that does not depend on the input point,
/// worked out once instead of once per evaluation.
///
/// A shading evaluates its function at every grid point — up to 129x129 for a
/// Type 1 shading — and a `/Separation` or `/DeviceN` tint transform runs once
/// per *pixel*. Anything recomputed inside that loop has its cost multiplied by
/// the grid or the image.
///
/// Type 0's sample stream was already hoisted this way. Type 4 was not: it
/// decoded **and recompiled** its PostScript program on every call, against the
/// explicit advice on [`crate::functions::Program`] to compile once and evaluate
/// many times. Table 79 makes that half the cases rather than a corner: a Type 1
/// `/Function` must be 2-in and types 2 and 3 must be 1-in, so a non-array
/// function reaching a mesh is essentially always type 0 or type 4.
///
/// The tree mirrors the function object's own shape, so the array form — which
/// got no benefit from the type-0 hoist either, and cost n times the old price —
/// is covered by construction.
pub(crate) enum PreparedFunction {
    /// A type 0 function's decoded sample stream.
    Sampled(Vec<u8>),
    /// A type 4 function's compiled program, shared with whatever cache
    /// compiled it.
    Calculator(std::sync::Arc<crate::functions::Program>),
    /// An array of single-output functions, one entry each, prepared on its
    /// first evaluation.
    Array(Vec<OnceLock<PreparedFunction>>),
    /// A type 3 function's `/Functions`, one entry each, prepared on its
    /// first evaluation: a stitched sampled or calculator function is decoded
    /// or compiled once, and only when an input falls in its sub-domain.
    Stitched(Vec<OnceLock<PreparedFunction>>),
    /// Type 2, and anything unrecognised: nothing to hoist.
    Nothing,
}

/// Prepare a resolved `/Function` object: decode a sampled function's stream
/// or compile a calculator's program, once.
///
/// Preparation is keyed on the function object, never on the input point, which
/// is exactly the property that makes reuse across evaluations sound: neither a
/// decoded sample stream nor a compiled program depends on where it is
/// evaluated. A failure to decode or compile is not fatal here — it yields
/// [`PreparedFunction::Nothing`] and the evaluator falls back to its per-call
/// path, which reports the error as it always did.
///
/// The members of an array or a stitching function are prepared on their
/// first evaluation rather than here. A stitching function may list many
/// pieces, nest further, or repeat one large sampled function; preparing them
/// all up front decodes every piece, where evaluation reaches only the pieces
/// its inputs fall in. Lazily, each piece is decoded at most once and only if
/// it is used.
pub(crate) fn prepare_function(func: &Object, doc: &PdfDocument) -> PreparedFunction {
    fn unprepared(n: usize) -> Vec<OnceLock<PreparedFunction>> {
        (0..n).map(|_| OnceLock::new()).collect()
    }
    if let Object::Array(arr) = func {
        return PreparedFunction::Array(unprepared(arr.len()));
    }
    let Some(dict) = func.as_dict() else {
        return PreparedFunction::Nothing;
    };
    match dict_int(dict, "FunctionType", doc) {
        Some(0) => match func.decode_stream_data() {
            Ok(bytes) => PreparedFunction::Sampled(bytes),
            Err(_) => PreparedFunction::Nothing,
        },
        Some(4) => match func
            .decode_stream_data()
            .ok()
            .and_then(|bytes| crate::functions::Program::compile(&bytes).ok())
        {
            Some(program) => PreparedFunction::Calculator(std::sync::Arc::new(program)),
            None => PreparedFunction::Nothing,
        },
        Some(3) => match dict_array(dict, "Functions", doc) {
            Some(functions) => PreparedFunction::Stitched(unprepared(functions.len())),
            None => PreparedFunction::Nothing,
        },
        _ => PreparedFunction::Nothing,
    }
}

/// Evaluate a PDF function object against `inputs`, returning the output
/// components. Supports an array of 1-output functions plus function types
/// 0 (sampled), 2 (exponential), 3 (stitching) and 4 (PostScript). Returns
/// `None` for unsupported shapes so callers fall back to the raw inputs.
///
/// `prepared` carries the input-independent work for this same function object;
/// [`PreparedFunction::Nothing`] is always valid and falls back to doing it per
/// call, which is what the nested paths that have no prepared tree do.
/// How deep a function may nest before evaluation gives up.
///
/// **This limit is ours, not the specification's.** Nothing in §7.10 bounds
/// the nesting of a `/FunctionType 3` stitching function's `/Functions`, and
/// Annex C is a floor on what a reader must manage rather than a ceiling on
/// what a file may contain — so no clause is being enforced here and none is
/// cited. The bound exists because a function that reaches itself otherwise
/// recurses until the stack is gone, and with `panic = "abort"` that is a
/// `SIGSEGV` a host cannot catch: a dead process rather than a rejected file.
///
/// Legitimate nesting is one or two deep and a legal three-deep nest is
/// asserted to still evaluate. The fill path's tint-transform evaluator in
/// `resolution::color` uses this same bound, so a function one path evaluates
/// is not refused by the other.
pub(crate) const MAX_FUNCTION_DEPTH: usize = 8;

pub(crate) fn eval_pdf_function(
    func: &Object,
    doc: &PdfDocument,
    inputs: &[f32],
    prepared: &PreparedFunction,
) -> Option<Vec<f32>> {
    eval_pdf_function_at_depth(func, doc, inputs, prepared, 0)
}

fn eval_pdf_function_at_depth(
    func: &Object,
    doc: &PdfDocument,
    inputs: &[f32],
    prepared: &PreparedFunction,
    depth: usize,
) -> Option<Vec<f32>> {
    if depth >= MAX_FUNCTION_DEPTH {
        return None;
    }
    if let Object::Array(arr) = func {
        // An array of n single-output functions, one per colour component.
        let entries = match prepared {
            PreparedFunction::Array(entries) if entries.len() == arr.len() => &entries[..],
            _ => &[],
        };
        let mut out = Vec::with_capacity(arr.len());
        for (i, f) in arr.iter().enumerate() {
            let resolved = doc.resolve_object(f).ok()?;
            let entry = match entries.get(i) {
                Some(lazy) => lazy.get_or_init(|| prepare_function(&resolved, doc)),
                None => &PreparedFunction::Nothing,
            };
            let mut r = eval_pdf_function_at_depth(&resolved, doc, inputs, entry, depth + 1)?;
            out.append(&mut r);
        }
        return Some(out);
    }

    let dict = func.as_dict()?;
    let Some(ftype) = dict_int(dict, "FunctionType", doc) else {
        report_undefined_function(None);
        return None;
    };
    // §7.10.1: "If an input value is outside the function's domain, it shall
    // be clipped to the nearest valid value", for every function type. A
    // stitching function's /Encode can map its sub-domain outside the
    // subfunction's domain ([0 0.4] onto [-1 1]); an unclipped exponential
    // then extrapolated past its C0 into negative components, which rendered
    // black at the centre of a blue gradient.
    let clipped: Vec<f32>;
    let inputs = match dict_nums(dict, "Domain", doc) {
        Some(domain) if domain.len() >= 2 * inputs.len() => {
            clipped = inputs
                .iter()
                .zip(domain.as_chunks::<2>().0)
                .map(|(&x, d)| x.clamp(d[0].min(d[1]), d[0].max(d[1])))
                .collect();
            &clipped[..]
        },
        _ => inputs,
    };
    match ftype {
        2 => eval_type2(dict, doc, inputs),
        3 => eval_type3(dict, doc, inputs, prepared, depth),
        0 => match prepared {
            PreparedFunction::Sampled(bytes) => eval_type0(bytes, dict, doc, inputs),
            // No prepared stream: a caller without a prepared tree. It
            // decodes per call.
            _ => eval_type0(&func.decode_stream_data().ok()?, dict, doc, inputs),
        },
        4 => eval_type4(func, dict, doc, inputs, prepared),
        other => {
            report_undefined_function(Some(other));
            None
        },
    }
}

/// Report a function this evaluator cannot run because the file gives it no
/// type §7.10.1 defines — only 0, 2, 3 and 4 exist. The caller then colours
/// from the raw inputs, which draws something where the file meant something
/// else, and says so. Repeats (one per sample) collapse in the sink.
fn report_undefined_function(ftype: Option<i64>) {
    let what = match ftype {
        Some(t) => format!("/FunctionType {t}"),
        None => "no /FunctionType".to_string(),
    };
    crate::extractors::warnings::report_content_skipped(format!(
        "a shading or colour function has {what}, which ISO 32000-1:2008 §7.10.1 \
         does not define (only 0, 2, 3 and 4); its colours are drawn from the raw \
         inputs instead"
    ));
}

/// Report a function refused because the file states it in a shape §7.10
/// does not allow; the caller then takes its own reported fallback.
fn report_malformed_function(what: &str) {
    crate::extractors::warnings::report_content_skipped(format!(
        "{what} (ISO 32000-1:2008 §7.10); the function is not evaluated"
    ));
}

/// Read a dictionary entry that must be an array, resolving an indirect
/// reference first.
///
/// ISO 32000-1:2008 §7.3.10 (`docs/spec/pdf.md:2032`): "any object in a PDF file
/// may be labelled as an indirect object … the semantics are equivalent".
/// Nothing in §7.10 restricts a function dictionary's `/Functions`, `/Bounds`,
/// `/Encode`, `/Domain`, `/Range`, `/Size`, `/C0` or `/C1` to direct objects,
/// and Acrobat routinely writes them as separate objects.
///
/// Reading them with a bare `as_array()` returned `None` for a `Reference`, and
/// in a stitching function that aborted the whole evaluation — so the shading
/// fell through to its caller's black-to-white safety net and painted a grey
/// ramp where the file asked for colour.
/// A scalar entry of a function dictionary, an indirect reference resolved
/// (§7.3.10: any object may be one, with the same meaning as the direct one).
fn dict_scalar(dict: &HashMap<String, Object>, key: &str, doc: &PdfDocument) -> Option<Object> {
    match dict.get(key)? {
        v @ Object::Reference(_) => doc.resolve_object(v).ok(),
        v => Some(v.clone()),
    }
}

/// An integer entry of a function dictionary, resolved (see [`dict_scalar`]).
fn dict_int(dict: &HashMap<String, Object>, key: &str, doc: &PdfDocument) -> Option<i64> {
    dict_scalar(dict, key, doc).and_then(|o| o.as_integer())
}

///
/// The elements may be indirect too — `/Bounds [6 0 R]` is the bound object 6
/// holds — and are read through, except `/Functions`', which are function
/// objects resolved where each is evaluated. An element whose reference does
/// not resolve reads as `null`, which no numeric entry accepts (see
/// [`dict_nums`]), rather than as a number it does not hold.
fn dict_array(dict: &HashMap<String, Object>, key: &str, doc: &PdfDocument) -> Option<Vec<Object>> {
    let v = dict.get(key)?;
    let items = match v {
        Object::Array(a) => a.clone(),
        Object::Reference(_) => doc.resolve_object(v).ok()?.as_array()?.to_vec(),
        _ => return None,
    };
    if key == "Functions" {
        return Some(items);
    }
    Some(
        items
            .into_iter()
            .map(|item| match item {
                Object::Reference(_) => doc.resolve_object(&item).unwrap_or(Object::Null),
                other => other,
            })
            .collect(),
    )
}

/// The numeric elements of [`dict_array`], for the many entries that are arrays
/// of numbers.
///
/// An array holding anything but numbers — including a reference that did not
/// resolve — gives `None`, which refuses a required entry and drops an
/// optional one to its default, rather than reading it as 0.
fn dict_nums(dict: &HashMap<String, Object>, key: &str, doc: &PdfDocument) -> Option<Vec<f32>> {
    dict_array(dict, key, doc)?
        .iter()
        .map(|o| {
            o.as_real()
                .map(|v| v as f32)
                .or_else(|| o.as_integer().map(|i| i as f32))
        })
        .collect()
}

/// [`pairs`] for an entry that may be an indirect reference (§7.3.10).
fn pairs_resolved(dict: &HashMap<String, Object>, key: &str, doc: &PdfDocument) -> Vec<[f64; 2]> {
    match dict_nums(dict, key, doc) {
        Some(v) => v
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| [f64::from(c[0]), f64::from(c[1])])
            .collect(),
        None => Vec::new(),
    }
}

/// Type 2 exponential interpolation: `f(x) = C0 + x^N (C1 - C0)`.
pub(crate) fn eval_type2(
    dict: &HashMap<String, Object>,
    doc: &PdfDocument,
    inputs: &[f32],
) -> Option<Vec<f32>> {
    // §7.10.1: the input is clipped to /Domain, the outputs to /Range.
    let mut input = [*inputs.first()?];
    crate::functions::clip_to_bounds(
        &mut input,
        &dict_nums(dict, "Domain", doc).unwrap_or_default(),
    );
    let x = input[0];
    let c0 = dict_nums(dict, "C0", doc).unwrap_or_else(|| vec![0.0]);
    let c1 = dict_nums(dict, "C1", doc).unwrap_or_else(|| vec![1.0]);
    let n = dict_scalar(dict, "N", doc).map(|o| num(&o)).unwrap_or(1.0);
    let xp = type2_power(x, n);
    let len = c0.len().max(c1.len());
    let mut out: Vec<f32> = (0..len)
        .map(|i| {
            // Table 40: C0 defaults to [0.0] and C1 to [1.0], entry by
            // entry, for as many outputs as the function has.
            let a = c0.get(i).copied().unwrap_or(0.0);
            let b = c1.get(i).copied().unwrap_or(1.0);
            a + xp * (b - a)
        })
        .collect();
    crate::functions::clip_to_bounds(&mut out, &dict_nums(dict, "Range", doc).unwrap_or_default());
    Some(out)
}

/// Type 3 stitching: select the sub-function whose sub-domain contains the
/// input, remap the input through `/Encode`, and evaluate it.
fn eval_type3(
    dict: &HashMap<String, Object>,
    doc: &PdfDocument,
    inputs: &[f32],
    prepared: &PreparedFunction,
    depth: usize,
) -> Option<Vec<f32>> {
    let x = *inputs.first()?;
    let funcs = dict_array(dict, "Functions", doc)?;
    if funcs.is_empty() {
        return None;
    }
    let domain = dict_nums(dict, "Domain", doc)?;
    let (d0, d1) = (*domain.first()?, *domain.get(1)?);
    // Table 39: the subdomains run upward from Domain0 through the bounds to
    // Domain1. A domain whose ends are reversed or not finite orders none.
    if !(d0.is_finite() && d1.is_finite() && d0 <= d1) {
        return None;
    }
    // Table 39: k subfunctions have k − 1 bounds. With fewer the domain
    // cannot be divided among them and the function is refused; bounds past
    // the k − 1 are not read, as MuPDF reads them.
    let mut bounds: Vec<f32> = dict_nums(dict, "Bounds", doc).unwrap_or_default();
    if bounds.len() + 1 < funcs.len() {
        report_malformed_function(
            "a stitching function has fewer /Bounds than its /Functions need",
        );
        return None;
    }
    bounds.truncate(funcs.len() - 1);
    let encode: Vec<f32> = dict_nums(dict, "Encode", doc).unwrap_or_default();

    let xc = x.clamp(d0, d1);
    // Find the sub-function index `k`.
    let mut k = 0usize;
    while k < bounds.len() && xc >= bounds[k] {
        k += 1;
    }
    // Sub-domain [lo, hi) for segment k.
    let lo = if k == 0 { d0 } else { bounds[k - 1] };
    let hi = if k < bounds.len() { bounds[k] } else { d1 };
    let (e0, e1) = (
        encode.get(2 * k).copied().unwrap_or(0.0),
        encode.get(2 * k + 1).copied().unwrap_or(1.0),
    );
    let xe = if (hi - lo).abs() < f32::EPSILON {
        e0
    } else {
        e0 + (xc - lo) * (e1 - e0) / (hi - lo)
    };
    let sub = doc.resolve_object(&funcs[k]).ok()?;
    let sub_prepared = match prepared {
        PreparedFunction::Stitched(entries) if entries.len() == funcs.len() => {
            entries[k].get_or_init(|| prepare_function(&sub, doc))
        },
        _ => &PreparedFunction::Nothing,
    };
    let mut out = eval_pdf_function_at_depth(&sub, doc, &[xe], sub_prepared, depth + 1)?;
    // §7.10.1: a function's outputs are clipped to its own /Range too.
    crate::functions::clip_to_bounds(&mut out, &dict_nums(dict, "Range", doc).unwrap_or_default());
    Some(out)
}

/// x^N for a Type 2 function (Table 40). With an integer N, x may be
/// negative and the power is the ordinary one — an even N gives a positive
/// value. A non-integer N admits only non-negative x, so a negative x is
/// taken as 0 rather than producing NaN; a negative N admits no x of 0, and
/// the infinity that would give is taken as 0 too.
pub(crate) fn type2_power(x: f32, n: f32) -> f32 {
    let p = if n.fract() == 0.0 && n.abs() <= i32::MAX as f32 {
        x.powi(n as i32)
    } else {
        x.max(0.0).powf(n)
    };
    if p.is_finite() {
        p
    } else {
        0.0
    }
}

/// How many function objects [`stitching_breakpoints`] visits before it stops.
/// A stitching function may name the same subfunction many times over, and
/// nested that compounds; this bounds the walk the way `MAX_FUNCTION_DEPTH`
/// bounds the evaluation.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // shading breakpoints
const MAX_BREAKPOINT_VISITS: usize = 4096;

/// The inputs strictly inside `(a, b)` at which a one-input function changes
/// from one stitching piece to the next, sorted and without repeats.
///
/// ISO 32000-1:2008 §7.10.4 (Table 39) splits a type 3 function's domain at
/// its `/Bounds` into subdomains that each run their own subfunction, so the
/// output may jump at every bound — and at every bound of a stitching function
/// nested inside it, which lands in the outer input space through the
/// inverse of the piece's `/Encode`. An array of functions (§7.10.1) jumps
/// wherever any of its members does. Types 0, 2 and 4 contribute nothing: they
/// are continuous over their domain.
///
/// A sampler that does not know these positions blends across each jump over
/// a whole sample interval and, when the jumps fall between its samples
/// unevenly, shifts one colour's share of the ramp at the expense of the
/// other's.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // shading breakpoints
pub(crate) fn stitching_breakpoints(func: &Object, doc: &PdfDocument, a: f64, b: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let mut visits = MAX_BREAKPOINT_VISITS;
    collect_breakpoints(func, doc, a, b, 0, &mut visits, &mut out);
    out.retain(|x| x.is_finite() && *x > a && *x < b);
    out.sort_by(f64::total_cmp);
    out.dedup();
    out
}

/// Whether `[a, b]` spans more than a point; false when either end is NaN.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // shading breakpoints
fn has_width(a: f64, b: f64) -> bool {
    a < b
}

#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // shading breakpoints
fn collect_breakpoints(
    func: &Object,
    doc: &PdfDocument,
    a: f64,
    b: f64,
    depth: usize,
    visits: &mut usize,
    out: &mut Vec<f64>,
) {
    if depth >= MAX_FUNCTION_DEPTH || *visits == 0 || !has_width(a, b) {
        return;
    }
    *visits -= 1;
    if let Object::Array(arr) = func {
        for f in arr {
            if let Ok(resolved) = doc.resolve_object(f) {
                collect_breakpoints(&resolved, doc, a, b, depth + 1, visits, out);
            }
        }
        return;
    }
    let Some(dict) = func.as_dict() else {
        return;
    };
    if dict_int(dict, "FunctionType", doc) != Some(3) {
        return;
    }
    let Some(funcs) = dict_array(dict, "Functions", doc) else {
        return;
    };
    let Some(domain) = dict_nums(dict, "Domain", doc) else {
        return;
    };
    let (Some(&d0), Some(&d1)) = (domain.first(), domain.get(1)) else {
        return;
    };
    // §7.10.1: an input outside the domain is clipped to it, so nothing
    // outside the domain can jump.
    let (d0, d1) = (f64::from(d0.min(d1)), f64::from(d0.max(d1)));
    let (a, b) = (a.max(d0), b.min(d1));
    if !has_width(a, b) || funcs.is_empty() {
        return;
    }
    let mut bounds: Vec<f64> = dict_nums(dict, "Bounds", doc)
        .unwrap_or_default()
        .into_iter()
        .map(f64::from)
        .collect();
    // As `eval_type3` reads them: the first k − 1 bounds of k subfunctions,
    // and no pieces at all with fewer.
    if bounds.len() + 1 < funcs.len() {
        return;
    }
    bounds.truncate(funcs.len() - 1);
    let encode: Vec<f64> = dict_nums(dict, "Encode", doc)
        .unwrap_or_default()
        .into_iter()
        .map(f64::from)
        .collect();
    // The pieces `eval_type3` can select: one per bound plus one, never more
    // than there are subfunctions.
    let pieces = (bounds.len() + 1).min(funcs.len());
    for k in 0..pieces {
        let lo = if k == 0 { d0 } else { bounds[k - 1] };
        let hi = if k < bounds.len() { bounds[k] } else { d1 };
        if k > 0 {
            out.push(lo);
        }
        let (pa, pb) = (a.max(lo), b.min(hi));
        if !has_width(pa, pb) {
            continue; // an empty subdomain, or one outside (a, b)
        }
        let e0 = encode.get(2 * k).copied().unwrap_or(0.0);
        let e1 = encode.get(2 * k + 1).copied().unwrap_or(1.0);
        if e0 == e1 {
            continue; // the piece is constant
        }
        let to_sub = |x: f64| e0 + (x - lo) * (e1 - e0) / (hi - lo);
        let from_sub = |u: f64| lo + (u - e0) * (hi - lo) / (e1 - e0);
        let (ua, ub) = (to_sub(pa), to_sub(pb));
        let Ok(sub) = doc.resolve_object(&funcs[k]) else {
            continue;
        };
        let mut inner = Vec::new();
        collect_breakpoints(&sub, doc, ua.min(ub), ua.max(ub), depth + 1, visits, &mut inner);
        out.extend(
            inner
                .into_iter()
                .map(from_sub)
                .filter(|x| *x > pa && *x < pb),
        );
    }
}

/// Type 4 PostScript calculator function.
fn eval_type4(
    func: &Object,
    dict: &HashMap<String, Object>,
    doc: &PdfDocument,
    inputs: &[f32],
    prepared: &PreparedFunction,
) -> Option<Vec<f32>> {
    let domain = pairs_resolved(dict, "Domain", doc);
    let range = pairs_resolved(dict, "Range", doc);
    let in64: Vec<f64> = inputs.iter().map(|&v| v as f64).collect();
    let out = match prepared {
        PreparedFunction::Calculator(program) => {
            program.evaluate_clamped(&in64, &domain, &range).ok()?
        },
        // No prepared program: a nested function the tree does not reach. It
        // still decodes and compiles per call, as every type 4 used to.
        _ => {
            let bytes = func.decode_stream_data().ok()?;
            crate::functions::evaluate_type4_clamped(&bytes, &in64, &domain, &range).ok()?
        },
    };
    Some(out.into_iter().map(|v| v as f32).collect())
}

/// How many of a sampled function's inputs may interpolate at once.
///
/// **This limit is ours, not the specification's.** §7.10.2 bounds neither the
/// inputs nor the outputs, but multilinear interpolation reads 2^k grid
/// corners per evaluation for the k inputs whose dimension has two or more
/// samples. An input of a single sample always reads that sample and spreads
/// no corners, so any number of those is evaluated. Eight covers a Type 1
/// shading's two inputs and the tint transform of a DeviceN space with eight
/// colorants of more than one sample each; a `/Size` with more than that is
/// refused rather than walking 2^k corners for a `k` the file chooses.
const MAX_INTERPOLATED_INPUTS: usize = 8;

/// Table 39's sample depths, the only ones a sampled function may use.
const SAMPLE_DEPTHS: [u32; 8] = [1, 2, 4, 8, 12, 16, 24, 32];

/// `n` pairs from a Table 39 array entry that holds two numbers per input or
/// output, or `default` when the entry is absent. An entry with fewer than
/// `2n` numbers leaves some input or output with no mapping and gives `None`;
/// numbers past the first `2n` are not read.
fn entry_pairs(
    dict: &HashMap<String, Object>,
    key: &str,
    doc: &PdfDocument,
    n: usize,
    default: impl FnOnce() -> Vec<(f32, f32)>,
) -> Option<Vec<(f32, f32)>> {
    let Some(values) = dict_nums(dict, key, doc) else {
        return Some(default());
    };
    if values.len() < 2 * n {
        return None;
    }
    Some(
        values.as_chunks::<2>().0[..n]
            .iter()
            .map(|c| (c[0], c[1]))
            .collect(),
    )
}

/// Type 0 sampled function (§7.10.2): each input clipped to `/Domain` and
/// mapped through `/Encode` onto the sample grid, multilinear interpolation
/// across the grid corners around that point (cubic for one input under
/// `/Order 3`), samples of any Table 39 depth mapped through `/Decode`, and the
/// outputs clipped to `/Range`. An input the caller does not supply reads as
/// 0. Returns `None` for a function that cannot be read as the file states
/// it: a required entry missing, a depth Table 39 does not list, an `/Encode`
/// or `/Decode` too short for the inputs or outputs, more than
/// [`MAX_INTERPOLATED_INPUTS`] interpolating inputs, or a sample stream
/// shorter than its grid.
fn eval_type0(
    bytes: &[u8],
    dict: &HashMap<String, Object>,
    doc: &PdfDocument,
    inputs: &[f32],
) -> Option<Vec<f32>> {
    // §7.3.10: every one of these may be an indirect reference.
    let domain = pairs_resolved(dict, "Domain", doc);
    let range = pairs_resolved(dict, "Range", doc);
    let size: Vec<usize> = dict_array(dict, "Size", doc)?
        .iter()
        .map(|o| o.as_integer().unwrap_or(0).max(0) as usize)
        .collect();
    let bps = u32::try_from(dict_int(dict, "BitsPerSample", doc)?).ok()?;
    let m = size.len();
    let n = range.len();
    if m == 0 || n == 0 || !SAMPLE_DEPTHS.contains(&bps) {
        return None;
    }
    if size.contains(&0) || domain.len() < m {
        return None;
    }
    // The inputs that interpolate: those whose dimension has two or more
    // samples. Only these spread the corners, so only these meet the cap.
    let interpolating = size.iter().filter(|&&s| s > 1).count();
    if interpolating > MAX_INTERPOLATED_INPUTS {
        return None;
    }
    // Table 39: /Order 3 asks for cubic spline interpolation, and a
    // dimension of fewer than four samples takes linear. A function of one
    // input is interpolated as a cubic; one of several, linearly, and said so.
    let order3 = dict_int(dict, "Order", doc) == Some(3);
    let cubic = order3 && m == 1 && size[0] >= 4;
    if order3 && m > 1 {
        crate::extractors::warnings::report_content_skipped(
            "a sampled function of several inputs asks for cubic interpolation (/Order 3); \
             it is interpolated linearly"
                .to_string(),
        );
    }
    // `/Size` is document controlled. Bounding the declared grid by what the
    // sample stream holds keeps the stride and flat-index products below from
    // wrapping a bogus grid into a valid-looking offset.
    let declared_bits = size
        .iter()
        .try_fold(1usize, |acc, &s| acc.checked_mul(s))
        .and_then(|samples| samples.checked_mul(n))
        .and_then(|values| values.checked_mul(bps as usize));
    if declared_bits.is_none_or(|bits| bits > bytes.len().saturating_mul(8)) {
        log::warn!(
            "Skipping sampled function: /Size {:?} with {} outputs at {} bits declares \
             more samples than the {}-byte sample stream holds",
            size,
            n,
            bps,
            bytes.len()
        );
        return None;
    }
    // Table 39: /Encode defaults to [0 (Size_i − 1)] per input, /Decode to
    // /Range.
    let encode = entry_pairs(dict, "Encode", doc, m, || {
        size.iter()
            .map(|&s| (0.0, (s.saturating_sub(1)) as f32))
            .collect()
    })?;
    let decode = entry_pairs(dict, "Decode", doc, n, || {
        range.iter().map(|r| (r[0] as f32, r[1] as f32)).collect()
    })?;

    // Encode each input to a continuous grid coordinate in [0, Size_i - 1].
    let mut e = vec![0.0f32; m];
    for i in 0..m {
        let (d0, d1) = (domain[i][0] as f32, domain[i][1] as f32);
        let x = inputs
            .get(i)
            .copied()
            .unwrap_or(0.0)
            .clamp(d0.min(d1), d0.max(d1));
        let (en0, en1) = encode[i];
        let ec = if (d1 - d0).abs() < f32::EPSILON {
            en0
        } else {
            en0 + (x - d0) * (en1 - en0) / (d1 - d0)
        };
        e[i] = if ec.is_finite() {
            ec.clamp(0.0, (size[i] - 1) as f32)
        } else {
            0.0
        };
    }

    let max_sample = if bps >= 32 {
        u32::MAX as f64
    } else {
        ((1u64 << bps) - 1) as f64
    };

    // Multilinear interpolation (§7.10.2). Only the inputs that fall between
    // two grid points interpolate; an input on a grid point contributes one
    // corner, not two. So the corners read are 2^k for the k inputs strictly
    // between grid points — at most 2^MAX_INTERPOLATED_INPUTS, and one for
    // exact tints.
    let mut base = vec![0usize; m];
    let mut frac = vec![0.0f32; m];
    let mut active = Vec::with_capacity(interpolating);
    for i in 0..m {
        base[i] = e[i].floor() as usize;
        frac[i] = e[i] - base[i] as f32;
        if frac[i] > 0.0 && base[i] + 1 < size[i] {
            active.push(i);
        }
    }
    let k = active.len();
    let mut acc = vec![0.0f32; n];
    let sample = |index: usize, o: usize| -> f64 {
        let bit_off = (index * n + o) * bps as usize;
        read_bits_at(bytes, bit_off, bps).unwrap_or(0) as f64 / max_sample
    };
    if cubic && k == 1 {
        let last = size[0] - 1;
        let i = base[0];
        let at = |j: isize| j.clamp(0, last as isize) as usize;
        for (o, slot) in acc.iter_mut().enumerate() {
            *slot = crate::functions::cubic_between(
                sample(at(i as isize - 1), o),
                sample(at(i as isize), o),
                sample(at(i as isize + 1), o),
                sample(at(i as isize + 2), o),
                frac[0] as f64,
            ) as f32;
        }
    } else {
        let mut coord = vec![0usize; m];
        for c in 0..(1usize << k) {
            coord.copy_from_slice(&base);
            let mut weight = 1.0f32;
            for (bit, &i) in active.iter().enumerate() {
                if (c >> bit) & 1 == 1 {
                    coord[i] += 1;
                    weight *= frac[i];
                } else {
                    weight *= 1.0 - frac[i];
                }
            }
            if weight == 0.0 {
                continue;
            }
            let mut flat = 0usize;
            let mut stride = 1usize;
            for i in 0..m {
                flat += coord[i].min(size[i] - 1) * stride;
                stride *= size[i];
            }
            for (o, slot) in acc.iter_mut().enumerate() {
                *slot += weight * sample(flat, o) as f32;
            }
        }
    }

    // Map normalised samples through /Decode, then clip to /Range (§7.10.1).
    let mut out: Vec<f32> = acc
        .iter()
        .zip(&decode)
        .map(|(&v, &(lo, hi))| lo + v * (hi - lo))
        .collect();
    crate::functions::clip_to_bounds(&mut out, &dict_nums(dict, "Range", doc).unwrap_or_default());
    Some(out)
}

/// Read `nbits` (≤32) MSB-first from an arbitrary bit offset. Returns
/// `None` when the range exceeds the buffer.
pub(crate) fn read_bits_at(bytes: &[u8], bit_off: usize, nbits: u32) -> Option<u32> {
    let nbits = nbits as usize;
    if nbits == 0 {
        return Some(0);
    }
    if bit_off + nbits > bytes.len() * 8 {
        return None;
    }
    let mut value: u32 = 0;
    for i in 0..nbits {
        let pos = bit_off + i;
        let byte = bytes[pos >> 3];
        let bit = (byte >> (7 - (pos & 7))) & 1;
        value = (value << 1) | bit as u32;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc() -> PdfDocument {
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
        PdfDocument::from_bytes(pdf).unwrap()
    }

    /// The test document with objects 3 and 4 both the integer 2, for
    /// function entries given as indirect references.
    fn doc_with_twos() -> PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "2",
            "2",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    /// A type 2 function's /N and /FunctionType may be indirect (§7.3.10):
    /// `/N 3 0 R` with object 3 the integer 2 is an exponent of 2, and an
    /// indirect /FunctionType is the type it names.
    #[test]
    fn test_indirect_scalar_function_entries_are_resolved() {
        let doc = doc_with_twos();
        let type2 = |ftype: Object, n: Object| {
            Object::Dictionary(HashMap::from([
                ("FunctionType".to_string(), ftype),
                (
                    "Domain".to_string(),
                    Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
                ),
                ("C0".to_string(), Object::Array(vec![Object::Real(0.0)])),
                ("C1".to_string(), Object::Array(vec![Object::Real(1.0)])),
                ("N".to_string(), n),
            ]))
        };
        let indirect_n =
            type2(Object::Integer(2), Object::Reference(crate::object::ObjectRef::new(3, 0)));
        assert!((eval(&indirect_n, &doc, &[0.5]) - 0.25).abs() < 1e-5);
        let indirect_type =
            type2(Object::Reference(crate::object::ObjectRef::new(4, 0)), Object::Integer(2));
        assert!((eval(&indirect_type, &doc, &[0.5]) - 0.25).abs() < 1e-5);
    }

    /// An m-input sampled function on a 2×…×2 grid with one output, whose
    /// sample at corner `c` (bit i set = input i at 1) is `table[c]`.
    fn sampled(m: usize, table: &[u8]) -> Object {
        let pairs = |v: [f64; 2]| -> Object {
            Object::Array(v.repeat(m).into_iter().map(Object::Real).collect())
        };
        let mut d = HashMap::new();
        d.insert("FunctionType".to_string(), Object::Integer(0));
        d.insert("Domain".to_string(), pairs([0.0, 1.0]));
        d.insert("Range".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
        d.insert("Size".to_string(), Object::Array(vec![Object::Integer(2); m]));
        d.insert("BitsPerSample".to_string(), Object::Integer(8));
        Object::Stream {
            dict: d,
            data: bytes::Bytes::copy_from_slice(table),
        }
    }

    fn eval(f: &Object, doc: &PdfDocument, inputs: &[f32]) -> f32 {
        let prepared = prepare_function(f, doc);
        eval_pdf_function(f, doc, inputs, &prepared).unwrap()[0]
    }

    /// Table 40: without /C1 every output ends at 1.0, not only the first.
    #[test]
    fn test_type2_default_c1_fills_every_output() {
        let doc = doc();
        let zeros = Object::Array(vec![Object::Real(0.0); 3]);
        let dict = HashMap::from([
            ("FunctionType".to_string(), Object::Integer(2)),
            ("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)])),
            ("C0".to_string(), zeros),
            ("N".to_string(), Object::Integer(1)),
        ]);
        assert_eq!(eval_type2(&dict, &doc, &[1.0]), Some(vec![1.0, 1.0, 1.0]));
        assert_eq!(eval_type2(&dict, &doc, &[0.5]), Some(vec![0.5, 0.5, 0.5]));
    }

    /// §7.10.2: multilinear interpolation over any number of inputs; an
    /// input on a grid point reads that point, one between reads both sides.
    #[test]
    fn test_sampled_function_interpolates_across_its_inputs() {
        let doc = doc();
        // Three inputs, sample = 30 × corner index.
        let table: Vec<u8> = (0..8u8).map(|c| c * 30).collect();
        let f = sampled(3, &table);
        assert!((eval(&f, &doc, &[1.0, 0.0, 1.0]) - 150.0 / 255.0).abs() < 1e-4, "corner 5");
        assert!((eval(&f, &doc, &[0.5, 0.0, 0.0]) - 15.0 / 255.0).abs() < 1e-4, "halfway 0–1");
        assert!(
            (eval(&f, &doc, &[0.5, 1.0, 0.5]) - 135.0 / 255.0).abs() < 1e-4,
            "mean of 2,3,6,7"
        );

        // Eight inputs: the inputs a caller leaves out are 0, on a grid point,
        // so a two-input evaluation reads four corners, not 256.
        let table: Vec<u8> = (0..=255u8).collect();
        let f = sampled(8, &table);
        assert!((eval(&f, &doc, &[1.0, 1.0]) - 3.0 / 255.0).abs() < 1e-4);
        assert!((eval(&f, &doc, &[1.0; 8]) - 1.0).abs() < 1e-4);
        assert!((eval(&f, &doc, &[0.5; 8]) - 127.5 / 255.0).abs() < 1e-4);
    }

    fn nums(v: &[f64]) -> Object {
        Object::Array(v.iter().map(|&x| Object::Real(x)).collect())
    }

    /// A one-output sampled function from its dictionary entries and samples.
    fn sampled_with(entries: &[(&str, Object)], table: &[u8]) -> Object {
        Object::Stream {
            dict: entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
            data: bytes::Bytes::copy_from_slice(table),
        }
    }

    fn eval_all(f: &Object, doc: &PdfDocument, inputs: &[f32]) -> Option<Vec<f32>> {
        eval_pdf_function(f, doc, inputs, &prepare_function(f, doc))
    }

    /// Table 39 lists the sample depths a sampled function may use — 1, 2, 4,
    /// 8, 12, 16, 24 and 32 bits. A depth outside that list is not a sampled
    /// function this reader can read the way its writer meant, so it is
    /// refused rather than read at a guessed width.
    #[test]
    fn test_sampled_function_refuses_a_sample_depth_the_spec_does_not_list() {
        let doc = doc();
        let f = |bps: i64| {
            sampled_with(
                &[
                    ("FunctionType", Object::Integer(0)),
                    ("Domain", nums(&[0.0, 1.0])),
                    ("Range", nums(&[0.0, 1.0])),
                    ("Size", Object::Array(vec![Object::Integer(2)])),
                    ("BitsPerSample", Object::Integer(bps)),
                ],
                &[0xFF, 0xFF, 0xFF, 0xFF],
            )
        };
        assert!(eval_all(&f(4), &doc, &[1.0]).is_some(), "4 bits is listed");
        assert_eq!(eval_all(&f(3), &doc, &[1.0]), None, "3 bits is not");
        assert_eq!(eval_all(&f(7), &doc, &[1.0]), None, "7 bits is not");
    }

    /// Only the inputs whose dimension has two or more samples spread the
    /// interpolation corners; an input of one sample always reads that
    /// sample. So a function of many inputs, most of a single sample, is as
    /// cheap as one of few, and is evaluated.
    #[test]
    fn test_sampled_function_of_many_inputs_of_one_sample_each_is_evaluated() {
        let doc = doc();
        let mut size = vec![Object::Integer(2)];
        size.extend(std::iter::repeat_n(Object::Integer(1), 11));
        let f = sampled_with(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", nums(&[0.0, 1.0].repeat(12))),
                ("Range", nums(&[0.0, 1.0])),
                ("Size", Object::Array(size)),
                ("BitsPerSample", Object::Integer(8)),
            ],
            &[0, 255],
        );
        let out = eval_all(&f, &doc, &[0.5; 12]).expect("twelve inputs, one interpolating");
        assert!((out[0] - 0.5).abs() < 1e-4, "got {out:?}");
    }

    /// §7.10.2 puts no bound on a sampled function's output count; a function
    /// of nine outputs gives nine values.
    #[test]
    fn test_sampled_function_gives_every_one_of_many_outputs() {
        let doc = doc();
        let f = sampled_with(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", nums(&[0.0, 1.0])),
                ("Range", nums(&[0.0, 1.0].repeat(9))),
                ("Size", Object::Array(vec![Object::Integer(2)])),
                ("BitsPerSample", Object::Integer(8)),
            ],
            &[[0u8; 9], [255u8; 9]].concat(),
        );
        let out = eval_all(&f, &doc, &[1.0]).expect("nine outputs");
        assert_eq!(out, vec![1.0; 9]);
    }

    /// Table 39: /Encode holds two numbers per input and /Decode two per
    /// output. One that holds fewer leaves a dimension with no mapping, so
    /// the function is refused rather than given a mapping the file did not
    /// state; entries past the ones needed are not read.
    #[test]
    fn test_sampled_function_refuses_a_short_encode_or_decode_and_ignores_extra_entries() {
        let doc = doc();
        let f = |extra: (&str, Object)| {
            sampled_with(
                &[
                    ("FunctionType", Object::Integer(0)),
                    ("Domain", nums(&[0.0, 1.0])),
                    ("Range", nums(&[0.0, 1.0])),
                    ("Size", Object::Array(vec![Object::Integer(2)])),
                    ("BitsPerSample", Object::Integer(8)),
                    extra,
                ],
                &[0, 255],
            )
        };
        assert_eq!(eval_all(&f(("Encode", nums(&[0.0]))), &doc, &[1.0]), None);
        assert_eq!(eval_all(&f(("Decode", nums(&[0.0]))), &doc, &[1.0]), None);
        let long = f(("Encode", nums(&[0.0, 1.0, 5.0, 5.0])));
        assert_eq!(eval_all(&long, &doc, &[1.0]), Some(vec![1.0]));
    }

    /// Table 39: a stitching function of k subfunctions has k − 1 bounds.
    /// Bounds past those are not read, so every input reaches a subfunction;
    /// fewer bounds than that cannot divide the domain, and the function is
    /// refused at every input, not only at some.
    #[test]
    fn test_stitching_function_reads_the_bounds_its_functions_need() {
        let doc = doc();
        let piece = Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(2)),
            ("Domain".to_string(), nums(&[0.0, 1.0])),
            ("C0".to_string(), nums(&[0.25])),
            ("C1".to_string(), nums(&[0.25])),
            ("N".to_string(), Object::Integer(1)),
        ]));
        let f = Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(3)),
            ("Domain".to_string(), nums(&[0.0, 1.0])),
            ("Functions".to_string(), Object::Array(vec![piece])),
            ("Bounds".to_string(), nums(&[0.5])),
            ("Encode".to_string(), nums(&[0.0, 1.0, 0.0, 1.0])),
        ]));
        assert_eq!(eval_all(&f, &doc, &[0.25]), Some(vec![0.25]));
        assert_eq!(eval_all(&f, &doc, &[0.75]), Some(vec![0.25]), "the extra bound is not read");
        let two = |bounds: &[f64]| {
            let piece = |c: f64| {
                Object::Dictionary(HashMap::from([
                    ("FunctionType".to_string(), Object::Integer(2)),
                    ("Domain".to_string(), nums(&[0.0, 1.0])),
                    ("C0".to_string(), nums(&[c])),
                    ("C1".to_string(), nums(&[c])),
                    ("N".to_string(), Object::Integer(1)),
                ]))
            };
            Object::Dictionary(HashMap::from([
                ("FunctionType".to_string(), Object::Integer(3)),
                ("Domain".to_string(), nums(&[0.0, 1.0])),
                ("Functions".to_string(), Object::Array(vec![piece(0.25), piece(0.75)])),
                ("Bounds".to_string(), nums(bounds)),
                ("Encode".to_string(), nums(&[0.0, 1.0, 0.0, 1.0])),
            ]))
        };
        let f = two(&[0.5, 1.0]);
        assert_eq!(eval_all(&f, &doc, &[1.0]), Some(vec![0.75]), "a bound at the end is not read");
        let f = two(&[]);
        assert_eq!(eval_all(&f, &doc, &[0.25]), None);
        assert_eq!(eval_all(&f, &doc, &[0.75]), None);
    }

    /// A stitching function's subdomains run upward from its /Domain's first
    /// value to its second; a /Domain whose ends are reversed or not finite
    /// orders no subdomains and the function is refused.
    #[test]
    fn test_stitching_function_with_a_reversed_domain_is_refused() {
        let doc = doc();
        let piece = Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(2)),
            ("Domain".to_string(), nums(&[0.0, 1.0])),
            ("N".to_string(), Object::Integer(1)),
        ]));
        let f = |domain: &[f64]| {
            Object::Dictionary(HashMap::from([
                ("FunctionType".to_string(), Object::Integer(3)),
                ("Domain".to_string(), nums(domain)),
                ("Functions".to_string(), Object::Array(vec![piece.clone()])),
                ("Bounds".to_string(), nums(&[])),
                ("Encode".to_string(), nums(&[0.0, 1.0])),
            ]))
        };
        assert!(eval_all(&f(&[0.0, 1.0]), &doc, &[0.25]).is_some());
        assert_eq!(eval_all(&f(&[1.0, 0.0]), &doc, &[0.25]), None);
    }

    /// §7.3.10: a number inside a function's arrays may itself be an indirect
    /// object — `/Bounds [3 0 R]` is the bound object 3 holds, not 0.
    #[test]
    fn test_indirect_numbers_inside_function_arrays_are_resolved() {
        // Objects 3 and 4 hold 2; a bound of 2 inside a [0 4] domain.
        let doc = doc_with_twos();
        let piece = |c: f64| {
            Object::Dictionary(HashMap::from([
                ("FunctionType".to_string(), Object::Integer(2)),
                ("Domain".to_string(), nums(&[0.0, 1.0])),
                ("C0".to_string(), nums(&[c])),
                ("C1".to_string(), nums(&[c])),
                ("N".to_string(), Object::Integer(1)),
            ]))
        };
        let f = Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(3)),
            ("Domain".to_string(), nums(&[0.0, 4.0])),
            ("Functions".to_string(), Object::Array(vec![piece(0.25), piece(0.75)])),
            (
                "Bounds".to_string(),
                Object::Array(vec![Object::Reference(crate::object::ObjectRef::new(3, 0))]),
            ),
            ("Encode".to_string(), nums(&[0.0, 1.0, 0.0, 1.0])),
        ]));
        assert_eq!(eval_all(&f, &doc, &[1.0]), Some(vec![0.25]), "below the bound of 2");
        assert_eq!(eval_all(&f, &doc, &[3.0]), Some(vec![0.75]), "above it");
    }
}
