//! PDF functions (ISO 32000-1:2008 §7.10): one evaluator for every function
//! type — 0 (sampled), 2 (exponential), 3 (stitching) and 4 (PostScript
//! calculator) — and for arrays of functions.
//!
//! Shadings, soft-mask transfer functions and backdrops, and the tint
//! transforms of Separation and DeviceN colour spaces all evaluate through
//! it, so every function type works on every path.

use crate::cache::MutexExt;
use crate::document::PdfDocument;
use crate::object::Object;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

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
    Array(Vec<OnceLock<PreparedFunction>>, Room),
    /// A type 3 function's arrays and pieces.
    Stitched(Stitching),
    /// A function that cannot be decoded or compiled, or that holds more,
    /// with the functions in it, than [`MAX_PREPARED_BYTES`]: it has no value.
    Unusable,
    /// Type 2, and anything unrecognised: nothing to hoist.
    Nothing,
}

/// Prepare a resolved `/Function` object: decode a sampled function's stream
/// or compile a calculator's program, once.
///
/// Preparation is keyed on the function object, never on the input point, which
/// is exactly the property that makes reuse across evaluations sound: neither a
/// decoded sample stream nor a compiled program depends on where it is
/// evaluated. One that cannot be decoded or compiled is found so once, as
/// [`PreparedFunction::Unusable`], and has no value at any point.
///
/// The members of an array or a stitching function are prepared on their
/// first evaluation rather than here. A stitching function may list many
/// pieces, nest further, or repeat one large sampled function; preparing them
/// all up front decodes every piece, where evaluation reaches only the pieces
/// its inputs fall in. Lazily, each piece is decoded at most once and only if
/// it is used.
pub(crate) fn prepare_function(func: &Object, doc: &PdfDocument) -> PreparedFunction {
    prepare_within(func, doc, &Room::default())
}

/// The most bytes one function keeps prepared, with every function in it, or
/// all the tint transforms kept in one cache: a page's when it is rendered, a
/// document's when its text is read. A piece that several stitching functions
/// name is prepared for each of them.
const MAX_PREPARED_BYTES: usize = 256 * 1024 * 1024;

/// The bytes still free for the functions that are kept together, of
/// [`MAX_PREPARED_BYTES`] unless another number is given.
#[derive(Clone)]
pub(crate) struct Room {
    all: usize,
    left: Arc<Mutex<usize>>,
}

impl Default for Room {
    fn default() -> Self {
        Self::of(MAX_PREPARED_BYTES)
    }
}

impl Room {
    pub(crate) fn of(bytes: usize) -> Self {
        Self {
            all: bytes,
            left: Arc::new(Mutex::new(bytes)),
        }
    }

    /// Frees all of it: nothing of what took it is kept any more.
    #[cfg_attr(not(feature = "rendering"), allow(dead_code))] // with the cache it is for
    pub(crate) fn empty(&self) {
        *self.left.lock_or_recover() = self.all;
    }

    pub(crate) fn is_spent(&self) -> bool {
        *self.left.lock_or_recover() == 0
    }

    /// Takes `bytes`; `false`, and says so, when they are more than is left.
    pub(crate) fn take(&self, bytes: usize) -> bool {
        let mut left = self.left.lock_or_recover();
        let rest = left.checked_sub(bytes);
        *left = rest.unwrap_or(0);
        drop(left);
        let taken = rest.is_some();
        if !taken {
            report_malformed_function(&format!(
                "the functions, or the graphics states, kept together hold more than \
                 {} bytes",
                self.all
            ));
        }
        taken
    }
}

fn unprepared(n: usize) -> Vec<OnceLock<PreparedFunction>> {
    (0..n).map(|_| OnceLock::new()).collect()
}

/// [`prepare_within`] for the function that `value` is or refers to.
pub(crate) fn prepare_named(value: &Object, doc: &PdfDocument, room: &Room) -> PreparedFunction {
    match doc.resolve_in_the_clear(value) {
        Ok(function) => prepare_within(&function, doc, room),
        Err(e) => {
            report_malformed_function(&e.to_string());
            PreparedFunction::Unusable
        },
    }
}

/// Prepares `func`, a function whose stream is in the clear
/// ([`PdfDocument::resolve_in_the_clear`]).
pub(crate) fn prepare_within(func: &Object, doc: &PdfDocument, room: &Room) -> PreparedFunction {
    if let Object::Array(arr) = func {
        // A longer array is refused when it is evaluated.
        let members = unprepared(arr.len().min(MAX_FUNCTION_COMPONENTS));
        return PreparedFunction::Array(members, room.clone());
    }
    let Some(dict) = func.as_dict() else {
        return PreparedFunction::Nothing;
    };
    match dict_int(dict, "FunctionType", doc) {
        // Each piece of a stitching function may be one that fails.
        Some(0 | 4) if room.is_spent() => PreparedFunction::Unusable,
        Some(0) => match decode_within(func, room) {
            Some(bytes) => PreparedFunction::Sampled(bytes),
            None => PreparedFunction::Unusable,
        },
        Some(4) => match decode_within(func, room)
            .and_then(|bytes| {
                crate::functions::Program::compile(&bytes)
                    .inspect_err(|e| report_malformed_function(&e.to_string()))
                    .ok()
            })
            .filter(|program| room.take(program.heap_bytes()))
        {
            Some(program) => PreparedFunction::Calculator(Arc::new(program)),
            None => PreparedFunction::Unusable,
        },
        Some(3) if has_usable_lengths(dict, doc, 3) => match Stitching::of(dict, doc, room) {
            Some(stitching) if room.take(stitching.heap_bytes()) => {
                PreparedFunction::Stitched(stitching)
            },
            _ => PreparedFunction::Unusable,
        },
        _ => PreparedFunction::Nothing,
    }
}

/// The data of the stream `func`, if there is `room` for what decoding it
/// costs, which is also taken when it fails.
fn decode_within(func: &Object, room: &Room) -> Option<Vec<u8>> {
    let before = crate::decoders::bytes_decoded();
    let data = func
        .decode_stream_data()
        .inspect_err(|e| report_malformed_function(&e.to_string()))
        .ok();
    let cost = usize::try_from(crate::decoders::bytes_decoded() - before).unwrap_or(usize::MAX);
    let length = data.as_ref().map_or(0, Vec::len);
    if room.take(cost.max(length)) {
        data
    } else {
        None
    }
}

/// A stitching function (§7.10.4) with its arrays read: each has an element
/// for every piece, and a shading evaluates the function at every point.
pub(crate) struct Stitching {
    /// The subfunctions, each a reference or the function itself.
    functions: Vec<Object>,
    domain: [f32; 2],
    /// Where the pieces but the first begin.
    bounds: Vec<f32>,
    /// For each of `bounds`, the largest up to there: they need not ascend in
    /// a damaged file, and a piece is the first whose end is past the input.
    ends: Vec<f32>,
    encode: Vec<f32>,
    range: Vec<f32>,
    /// Each subfunction, prepared on its first evaluation: a sampled or
    /// calculator one is decoded or compiled once, and only when an input
    /// falls in its subdomain.
    pub(crate) entries: Vec<OnceLock<PreparedFunction>>,
    /// For each piece, the first that names the same function: it is prepared
    /// there for all of them.
    first: Vec<usize>,
    room: Room,
}

impl Stitching {
    fn of(dict: &HashMap<String, Object>, doc: &PdfDocument, room: &Room) -> Option<Self> {
        crate::work::add(crate::work::Work::StitchingReads, 1);
        let functions = dict_array(dict, "Functions", doc)?;
        if functions.is_empty() {
            return None;
        }
        let domain = dict_nums(dict, "Domain", doc)?;
        let domain = [*domain.first()?, *domain.get(1)?];
        // Table 39: the subdomains run upward from Domain0 through the bounds
        // to Domain1. A domain whose ends are reversed or not finite orders
        // none.
        if !(domain[0].is_finite() && domain[1].is_finite() && domain[0] <= domain[1]) {
            return None;
        }
        // Table 39: k subfunctions have k − 1 bounds. With fewer the domain
        // cannot be divided among them and the function is refused; bounds
        // past the k − 1 are not read.
        let mut bounds = dict_nums(dict, "Bounds", doc).unwrap_or_default();
        if bounds.len() + 1 < functions.len() {
            report_malformed_function(
                "a stitching function has fewer /Bounds than its /Functions need",
            );
            return None;
        }
        bounds.truncate(functions.len() - 1);
        let ends = bounds
            .iter()
            .scan(f32::NEG_INFINITY, |largest, &bound| {
                *largest = if bound.is_nan() {
                    f32::INFINITY
                } else {
                    largest.max(bound)
                };
                Some(*largest)
            })
            .collect();
        let mut named = HashMap::new();
        let first = functions
            .iter()
            .enumerate()
            .map(|(k, function)| match function.as_reference() {
                Some(r) => *named.entry(r).or_insert(k),
                None => k,
            })
            .collect();
        Some(Self {
            entries: unprepared(functions.len()),
            first,
            encode: dict_nums(dict, "Encode", doc).unwrap_or_default(),
            range: dict_nums(dict, "Range", doc).unwrap_or_default(),
            functions,
            domain,
            bounds,
            ends,
            room: room.clone(),
        })
    }

    fn heap_bytes(&self) -> usize {
        let numbers = self.bounds.len() + self.ends.len() + self.encode.len() + self.range.len();
        self.functions.iter().map(Object::deep_size).sum::<usize>()
            + std::mem::size_of_val(self.entries.as_slice())
            + std::mem::size_of_val(self.first.as_slice())
            + numbers * std::mem::size_of::<f32>()
    }

    /// Selects the subfunction whose subdomain contains `x`, maps `x` through
    /// `/Encode` and evaluates it.
    fn eval(&self, doc: &PdfDocument, x: f32, depth: usize) -> Option<Vec<f32>> {
        let [d0, d1] = self.domain;
        let xc = x.clamp(d0, d1);
        let k = self.ends.partition_point(|&end| xc >= end);
        // The subdomain [lo, hi) of piece k.
        let lo = if k == 0 { d0 } else { self.bounds[k - 1] };
        let hi = self.bounds.get(k).copied().unwrap_or(d1);
        let (e0, e1) = (
            self.encode.get(2 * k).copied().unwrap_or(0.0),
            self.encode.get(2 * k + 1).copied().unwrap_or(1.0),
        );
        let xe = if (hi - lo).abs() < f32::EPSILON {
            e0
        } else {
            e0 + (xc - lo) * (e1 - e0) / (hi - lo)
        };
        let sub = doc.resolve_shared(&self.functions[k]).ok()?;
        let prepared = self.entries[self.first[k]]
            .get_or_init(|| prepare_named(&self.functions[k], doc, &self.room));
        let mut out = eval_pdf_function_at_depth(&sub, doc, &[xe], prepared, depth + 1)?;
        // §7.10.1: a function's outputs are clipped to its own /Range too.
        crate::functions::clip_to_bounds(&mut out, &self.range);
        Some(out)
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

/// The most inputs, and the most outputs, a function may have: a colour has at
/// most 32 components (Annex C, Table C.1), and no function of a file gives or
/// takes more. Every evaluation costs the outputs it computes, and a shading
/// or a page evaluates a function many thousand times.
const MAX_FUNCTION_COMPONENTS: usize = 32;

/// The most pieces of a stitching function (§7.10.4). An evaluation with none
/// prepared reads its arrays. This limit is ours; gradients have a few dozen.
const MAX_STITCHED_FUNCTIONS: usize = 4096;

/// Whether the arrays of a function of type `ftype` are as long as the
/// function can use, told from their lengths alone; says so when not.
fn has_usable_lengths(dict: &HashMap<String, Object>, doc: &PdfDocument, ftype: i64) -> bool {
    let most_of = |key: &str| match key {
        "C0" | "C1" | "Size" => MAX_FUNCTION_COMPONENTS,
        "Functions" | "Bounds" => MAX_STITCHED_FUNCTIONS,
        "Encode" if ftype == 3 => 2 * MAX_STITCHED_FUNCTIONS,
        _ => 2 * MAX_FUNCTION_COMPONENTS,
    };
    let keys = [
        "Domain",
        "Range",
        "C0",
        "C1",
        "Size",
        "Encode",
        "Decode",
        "Functions",
        "Bounds",
    ];
    let too_long = keys.into_iter().find(|key| {
        dict.get(*key)
            .and_then(|v| doc.resolve_shared(v).ok()?.as_array().map(|a| a.len()))
            .is_some_and(|len| len > most_of(key))
    });
    if let Some(key) = too_long {
        report_malformed_function(&format!(
            "the /{key} of a function has more than {} elements",
            most_of(key)
        ));
    }
    too_long.is_none()
}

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
        // Only where a function is asked for may an array of them stand
        // (Table 78 and the like); its elements, and the `/Functions` of a
        // stitching function (Table 41), are functions. Arrays of arrays
        // multiplied the evaluations at every level.
        if depth > 0 {
            return None;
        }
        // An array of n single-output functions, one per colour component.
        if arr.len() > MAX_FUNCTION_COMPONENTS {
            report_malformed_function(&format!(
                "an array of more than {MAX_FUNCTION_COMPONENTS} functions stands where one for \
                 each colour component is asked for"
            ));
            return None;
        }
        let (entries, room) = match prepared {
            PreparedFunction::Array(entries, room) if entries.len() == arr.len() => {
                (&entries[..], Some(room))
            },
            _ => (&[][..], None),
        };
        let mut out = Vec::with_capacity(arr.len());
        for (i, f) in arr.iter().enumerate() {
            let resolved = doc.resolve_shared(f).ok()?;
            let entry = match (entries.get(i), room) {
                (Some(lazy), Some(room)) => lazy.get_or_init(|| prepare_named(f, doc, room)),
                _ => &PreparedFunction::Nothing,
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
    // The arrays of a prepared stitching function were looked at then.
    if matches!(prepared, PreparedFunction::Unusable)
        || !(matches!(prepared, PreparedFunction::Stitched(_))
            || has_usable_lengths(dict, doc, ftype))
    {
        return None;
    }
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
        3 => {
            let x = *inputs.first()?;
            match prepared {
                PreparedFunction::Stitched(stitching) => stitching.eval(doc, x, depth),
                _ => Stitching::of(dict, doc, &Room::of(MAX_PREPARED_BYTES))?.eval(doc, x, depth),
            }
        },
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
    Some(number_or_null(&*doc.resolve_shared(dict.get(key)?).ok()?))
}

/// `object` if it is a number, and `null` for any other: these are read at every
/// evaluation, and what is no number may be of any size.
fn number_or_null(object: &Object) -> Object {
    match object {
        Object::Integer(_) | Object::Real(_) => object.clone(),
        _ => Object::Null,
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
    let value = doc.resolve_shared(dict.get(key)?).ok()?;
    let items = value.as_array()?;
    if key == "Functions" {
        return Some(items.to_vec());
    }
    Some(numbers_or_null(items, doc))
}

fn numbers_or_null(items: &[Object], doc: &PdfDocument) -> Vec<Object> {
    let number = |item| {
        doc.resolve_shared(item)
            .map_or(Object::Null, |item| number_or_null(&item))
    };
    items.iter().map(number).collect()
}

/// The entries of an exponential function (§7.10.3, Table 40) without any other, each read
/// through its references; `None` when `func` is of another type. It is small whatever the
/// file holds.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // for shadings
pub(crate) fn exponential_entries(func: &Object, doc: &PdfDocument) -> Option<Object> {
    let dict = func.as_dict()?;
    if dict_int(dict, "FunctionType", doc) != Some(2) {
        return None;
    }
    // The longest is a /Range; one more number still shows as too many.
    let array = |key: &str| {
        let value = doc.resolve_shared(dict.get(key)?).ok()?;
        let items = value.as_array()?;
        let items = &items[..items.len().min(2 * MAX_FUNCTION_COMPONENTS + 1)];
        Some(Object::Array(numbers_or_null(items, doc)))
    };
    let arrays = ["Domain", "Range", "C0", "C1"].map(|key| (key, array(key)));
    let scalars = ["FunctionType", "N"].map(|key| (key, dict_scalar(dict, key, doc)));
    let stated = arrays.into_iter().chain(scalars);
    Some(Object::Dictionary(
        stated
            .filter_map(|(key, value)| Some((key.to_string(), value?)))
            .collect(),
    ))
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

/// The first `most` numbers of an array, read through references; none when one of them is no
/// number.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // shading breakpoints
fn first_numbers(
    dict: &HashMap<String, Object>,
    key: &str,
    doc: &PdfDocument,
    most: usize,
) -> Vec<f64> {
    let Some(stated) = dict
        .get(key)
        .and_then(|value| doc.resolve_shared(value).ok())
    else {
        return Vec::new();
    };
    let items = stated.as_array().map_or(&[][..], Vec::as_slice);
    let read = &items[..items.len().min(most)];
    crate::work::add(crate::work::Work::BreakpointNumbers, read.len());
    let number = |item: Object| match item {
        Object::Integer(value) => Some(f64::from(value as f32)),
        Object::Real(value) => Some(f64::from(value as f32)),
        _ => None,
    };
    let numbers: Option<Vec<f64>> = numbers_or_null(read, doc).into_iter().map(number).collect();
    numbers.unwrap_or_default()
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

/// How many function objects, and pieces of them, [`stitching_breakpoints`] visits before it
/// stops.
/// A stitching function may name the same subfunction many times over, and
/// nested that compounds; this bounds the walk the way `MAX_FUNCTION_DEPTH`
/// bounds the evaluation.
#[cfg_attr(not(feature = "rendering"), allow(dead_code))] // shading breakpoints
const MAX_BREAKPOINT_VISITS: usize = 16 * MAX_STITCHED_FUNCTIONS;

/// The inputs strictly inside `(a, b)` at which a one-input function changes
/// from one stitching piece to the next, sorted and without repeats, and how many functions
/// and pieces were looked at to find them.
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
pub(crate) fn stitching_breakpoints(
    func: &Object,
    doc: &PdfDocument,
    (a, b): (f64, f64),
) -> (Vec<f64>, usize) {
    let mut out = Vec::new();
    let mut visits = MAX_BREAKPOINT_VISITS;
    collect_breakpoints(func, doc, a, b, 0, &mut visits, &mut out);
    out.retain(|x| x.is_finite() && *x > a && *x < b);
    out.sort_by(f64::total_cmp);
    out.dedup();
    (out, MAX_BREAKPOINT_VISITS - visits)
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
        // As evaluation takes one: at the top, and of no more than these.
        if depth > 0 || arr.len() > MAX_FUNCTION_COMPONENTS {
            return;
        }
        for f in arr {
            if let Ok(resolved) = doc.resolve_shared(f) {
                collect_breakpoints(&resolved, doc, a, b, depth + 1, visits, out);
            }
        }
        return;
    }
    let Some(dict) = func.as_dict() else {
        return;
    };
    if dict_int(dict, "FunctionType", doc) != Some(3) || !has_usable_lengths(dict, doc, 3) {
        return;
    }
    let stated = dict
        .get("Functions")
        .and_then(|functions| doc.resolve_shared(functions).ok());
    let Some(funcs) = stated.as_deref().and_then(Object::as_array) else {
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
    // Of each array no more is read than the pieces use, so that reading them costs as much
    // as there are pieces.
    *visits = visits.saturating_sub(funcs.len());
    // As `Stitching` reads them: the first k − 1 bounds of k subfunctions,
    // and no pieces at all with fewer.
    let bounds = first_numbers(dict, "Bounds", doc, funcs.len() - 1);
    if bounds.len() + 1 < funcs.len() {
        return;
    }
    let encode = first_numbers(dict, "Encode", doc, 2 * funcs.len());
    // The pieces `Stitching` can select: one per bound plus one, never more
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
        let Ok(sub) = doc.resolve_shared(&funcs[k]) else {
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
#[path = "_tests/pdf_function__tests.rs"]
mod tests;
