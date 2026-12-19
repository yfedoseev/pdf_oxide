//! Inference-backend seam for OCR.
//!
//! `TextDetector` / `TextRecognizer` used to call `ort` (native ONNX
//! Runtime) inline, which has no `wasm32` story. This module isolates
//! the single "run an ONNX graph" operation behind [`InferenceBackend`]
//! so the same detector/recognizer + pre/post-processing drive either:
//!
//! * [`OrtBackend`] — native ONNX Runtime (`ocr` feature), the
//!   default everywhere it is available; unchanged behaviour.
//! * [`TractBackend`] — pure-Rust `tract` (`ocr-tract` feature, which
//!   `ml` implies), the path the browser/Deno/edge `wasm32` build uses
//!   since it needs no native library and no JS bridge. Validated to
//!   load + run the PaddleOCR det/rec graphs (Approach-B
//!   gate).
//!
//! Both consume ONNX model **bytes** and expose one call: a single
//! `f32` input tensor named `"x"` in, the first `f32` output tensor
//! out, as a dynamic-rank `ndarray`. All image normalization, box
//! extraction and CTC decoding stays shared in the sibling modules, so
//! the two backends are numerically comparable by construction.

use super::error::{OcrError, OcrResult};

/// One ONNX graph evaluation: `[N,C,H,W] f32` ("x") → first `f32`
/// output as a dynamic-rank array. Implementors must be `Send + Sync`
/// (the detector/recognizer are shared across threads on native).
pub(crate) trait InferenceBackend: Send + Sync {
    /// Run the graph on `input` and return the first output tensor.
    fn run(&self, input: &ndarray::Array4<f32>) -> OcrResult<ndarray::ArrayD<f32>>;

    /// How many recognition crops this backend runs together in one call.
    /// One, unless batching was measured to pay on it: on the pure-Rust
    /// backend a batch of same-width crops cost more work than the crops
    /// one by one, so it reads them one at a time.
    fn recognition_batch(&self) -> usize {
        1
    }
}

/// Build the backend appropriate for the current build: with the opt-in
/// `ocr-ort` feature, native ONNX Runtime when its library loads and the
/// pure-Rust `tract` backend when it does not; otherwise `tract` (which
/// `ocr`, `ml` and `wasm-ocr` bring). `num_threads` is honoured only by the
/// native backend.
#[allow(unused_variables)]
pub(crate) fn build_backend(
    model_bytes: &[u8],
    num_threads: usize,
) -> OcrResult<Box<dyn InferenceBackend>> {
    // Exactly one of these cfg blocks is compiled, and it is the
    // function's tail expression — no `return` needed (clippy-clean).
    // The native backend when its library loads; otherwise the pure-Rust
    // one, so a build that opted into ONNX Runtime still reads a page on a
    // machine without it, only more slowly.
    #[cfg(feature = "ocr-ort")]
    {
        match load_onnx_runtime() {
            Ok(_) => Ok(Box::new(OrtBackend::from_bytes(model_bytes, num_threads)?)),
            Err(e) => {
                log::warn!("{e}; running OCR on the pure-Rust backend instead");
                Ok(Box::new(TractBackend::from_bytes(model_bytes)?))
            },
        }
    }
    #[cfg(all(not(feature = "ocr-ort"), feature = "ocr-tract"))]
    {
        Ok(Box::new(TractBackend::from_bytes(model_bytes)?))
    }
    #[cfg(all(not(feature = "ocr-ort"), not(feature = "ocr-tract")))]
    {
        Err(OcrError::ModelLoadError(
            "no OCR inference backend compiled in (enable `ocr`, `ocr-tract` or `ocr-ort`)"
                .to_string(),
        ))
    }
}

// ---------------------------------------------------------------------------
// Native ONNX Runtime backend (`ort`).
// ---------------------------------------------------------------------------

/// How to make `libonnxruntime` loadable, for a load failure's message.
#[cfg(feature = "ocr-ort")]
const ORT_INSTALL_HINT: &str = "Install onnxruntime, then set ORT_DYLIB_PATH to the \
     library FILE (e.g. .../libonnxruntime.dylib) — not a directory — or add its \
     directory to DYLD_LIBRARY_PATH (macOS) / LD_LIBRARY_PATH (Linux).";

/// Load `libonnxruntime` through `ort`'s fallible entry point.
///
/// Left to itself, `ort` loads the library on first use through an
/// `expect`, so a missing library is a panic — which a `panic = "abort"`
/// build (the consumer's profile decides) cannot catch. Loading it here
/// first, from the same place `ort` would look, makes it an error under
/// any panic strategy. A library already loaded is not loaded again.
///
/// The load is tried once per process and its answer kept: after a failed
/// attempt `ort` reports a second one as a success and then resolves its
/// symbols in the wrong library, so a second engine (the recognizer after the
/// detector) took the native path without a runtime.
///
/// The answer is the runtime's environment, kept for the process: sessions
/// are built in it, and it lives as long as the process does.
#[cfg(feature = "ocr-ort")]
fn load_onnx_runtime() -> OcrResult<ort::environment::Environment> {
    static LOADED: std::sync::OnceLock<Result<ort::environment::Environment, String>> =
        std::sync::OnceLock::new();
    LOADED
        .get_or_init(|| {
            try_load_onnx_runtime().map_err(|e| match e {
                OcrError::ModelLoadError(message) => message,
                other => other.to_string(),
            })
        })
        .clone()
        .map_err(OcrError::ModelLoadError)
}

/// One attempt to load `libonnxruntime` and build its environment; see
/// [`load_onnx_runtime`].
#[cfg(feature = "ocr-ort")]
fn try_load_onnx_runtime() -> OcrResult<ort::environment::Environment> {
    let path = match std::env::var("ORT_DYLIB_PATH") {
        Ok(path) if !path.is_empty() => path,
        _ if cfg!(target_os = "windows") => "onnxruntime.dll".to_string(),
        _ if cfg!(any(target_os = "macos", target_os = "ios")) => {
            "libonnxruntime.dylib".to_string()
        },
        _ => "libonnxruntime.so".to_string(),
    };
    let builder = ort::init_from(&path).map_err(|e| {
        OcrError::ModelLoadError(format!(
            "ONNX Runtime could not be loaded from `{path}`: {e}. {ORT_INSTALL_HINT}"
        ))
    })?;
    builder.build().map_err(|e| {
        OcrError::ModelLoadError(format!(
            "ONNX Runtime loaded from `{path}` could not start its environment: {e}"
        ))
    })
}

#[cfg(feature = "ocr-ort")]
pub(crate) struct OrtBackend {
    // `Mutex` because `ort::Session::run` needs `&mut` while the
    // detector/recognizer are shared `&self` across threads — exactly
    // the prior `TextDetector`/`TextRecognizer` ownership model.
    session: std::sync::Mutex<ort::session::Session>,
}

#[cfg(feature = "ocr-ort")]
impl OrtBackend {
    pub(crate) fn from_bytes(model_bytes: &[u8], num_threads: usize) -> OcrResult<Self> {
        // A missing `libonnxruntime` (the default-wheel case where ORT is
        // not bundled) is reported by `load_onnx_runtime` as a clean
        // `OcrError::ModelLoadError`, which each binding's wrapper
        // translates to its language-native exception (`OcrUnavailable`
        // in Python / Java / Ruby / PHP / Go / C# / Node / WASM per
        // `research-typed-signals-cross-lang.md` §13). The builder chain
        // stays under `catch_unwind` so any other panic inside `ort` does
        // not cross the PyO3 / JNI / N-API / cgo / FFI boundary where
        // unwinding is available.
        //
        // `&[u8]` is already `UnwindSafe`, and `AssertUnwindSafe`
        // additionally allows borrowing it through the closure without
        // an owned copy. A previous revision called `.to_vec()` first,
        // which copied the full 50-100 MB PaddleOCR detection model on
        // the OCR hot path for no safety benefit.
        let environment = load_onnx_runtime()?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ort::session::Session::builder(&environment)
                .map_err(|e| {
                    OcrError::ModelLoadError(format!("Failed to create session builder: {}", e))
                })?
                .with_intra_threads(num_threads)
                .map_err(|e| OcrError::ModelLoadError(format!("Failed to set threads: {}", e)))?
                .commit_from_memory(model_bytes)
                .map_err(|e| OcrError::ModelLoadError(format!("Failed to load model: {}", e)))
        }));
        let session = match result {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => return Err(e),
            Err(panic_payload) => {
                let detail = panic_payload
                    .downcast::<String>()
                    .map(|b| *b)
                    .unwrap_or_else(|p| {
                        p.downcast::<&'static str>()
                            .map(|b| (*b).to_string())
                            .unwrap_or_else(|_| "unknown panic".to_string())
                    });
                return Err(OcrError::ModelLoadError(format!(
                    "ONNX Runtime initialisation panicked. {ORT_INSTALL_HINT} Detail: {detail}"
                )));
            },
        };
        Ok(Self {
            session: std::sync::Mutex::new(session),
        })
    }
}

#[cfg(feature = "ocr-ort")]
impl InferenceBackend for OrtBackend {
    /// ONNX Runtime runs a batch of same-width crops in less work than the
    /// crops one by one.
    fn recognition_batch(&self) -> usize {
        crate::ocr::recognizer::MAX_RECOGNITION_BATCH
    }

    fn run(&self, input: &ndarray::Array4<f32>) -> OcrResult<ndarray::ArrayD<f32>> {
        use ort::value::TensorRef;

        let mut session = self.session.lock().map_err(|e| {
            OcrError::InferenceError(format!("Failed to acquire session lock: {}", e))
        })?;

        let input_tensor = TensorRef::from_array_view(input).map_err(|e| {
            OcrError::InferenceError(format!("Failed to create input tensor: {}", e))
        })?;

        let outputs = session
            .run(ort::inputs!["x" => input_tensor])
            .map_err(|e| OcrError::InferenceError(format!("Inference failed: {}", e)))?;

        let (_, output_tensor) = outputs
            .iter()
            .next()
            .ok_or_else(|| OcrError::InferenceError("No output tensor found".to_string()))?;

        let view = output_tensor
            .try_extract_array::<f32>()
            .map_err(|e| OcrError::InferenceError(format!("Failed to extract output: {}", e)))?;

        // Own the data: the `outputs` (and its borrow of `session`) are
        // dropped at function end, so hand back an owned `ArrayD`.
        Ok(view.to_owned())
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust `tract` backend — the wasm32 path.
// ---------------------------------------------------------------------------

// When both `ocr` and `ocr-tract` are on (e.g. `--features ocr,ml`),
// the native `ort` backend wins in `build_backend`, so this type is
// compiled but unconstructed — intentional, not dead code. In a real
// `wasm-ocr` build (`ocr` off) it *is* constructed, so the allow is
// scoped to the combined-feature case only.
#[cfg(feature = "ocr-tract")]
#[cfg_attr(feature = "ocr-ort", allow(dead_code))]
pub(crate) struct TractBackend {
    // The unoptimized inference graph. PaddleOCR det/rec have dynamic
    // H/W, so a plan is specialised + cached per concrete input shape
    // on first use. The shapes follow the page images, so the cache
    // keeps the most recently used plans only.
    model: tract_onnx::prelude::InferenceModel,
    plans: std::sync::Mutex<PlanCache<TractPlan>>,
}

/// Most tract plans kept at once: one per recent input shape.
#[cfg(feature = "ocr-tract")]
const MAX_CACHED_PLANS: usize = 32;

/// Runnable plans keyed by input shape, least recently used first.
#[cfg(feature = "ocr-tract")]
#[cfg_attr(feature = "ocr-ort", allow(dead_code))]
struct PlanCache<V> {
    capacity: usize,
    entries: std::collections::VecDeque<(Vec<usize>, std::sync::Arc<V>)>,
}

#[cfg(feature = "ocr-tract")]
#[cfg_attr(feature = "ocr-ort", allow(dead_code))]
impl<V> PlanCache<V> {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: std::collections::VecDeque::with_capacity(capacity),
        }
    }

    /// The plan for `shape`, now the most recently used.
    fn get(&mut self, shape: &[usize]) -> Option<std::sync::Arc<V>> {
        let i = self.entries.iter().position(|(key, _)| key == shape)?;
        let entry = self.entries.remove(i)?;
        let plan = entry.1.clone();
        self.entries.push_back(entry);
        Some(plan)
    }

    /// Add a plan, evicting the least recently used one when full.
    fn insert(&mut self, shape: Vec<usize>, plan: std::sync::Arc<V>) {
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((shape, plan));
    }
}

#[cfg(feature = "ocr-tract")]
#[cfg_attr(feature = "ocr-ort", allow(dead_code))]
type TractPlan = tract_onnx::prelude::TypedRunnableModel;

#[cfg(feature = "ocr-tract")]
#[cfg_attr(feature = "ocr-ort", allow(dead_code))]
impl TractBackend {
    pub(crate) fn from_bytes(model_bytes: &[u8]) -> OcrResult<Self> {
        use tract_onnx::prelude::*;
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(model_bytes))
            .map_err(|e| OcrError::ModelLoadError(format!("tract: parse ONNX: {}", e)))?;
        Ok(Self {
            model,
            plans: std::sync::Mutex::new(PlanCache::new(MAX_CACHED_PLANS)),
        })
    }

    /// Specialise (or fetch a cached) runnable plan for `shape`.
    fn plan_for(&self, shape: &[usize]) -> OcrResult<std::sync::Arc<TractPlan>> {
        use tract_onnx::prelude::*;

        let mut plans = self
            .plans
            .lock()
            .map_err(|e| OcrError::InferenceError(format!("tract: plan lock: {}", e)))?;
        if let Some(p) = plans.get(shape) {
            return Ok(p);
        }
        // `into_optimized()` is mandatory, not a nicety: with only
        // `into_typed()` the DBNet detector graph is so slow on a
        // full-page image that a single inference effectively hangs
        // (empirically >5 min vs sub-second optimized — an earlier report task 5).
        let runnable = self
            .model
            .clone()
            .with_input_fact(0, f32::fact(shape).into())
            .map_err(|e| OcrError::InferenceError(format!("tract: input fact: {}", e)))?
            .into_optimized()
            .map_err(|e| OcrError::InferenceError(format!("tract: optimize: {}", e)))?
            .into_runnable()
            .map_err(|e| OcrError::InferenceError(format!("tract: runnable: {}", e)))?;
        // tract 0.23's `into_runnable()` already hands back an `Arc`.
        plans.insert(shape.to_vec(), runnable.clone());
        Ok(runnable)
    }
}

#[cfg(feature = "ocr-tract")]
impl InferenceBackend for TractBackend {
    fn run(&self, input: &ndarray::Array4<f32>) -> OcrResult<ndarray::ArrayD<f32>> {
        use tract_onnx::prelude::*;

        let shape: Vec<usize> = input.shape().to_vec();
        let plan = self.plan_for(&shape)?;

        // Bridge via flat data + shape rather than ndarray types:
        // tract bundles its own `ndarray` version, so array types are
        // not interchangeable with this crate's `ndarray`. `.iter()`
        // yields logical C-order, matching `shape`, regardless of the
        // input's memory layout.
        let data: Vec<f32> = input.iter().copied().collect();
        let tensor = Tensor::from_shape(&shape, &data)
            .map_err(|e| OcrError::InferenceError(format!("tract: input tensor: {}", e)))?;

        let result = plan
            .run(tvec!(tensor.into()))
            .map_err(|e| OcrError::InferenceError(format!("tract: run: {}", e)))?;

        let out = result
            .into_iter()
            .next()
            .ok_or_else(|| OcrError::InferenceError("tract: no output tensor".to_string()))?;

        let out_shape: Vec<usize> = out.shape().to_vec();
        // tract 0.23 moved flat-slice access behind a plain-storage view:
        // a tensor may be backed by non-contiguous storage, so asking for
        // the slice is now fallible in two steps rather than one.
        let plain = out
            .try_as_plain_ram()
            .map_err(|e| OcrError::InferenceError(format!("tract: output storage: {}", e)))?;
        let out_data = plain
            .as_slice::<f32>()
            .map_err(|e| OcrError::InferenceError(format!("tract: extract output: {}", e)))?;
        ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&out_shape), out_data.to_vec())
            .map_err(|e| OcrError::InferenceError(format!("tract: reshape output: {}", e)))
    }
}

// ---------------------------------------------------------------------------
// Task 5 — ort↔tract numerical-equivalence harness.
//
// Feeds an *identical* deterministic input tensor through both backends
// for the real PaddleOCR graphs and reports the output divergence. A
// large diff localizes the recognition garble to a tract inference op
// (vs. shared preprocessing/CTC, which cannot differ between backends).
// `#[ignore]`d: needs the model files and the ONNX Runtime dylib —
//   ORT_DYLIB_PATH=/path/libonnxruntime.so \
//   cargo test --features ocr,ml --lib backend::parity -- --ignored --nocapture
// ---------------------------------------------------------------------------
#[cfg(all(test, feature = "ocr-ort", feature = "ocr-tract"))]
mod parity {
    use super::*;

    fn models_dir() -> std::path::PathBuf {
        std::env::var_os("PDF_OXIDE_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(std::env::var("HOME").expect("HOME"))
                    .join(".cache/pdf_oxide/models")
            })
    }

    /// Reproducible input; values span a typical normalized range so the
    /// graphs exercise real arithmetic (we test engine *agreement*, not
    /// OCR correctness — identical bytes go to both backends).
    fn deterministic_input(shape: [usize; 4]) -> ndarray::Array4<f32> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.013).sin() * 2.0).collect();
        ndarray::Array4::from_shape_vec(shape, v).expect("input shape")
    }

    fn diff(a: &ndarray::ArrayD<f32>, b: &ndarray::ArrayD<f32>) -> (f32, f64) {
        assert_eq!(
            a.shape(),
            b.shape(),
            "ort/tract output SHAPES differ: {:?} vs {:?}",
            a.shape(),
            b.shape()
        );
        let mut max = 0f32;
        let mut sum = 0f64;
        for (x, y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            max = max.max(d);
            sum += d as f64;
        }
        (max, sum / a.len().max(1) as f64)
    }

    #[test]
    #[ignore = "needs PDF_OXIDE_MODEL_DIR models + ORT_DYLIB_PATH"]
    fn ort_vs_tract_detector() {
        let m = std::fs::read(models_dir().join("det.onnx")).expect("det.onnx");
        let ort = OrtBackend::from_bytes(&m, 1).expect("ort det");
        let tract = TractBackend::from_bytes(&m).expect("tract det");
        let inp = deterministic_input([1, 3, 640, 640]);
        let o = ort.run(&inp).expect("ort run");
        let t = tract.run(&inp).expect("tract run");
        let (mx, mean) = diff(&o, &t);
        println!("DET  shape={:?}  max_abs_diff={mx:.6}  mean_abs_diff={mean:.6}", o.shape());
        assert!(mx < 1e-2, "detector ort/tract diverge: max_abs_diff={mx}");
    }

    #[test]
    #[ignore = "needs PDF_OXIDE_MODEL_DIR models + ORT_DYLIB_PATH"]
    fn ort_vs_tract_recognizer() {
        let m = std::fs::read(models_dir().join("rec.onnx")).expect("rec.onnx");
        let ort = OrtBackend::from_bytes(&m, 1).expect("ort rec");
        let tract = TractBackend::from_bytes(&m).expect("tract rec");
        let inp = deterministic_input([1, 3, 48, 320]);
        let o = ort.run(&inp).expect("ort run");
        let t = tract.run(&inp).expect("tract run");
        let (mx, mean) = diff(&o, &t);
        println!("REC  shape={:?}  max_abs_diff={mx:.6}  mean_abs_diff={mean:.6}", o.shape());
        assert!(mx < 1e-2, "recognizer ort/tract diverge: max_abs_diff={mx}");
    }
}

#[cfg(all(test, feature = "ocr-tract"))]
mod plan_cache_tests {
    use super::PlanCache;
    use std::sync::Arc;

    /// Every distinct input shape optimises its own plan, and the shapes
    /// are PDF-controlled; the cache keeps the most recently used plans
    /// and evicts the rest.
    #[test]
    fn test_plan_cache_evicts_the_least_recently_used_shape() {
        let mut cache = PlanCache::new(2);
        cache.insert(vec![1, 3, 48, 100], Arc::new(1));
        cache.insert(vec![1, 3, 48, 200], Arc::new(2));
        assert_eq!(cache.get(&[1, 3, 48, 100]).as_deref(), Some(&1));
        cache.insert(vec![1, 3, 48, 300], Arc::new(3));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.get(&[1, 3, 48, 200]), None);
        assert_eq!(cache.get(&[1, 3, 48, 100]).as_deref(), Some(&1));
        assert_eq!(cache.get(&[1, 3, 48, 300]).as_deref(), Some(&3));
    }
}
