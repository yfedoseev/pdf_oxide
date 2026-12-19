//! Text recognition using SVTR model.
//!
//! SVTR (Scene Text Recognition with Visual and Linguistic Transformation)
//! recognizes text from cropped text region images.

use std::path::Path;

use image::DynamicImage;
use ndarray::Array4;

use super::backend::{build_backend, InferenceBackend};
use super::config::OcrConfig;
use super::error::{OcrError, OcrResult};
use super::preprocessor::preprocess_for_recognition;

/// Result of text recognition for a single text region.
#[derive(Debug, Clone)]
pub struct RecognitionResult {
    /// Recognized text
    pub text: String,
    /// Overall confidence score (0.0 - 1.0)
    pub confidence: f32,
    /// Per-character confidence scores
    pub char_confidences: Vec<f32>,
}

/// The most crops one model run recognizes together.
pub(crate) const MAX_RECOGNITION_BATCH: usize = 16;

/// The most bytes one batched model run may take, its input and its output
/// together: a batch of long lines over a large dictionary is cut to fewer
/// crops, down to one, so a run costs about what a few crops alone do.
pub(crate) const MAX_RECOGNITION_RUN_BYTES: usize = 32 << 20;

/// About how many bytes of model input a page's recognition holds at once:
/// crops are turned into inputs and dropped one by one, and their inputs are
/// recognized in windows that close once they reach this size (so a window
/// may exceed it by one input), so a page of many large text regions never
/// holds them all. A run's batch, bounded by [`MAX_RECOGNITION_RUN_BYTES`],
/// comes on top of the window.
pub(crate) const MAX_RECOGNITION_WINDOW_BYTES: usize = 64 << 20;

/// Text recognizer using an SVTR ONNX model, run through a pluggable
/// [`InferenceBackend`] (`ort` natively, `tract` on `wasm32`).
pub struct TextRecognizer {
    backend: Box<dyn InferenceBackend>,
    dictionary: Vec<char>,
    config: OcrConfig,
}

impl TextRecognizer {
    /// Create a new text recognizer from model file and dictionary.
    ///
    /// # Arguments
    ///
    /// * `model_path` - Path to the SVTR ONNX model file
    /// * `dict_path` - Path to the character dictionary file
    /// * `config` - OCR configuration
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::ocr::{TextRecognizer, OcrConfig};
    ///
    /// let recognizer = TextRecognizer::new(
    ///     "models/rec.onnx",
    ///     "models/en_dict.txt",
    ///     OcrConfig::default()
    /// )?;
    /// ```
    pub fn new(
        model_path: impl AsRef<Path>,
        dict_path: impl AsRef<Path>,
        config: OcrConfig,
    ) -> OcrResult<Self> {
        let model_bytes = std::fs::read(model_path.as_ref())
            .map_err(|e| OcrError::ModelLoadError(format!("Failed to read model file: {}", e)))?;

        let dict_content = std::fs::read_to_string(dict_path.as_ref())
            .map_err(|e| OcrError::DictionaryError(format!("Failed to read dictionary: {}", e)))?;

        Self::from_bytes(&model_bytes, &dict_content, config)
    }

    /// Create a new text recognizer from model bytes and dictionary string.
    ///
    /// # Arguments
    ///
    /// * `model_bytes` - ONNX model data as bytes
    /// * `dict_content` - Character dictionary as string (one char per line)
    /// * `config` - OCR configuration
    pub fn from_bytes(
        model_bytes: &[u8],
        dict_content: &str,
        config: OcrConfig,
    ) -> OcrResult<Self> {
        let dictionary = Self::parse_dictionary(dict_content)?;
        let backend = build_backend(model_bytes, config.num_threads)?;
        Ok(Self {
            backend,
            dictionary,
            config,
        })
    }

    /// Parse character dictionary from string.
    ///
    /// PaddleOCR convention: model output index 0 is the CTC blank token,
    /// and dictionary characters map to indices 1..N. We insert a blank
    /// placeholder at index 0 so that `dictionary[model_index]` gives
    /// the correct character.
    ///
    /// PaddleOCR also emits a **space** as its last class. Native
    /// provisioning (`AutoExtractor::prefetch_models`) appends a
    /// trailing-space line to the dict file so that class is decodable.
    /// The `wasm32` build, however, receives dict *bytes* directly from
    /// the host (no filesystem / no `prefetch_models` post-processing —
    /// An earlier report), so guarantee the space class here instead: append a
    /// trailing space unless the dict already ends with one. Idempotent
    /// (native dicts already end with `" "` → no-op) and safe for models
    /// without a space class (the extra index is simply never the
    /// arg-max). Without this, every inter-word space is dropped and the
    /// text runs together (empirically confirmed, an earlier report task 5).
    fn parse_dictionary(content: &str) -> OcrResult<Vec<char>> {
        let chars: Vec<char> = content
            .lines()
            .filter(|line| !line.is_empty())
            .filter_map(|line| line.chars().next())
            .collect();

        if chars.is_empty() {
            return Err(OcrError::DictionaryError("Dictionary is empty".to_string()));
        }

        // Prepend blank character at index 0 (PaddleOCR CTC blank convention)
        let mut dict = Vec::with_capacity(chars.len() + 2);
        dict.push('\0'); // index 0 = CTC blank
        dict.extend(chars);
        if dict.last() != Some(&' ') {
            dict.push(' '); // PaddleOCR space class (last)
        }

        Ok(dict)
    }

    /// Recognize text from a single cropped text region.
    ///
    /// # Arguments
    ///
    /// * `crop` - Cropped image of a text region
    ///
    /// # Returns
    ///
    /// Recognition result with text, confidence, and per-character scores.
    pub fn recognize(&self, crop: &DynamicImage) -> OcrResult<RecognitionResult> {
        // Preprocess the crop
        let input_tensor = preprocess_for_recognition(crop, self.config.rec_target_height)?;

        // Run inference
        self.run_inference(&input_tensor)
    }

    /// Recognize text from multiple cropped regions (batched).
    ///
    /// # Arguments
    ///
    /// * `crops` - Vector of cropped text region images
    ///
    /// # Returns
    ///
    /// Vector of recognition results.
    pub fn recognize_batch(&self, crops: &[DynamicImage]) -> OcrResult<Vec<RecognitionResult>> {
        let tensors = crops
            .iter()
            .map(|crop| self.preprocess(crop))
            .collect::<OcrResult<Vec<_>>>()?;
        self.recognize_tensors(&tensors)
    }

    /// The model input for one crop: resized to the recognition height and
    /// normalised. Far smaller than the crop itself, so a caller can drop the
    /// crop as soon as this exists.
    pub(crate) fn preprocess(&self, crop: &DynamicImage) -> OcrResult<Array4<f32>> {
        preprocess_for_recognition(crop, self.config.rec_target_height)
    }

    /// Recognize model inputs produced one by one by `inputs`, holding at
    /// most `window_bytes` of them at once: inputs gather until the budget,
    /// then run in width batches ([`Self::recognize_tensors`]) and are freed.
    /// Results come back in the order of `inputs`.
    pub(crate) fn recognize_streamed(
        &self,
        inputs: impl Iterator<Item = OcrResult<Array4<f32>>>,
        window_bytes: usize,
    ) -> OcrResult<Vec<RecognitionResult>> {
        let mut out = Vec::new();
        let mut window: Vec<Array4<f32>> = Vec::new();
        let mut held = 0usize;
        for input in inputs {
            let tensor = input?;
            held += tensor.len() * std::mem::size_of::<f32>();
            window.push(tensor);
            if held >= window_bytes {
                out.extend(self.recognize_tensors(&window)?);
                window.clear();
                held = 0;
            }
        }
        if !window.is_empty() {
            out.extend(self.recognize_tensors(&window)?);
        }
        Ok(out)
    }

    /// [`Self::recognize_batch`] on inputs already made by [`Self::preprocess`].
    pub(crate) fn recognize_tensors(
        &self,
        tensors: &[Array4<f32>],
    ) -> OcrResult<Vec<RecognitionResult>> {
        // Crops whose tensors have the same width run together: rows of one
        // run are independent, so each reads exactly what it reads alone.
        // Padding crops to a common width instead would change the text the
        // model reads near their ends.
        let mut by_width: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (i, tensor) in tensors.iter().enumerate() {
            by_width.entry(tensor.dim().3).or_default().push(i);
        }
        let mut results: Vec<Option<RecognitionResult>> =
            (0..tensors.len()).map(|_| None).collect();
        let batch = self
            .backend
            .recognition_batch()
            .clamp(1, MAX_RECOGNITION_BATCH);
        // A crop's share of a run: its input, and its output of one score per
        // dictionary entry (and the blank) at each of its width's steps.
        let classes = self.dictionary.len() + 1;
        for (&width, indices) in &by_width {
            let input = tensors[indices[0]].len();
            let output = (width / 8 + 1).saturating_mul(classes);
            let per_crop = input
                .saturating_add(output)
                .saturating_mul(std::mem::size_of::<f32>());
            let fits = (MAX_RECOGNITION_RUN_BYTES / per_crop.max(1)).max(1);
            for chunk in indices.chunks(batch.min(fits)) {
                if let [only] = chunk {
                    results[*only] = Some(self.run_inference(&tensors[*only])?);
                    continue;
                }
                let views: Vec<_> = chunk.iter().map(|&i| tensors[i].view()).collect();
                let batch = ndarray::concatenate(ndarray::Axis(0), &views).map_err(|e| {
                    OcrError::InferenceError(format!("cannot stack recognition crops: {e}"))
                })?;
                let output = self.backend.run(&batch)?;
                let view = output.view();
                if view.ndim() != 3 || view.shape()[0] != chunk.len() {
                    return Err(OcrError::InferenceError(format!(
                        "recognition model returned shape {:?} for a batch of {}",
                        view.shape(),
                        chunk.len()
                    )));
                }
                for (row, &i) in chunk.iter().enumerate() {
                    results[i] = Some(self.ctc_greedy_decode(&view, row)?);
                }
            }
        }
        Ok(results
            .into_iter()
            .map(|r| r.expect("every crop is in exactly one batch"))
            .collect())
    }

    /// Run model inference through the configured backend.
    fn run_inference(&self, input: &Array4<f32>) -> OcrResult<RecognitionResult> {
        // SVTR outputs `[N, T, C]` (or `[T, C]`) softmax scores.
        let output_array = self.backend.run(input)?;
        // Decode using CTC greedy decoding.
        self.ctc_greedy_decode(&output_array.view(), 0)
    }

    /// CTC greedy decoding.
    ///
    /// Takes softmax output [N, T, C] (row `row` of the batch) or [T, C]
    /// and produces text by:
    /// 1. Taking argmax at each timestep
    /// 2. Removing consecutive duplicates
    /// 3. Removing blank tokens
    fn ctc_greedy_decode(
        &self,
        output: &ndarray::ArrayViewD<f32>,
        row: usize,
    ) -> OcrResult<RecognitionResult> {
        let shape = output.shape();

        // Handle different output shapes
        let (seq_len, num_classes) = match shape.len() {
            2 if row == 0 => (shape[0], shape[1]),
            3 if row < shape[0] => (shape[1], shape[2]),
            _ => {
                return Err(OcrError::InferenceError(format!(
                    "Unexpected output shape: {:?} for row {}, expected 2D or 3D tensor",
                    shape, row
                )));
            },
        };

        let blank_idx = 0; // PaddleOCR CTC blank is always index 0
        let mut text = String::new();
        let mut char_confidences = Vec::new();
        let mut prev_idx = blank_idx;

        for t in 0..seq_len {
            // Find argmax and max confidence for this timestep
            let mut max_idx = 0;
            let mut max_conf = f32::MIN;

            for c in 0..num_classes {
                let prob = if shape.len() == 3 {
                    output[[row, t, c]]
                } else {
                    output[[t, c]]
                };

                if prob > max_conf {
                    max_conf = prob;
                    max_idx = c;
                }
            }

            // Skip if same as previous or blank
            if max_idx != prev_idx && max_idx != blank_idx && max_idx < self.dictionary.len() {
                let ch = self.dictionary[max_idx];
                if ch != '\0' {
                    text.push(ch);
                    char_confidences.push(max_conf);
                }
            }

            prev_idx = max_idx;
        }

        // Calculate overall confidence as geometric mean of character confidences
        let confidence = if char_confidences.is_empty() {
            0.0
        } else {
            let log_sum: f32 = char_confidences.iter().map(|c| c.ln()).sum();
            (log_sum / char_confidences.len() as f32).exp()
        };

        Ok(RecognitionResult {
            text,
            confidence,
            char_confidences,
        })
    }

    /// Get the character dictionary.
    pub fn dictionary(&self) -> &[char] {
        &self.dictionary
    }

    /// Check if a model is loaded. A `TextRecognizer` cannot be
    /// constructed without a successfully built backend, so this is
    /// always `true` once the value exists (kept for API stability).
    pub fn is_loaded(&self) -> bool {
        true
    }
}

// `TextRecognizer` is `Send + Sync`: the backend trait object is bound
// `Send + Sync` and all other fields are.

#[cfg(test)]
mod tests {
    use super::*;

    /// A backend standing in for the recognition model: it counts its runs
    /// and, for each row of the batch, emits one class per 8 columns, chosen
    /// by the row's own pixels, so each crop decodes to its own text.
    struct CountingBackend {
        runs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        classes: usize,
        batch: usize,
    }

    impl InferenceBackend for CountingBackend {
        fn recognition_batch(&self) -> usize {
            self.batch
        }

        fn run(&self, input: &Array4<f32>) -> OcrResult<ndarray::ArrayD<f32>> {
            self.runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let (n, _, _, w) = input.dim();
            let steps = (w / 8).max(1);
            let mut out = ndarray::Array3::<f32>::zeros((n, steps, self.classes));
            for row in 0..n {
                for t in 0..steps {
                    // The pixel value at the step's column picks the class:
                    // different crops give different texts, and a decoder
                    // that read the wrong row would read another crop's.
                    let v = input[[row, 0, 0, (t * 8).min(w - 1)]];
                    let class = 1 + (((v + 1.0) * 10.0) as usize + t) % (self.classes - 1);
                    out[[row, t, class]] = 1.0;
                }
            }
            Ok(out.into_dyn())
        }
    }

    fn counting_recognizer() -> (TextRecognizer, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        counting_recognizer_batching(MAX_RECOGNITION_BATCH)
    }

    fn counting_recognizer_batching(
        batch: usize,
    ) -> (TextRecognizer, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let dictionary = TextRecognizer::parse_dictionary("a\nb\nc\nd\ne\nf\ng\nh").unwrap();
        let classes = dictionary.len();
        let recognizer = TextRecognizer {
            backend: Box::new(CountingBackend {
                runs: runs.clone(),
                classes,
                batch,
            }),
            dictionary,
            config: OcrConfig::default(),
        };
        (recognizer, runs)
    }

    /// A crop `w` pixels wide at the recognition height, with a grey level
    /// that makes its decoded text its own.
    fn crop(w: u32, grey: u8) -> DynamicImage {
        let h = OcrConfig::default().rec_target_height;
        DynamicImage::ImageRgb8(image::RgbImage::from_pixel(w, h, image::Rgb([grey, grey, grey])))
    }

    /// A backend that reads one crop per run gets one run per crop, and the
    /// texts are those the batching backend reads.
    #[test]
    fn test_a_backend_that_reads_one_crop_at_a_time_is_given_one_crop_per_run() {
        let crops: Vec<DynamicImage> = [(64, 10), (64, 120), (64, 200), (128, 60)]
            .iter()
            .map(|&(w, g)| crop(w, g))
            .collect();
        let (single, runs) = counting_recognizer_batching(1);
        let one_by_one = single.recognize_batch(&crops).unwrap();
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), crops.len());
        let (batching, _) = counting_recognizer();
        let batched = batching.recognize_batch(&crops).unwrap();
        let texts = |r: &[RecognitionResult]| r.iter().map(|x| x.text.clone()).collect::<Vec<_>>();
        assert_eq!(texts(&one_by_one), texts(&batched));
    }

    /// Crops of the same width run through the model together, one run per
    /// width, and each reads exactly what it reads alone.
    #[test]
    fn test_crops_of_one_width_are_recognized_in_one_run() {
        let crops: Vec<DynamicImage> = [
            (64, 10),
            (128, 60),
            (64, 120),
            (64, 200),
            (128, 250),
            (96, 90),
        ]
        .iter()
        .map(|&(w, g)| crop(w, g))
        .collect();
        let (recognizer, runs) = counting_recognizer();
        let alone: Vec<String> = crops
            .iter()
            .map(|c| recognizer.recognize(c).unwrap().text)
            .collect();
        runs.store(0, std::sync::atomic::Ordering::SeqCst);

        let together = recognizer.recognize_batch(&crops).unwrap();
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 3, "one run per crop width");
        let texts: Vec<String> = together.into_iter().map(|r| r.text).collect();
        assert_eq!(texts, alone, "each crop reads what it reads alone, in its own place");
    }

    /// Streamed inputs are held in windows of the byte budget: with a budget
    /// of two inputs, six crops of one width run as three batches of two,
    /// never all six at once, and still read what each reads alone.
    #[test]
    fn test_streamed_inputs_are_held_in_windows_of_the_budget() {
        let crops: Vec<DynamicImage> = (0..6).map(|i| crop(64, (i * 31) as u8)).collect();
        let (recognizer, runs) = counting_recognizer();
        let alone: Vec<String> = crops
            .iter()
            .map(|c| recognizer.recognize(c).unwrap().text)
            .collect();
        runs.store(0, std::sync::atomic::Ordering::SeqCst);
        let one = recognizer.preprocess(&crops[0]).unwrap();
        let two_inputs = 2 * one.len() * std::mem::size_of::<f32>();
        let streamed = recognizer
            .recognize_streamed(crops.iter().map(|c| recognizer.preprocess(c)), two_inputs)
            .unwrap();
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 3, "three windows of two");
        let texts: Vec<String> = streamed.into_iter().map(|r| r.text).collect();
        assert_eq!(texts, alone);
    }

    /// The last window runs even when it is short of the budget: five
    /// crops in windows of two run as two, two and one.
    #[test]
    fn test_the_last_window_runs_short_of_the_budget() {
        let crops: Vec<DynamicImage> = (0..5).map(|i| crop(64, (i * 37) as u8)).collect();
        let (recognizer, runs) = counting_recognizer();
        let alone: Vec<String> = crops
            .iter()
            .map(|c| recognizer.recognize(c).unwrap().text)
            .collect();
        runs.store(0, std::sync::atomic::Ordering::SeqCst);
        let one = recognizer.preprocess(&crops[0]).unwrap();
        let two_inputs = 2 * one.len() * std::mem::size_of::<f32>();
        let streamed = recognizer
            .recognize_streamed(crops.iter().map(|c| recognizer.preprocess(c)), two_inputs)
            .unwrap();
        assert_eq!(
            runs.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "windows of two, two and one"
        );
        let texts: Vec<String> = streamed.into_iter().map(|r| r.text).collect();
        assert_eq!(texts, alone);
    }

    /// A run is bounded in bytes as well as in crops: over a dictionary large
    /// enough that sixteen crops' outputs would pass the run budget, the
    /// crops run in smaller batches, and read what they read alone.
    #[test]
    fn test_a_batch_over_a_large_dictionary_is_cut_to_the_run_budget() {
        let entries: String = (0x10000u32..0x10000 + 70_000)
            .filter_map(char::from_u32)
            .map(|c| format!("{c}\n"))
            .collect();
        let dictionary = TextRecognizer::parse_dictionary(&entries).unwrap();
        let runs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let classes = dictionary.len();
        let recognizer = TextRecognizer {
            backend: Box::new(CountingBackend {
                runs: runs.clone(),
                classes,
                batch: MAX_RECOGNITION_BATCH,
            }),
            dictionary,
            config: OcrConfig::default(),
        };
        let crops: Vec<DynamicImage> = (0..MAX_RECOGNITION_BATCH)
            .map(|i| crop(64, (i * 13) as u8))
            .collect();
        let alone: Vec<String> = crops
            .iter()
            .map(|c| recognizer.recognize(c).unwrap().text)
            .collect();
        runs.store(0, std::sync::atomic::Ordering::SeqCst);
        let batched = recognizer.recognize_batch(&crops).unwrap();
        let n = runs.load(std::sync::atomic::Ordering::SeqCst);
        assert!(n > 1, "sixteen crops over a large dictionary ran as one batch");
        let texts: Vec<String> = batched.into_iter().map(|r| r.text).collect();
        assert_eq!(texts, alone);
    }

    /// A backend whose output does not have one row per crop of the batch is
    /// an error naming the shape, never a misread.
    #[test]
    fn test_a_batch_output_of_the_wrong_shape_is_an_error() {
        struct OneRow;
        impl InferenceBackend for OneRow {
            fn recognition_batch(&self) -> usize {
                MAX_RECOGNITION_BATCH
            }
            fn run(&self, input: &Array4<f32>) -> OcrResult<ndarray::ArrayD<f32>> {
                let steps = (input.dim().3 / 8).max(1);
                Ok(ndarray::Array3::<f32>::zeros((1, steps, 4)).into_dyn())
            }
        }
        let recognizer = TextRecognizer {
            backend: Box::new(OneRow),
            dictionary: TextRecognizer::parse_dictionary("a\nb\nc").unwrap(),
            config: OcrConfig::default(),
        };
        let crops = vec![crop(64, 10), crop(64, 90)];
        let err = recognizer
            .recognize_batch(&crops)
            .expect_err("one row for two crops");
        assert!(format!("{err}").contains("shape"), "{err}");
    }

    /// A batch is split at the batch cap, so one width with many crops still
    /// runs in bounded pieces.
    #[test]
    fn test_a_batch_is_split_at_its_cap() {
        let crops: Vec<DynamicImage> = (0..(MAX_RECOGNITION_BATCH + 3))
            .map(|i| crop(64, (i * 7) as u8))
            .collect();
        let (recognizer, runs) = counting_recognizer();
        let results = recognizer.recognize_batch(&crops).unwrap();
        assert_eq!(results.len(), crops.len());
        assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn test_parse_dictionary() {
        let dict_content = "a\nb\nc\n1\n2\n3";
        let dict = TextRecognizer::parse_dictionary(dict_content).unwrap();

        // 1 blank + 6 chars + appended PaddleOCR space class.
        assert_eq!(dict.len(), 8);
        assert_eq!(dict[0], '\0'); // Blank at index 0 (PaddleOCR CTC convention)
        assert_eq!(dict[1], 'a');
        assert_eq!(dict[6], '3');
        assert_eq!(dict[7], ' '); // space is the last class
    }

    #[test]
    fn test_parse_dictionary_space_class_is_idempotent() {
        // A dict that already ends with a lone-space line (how native
        // `prefetch_models` writes it) must NOT get a second space —
        // otherwise the dict is one class too long and every output
        // index is shifted, garbling all text (task 5).
        let with_space = TextRecognizer::parse_dictionary("a\nb\n ").unwrap();
        assert_eq!(with_space, vec!['\0', 'a', 'b', ' ']);

        // A raw dict with no space line (how the wasm host supplies
        // bytes) gets exactly one space appended so the space class is
        // decodable and inter-word spaces survive.
        let no_space = TextRecognizer::parse_dictionary("a\nb").unwrap();
        assert_eq!(no_space, vec!['\0', 'a', 'b', ' ']);
    }

    #[test]
    fn test_parse_dictionary_empty() {
        let result = TextRecognizer::parse_dictionary("");
        assert!(result.is_err());
    }

    #[test]
    fn test_recognition_result() {
        let result = RecognitionResult {
            text: "Hello".to_string(),
            confidence: 0.95,
            char_confidences: vec![0.99, 0.98, 0.92, 0.93, 0.95],
        };

        assert_eq!(result.text, "Hello");
        assert!(result.confidence > 0.9);
        assert_eq!(result.char_confidences.len(), 5);
    }
}
