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
    assert_eq!(runs.load(std::sync::atomic::Ordering::SeqCst), 3, "windows of two, two and one");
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
