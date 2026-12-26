;; Coverage for the Clojure facade over the Java binding. Self-contained: builds
;; its own PDF from Markdown, and exercises every public fn in pdf-oxide.core at
;; least once — matching the "one test per public member" standard of the other
;; pdf_oxide bindings. Handles are AutoCloseable -> `with-open`.
(ns pdf-oxide.core-test
  (:require [clojure.test :refer [deftest is]]
            [pdf-oxide.core :as pdf])
  (:import [fyi.oxide.pdf.geometry BBox]
           [fyi.oxide.pdf.compliance PdfALevel]
           [fyi.oxide.pdf.exception PdfUnsupportedException]))

(defn sample-pdf ^bytes []
  (with-open [p (pdf/from-markdown "# Alpha Heading\n\nHello world from the Clojure facade. Beta gamma.\n")]
    (pdf/save p)))

(deftest creation-from-markdown-and-html
  (let [md (sample-pdf)]
    (is (> (count md) 100))
    (is (= (byte \%) (aget md 0))))
  (with-open [p (pdf/from-html "<h1>Hi</h1><p>body</p>")]
    (is (> (count (pdf/save p)) 100))))

(deftest document-open-and-extraction
  (with-open [d (pdf/open (sample-pdf))]
    (is (pdf/open? d))
    (is (>= (pdf/page-count d) 1))
    (is (let [t (pdf/extract-text d 0)] (or (.contains t "Hello") (.contains t "Alpha"))))
    (is (seq (pdf/to-markdown d)))
    (is (seq (pdf/to-markdown d 0)))
    (is (.contains (pdf/to-html d) "<"))
    (is (.contains (pdf/to-html d 0) "<"))
    (is (seq (pdf/extract-structured d 0)))
    (is (vector? (pdf/pages d)))))

(deftest open-with-password-and-authenticate
  (with-open [d (pdf/open (sample-pdf))]
    ;; non-encrypted doc: authenticate is callable and returns a boolean.
    (is (boolean? (pdf/authenticate d "anything")))))

(deftest page-element-extraction
  (with-open [d (pdf/open (sample-pdf))]
    (let [pg (pdf/page d 0)
          ws (pdf/words pg)]
      (is (pos? (.width pg)))
      (is (seq ws))
      (is (seq (.text (first ws))))
      (is (vector? (pdf/lines pg)))
      (is (vector? (pdf/chars pg)))
      (is (vector? (pdf/tables pg)))
      (is (vector? (pdf/images pg)))
      (is (vector? (pdf/image-handles pg)))
      (is (vector? (pdf/annotations pg)))
      (is (let [t (pdf/page-text pg)] (or (.contains t "Hello") (.contains t "Alpha"))))
      (is (string? (pdf/page-text pg (BBox. 0.0 0.0 1000.0 1000.0)))))))

(deftest search-and-forms
  (with-open [d (pdf/open (sample-pdf))]
    (let [ms (pdf/search d "Hello")]
      (is (seq ms))
      (is (.contains (.text (first ms)) "Hello")))
    ;; The sample is built from Markdown: it has no form, so no fields.
    (is (= [] (pdf/form-fields d)))))

(deftest prepare-and-clear-search-index
  (with-open [d (pdf/open (sample-pdf))]
    (pdf/prepare-search d)
    (is (seq (pdf/search d "Hello")))
    (pdf/clear-search-index d)
    (is (seq (pdf/search d "Hello")))))

(deftest render-page
  (with-open [d (pdf/open (sample-pdf))]
    (is (> (count (pdf/render d 0)) 100))
    (is (> (count (pdf/render d 0 150)) 100))))

(deftest metadata-optional->nil
  ;; The writer names itself: Producer "pdf_oxide <version>", default Creator
  ;; "pdf_oxide". A broken Optional -> nil conversion would give nil here.
  (with-open [d (pdf/open (sample-pdf))]
    (is (.startsWith ^String (pdf/producer d) "pdf_oxide "))
    (is (= "pdf_oxide" (pdf/creator d)))))

(deftest document-info-reads-the-information-dictionary
  (with-open [d (pdf/open (sample-pdf))]
    (let [info (pdf/document-info d)]
      (is (= #{:title :author :subject :keywords :creator :producer
               :creation-date :modification-date}
             (set (keys info))))
      (is (= (pdf/producer d) (:producer info)))
      (is (= "pdf_oxide" (:creator info)))
      (is (nil? (:keywords info))))))

(deftest viewer-settings-and-open-action-are-json
  (with-open [d (pdf/open "../tests/fixtures/viewer_settings_open_action.pdf")]
    (is (.contains ^String (pdf/viewer-settings-json d) "\"page_mode\":\"UseOutlines\""))
    (is (.contains ^String (pdf/open-action-json d) "\"kind\":\"destination\"")))
  (with-open [d (pdf/open (sample-pdf))]
    (is (.contains ^String (pdf/viewer-settings-json d) "\"page_mode\":\"UseNone\""))))

(deftest document-editor-redaction-and-save
  (with-open [ed (pdf/editor (sample-pdf))]
    (is (pdf/open? ed))
    (pdf/scrub-metadata ed)
    (pdf/add-redaction ed 0 (BBox. 10.0 10.0 50.0 20.0))
    (let [result (pdf/apply-redactions ed)]
      (is (= 1 (.regionsApplied ^fyi.oxide.pdf.redaction.RedactResult result))))
    (is (> (count (pdf/editor-save ed)) 100))))

(deftest auto-extractor
  (with-open [d (pdf/open (sample-pdf))]
    (let [t (pdf/auto-text (pdf/auto-extractor d))]
      (is (or (.contains t "Hello") (.contains t "Alpha"))))))

(deftest convert-to-pdf-a-round-trip
  (let [result (pdf/convert-to-pdf-a (sample-pdf) PdfALevel/A_2B)]
    (is (> (count (.convertedPdf result)) 100))
    (with-open [d (pdf/open (.convertedPdf result))]
      (is (= 1 (pdf/page-count d))))))

(deftest convert-to-pdf-a-rejects-pdf-a-4
  (is (thrown? PdfUnsupportedException (pdf/convert-to-pdf-a (sample-pdf) PdfALevel/A_4))))

(deftest explicit-close
  ;; `close` is the escape hatch for non-with-open usage.
  (let [d (pdf/open (sample-pdf))]
    (is (pdf/open? d))
    (pdf/close d)
    (is (not (pdf/open? d)))))

(deftest reads-options-and-text-order-are-reachable
  (with-open [d (pdf/open "../tests/fixtures/read_surface.pdf")]
    (is (.contains ^String (pdf/effective-metadata-json d) "\"title\":\"Read surface\""))
    (is (= "2.0" (pdf/page-user-unit-json d 0)))
    (is (= "\"Structure\"" (pdf/page-tab-order-json d 0)))
    (is (.contains ^String (pdf/name-tree-json d "Dests") "\"name\":\"Intro\""))
    (is (.contains ^String (pdf/piece-info-json d) "SyntheticApp"))
    (is (= "[]" (pdf/piece-info-json d 0)))
    (let [out (pdf/to-plain-text-with-options d 0 {:include_artifacts false})]
      (is (not (.contains ^String out "Running header")))
      (is (.contains ^String out "Ledger")))
    (is (thrown? Exception (pdf/to-html-with-options d -1 {})))
    (let [spans ^String (pdf/spans-json d 0 :content-stream)]
      (is (< (.indexOf spans "\"tail\"") (.indexOf spans "\"Title\"") (.indexOf spans "\"Bo\""))))
    (is (.contains ^String (pdf/chars-json d 0 :top-to-bottom) "\"font_ascent\":0.8"))))

(deftest characters-are-read-without-to-unicode-when-asked
  (with-open [d (pdf/open "../tests/fixtures/to_unicode_one_letter_off.pdf")]
    (let [page (pdf/page d 0)
          text (fn [maps] (apply str (map :char maps)))]
      (is (= "tbu" (text (pdf/char-maps page))))
      (is (= "sat" (text (pdf/char-maps page false))))
      (is (= 3 (count (pdf/chars page false))))
      (is (.contains ^String (pdf/chars-json d 0 :content-stream) "\"char\":\"t\""))
      (is (.contains ^String (pdf/chars-json d 0 :content-stream false) "\"char\":\"s\"")))))

(deftest signing-into-an-existing-signature-field
  (let [fixtures (java.nio.file.Paths/get "../tests/fixtures" (make-array String 0))
        pdf-bytes (java.nio.file.Files/readAllBytes (.resolve fixtures "empty_signature_field.pdf"))
        p12 (java.nio.file.Files/readAllBytes (.resolve fixtures "test_signing.p12"))
        signed (pdf/sign-into-field pdf-bytes p12 "testpass" "Approval" "Approved" nil)]
    (is (> (count signed) (count pdf-bytes)))
    (with-open [d (pdf/open signed)]
      (is (= 1 (pdf/page-count d))))
    (is (thrown? Exception (pdf/sign-into-field pdf-bytes p12 "testpass" "Missing")))))

