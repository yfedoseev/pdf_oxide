;; The Java surface the facade used to leave to interop: page geometry, the
;; document's version and metadata fields, text elements as maps, validation,
;; signing and verification, auto-extraction with a configuration, splitting by
;; bookmarks, the editor's form fields and saves, creation from images and text,
;; and the crypto policy. Surface only: each fn reaches the Java binding and
;; returns Clojure data; the semantics are tested in Rust.
(ns pdf-oxide.facade-coverage-test
  (:require [clojure.java.io :as io]
            [clojure.test :refer [deftest is testing]]
            [pdf-oxide.core :as pdf]))

(defn- sample ^bytes []
  (with-open [p (pdf/from-markdown "# Alpha\n\nBravo charlie bravo.\n")]
    (pdf/save p)))

(defn- fixture ^java.io.File [name]
  (io/file ".." "tests" "fixtures" name))

(deftest page-geometry-and-document-fields
  (with-open [d (pdf/open (sample))]
    (let [pg (pdf/page d 0)]
      (is (= 0 (pdf/page-index pg)))
      (is (pos? (pdf/page-width pg)))
      (is (pos? (pdf/page-height pg)))
      (is (contains? #{0 90 180 270} (pdf/page-rotation pg)))
      (is (= #{:x0 :y0 :x1 :y1 :width :height} (set (keys (pdf/media-box pg)))))
      (is (= (pdf/media-box pg) (pdf/crop-box pg))))
    (is (= #{:major :minor} (set (keys (pdf/version d)))))
    (is (false? (pdf/encrypted? d)))
    (is (boolean? (pdf/has-structure-tree? d)))
    (testing "document information fields are values or nil"
      (doseq [f [pdf/title pdf/author pdf/subject pdf/keywords pdf/creation-date pdf/modification-date]]
        (is (or (nil? (f d)) (string? (f d))))))
    (is (string? (pdf/extract-text-auto d 0)))
    (is (= 1 (count (pdf/pages-seq d))))
    (is (string? (pdf/to-plain-text d)))))

(deftest text-elements-as-maps
  (with-open [d (pdf/open (sample))]
    (let [pg (pdf/page d 0)
          w (first (pdf/word-maps pg))
          l (first (pdf/line-maps pg))
          c (first (pdf/char-maps pg))]
      (is (= #{:text :bbox :confidence :sequence :rotation-degrees} (set (keys w))))
      (is (= #{:text :bbox :words} (set (keys l))))
      (is (= #{:char :codepoint :bbox :confidence :synthetic} (set (keys c))))
      (is (= #{:x0 :y0 :x1 :y1 :width :height} (set (keys (:bbox w))))))))

(deftest validation
  (with-open [d (pdf/open (sample))]
    (let [r (pdf/validate-pdf-a d :a-2b)]
      (is (boolean? (:valid r)))
      (is (vector? (:violations r)))
      (doseq [v (:violations r)]
        (is (contains? v :rule-id))))
    (is (boolean? (pdf/pdf-a? d :a-1b)))
    (is (boolean? (:valid (pdf/validate-pdf-ua d :ua-1))))
    (is (boolean? (pdf/pdf-ua? d :ua-1)))
    (is (boolean? (:valid (pdf/validate-pdf-x d :x-4))))
    (is (thrown? IllegalArgumentException (pdf/validate-pdf-a d :not-a-level)))))

(deftest signing-and-verification
  (let [p12 (java.nio.file.Files/readAllBytes (.toPath (fixture "test_signing.p12")))
        s (pdf/signer p12 "testpass")
        signed (pdf/sign s (sample) {:level :b-b :reason "Approval" :location "Here"})]
    (is (> (count signed) 100))
    (is (boolean? (pdf/verify s signed)))
    (is (contains? #{:no-signatures :intact :modified :invalid :unverifiable}
                   (pdf/verify-all signed)))
    (is (contains? #{:b-b :b-t :b-lt} (pdf/classify-level signed)))
    (is (thrown? IllegalArgumentException (pdf/sign s (sample) {:level :nope})))))

(deftest auto-extraction-with-a-configuration
  (with-open [d (pdf/open (sample))]
    (let [ax (pdf/auto-extractor d {:mode :text-only :min-ocr-confidence 0.5 :ocr-languages ["en"]})
          page (pdf/extract-auto-page ax 0)
          whole (pdf/extract-auto-document ax)]
      (is (string? (pdf/auto-text-for-page ax 0)))
      (is (= #{:text :markdown :html :reason :confidence :ocr-used :pages-needing-ocr}
             (set (keys page))))
      (is (keyword? (:reason page)))
      (is (vector? (:pages-needing-ocr whole)))
      (is (map? (pdf/auto-extract-page ax 0)))
      (is (map? (pdf/auto-extract-document ax)))
      (is (keyword? (pdf/classify-page ax 0)))
      (is (every? keyword? (pdf/classify-document ax)))
      (is (string? (pdf/extract-page-json ax 0)))
      (is (string? (pdf/extract-document-json ax)))
      (is (vector? (pdf/pages-needing-ocr ax))))
    (is (some? (pdf/auto-extractor d :fast)))
    (is (some? (pdf/auto-extractor d :balanced)))
    (is (some? (pdf/auto-extractor d :high-fidelity)))))

(deftest splitting-creation-editor-and-policy
  (let [src (sample)
        outlined (java.nio.file.Files/readAllBytes (.toPath (fixture "outline.pdf")))]
    (is (pos? (pdf/plan-split-by-bookmarks-count outlined 1)))
    (is (every? bytes? (pdf/split-by-bookmarks-from-bytes outlined 1)))
    (testing "a document without bookmarks is refused, not split into one piece"
      (is (thrown? fyi.oxide.pdf.exception.PdfException (pdf/split-by-bookmarks-from-bytes src 1))))
    (with-open [p (pdf/from-text "plain text")]
      (is (thrown? fyi.oxide.pdf.exception.PdfException (pdf/split-by-bookmarks p {:level 1})))
      (let [f (java.io.File/createTempFile "pdfoxide-clj" ".pdf")]
        (pdf/save-to p (.getPath f))
        (is (pos? (.length f)))
        (.delete f)))
    (with-open [p (pdf/from-images [(java.nio.file.Files/readAllBytes
                                     (.toPath (fixture "adobe_cmyk_10x11_white.jpg")))])]
      (is (> (count (pdf/save p)) 100)))
    (with-open [ed (pdf/editor src)]
      (is (= 0 (pdf/redaction-count ed)))
      (is (= 0 (pdf/redaction-count ed 0)))
      (is (contains? #{ed :refused}
                     (try (pdf/set-form-field ed "missing" "x") (catch Exception _ :refused))))
      (is (bytes? (pdf/save-incremental ed)))
      (let [f (java.io.File/createTempFile "pdfoxide-clj" ".pdf")]
        (pdf/save-to ed (.getPath f))
        (is (pos? (.length f)))
        (.delete f))))
  (is (contains? #{:compat :strict :fips-strict} (pdf/policy-mode))))
