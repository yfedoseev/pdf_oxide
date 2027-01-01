;; pdf_oxide — idiomatic Clojure wrapper over the `fyi.oxide:pdf-oxide` Java
;; binding (which owns the single JNI native bridge). No JNA / native code: we
;; call the Java classes directly via interop, returning Clojure-friendly values
;; (java.util.List -> vector, java.util.Optional -> value-or-nil). The handle
;; types (Pdf, PdfDocument, DocumentEditor) implement AutoCloseable, so use
;; `with-open` for deterministic cleanup.
(ns pdf-oxide.core
  (:refer-clojure :exclude [chars]) ; pdf/chars (page glyphs) intentionally shadows clojure.core/chars
  (:require [clojure.string :as str])
  (:import [fyi.oxide.pdf Pdf PdfDocument PdfPage DocumentEditor AutoExtractor PdfAConverter PdfSigner
            PdfValidator PdfPolicy]
           [fyi.oxide.pdf.auto AutoExtractConfig AutoResult ExtractMode]
           [fyi.oxide.pdf.compliance PdfALevel PdfUaLevel PdfXLevel ValidationResult ValidationViolation]
           [fyi.oxide.pdf.geometry BBox]
           [fyi.oxide.pdf.signature SignOptions SignatureLevel]
           [fyi.oxide.pdf.split SplitByBookmarksOptions]
           [fyi.oxide.pdf.text TextChar TextLine TextWord]
           [java.nio.file Paths]
           [java.util Optional]))

(defn- opt->nil
  "java.util.Optional -> value, or nil when empty."
  [^Optional o]
  (when (and o (.isPresent o)) (.get o)))

(defn- enum->kw
  "A Java enum constant as a keyword: B_LT -> :b-lt."
  [^Enum e]
  (keyword (str/lower-case (str/replace (.name e) "_" "-"))))

(defn- kw->enum
  "A keyword as the constant of `enum-class`: :b-lt -> B_LT. An unknown
  keyword throws IllegalArgumentException."
  [^Class enum-class kw]
  (Enum/valueOf enum-class (str/upper-case (str/replace (name kw) "-" "_"))))

(defn- path ^java.nio.file.Path [^String p] (Paths/get p (make-array String 0)))

;; ── Creation ────────────────────────────────────────────────────────────────
(defn from-markdown ^Pdf [^String markdown] (Pdf/fromMarkdown markdown))
(defn from-html ^Pdf [^String html] (Pdf/fromHtml html))
(defn from-text ^Pdf [^String text] (Pdf/fromText text))
(defn from-images
  "A Pdf with one page per image (JPEG or PNG byte arrays)."
  ^Pdf [images] (Pdf/fromImages (vec images)))
(defn save
  "Serialize a built Pdf to a byte array."
  ^bytes [^Pdf pdf] (.save pdf))

;; ── Opening ───────────────────────────────────────────────────────────────--
(defn open
  "Open a document from a byte array or a filesystem path string (optional password)."
  (^PdfDocument [source]
   (if (bytes? source) (PdfDocument/open ^bytes source) (PdfDocument/open ^String source)))
  (^PdfDocument [source ^String password]
   (if (bytes? source)
     (PdfDocument/open ^bytes source password)
     (PdfDocument/open ^String source password))))

;; ── Document queries / extraction ─────────────────────────────────────────--
(defn page-count [^PdfDocument doc] (.pageCount doc))
(defn version
  "The document's PDF version as {:major :minor}."
  [^PdfDocument doc]
  (let [v (.version doc)] {:major (.major v) :minor (.minor v)}))
(defn encrypted? [^PdfDocument doc] (.isEncrypted doc))
(defn has-structure-tree? [^PdfDocument doc] (.hasStructureTree doc))
(defn to-plain-text
  "The whole document as plain text."
  [^PdfDocument doc] (.toPlainText doc))
(defn extract-text-auto
  "A page's text, with OCR for scanned regions when the build has it."
  [^PdfDocument doc page] (.extractTextAuto doc (int page)))
(defn authenticate [^PdfDocument doc ^String password] (.authenticate doc password))
(defn extract-text [^PdfDocument doc page] (.extractText doc (int page)))
(defn to-markdown
  ([^PdfDocument doc] (.toMarkdown doc))
  ([^PdfDocument doc page] (.toMarkdown doc (int page))))
(defn to-html
  ([^PdfDocument doc] (.toHtml doc))
  ([^PdfDocument doc page] (.toHtml doc (int page))))
(defn extract-structured [^PdfDocument doc page] (.extractStructured doc (int page)))
(defn- warning->map
  "One `PdfWarning` as an idiomatic Clojure map.

  `:category` stays a STRING, never a keyword. The underlying category set is
  `#[non_exhaustive]` on the Rust side and gains members in minor releases;
  keywordising would invite `case`/`condp` dispatch that silently falls through
  on a token this version has never seen. Compare with `=` against the string,
  and pass anything else through.

  `:page` is nil for a document-scoped warning (xref recovery, trailer parse).
  nil and 0 are different answers."
  [^fyi.oxide.pdf.diagnostic.PdfWarning w]
  {:category     (.category w)
   :page         (.page w)
   :message      (.message w)
   :spec-section (.specSection w)})
(defn structured-warnings
  "The document's structured diagnostics as a vector of maps with keys
  `:category`, `:page`, `:message` and `:spec-section`. Non-destructive: a
  later call returns the same entries plus any raised since.

  Use `structured-warnings-json` for the raw wire format."
  [^PdfDocument doc] (mapv warning->map (.structuredWarnings doc)))
(defn take-structured-warnings
  "As `structured-warnings`, but drains: the returned entries are removed."
  [^PdfDocument doc] (mapv warning->map (.takeStructuredWarnings doc)))
(defn structured-warnings-json
  "The raw C-ABI JSON array string (\"[]\" when there are none). Prefer
  `structured-warnings`, which returns maps; this is for callers forwarding the
  wire format verbatim."
  [^PdfDocument doc] (.structuredWarningsJson doc))
(defn take-structured-warnings-json
  "As `structured-warnings-json`, but drains: the returned entries are removed."
  [^PdfDocument doc] (.takeStructuredWarningsJson doc))
(defn render
  (^bytes [^PdfDocument doc page] (.render doc (int page)))
  (^bytes [^PdfDocument doc page dpi] (.render doc (int page) (int dpi))))
(defn producer [^PdfDocument doc] (opt->nil (.producer doc)))
(defn creator [^PdfDocument doc] (opt->nil (.creator doc)))
(defn document-info
  "The document information dictionary as a map with keys `:title`, `:author`,
  `:subject`, `:keywords`, `:creator`, `:producer`, `:creation-date` and
  `:modification-date`; an entry the document does not carry is nil. Dates
  are the raw PDF date strings."
  [^PdfDocument doc]
  (let [^fyi.oxide.pdf.metadata.DocumentInfo i (.documentInfo doc)]
    {:title             (opt->nil (.title i))
     :author            (opt->nil (.author i))
     :subject           (opt->nil (.subject i))
     :keywords          (opt->nil (.keywords i))
     :creator           (opt->nil (.creator i))
     :producer          (opt->nil (.producer i))
     :creation-date     (opt->nil (.creationDate i))
     :modification-date (opt->nil (.modificationDate i))}))
(defn- info-field [doc k] (get (document-info doc) k))
(defn title "The /Info title, or nil." [doc] (info-field doc :title))
(defn author "The /Info author, or nil." [doc] (info-field doc :author))
(defn subject "The /Info subject, or nil." [doc] (info-field doc :subject))
(defn keywords "The /Info keywords, or nil." [doc] (info-field doc :keywords))
(defn creation-date "The /Info creation date (raw PDF date string), or nil." [doc] (info-field doc :creation-date))
(defn modification-date "The /Info modification date (raw PDF date string), or nil." [doc]
  (info-field doc :modification-date))
(defn viewer-settings-json
  "The catalog's viewer settings (page mode and layout, viewer preferences,
  URI base, requirements, ...) as the C-ABI JSON object string."
  [^PdfDocument doc] (.viewerSettingsJson doc))
(defn open-action-json
  "The catalog's /OpenAction as a JSON object string, or nil when the
  document has none."
  [^PdfDocument doc] (opt->nil (.openActionJson doc)))
(defn effective-metadata-json
  "The document information with the XMP metadata's precedence applied. As JSON text."
  [^PdfDocument doc] (.effectiveMetadataJson doc))
(defn file-identifier-json
  "The trailer /ID pair as two base64 strings, or null. As JSON text."
  [^PdfDocument doc] (.fileIdentifierJson doc))
(defn optional-content-json
  "The optional content properties (/OCProperties), or null. As JSON text."
  [^PdfDocument doc] (.optionalContentJson doc))
(defn document-additional-actions-json
  "The catalog's additional actions (/AA) as [{event, action}]. As JSON text."
  [^PdfDocument doc] (.documentAdditionalActionsJson doc))
(defn signature-field-constraints-json
  "The /Lock and /SV entries of each signature field. As JSON text."
  [^PdfDocument doc] (.signatureFieldConstraintsJson doc))
(defn pdf-extensions-json
  "The developer extensions the catalog declares (/Extensions). As JSON text."
  [^PdfDocument doc] (.pdfExtensionsJson doc))
(defn collection-items-json
  "The items of a portable collection. As JSON text."
  [^PdfDocument doc] (.collectionItemsJson doc))
(defn alternate-presentations-json
  "The alternate presentations (slide shows). As JSON text."
  [^PdfDocument doc] (.alternatePresentationsJson doc))
(defn related-files-json
  "The related-files arrays (/RF) of the embedded files. As JSON text."
  [^PdfDocument doc] (.relatedFilesJson doc))
(defn document-javascript-json
  "The document-level JavaScript as [{name, script}]. As JSON text."
  [^PdfDocument doc] (.documentJavascriptJson doc))
(defn web-capture-json
  "The web capture information, or null. As JSON text."
  [^PdfDocument doc] (.webCaptureJson doc))
(defn name-tree-json
  "The entries of one name tree, by its key (Dests, AP, JavaScript, Pages, Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions). As JSON text."
  [^PdfDocument doc ^String tree] (.nameTreeJson doc tree))
(defn structure-element-by-id-json
  "The structure element with this /ID, or null. As JSON text."
  [^PdfDocument doc ^String id] (.structureElementByIdJson doc id))
(defn associated-files-json
  "The associated files (/AF) of a page, or of the document when no page is given. As JSON text."
  ([^PdfDocument doc] (.associatedFilesJson doc))
  ([^PdfDocument doc page] (.associatedFilesJson doc (int page))))
(defn piece-info-json
  "The page-piece data (/PieceInfo) of a page, or of the document when no page is given. As JSON text."
  ([^PdfDocument doc] (.pieceInfoJson doc))
  ([^PdfDocument doc page] (.pieceInfoJson doc (int page))))
(defn page-xmp-metadata-json
  "The page's own XMP metadata, or null. As JSON text."
  [^PdfDocument doc page] (.pageXmpMetadataJson doc (int page)))
(defn page-thumbnail-json
  "The page's thumbnail as {width, height, png}, or null. As JSON text."
  [^PdfDocument doc page] (.pageThumbnailJson doc (int page)))
(defn page-transition-json
  "The page's transition (/Trans), or null. As JSON text."
  [^PdfDocument doc page] (.pageTransitionJson doc (int page)))
(defn page-user-unit-json
  "The page's user unit (/UserUnit, 1 when absent). As JSON text."
  [^PdfDocument doc page] (.pageUserUnitJson doc (int page)))
(defn page-tab-order-json
  "The page's tab order (/Tabs), or null. As JSON text."
  [^PdfDocument doc page] (.pageTabOrderJson doc (int page)))
(defn page-display-duration-json
  "The page's display duration in seconds (/Dur), or null. As JSON text."
  [^PdfDocument doc page] (.pageDisplayDurationJson doc (int page)))
(defn page-last-modified-json
  "The page's modification date (/LastModified), or null. As JSON text."
  [^PdfDocument doc page] (.pageLastModifiedJson doc (int page)))
(defn page-font-descriptors-json
  "The font descriptors of the page's fonts. As JSON text."
  [^PdfDocument doc page] (.pageFontDescriptorsJson doc (int page)))
(defn page-viewports-json
  "The page's viewports (/VP) and their measures. As JSON text."
  [^PdfDocument doc page] (.pageViewportsJson doc (int page)))
(defn separation-info-json
  "The page's separation information, or null. As JSON text."
  [^PdfDocument doc page] (.separationInfoJson doc (int page)))
(defn page-box-color-info-json
  "The page's box colour information, or null. As JSON text."
  [^PdfDocument doc page] (.pageBoxColorInfoJson doc (int page)))
(defn page-additional-actions-json
  "The page's additional actions (/AA) as [{event, action}]. As JSON text."
  [^PdfDocument doc page] (.pageAdditionalActionsJson doc (int page)))
(defn three-d-json
  "The page's 3D annotations. As JSON text."
  [^PdfDocument doc page] (.threeDJson doc (int page)))
(defn rich-media-json
  "The page's rich media annotations. As JSON text."
  [^PdfDocument doc page] (.richMediaJson doc (int page)))
(defn- options-map
  "A Clojure map of conversion options as the java.util.Map the Java binding takes."
  [options]
  (java.util.HashMap. ^java.util.Map (into {} (map (fn [[k v]] [(name k) v])) options)))
(defn to-markdown-with-options
  "Markdown of a page (or every page for nil) with ConversionOptions fields by
  their Rust names, e.g. {:include_artifacts false}; an unknown key throws."
  [^PdfDocument doc page options]
  (if (nil? page) (.toMarkdown doc ^java.util.Map (options-map options))
      (.toMarkdown doc (int page) ^java.util.Map (options-map options))))
(defn to-html-with-options
  "HTML of a page (or every page for nil) with conversion options."
  [^PdfDocument doc page options]
  (if (nil? page) (.toHtml doc ^java.util.Map (options-map options))
      (.toHtml doc (int page) ^java.util.Map (options-map options))))
(defn to-plain-text-with-options
  "Plain text of a page (or every page for nil) with conversion options."
  [^PdfDocument doc page options]
  (if (nil? page) (.toPlainText doc ^java.util.Map (options-map options))
      (.toPlainText doc (int page) ^java.util.Map (options-map options))))
(defn- reading-order
  [order]
  (case order
    :top-to-bottom fyi.oxide.pdf.text.ReadingOrder/TOP_TO_BOTTOM
    :column-aware fyi.oxide.pdf.text.ReadingOrder/COLUMN_AWARE
    :structure fyi.oxide.pdf.text.ReadingOrder/STRUCTURE
    :content-stream fyi.oxide.pdf.text.ReadingOrder/CONTENT_STREAM))
(defn chars-json
  "A page's characters with their metrics, sequence and declared font metrics
  as JSON text, in order :top-to-bottom or :content-stream. With
  use-to-unicode? false they are read as chars reads them so."
  ([doc page order] (chars-json doc page order true))
  ([^PdfDocument doc page order use-to-unicode?]
   (.charsJson (.page doc (int page)) (reading-order order) (boolean use-to-unicode?))))
(defn spans-json
  "A page's text spans with their sequence as JSON text, in order
  :top-to-bottom, :column-aware, :structure or :content-stream."
  [^PdfDocument doc page order]
  (.spansJson (.page doc (int page)) (reading-order order)))
(defn form-fields [^PdfDocument doc] (vec (.formFields doc)))
(defn search
  "Search the document; returns a vector of SearchMatch."
  [^PdfDocument doc ^String query] (vec (.search doc query)))
(defn prepare-search
  "Build the search index for every page up front, instead of the lazy
  per-page build `search` otherwise does on first use."
  [^PdfDocument doc] (.prepareSearch doc))
(defn clear-search-index
  "Drop the cached search index, if any, freeing its memory. `search`
  rebuilds it lazily on next use."
  [^PdfDocument doc] (.clearSearchIndex doc))
(defn page ^PdfPage [^PdfDocument doc idx] (.page doc (int idx)))
(defn pages [^PdfDocument doc] (vec (.pages doc)))
(defn pages-seq
  "The pages as a lazy seq, opened as they are read."
  [^PdfDocument doc] (iterator-seq (.iterator (.pagesStream doc))))

;; ── Page geometry ───────────────────────────────────────────────────────────
(defn bbox->map
  "A BBox as {:x0 :y0 :x1 :y1 :width :height}."
  [^BBox b]
  {:x0 (.x0 b) :y0 (.y0 b) :x1 (.x1 b) :y1 (.y1 b) :width (.width b) :height (.height b)})
(defn page-index [^PdfPage page] (.index page))
(defn page-width [^PdfPage page] (.width page))
(defn page-height [^PdfPage page] (.height page))
(defn page-rotation [^PdfPage page] (.rotation page))
(defn media-box [^PdfPage page] (bbox->map (.mediaBox page)))
(defn crop-box [^PdfPage page] (bbox->map (.cropBox page)))

;; ── Page element extraction (List -> vector) ─────────────────────────────────
(defn words [^PdfPage page] (vec (.words page)))
(defn lines [^PdfPage page] (vec (.lines page)))
(defn chars
  "The page's characters. With use-to-unicode? false every font is read as one
  that has no /ToUnicode: by its encoding and by the tables of its own program.
  It is for a file whose /ToUnicode is known to be wrong; where the map is
  right, the text read without it is poorer."
  ([page] (chars page true))
  ([^PdfPage page use-to-unicode?] (vec (.chars page (boolean use-to-unicode?)))))
(defn tables [^PdfPage page] (vec (.tables page)))
(defn images [^PdfPage page] (vec (.images page)))
(defn image-handles
  "The images `page` paints, read without decoding any of them."
  [^PdfPage page] (vec (.imageHandles page)))
(defn annotations [^PdfPage page] (vec (.annotations page)))
(defn word->map [^TextWord w]
  {:text (.text w) :bbox (bbox->map (.bbox w)) :confidence (.confidence w)
   :sequence (.sequence w) :rotation-degrees (.rotationDegrees w)})
(defn line->map [^TextLine l]
  {:text (.text l) :bbox (bbox->map (.bbox l)) :words (mapv word->map (.words l))})
(defn char->map [^TextChar c]
  {:char (.asString c) :codepoint (.codepoint c) :bbox (bbox->map (.bbox c))
   :confidence (.confidence c) :synthetic (.synthetic c)})
(defn word-maps "The page's words as maps." [^PdfPage page] (mapv word->map (.words page)))
(defn line-maps "The page's lines as maps." [^PdfPage page] (mapv line->map (.lines page)))
(defn char-maps
  "The page's characters, read as chars reads them, as maps."
  ([page] (char-maps page true))
  ([page use-to-unicode?] (mapv char->map (chars page use-to-unicode?))))
(defn page-text
  ([^PdfPage page] (.text page))
  ([^PdfPage page region] (.text page region)))

;; ── Editing ──────────────────────────────────────────────────────────────--
(defn editor
  "Open a DocumentEditor from a byte array or path string."
  ^DocumentEditor [source]
  (if (bytes? source) (DocumentEditor/open ^bytes source) (DocumentEditor/open ^String source)))
(defn scrub-metadata [^DocumentEditor ed] (.scrubMetadata ed))
(defn add-redaction [^DocumentEditor ed page region] (.addRedaction ed (int page) region))
(defn apply-redactions [^DocumentEditor ed] (.applyRedactionsDestructive ed))
(defn editor-save ^bytes [^DocumentEditor ed] (.save ed))
(defn set-form-field
  "Set a text field's value (a string) or a check box's state (a boolean)."
  ^DocumentEditor [^DocumentEditor ed ^String name value]
  (if (boolean? value) (.setFormField ed name (boolean value)) (.setFormField ed name ^String value)))
(defn redaction-count
  "Redactions queued on a page, or on every page."
  ([^DocumentEditor ed] (.redactionCount ed))
  ([^DocumentEditor ed page] (.redactionCount ed (int page))))
(defn save-incremental
  "The editor's changes as an incremental update appended to the source bytes."
  ^bytes [^DocumentEditor ed] (.saveIncremental ed))
(defn save-incremental-to [^DocumentEditor ed ^String out] (.saveIncrementalTo ed (path out)))
(defn save-to
  "Write a Pdf or a DocumentEditor to the file `out`."
  [resource ^String out]
  (if (instance? DocumentEditor resource)
    (.saveTo ^DocumentEditor resource (path out))
    (.saveTo ^Pdf resource (path out))))

;; ── Splitting ───────────────────────────────────────────────────────────────
(defn split-by-bookmarks
  "Split a Pdf at its bookmarks; opts {:level n :filename-prefix s}. A vector of byte arrays."
  [^Pdf pdf opts]
  (vec (.splitByBookmarks pdf (-> (SplitByBookmarksOptions/builder)
                                  (.withLevel (int (:level opts 1)))
                                  (.withFilenamePrefix ^String (:filename-prefix opts))
                                  (.build)))))
(defn plan-split-by-bookmarks-count [^bytes pdf-bytes level] (Pdf/planSplitByBookmarksCount pdf-bytes (int level)))
(defn split-by-bookmarks-from-bytes [^bytes pdf-bytes level] (vec (Pdf/splitByBookmarksFromBytes pdf-bytes (int level))))

;; ── Auto extraction ─────────────────────────────────────────────────────────
(defn- auto-config ^AutoExtractConfig [cfg]
  (cond-> (AutoExtractConfig/builder)
    (contains? cfg :mode) (.withMode ^ExtractMode (kw->enum ExtractMode (:mode cfg)))
    (contains? cfg :force-ocr-pages) (.withForceOcrPages ^java.util.List (mapv int (:force-ocr-pages cfg)))
    (contains? cfg :min-ocr-confidence) (.withMinOcrConfidence ^Double (double (:min-ocr-confidence cfg)))
    (contains? cfg :ocr-languages) (.withOcrLanguages ^java.util.List (vec (:ocr-languages cfg)))
    (contains? cfg :passwords) (.withPasswords ^java.util.List (vec (:passwords cfg)))
    (contains? cfg :top-margin-fraction) (.withTopMarginFraction (double (:top-margin-fraction cfg)))
    (contains? cfg :bottom-margin-fraction) (.withBottomMarginFraction (double (:bottom-margin-fraction cfg)))
    (contains? cfg :allow-single-column-tables)
    (.withAllowSingleColumnTables (boolean (:allow-single-column-tables cfg)))
    (contains? cfg :ocr-inline-images) (.withOcrInlineImages (boolean (:ocr-inline-images cfg)))
    true (.build)))
(defn auto-extractor
  "An AutoExtractor over `doc`: the default configuration, a preset (:fast,
  :balanced, :high-fidelity) or a configuration map (:mode :text-only/:auto/
  :force-ocr, :force-ocr-pages, :min-ocr-confidence, :ocr-languages,
  :passwords, :top-margin-fraction, :bottom-margin-fraction,
  :allow-single-column-tables, :ocr-inline-images)."
  ([^PdfDocument doc] (AutoExtractor/of doc))
  ([^PdfDocument doc config]
   (case config
     :fast (AutoExtractor/fast doc)
     :balanced (AutoExtractor/balanced doc)
     :high-fidelity (AutoExtractor/highFidelity doc)
     (AutoExtractor/of doc (auto-config config)))))
(defn auto-text [^AutoExtractor ax] (.extractText ax))
(defn auto-text-for-page [^AutoExtractor ax page] (.extractTextForPage ax (int page)))
(defn auto-result->map
  "An AutoResult as {:text :markdown :html :reason :confidence :ocr-used :pages-needing-ocr}."
  [^AutoResult r]
  {:text (.text r) :markdown (opt->nil (.markdown r)) :html (opt->nil (.html r))
   :reason (enum->kw (.reason r)) :confidence (.confidence r) :ocr-used (.ocrUsed r)
   :pages-needing-ocr (vec (.pagesNeedingOcr r))})
(defn extract-auto-page [^AutoExtractor ax page] (auto-result->map (.extractAutoPage ax (int page))))
(defn extract-auto-document [^AutoExtractor ax] (auto-result->map (.extractAutoDocument ax)))
(defn auto-extract-page [^AutoExtractor ax page] (auto-result->map (.extractPage ax (int page))))
(defn auto-extract-document [^AutoExtractor ax] (auto-result->map (.extractDocument ax)))
(defn classify-page "A page's kind: :text-layer, :scanned or :mixed." [^AutoExtractor ax page]
  (enum->kw (.classifyPageKind ax (int page))))
(defn classify-document [^AutoExtractor ax] (mapv enum->kw (.classifyDocumentKinds ax)))
(defn extract-page-json [^AutoExtractor ax page] (.extractPageJson ax (int page)))
(defn extract-document-json [^AutoExtractor ax] (.extractDocumentJson ax))
(defn pages-needing-ocr [^AutoExtractor ax] (:pages-needing-ocr (extract-auto-document ax)))

;; ── Compliance ────────────────────────────────────────────────────────────--
(defn- validation->map [^ValidationResult r]
  {:valid (.valid r)
   :violations (mapv (fn [^ValidationViolation v]
                       {:rule-id (.ruleId v) :description (.description v) :page (opt->nil (.pageIndex v))})
                     (.violations r))})
(defn validate-pdf-a
  "PDF/A validation at `level` (:a-1b, :a-2b, :a-3u, ...): {:valid :violations}."
  [^PdfDocument doc level] (validation->map (PdfValidator/validatePdfA doc (kw->enum PdfALevel level))))
(defn validate-pdf-ua
  "PDF/UA validation at `level` (:ua-1, :ua-2): {:valid :violations}."
  [^PdfDocument doc level] (validation->map (PdfValidator/validatePdfUa doc (kw->enum PdfUaLevel level))))
(defn validate-pdf-x
  "PDF/X validation at `level` (:x-1a-2001, :x-4, ...): {:valid :violations}."
  [^PdfDocument doc level] (validation->map (PdfValidator/validatePdfX doc (kw->enum PdfXLevel level))))
(defn pdf-a? [^PdfDocument doc level] (PdfValidator/isPdfA doc (kw->enum PdfALevel level)))
(defn pdf-ua? [^PdfDocument doc level] (PdfValidator/isPdfUa doc (kw->enum PdfUaLevel level)))
(defn convert-to-pdf-a
  "Convert `pdf-bytes` to the PDF/A conformance `level` (a fyi.oxide.pdf.compliance.PdfALevel
  constant, e.g. PdfALevel/A_2B). Returns a ConversionResult."
  ^fyi.oxide.pdf.compliance.ConversionResult [pdf-bytes ^PdfALevel level]
  (PdfAConverter/convert pdf-bytes level))

;; ── Signing ─────────────────────────────────────────────────────────────────
(defn signer
  "A PdfSigner from PKCS#12 bytes or a keystore path string and its password."
  ^PdfSigner [keystore ^String password]
  (if (bytes? keystore)
    (PdfSigner/fromPkcs12 ^bytes keystore password)
    (PdfSigner/fromPkcs12 (path keystore) password)))
(defn sign
  "Sign `pdf-bytes`; opts {:level :b-b/:b-t/:b-lt :reason :location :contact-info :tsa-url}."
  ^bytes [^PdfSigner s pdf-bytes opts]
  (.sign s ^bytes pdf-bytes
         (-> (SignOptions/builder)
             (.withLevel (kw->enum SignatureLevel (:level opts :b-b)))
             (.withReason ^String (:reason opts))
             (.withLocation ^String (:location opts))
             (.withContactInfo ^String (:contact-info opts))
             (.withTsaUrl ^String (:tsa-url opts))
             (.build))))
(defn verify
  "Whether every signature of `pdf-bytes` holds."
  [^PdfSigner s pdf-bytes] (.verify s ^bytes pdf-bytes))
(defn verify-all
  "The verdict over every signature: :no-signatures, :intact, :modified, :invalid, ..."
  [pdf-bytes] (enum->kw (PdfSigner/verifyAll ^bytes pdf-bytes)))
(defn classify-level
  "The PAdES level of the latest signature: :b-b, :b-t or :b-lt."
  [pdf-bytes] (enum->kw (PdfSigner/classifyLevel ^bytes pdf-bytes)))
(defn sign-into-field
  "Sign `pdf-bytes` into the document's existing, empty signature field named
  `field-name` (its fully qualified name), with credentials from the PKCS#12
  bytes `pkcs12` and `password`. Returns the signed bytes. The field's seed
  values (/SV) are checked and its lock (/Lock) recorded; a field the document
  does not have, one that is not a signature field or one already signed throws.
  `reason` and `location` may be nil."
  (^bytes [pdf-bytes pkcs12 ^String password ^String field-name]
   (sign-into-field pdf-bytes pkcs12 password field-name nil nil))
  (^bytes [pdf-bytes pkcs12 ^String password ^String field-name ^String reason ^String location]
   (.signIntoField (PdfSigner/fromPkcs12 ^bytes pkcs12 password) ^bytes pdf-bytes field-name reason location)))

;; ── Lifecycle (prefer `with-open`; these are escape hatches) ─────────────────
;; ── Crypto policy ───────────────────────────────────────────────────────────
(defn policy-mode "The process crypto policy: :compat, :strict or :fips-strict." []
  (enum->kw (PdfPolicy/current)))
(defn set-policy!
  "Set the process crypto policy once, before any other call: :compat, :strict or :fips-strict."
  [mode] (PdfPolicy/set (kw->enum fyi.oxide.pdf.policy.PolicyMode mode)))

(defn close [resource] (.close ^java.lang.AutoCloseable resource))
(defn open? [resource] (.isOpen resource))
