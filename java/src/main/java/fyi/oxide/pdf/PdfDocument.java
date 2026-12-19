/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import fyi.oxide.pdf.exception.PdfInvalidStateException;
import fyi.oxide.pdf.exception.PdfIoException;
import fyi.oxide.pdf.internal.NativeLoader;
import java.io.IOException;
import java.io.InputStream;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.LongConsumer;
import java.util.function.LongFunction;

/**
 * The primary read-only entry point to a PDF.
 *
 * <p><b>Lifecycle.</b> A {@code PdfDocument} owns native memory and
 * <b>must be closed</b> when no longer in use. The recommended idiom
 * is try-with-resources:
 *
 * <pre>{@code
 * try (PdfDocument doc = PdfDocument.open(Paths.get("invoice.pdf"))) {
 *     System.out.println(doc.extractText(0));
 * }
 * }</pre>
 *
 * <p>Calls to {@link #close()} are idempotent — a second call is a
 * no-op, NOT a JVM crash. A {@link java.lang.ref.Cleaner} backstop
 * is registered to free leaked handles and emit a warning, but
 * callers must not rely on it for timely cleanup; it runs on a
 * dedicated thread with no ordering guarantees.
 *
 * <p><b>Thread safety.</b> One instance can be shared between threads.
 * Reads (text, Markdown, HTML, rendering, search, page content) run
 * concurrently. {@link #close()}, {@link #authenticate}, search-index
 * changes, draining structured warnings and the {@link PdfValidator}
 * checks run exclusively: they wait for the calls already running and
 * make later calls wait. Every call blocks the calling thread until the
 * native work finishes; there is no cancellation of a running call. The
 * {@code *Async} methods ({@link #extractTextAsync(int)},
 * {@link #toMarkdownAsync()}, {@link #renderAsync(int)}, ...) run the same
 * call on an executor and return a {@link java.util.concurrent.CompletableFuture}
 * (see {@link PdfExecutors}). A call made after {@code close()} throws
 * {@link PdfInvalidStateException}.
 *
 * <p><b>Convenience helpers.</b> {@link #extractText(String)},
 * {@link #extractMarkdown(String)} and {@link #extractAuto(String)}
 * are static one-shots that open + extract + close in a single call.
 * Use them for the simple case; use {@link #open(Path)} +
 * try-with-resources for everything else.
 */
public final class PdfDocument implements AutoCloseable {

    static {
        NativeLoader.ensureLoaded();
    }

    /** Shared cleaner for leak detection (logs once per leaked handle). */
    private static final Cleaner CLEANER = Cleaner.create();

    /** Diagnostic: number of currently-live native handles. Test-only signal. */
    private static final AtomicLong LIVE_HANDLES = new AtomicLong(0);

    /**
     * Native handle state, **shared** between this {@code PdfDocument}
     * and its {@link HandleCleaner}. Stored in an {@link AtomicLong}
     * (not a {@code volatile long} field directly) so the cleaner
     * sees zero-ing done by {@link #close()} — captures-by-value
     * across the cleaner boundary would let the cleaner re-free a
     * pointer already freed by {@code close()} (the empirically-
     * observed glibc "double free or corruption (out)" — fixed by
     * this design).
     *
     * <p>The cleaner's reference to this object is OK for GC: the
     * cleaner holds only a reference to the {@code AtomicLong}, not
     * back to {@code PdfDocument}, so {@code PdfDocument} remains
     * GC-eligible once user code drops it.
     */
    private final AtomicLong handleState;

    /**
     * Orders native calls against {@link #close()}. Reads share the read
     * lock, so concurrent reads stay concurrent; {@code close()} and the
     * calls that mutate or take the document mutably take the write lock,
     * so the handle is never freed under a running call and two mutable
     * calls never overlap.
     */
    private final ReentrantReadWriteLock callLock = new ReentrantReadWriteLock();

    /** Cleaner registration for leak detection. */
    private final Cleaner.Cleanable cleanable;

    /**
     * Internal constructor. Public callers go through {@link #open}.
     * The native side leaks a {@code Box<PdfDocument>} and returns the
     * raw pointer cast to {@code jlong}; the Java side stores it and
     * frees on {@link #close()}.
     */
    private PdfDocument(long handle) {
        this.handleState = new AtomicLong(handle);
        LIVE_HANDLES.incrementAndGet();
        this.cleanable = CLEANER.register(this, new HandleCleaner(this.handleState));
    }

    // ────────────────────── factories ──────────────────────

    /**
     * Open a PDF from a filesystem path.
     *
     * @param path absolute or relative path to a PDF file.
     * @return a non-closed {@code PdfDocument} — caller is responsible
     *         for invoking {@link #close()} (use try-with-resources).
     * @throws fyi.oxide.pdf.exception.PdfParseException for malformed PDFs.
     * @throws fyi.oxide.pdf.exception.PdfEncryptedException for password-required PDFs.
     * @throws fyi.oxide.pdf.exception.PdfIoException for filesystem failures.
     */
    public static PdfDocument open(Path path) {
        Objects.requireNonNull(path, "path");
        final long h = nativeOpenPath(path.toAbsolutePath().toString());
        return new PdfDocument(h);
    }

    /** Convenience overload taking a string path. */
    public static PdfDocument open(String path) {
        Objects.requireNonNull(path, "path");
        return open(Paths.get(path));
    }

    /** Open a PDF from an in-memory byte array. The bytes are copied. */
    public static PdfDocument open(byte[] bytes) {
        Objects.requireNonNull(bytes, "bytes");
        final long h = nativeOpenBytes(bytes);
        return new PdfDocument(h);
    }

    /**
     * Open + authenticate in one call. Convenience for encrypted
     * PDFs where the password is known up front.
     *
     * @throws fyi.oxide.pdf.exception.PdfEncryptedException if the
     *         password is wrong (authentication returned false).
     */
    public static PdfDocument open(Path path, String password) {
        PdfDocument doc = open(path);
        try {
            if (!doc.authenticate(Objects.requireNonNull(password, "password"))) {
                throw new fyi.oxide.pdf.exception.PdfEncryptedException("wrong password for PDF: " + path);
            }
            return doc;
        } catch (RuntimeException | Error e) {
            doc.close();
            throw e;
        }
    }

    /** {@link #open(Path, String)} taking a string path. */
    public static PdfDocument open(String path, String password) {
        return open(Paths.get(Objects.requireNonNull(path, "path")), password);
    }

    /** {@link #open(Path, String)} taking in-memory bytes. */
    public static PdfDocument open(byte[] bytes, String password) {
        PdfDocument doc = open(bytes);
        try {
            if (!doc.authenticate(Objects.requireNonNull(password, "password"))) {
                throw new fyi.oxide.pdf.exception.PdfEncryptedException("wrong password for PDF (in-memory)");
            }
            return doc;
        } catch (RuntimeException | Error e) {
            doc.close();
            throw e;
        }
    }

    /** Open a PDF from an {@link InputStream}; reads to byte[] internally. */
    public static PdfDocument open(InputStream stream) {
        Objects.requireNonNull(stream, "stream");
        try {
            return open(readAll(stream));
        } catch (IOException e) {
            throw new PdfIoException("Failed reading InputStream: " + e.getMessage(), e);
        }
    }

    // ────────────────── static convenience ─────────────────

    /**
     * Open + extract page 0 text + close in one call. Convenience for
     * the most common case.
     */
    public static String extractText(String path) {
        try (PdfDocument doc = open(path)) {
            return doc.extractText(0);
        }
    }

    /** Same as {@link #extractText(String)} but accepting a {@link Path}. */
    public static String extractText(Path path) {
        try (PdfDocument doc = open(path)) {
            return doc.extractText(0);
        }
    }

    // ─────────────────────── instance ──────────────────────

    /**
     * Authenticate against this document's encryption with a password.
     *
     * <p>For unencrypted PDFs returns {@code true} immediately (no
     * authentication is needed). For encrypted PDFs returns
     * {@code true} on the correct password and {@code false} on the
     * wrong one.
     *
     * <p>Call once after {@link #open} before any extraction call —
     * subsequent calls on a successfully-authenticated document
     * succeed normally; calls before successful authentication on an
     * encrypted document throw {@link PdfEncryptedException}.
     *
     * @param password the password as bytes (UTF-8 typically; ISO 32000-1
     *                 §7.6.3 permits PDFDocEncoding for owner password).
     * @return {@code true} on success.
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public boolean authenticate(byte[] password) {
        Objects.requireNonNull(password, "password");
        return withExclusiveHandle(nativePtr -> nativeAuthenticate(nativePtr, password));
    }

    /** Convenience: {@code authenticate(password.getBytes(StandardCharsets.UTF_8))}. */
    public boolean authenticate(String password) {
        Objects.requireNonNull(password, "password");
        return authenticate(password.getBytes(java.nio.charset.StandardCharsets.UTF_8));
    }

    /** The PDF header version of a document. */
    public static final class Version {
        private final int major;
        private final int minor;

        Version(int major, int minor) {
            this.major = major;
            this.minor = minor;
        }

        public int major() {
            return major;
        }

        public int minor() {
            return minor;
        }

        @Override
        public boolean equals(Object other) {
            if (!(other instanceof Version)) {
                return false;
            }
            Version v = (Version) other;
            return v.major == major && v.minor == minor;
        }

        @Override
        public int hashCode() {
            return 31 * major + minor;
        }

        @Override
        public String toString() {
            return major + "." + minor;
        }
    }

    /**
     * @return the PDF header version (for example 1.7 is {@code Version(1, 7)}).
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public Version version() {
        int packed = withHandle(nativePtr -> nativeVersion(nativePtr));
        return new Version(packed >> 8, packed & 0xFF);
    }

    /**
     * @return {@code true} if the document has an encryption dictionary.
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public boolean isEncrypted() {
        return withHandle(nativePtr -> nativeIsEncrypted(nativePtr));
    }

    /**
     * @return {@code true} if the document carries a logical structure tree (a tagged PDF).
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public boolean hasStructureTree() {
        return withHandle(nativePtr -> nativeHasStructureTree(nativePtr));
    }

    /**
     * @return the plain text of the whole document, pages separated as in the other bindings.
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public String toPlainText() {
        return withHandle(nativePtr -> nativeToPlainText(nativePtr));
    }

    /**
     * One read of the C ABI's {@code pdf_document_read_json}: JSON text in the
     * shape of the Rust type, byte strings as base64.
     */
    private String readJson(String name, int pageIndex, @org.jspecify.annotations.Nullable String arg) {
        return withHandle(nativePtr -> nativeReadJson(nativePtr, name, pageIndex, arg));
    }

    /** The document information with the XMP metadata's precedence applied. @return the JSON text. */
    public String effectiveMetadataJson() {
        return readJson("effective_metadata", -1, null);
    }

    /** The trailer /ID pair as two base64 strings, or null. @return the JSON text. */
    public String fileIdentifierJson() {
        return readJson("file_identifier", -1, null);
    }

    /** The optional content properties (/OCProperties), or null. @return the JSON text. */
    public String optionalContentJson() {
        return readJson("optional_content", -1, null);
    }

    /** The catalog's additional actions (/AA) as [{event, action}]. @return the JSON text. */
    public String documentAdditionalActionsJson() {
        return readJson("document_actions", -1, null);
    }

    /** The /Lock and /SV entries of each signature field. @return the JSON text. */
    public String signatureFieldConstraintsJson() {
        return readJson("signature_field_constraints", -1, null);
    }

    /** The developer extensions the catalog declares (/Extensions). @return the JSON text. */
    public String pdfExtensionsJson() {
        return readJson("extensions", -1, null);
    }

    /** The items of a portable collection. @return the JSON text. */
    public String collectionItemsJson() {
        return readJson("collection_items", -1, null);
    }

    /** The alternate presentations (slide shows). @return the JSON text. */
    public String alternatePresentationsJson() {
        return readJson("alternate_presentations", -1, null);
    }

    /** The related-files arrays (/RF) of the embedded files. @return the JSON text. */
    public String relatedFilesJson() {
        return readJson("related_files", -1, null);
    }

    /** The document-level JavaScript as [{name, script}]. @return the JSON text. */
    public String documentJavascriptJson() {
        return readJson("document_javascript", -1, null);
    }

    /** The web capture information, or null. @return the JSON text. */
    public String webCaptureJson() {
        return readJson("web_capture", -1, null);
    }

    /** The entries of one name tree, by its key (Dests, AP, JavaScript, Pages, Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions). @return the JSON text. */
    public String nameTreeJson(String tree) {
        return readJson("name_tree", -1, java.util.Objects.requireNonNull(tree, "tree"));
    }

    /** The structure element with this /ID, or null. @return the JSON text ({@code null} JSON when there is none). */
    public String structureElementByIdJson(String id) {
        return readJson("structure_element", -1, java.util.Objects.requireNonNull(id, "id"));
    }

    /** The associated files (/AF) of a page, or of the document when no page is given. @return the document's, as JSON text. */
    public String associatedFilesJson() {
        return readJson("associated_files", -1, null);
    }

    /** The associated files (/AF) of a page, or of the document when no page is given. @param pageIndex 0-based page index. @return the page's, as JSON text. */
    public String associatedFilesJson(int pageIndex) {
        return readJson("associated_files", pageIndex, null);
    }

    /** The page-piece data (/PieceInfo) of a page, or of the document when no page is given. @return the document's, as JSON text. */
    public String pieceInfoJson() {
        return readJson("piece_info", -1, null);
    }

    /** The page-piece data (/PieceInfo) of a page, or of the document when no page is given. @param pageIndex 0-based page index. @return the page's, as JSON text. */
    public String pieceInfoJson(int pageIndex) {
        return readJson("piece_info", pageIndex, null);
    }

    /** The page's own XMP metadata, or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageXmpMetadataJson(int pageIndex) {
        return readJson("xmp_metadata", pageIndex, null);
    }

    /** The page's thumbnail as {width, height, png}, or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageThumbnailJson(int pageIndex) {
        return readJson("thumbnail", pageIndex, null);
    }

    /** The page's transition (/Trans), or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageTransitionJson(int pageIndex) {
        return readJson("transition", pageIndex, null);
    }

    /** The page's user unit (/UserUnit, 1 when absent). @param pageIndex 0-based page index. @return the JSON text. */
    public String pageUserUnitJson(int pageIndex) {
        return readJson("user_unit", pageIndex, null);
    }

    /** The page's tab order (/Tabs), or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageTabOrderJson(int pageIndex) {
        return readJson("tab_order", pageIndex, null);
    }

    /** The page's display duration in seconds (/Dur), or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageDisplayDurationJson(int pageIndex) {
        return readJson("display_duration", pageIndex, null);
    }

    /** The page's modification date (/LastModified), or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageLastModifiedJson(int pageIndex) {
        return readJson("last_modified", pageIndex, null);
    }

    /** The font descriptors of the page's fonts. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageFontDescriptorsJson(int pageIndex) {
        return readJson("font_descriptors", pageIndex, null);
    }

    /** The page's viewports (/VP) and their measures. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageViewportsJson(int pageIndex) {
        return readJson("viewports", pageIndex, null);
    }

    /** The page's separation information, or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String separationInfoJson(int pageIndex) {
        return readJson("separation_info", pageIndex, null);
    }

    /** The page's box colour information, or null. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageBoxColorInfoJson(int pageIndex) {
        return readJson("box_color_info", pageIndex, null);
    }

    /** The page's additional actions (/AA) as [{event, action}]. @param pageIndex 0-based page index. @return the JSON text. */
    public String pageAdditionalActionsJson(int pageIndex) {
        return readJson("page_actions", pageIndex, null);
    }

    /** The page's 3D annotations. @param pageIndex 0-based page index. @return the JSON text. */
    public String threeDJson(int pageIndex) {
        return readJson("three_d", pageIndex, null);
    }

    /** The page's rich media annotations. @param pageIndex 0-based page index. @return the JSON text. */
    public String richMediaJson(int pageIndex) {
        return readJson("rich_media", pageIndex, null);
    }

    private String convert(int kind, int pageIndex, boolean all, java.util.Map<String, ?> options) {
        String json = new org.json.JSONObject(java.util.Objects.requireNonNull(options, "options")).toString();
        return withHandle(nativePtr -> nativeConvertWithOptions(nativePtr, kind, pageIndex, json, all));
    }

    /**
     * Convert one page to Markdown with {@code options}, the
     * {@code ConversionOptions} fields by their Rust names (e.g.
     * {@code include_artifacts}); an unknown key throws.
     */
    public String toMarkdown(int pageIndex, java.util.Map<String, ?> options) {
        return convert(0, pageIndex, false, options);
    }

    /** Convert one page to HTML with {@code options}. */
    public String toHtml(int pageIndex, java.util.Map<String, ?> options) {
        return convert(1, pageIndex, false, options);
    }

    /** Convert one page to plain text with {@code options}. */
    public String toPlainText(int pageIndex, java.util.Map<String, ?> options) {
        return convert(2, pageIndex, false, options);
    }

    /** Convert every page to Markdown with {@code options}. */
    public String toMarkdown(java.util.Map<String, ?> options) {
        return convert(0, 0, true, options);
    }

    /** Convert every page to HTML with {@code options}. */
    public String toHtml(java.util.Map<String, ?> options) {
        return convert(1, 0, true, options);
    }

    /** Convert every page to plain text with {@code options}. */
    public String toPlainText(java.util.Map<String, ?> options) {
        return convert(2, 0, true, options);
    }

    /**
     * @return the number of pages in the document.
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public int pageCount() {
        return withHandle(nativePtr -> nativePageCount(nativePtr));
    }

    /**
     * Auto-routed extraction for a single page (v0.3.51).
     * Returns native text-layer content when present, OCR text for
     * scanned regions when the {@code ocr} feature is available, and
     * gracefully falls back to native + a logged warning when OCR is
     * unavailable — <b>never</b> throws
     * {@link fyi.oxide.pdf.exception.PdfOcrUnavailableException} on
     * this path (use {@link AutoExtractor#extractPage} with
     * {@code mode=FORCE_OCR} for the strict-OCR variant).
     *
     * @param pageIndex 0-based page index.
     * @return the extracted text; may be empty if the page has no text.
     */
    public String extractTextAuto(int pageIndex) {
        return withHandle(nativePtr -> nativeExtractTextAuto(nativePtr, pageIndex));
    }

    /**
     * This document's structured diagnostics, as a raw JSON array string
     * ({@code "[]"} when there are none). Non-destructive: a later call
     * returns the same entries plus any raised since.
     *
     * <p>Each entry looks like {@code {"category":"no_text_layer","page":0,
     * "message":"…","spec_section":null}}. The {@code category} token is
     * open-ended — new ones ship in minor releases, so keep it a string and
     * tolerate tokens this version does not know.
     *
     * @return a JSON array string; never {@code null}.
     */
    public String structuredWarningsJson() {
        return withHandle(nativePtr -> nativeStructuredWarnings(nativePtr));
    }

    /**
     * As {@link #structuredWarnings()}, but drains: the returned entries are
     * removed, so a batch pipeline can read per document without the sink
     * growing across the run.
     *
     * @return a JSON array string; never {@code null}.
     */
    public String takeStructuredWarningsJson() {
        return withExclusiveHandle(nativePtr -> nativeTakeStructuredWarnings(nativePtr));
    }

    /**
     * The document's structured diagnostics as records.
     * Non-destructive: a later call returns the same entries plus any raised
     * since.
     *
     * <p>Each {@link fyi.oxide.pdf.diagnostic.PdfWarning#category()} is an open
     * string, never an enum: the underlying set gains variants in minor
     * releases, and an unrecognised token is returned verbatim rather than
     * rejected.
     *
     * @return an unmodifiable list; never {@code null}.
     */
    public java.util.List<fyi.oxide.pdf.diagnostic.PdfWarning> structuredWarnings() {
        return fyi.oxide.pdf.diagnostic.PdfWarning.parseList(structuredWarningsJson());
    }

    /**
     * As {@link #structuredWarnings()}, but drains: the returned entries are
     * removed, so a batch pipeline can read per document without the sink
     * growing across the run.
     *
     * @return an unmodifiable list; never {@code null}.
     */
    public java.util.List<fyi.oxide.pdf.diagnostic.PdfWarning> takeStructuredWarnings() {
        return fyi.oxide.pdf.diagnostic.PdfWarning.parseList(takeStructuredWarningsJson());
    }

    /**
     * Render a page to PNG bytes at the default 150 DPI. Requires
     * the {@code rendering} Cargo feature on the {@code pdf_oxide_jni}
     * build (included in the {@code full} feature, which the
     * published fat-jar ships with).
     *
     * @param pageIndex 0-based page index.
     * @return PNG-encoded image bytes (decodable by {@link
     *         javax.imageio.ImageIO#read(java.io.InputStream)}).
     */
    public byte[] render(int pageIndex) {
        return withHandle(nativePtr -> nativeRenderPng(nativePtr, pageIndex, 0));
    }

    /**
     * Render a page to PNG bytes at the supplied DPI.
     *
     * @param pageIndex 0-based page index.
     * @param dpi resolution in dots-per-inch (e.g. 72, 150, 300).
     *            Must be positive; {@code &le; 0} uses the default 150.
     */
    public byte[] render(int pageIndex, int dpi) {
        return withHandle(nativePtr -> nativeRenderPng(nativePtr, pageIndex, dpi));
    }

    /**
     * @return the Document Info dictionary's {@code /Producer} entry,
     *         or {@link java.util.Optional#empty()} if missing.
     */
    public java.util.Optional<String> producer() {
        return java.util.Optional.ofNullable(withHandle(nativePtr -> nativeProducer(nativePtr)));
    }

    /**
     * @return the Document Info dictionary's {@code /Creator} entry,
     *         or {@link java.util.Optional#empty()} if missing.
     */
    public java.util.Optional<String> creator() {
        return java.util.Optional.ofNullable(withHandle(nativePtr -> nativeCreator(nativePtr)));
    }

    /**
     * The document information dictionary (ISO 32000-1 §14.3.3): title,
     * author, subject, keywords, creator, producer and the creation and
     * modification dates (raw PDF date strings, {@code D:YYYYMMDDHHmmSS...}).
     *
     * @return the information; an entry the document does not carry is
     *         {@link java.util.Optional#empty()}.
     */
    public fyi.oxide.pdf.metadata.DocumentInfo documentInfo() {
        String json = withHandle(nativePtr -> nativeDocumentInfo(nativePtr));
        org.json.JSONObject o = new org.json.JSONObject(json);
        return new fyi.oxide.pdf.metadata.DocumentInfo(
                optText(o, "title"),
                optText(o, "author"),
                optText(o, "subject"),
                optText(o, "keywords"),
                optText(o, "creator"),
                optText(o, "producer"),
                optText(o, "creation_date"),
                optText(o, "mod_date"));
    }

    private static @org.jspecify.annotations.Nullable String optText(org.json.JSONObject o, String key) {
        return o.isNull(key) ? null : o.getString(key);
    }

    /**
     * The catalog's viewer settings (ISO 32000-1 §7.7.2 Table 28, §12.2
     * Table 150) as a JSON object: {@code page_mode}, {@code page_layout},
     * {@code preferences} ({@code hide_toolbar}, {@code fit_window},
     * {@code right_to_left}, ...), {@code uri_base}, {@code needs_rendering},
     * {@code requirements}, {@code permissions}, {@code legal} and
     * {@code collection}. An entry the document leaves out reads as its
     * default.
     *
     * @return a JSON object string; never {@code null}.
     */
    public String viewerSettingsJson() {
        return withHandle(nativePtr -> nativeViewerSettings(nativePtr));
    }

    /**
     * What the document does when it is opened (the catalog's
     * {@code /OpenAction}) as a JSON object: {@code {"kind": "destination",
     * "destination": ...}} (an {@code explicit} destination has a 0-based
     * {@code page}, {@code fit} and {@code params}; a {@code named} one a
     * {@code name}) or {@code {"kind": "action", "action": ...}} (whose
     * {@code type} is the PDF action name, e.g. {@code URI}).
     *
     * @return the JSON, or {@link java.util.Optional#empty()} when the
     *         document has no open action.
     */
    public java.util.Optional<String> openActionJson() {
        return java.util.Optional.ofNullable(withHandle(nativePtr -> nativeOpenAction(nativePtr)));
    }

    /**
     * @return all AcroForm fields in this document.
     *         Limitation: each field's {@code pageIndex} is {@code -1}
     *         because pdf_oxide's form extractor doesn't yet expose
     *         per-field page placement; the field is identified by
     *         its {@code name} only.
     */
    public java.util.List<fyi.oxide.pdf.form.FormField> formFields() {
        return withHandle(nativePtr -> nativeFormFields(nativePtr));
    }

    /**
     * Search the document for a pattern (literal text by default;
     * regex when {@code regex=true}). Returns the matches in
     * document order with per-match page index, on-page bbox, and
     * the matched text.
     *
     * @param query           the pattern to search for.
     * @param caseInsensitive whether to ignore case.
     * @param regex           when true, treat {@code query} as a
     *                        regex; when false, treat as literal.
     * @param maxResults      cap on number of matches ({@code &le; 0}
     *                        means no cap).
     */
    public java.util.List<fyi.oxide.pdf.search.SearchMatch> search(
            String query, boolean caseInsensitive, boolean regex, int maxResults) {
        Objects.requireNonNull(query, "query");
        return search(query, caseInsensitive, regex, false, maxResults);
    }

    private java.util.List<fyi.oxide.pdf.search.SearchMatch> search(
            String query, boolean caseInsensitive, boolean regex, boolean wholeWord, int maxResults) {
        return withHandle(nativePtr -> nativeSearch(nativePtr, query, caseInsensitive, !regex, wholeWord, maxResults));
    }

    /**
     * Search with an options object; every option is honoured, including
     * {@code wholeWord}.
     */
    public java.util.List<fyi.oxide.pdf.search.SearchMatch> search(
            String query, fyi.oxide.pdf.search.SearchOptions options) {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(options, "options");
        return search(
                query,
                !options.caseSensitive(),
                options.regex(),
                options.wholeWord(),
                options.maxResults().orElse(0));
    }

    /** {@link #search(String, boolean, boolean, int)} with defaults (literal, case-sensitive, no cap). */
    public java.util.List<fyi.oxide.pdf.search.SearchMatch> search(String query) {
        return search(query, false, false, 0);
    }

    /**
     * Build the search index for every page up front, instead of the
     * lazy per-page build {@link #search(String)} otherwise does on
     * first use.
     */
    public void prepareSearch() {
        runExclusive(nativePtr -> nativePrepareSearch(nativePtr));
    }

    /**
     * Drop the cached search index, if any, freeing its memory.
     * {@link #search(String)} rebuilds it lazily on next use.
     */
    public void clearSearchIndex() {
        runExclusive(nativePtr -> nativeClearSearchIndex(nativePtr));
    }

    /**
     * Convenience: convert this document to Markdown. Equivalent to
     * {@link MarkdownConverter#toMarkdown(PdfDocument)}.
     */
    public String toMarkdown() {
        return MarkdownConverter.toMarkdown(this);
    }

    /**
     * Convenience: convert one page to Markdown. Equivalent to
     * {@link MarkdownConverter#toMarkdown(PdfDocument, int)}.
     */
    public String toMarkdown(int pageIndex) {
        return MarkdownConverter.toMarkdown(this, pageIndex);
    }

    /**
     * Convenience: convert this document to HTML. Equivalent to
     * {@link MarkdownConverter#toHtml(PdfDocument)}.
     */
    public String toHtml() {
        return MarkdownConverter.toHtml(this);
    }

    /**
     * Convenience: convert one page to HTML. Equivalent to
     * {@link MarkdownConverter#toHtml(PdfDocument, int)}.
     */
    public String toHtml(int pageIndex) {
        return MarkdownConverter.toHtml(this, pageIndex);
    }

    // ─────────────────────── async ────────────────────────
    //
    // Each *Async method runs the blocking native call of its synchronous
    // counterpart on an executor (PdfExecutors.defaultExecutor(), or the one
    // passed) and completes the returned future with the result. The call
    // takes this document's lock as the synchronous call does: reads share
    // it, close() waits for them. Cancelling the future before its task starts
    // skips the native call; a call that has started runs to completion.

    /**
     * {@link #extractText(int)} on the default executor.
     *
     * @param pageIndex 0-based page index.
     * @return a future of the page's text; it fails with the exception the synchronous call
     *         throws ({@link PdfInvalidStateException} once the document is closed).
     */
    public java.util.concurrent.CompletableFuture<String> extractTextAsync(int pageIndex) {
        return extractTextAsync(pageIndex, PdfExecutors.defaultExecutor());
    }

    /**
     * {@link #extractText(int)} on {@code executor}: the native call blocks one of its threads
     * for its whole length. Cancelling the future before the task starts skips the call.
     *
     * @param pageIndex 0-based page index.
     * @param executor  where the call runs.
     * @return a future of the page's text.
     */
    public java.util.concurrent.CompletableFuture<String> extractTextAsync(
            int pageIndex, java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, () -> extractText(pageIndex));
    }

    /**
     * {@link #extractText(int)} for every page, on the default executor, one task per page.
     *
     * @return a future of the pages' text in page order.
     */
    public java.util.concurrent.CompletableFuture<java.util.List<String>> extractTextPagesAsync() {
        return extractTextPagesAsync(PdfExecutors.defaultExecutor());
    }

    /**
     * {@link #extractText(int)} for every page, on {@code executor}. Pages are read one at a
     * time, each as its own task submitted when the previous page finishes, so cancelling the
     * future stops the read before the next page (the page being read finishes first), and other
     * work on the executor runs between pages. A failing page fails the future.
     *
     * @param executor where the page reads run.
     * @return a future of the pages' text in page order.
     */
    public java.util.concurrent.CompletableFuture<java.util.List<String>> extractTextPagesAsync(
            java.util.concurrent.Executor executor) {
        Objects.requireNonNull(executor, "executor");
        java.util.concurrent.CompletableFuture<java.util.List<String>> result =
                new java.util.concurrent.CompletableFuture<>();
        new PageTextReader(executor, result).requestNext();
        return result;
    }

    /**
     * Reads one page per task on an executor, scheduling the next page when one finishes.
     * Scheduling is a trampoline: {@code wip} counts requests, and only the caller that
     * raises it from zero submits, looping while requests arrive. So an executor that runs
     * the task on the submitting thread ({@code Runnable::run}) reads page after page in a
     * loop instead of one stack frame chain per page, and a pool executor sees exactly one
     * task per page.
     */
    private final class PageTextReader implements Runnable {
        private final java.util.concurrent.Executor executor;
        private final java.util.concurrent.CompletableFuture<java.util.List<String>> result;
        private final java.util.List<String> pages = new java.util.ArrayList<>();
        private final java.util.concurrent.atomic.AtomicInteger wip = new java.util.concurrent.atomic.AtomicInteger();
        private int total = -1;

        PageTextReader(
                java.util.concurrent.Executor executor,
                java.util.concurrent.CompletableFuture<java.util.List<String>> result) {
            this.executor = executor;
            this.result = result;
        }

        void requestNext() {
            if (wip.getAndIncrement() != 0) {
                return;
            }
            do {
                if (result.isDone()) {
                    wip.set(0);
                    return;
                }
                try {
                    executor.execute(this);
                } catch (RuntimeException rejected) {
                    result.completeExceptionally(rejected);
                }
            } while (wip.decrementAndGet() != 0);
        }

        @Override
        public void run() {
            if (result.isDone()) {
                return;
            }
            try {
                if (total < 0) {
                    total = pageCount();
                }
                if (pages.size() < total) {
                    pages.add(extractText(pages.size()));
                }
            } catch (Throwable t) {
                result.completeExceptionally(t);
                return;
            }
            if (pages.size() >= total) {
                result.complete(java.util.Collections.unmodifiableList(pages));
            } else {
                requestNext();
            }
        }
    }

    /**
     * {@link #extractTextAuto(int)} on the default executor: native text, or OCR for a
     * scanned page, which can take seconds.
     *
     * @return a future of the page's text.
     */
    public java.util.concurrent.CompletableFuture<String> extractTextAutoAsync(int pageIndex) {
        return extractTextAutoAsync(pageIndex, PdfExecutors.defaultExecutor());
    }

    /**
     * {@link #extractTextAuto(int)} on {@code executor}; the call (OCR included) blocks one of
     * its threads for its whole length, and cancellation skips it only before it starts.
     *
     * @return a future of the page's text.
     */
    public java.util.concurrent.CompletableFuture<String> extractTextAutoAsync(
            int pageIndex, java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, () -> extractTextAuto(pageIndex));
    }

    /** {@link #toMarkdown()} on the default executor. @return a future of the Markdown. */
    public java.util.concurrent.CompletableFuture<String> toMarkdownAsync() {
        return toMarkdownAsync(PdfExecutors.defaultExecutor());
    }

    /**
     * {@link #toMarkdown()} on {@code executor}: one native call over the whole document, which
     * blocks one executor thread until it finishes; cancellation skips it only before it starts.
     *
     * @param executor where the call runs.
     * @return a future of the Markdown.
     */
    public java.util.concurrent.CompletableFuture<String> toMarkdownAsync(java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, this::toMarkdown);
    }

    /** {@link #toMarkdown(int)} on the default executor. @return a future of the page's Markdown. */
    public java.util.concurrent.CompletableFuture<String> toMarkdownAsync(int pageIndex) {
        return toMarkdownAsync(pageIndex, PdfExecutors.defaultExecutor());
    }

    /** {@link #toMarkdown(int)} on {@code executor}. @return a future of the page's Markdown. */
    public java.util.concurrent.CompletableFuture<String> toMarkdownAsync(
            int pageIndex, java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, () -> toMarkdown(pageIndex));
    }

    /** {@link #toHtml()} on the default executor. @return a future of the HTML. */
    public java.util.concurrent.CompletableFuture<String> toHtmlAsync() {
        return toHtmlAsync(PdfExecutors.defaultExecutor());
    }

    /**
     * {@link #toHtml()} on {@code executor}: one native call over the whole document;
     * cancellation skips it only before it starts.
     */
    public java.util.concurrent.CompletableFuture<String> toHtmlAsync(java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, this::toHtml);
    }

    /** {@link #toHtml(int)} on the default executor. @return a future of the page's HTML. */
    public java.util.concurrent.CompletableFuture<String> toHtmlAsync(int pageIndex) {
        return toHtmlAsync(pageIndex, PdfExecutors.defaultExecutor());
    }

    /** {@link #toHtml(int)} on {@code executor}. @return a future of the page's HTML. */
    public java.util.concurrent.CompletableFuture<String> toHtmlAsync(
            int pageIndex, java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, () -> toHtml(pageIndex));
    }

    /** {@link #toPlainText()} on the default executor. @return a future of the plain text. */
    public java.util.concurrent.CompletableFuture<String> toPlainTextAsync() {
        return toPlainTextAsync(PdfExecutors.defaultExecutor());
    }

    /**
     * {@link #toPlainText()} on {@code executor}: one native call over the whole document;
     * cancellation skips it only before it starts.
     */
    public java.util.concurrent.CompletableFuture<String> toPlainTextAsync(java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, this::toPlainText);
    }

    /** {@link #render(int)} on the default executor. @return a future of the PNG bytes. */
    public java.util.concurrent.CompletableFuture<byte[]> renderAsync(int pageIndex) {
        return renderAsync(pageIndex, 0, PdfExecutors.defaultExecutor());
    }

    /** {@link #render(int, int)} on the default executor. @return a future of the PNG bytes. */
    public java.util.concurrent.CompletableFuture<byte[]> renderAsync(int pageIndex, int dpi) {
        return renderAsync(pageIndex, dpi, PdfExecutors.defaultExecutor());
    }

    /**
     * {@link #render(int, int)} on {@code executor} ({@code dpi} {@code <= 0} is the default
     * 150); cancellation skips the render only before it starts.
     *
     * @return a future of the PNG bytes.
     */
    public java.util.concurrent.CompletableFuture<byte[]> renderAsync(
            int pageIndex, int dpi, java.util.concurrent.Executor executor) {
        return PdfExecutors.supply(executor, () -> render(pageIndex, dpi));
    }

    /** {@link #search(String)} on the default executor. @return a future of the matches. */
    public java.util.concurrent.CompletableFuture<java.util.List<fyi.oxide.pdf.search.SearchMatch>> searchAsync(
            String query) {
        return searchAsync(query, PdfExecutors.defaultExecutor());
    }

    /** {@link #search(String)} on {@code executor}. @return a future of the matches. */
    public java.util.concurrent.CompletableFuture<java.util.List<fyi.oxide.pdf.search.SearchMatch>> searchAsync(
            String query, java.util.concurrent.Executor executor) {
        Objects.requireNonNull(query, "query");
        return PdfExecutors.supply(executor, () -> search(query));
    }

    /**
     * Get a lightweight view of the page at {@code index}. The
     * returned {@link PdfPage} borrows from this document — it is
     * invalidated when this document is closed.
     *
     * @param index 0-based page index.
     * @throws IndexOutOfBoundsException if {@code index} is out of range.
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public PdfPage page(int index) {
        if (index < 0 || index >= pageCount()) {
            throw new IndexOutOfBoundsException("page index " + index + " out of range [0, " + pageCount() + ")");
        }
        return new PdfPage(this, index);
    }

    /**
     * @return all pages as a {@link java.util.List} (eager — for the
     *         lazy {@link java.util.stream.Stream} variant see
     *         {@link #pagesStream()}, which is preferred for large docs).
     */
    public java.util.List<PdfPage> pages() {
        final int n = pageCount();
        java.util.ArrayList<PdfPage> pages = new java.util.ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            pages.add(new PdfPage(this, i));
        }
        return pages;
    }

    /**
     * @return all pages as a lazy {@link java.util.stream.Stream}: each
     *         {@link PdfPage} is made when the stream reaches it, so
     *         {@code limit}/{@code filter} touch only the pages they read.
     *         The stream is {@link AutoCloseable} like every stream (closing
     *         it releases nothing native; the pages borrow this document).
     *         Consume it before closing the document: a page read after
     *         that throws {@link PdfInvalidStateException}.
     */
    public java.util.stream.Stream<PdfPage> pagesStream() {
        final int n = pageCount();
        return java.util.stream.IntStream.range(0, n).mapToObj(i -> new PdfPage(this, i));
    }

    /**
     * Extract plain text for a single page.
     *
     * @param pageIndex 0-based page index.
     * @return the extracted text. Empty string if the page has no text.
     * @throws IndexOutOfBoundsException if {@code pageIndex} is out of range.
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public String extractText(int pageIndex) {
        return withHandle(nativePtr -> nativeExtractText(nativePtr, pageIndex));
    }

    /**
     * Extract the structured layout of a single page as a JSON string
     *. The returned JSON is a serialized {@code StructuredPage}:
     * {@code {page_index, page_width, page_height, regions:[{kind, text,
     * bbox, spans, column_index}]}}.
     *
     * <p>Like {@link #extractText(int)}, this returns the raw payload
     * (here, JSON) rather than parsing it — callers may deserialize with
     * the JSON library of their choice. This keeps the binding free of a
     * JSON-parser dependency.
     *
     * @param page 0-based page index.
     * @return the structured page serialized as a JSON string.
     * @throws IndexOutOfBoundsException if {@code page} is out of range.
     * @throws PdfInvalidStateException if this document has been closed.
     */
    public String extractStructured(int page) {
        return withHandle(nativePtr -> nativeExtractStructured(nativePtr, page));
    }

    /**
     * @return true if this document is still open (handle has not
     *         been freed). Useful for diagnostics; in normal code paths
     *         prefer the try-with-resources pattern.
     */
    public boolean isOpen() {
        return handleState.get() != 0L;
    }

    /**
     * Free the native handle. Idempotent — calling more than once is
     * a no-op, not a JVM crash. Safe to call from a finally block.
     */
    @Override
    public void close() {
        // Atomically zero the handle and capture the prior value.
        // Two concurrent close() calls cooperate: only the winner of
        // the CAS frees; the loser sees 0 and bails.
        final long h;
        callLock.writeLock().lock();
        try {
            h = handleState.getAndSet(0L);
            if (h == 0L) {
                return; // already closed
            }
            nativeClose(h);
        } finally {
            callLock.writeLock().unlock();
        }
        LIVE_HANDLES.decrementAndGet();
        // The cleaner now sees handleState == 0 and skips its free.
        // Still call clean() to deregister so it doesn't keep the
        // PhantomReference alive longer than necessary. clean() is
        // idempotent in the JDK Cleaner.
        cleanable.clean();
    }

    /** Runs {@code body} with the live handle under the shared lock. */
    <T> T withHandle(LongFunction<T> body) {
        callLock.readLock().lock();
        try {
            return body.apply(checkHandle());
        } finally {
            // The cleaner must not free the handle while this call runs.
            callLock.readLock().unlock();
            // Unlocked first: the fence only keeps this object reachable past the
            // call above, and the lock is then released on every path.
            Reference.reachabilityFence(this);
        }
    }

    /** Runs {@code body} with the live handle while no other native call runs. */
    <T> T withExclusiveHandle(LongFunction<T> body) {
        callLock.writeLock().lock();
        try {
            return body.apply(checkHandle());
        } finally {
            // The cleaner must not free the handle while this call runs.
            callLock.writeLock().unlock();
            // Unlocked first: the fence only keeps this object reachable past the
            // call above, and the lock is then released on every path.
            Reference.reachabilityFence(this);
        }
    }

    /** {@link #withExclusiveHandle} for calls with no result. */
    void runExclusive(LongConsumer body) {
        callLock.writeLock().lock();
        try {
            body.accept(checkHandle());
        } finally {
            // The cleaner must not free the handle while this call runs.
            callLock.writeLock().unlock();
            // Unlocked first: the fence only keeps this object reachable past the
            // call above, and the lock is then released on every path.
            Reference.reachabilityFence(this);
        }
    }

    private long checkHandle() {
        final long h = handleState.get();
        if (h == 0L) {
            throw new PdfInvalidStateException("PdfDocument has been closed");
        }
        return h;
    }

    /** Test-only: how many handles are currently outstanding across the JVM. */
    static long liveHandleCount() {
        return LIVE_HANDLES.get();
    }

    private static byte[] readAll(InputStream s) throws IOException {
        // Java 9+ has InputStream.readAllBytes() — JDK 11 floor allows it.
        return s.readAllBytes();
    }

    /**
     * Cleaner action for leaked handles. Holds the **same**
     * {@link AtomicLong} state as the {@link PdfDocument} (not a
     * captured-by-value long), so when {@link #close()} CAS-zeroes
     * the state, the cleaner sees 0 and skips — preventing the
     * double-free that bit the empirical first run of this binding.
     *
     * <p>Holding a reference to {@code AtomicLong} (not to
     * {@code PdfDocument}) keeps the cleaner registration GC-correct:
     * the outer object can still be collected even though the
     * cleaner action is reachable. Standard Cleaner pattern.
     */
    private static final class HandleCleaner implements Runnable {
        private final AtomicLong state;

        HandleCleaner(AtomicLong state) {
            this.state = state;
        }

        @Override
        public void run() {
            // CAS — race-free with close() running concurrently.
            final long h = state.getAndSet(0L);
            if (h == 0L) {
                return; // close() already freed it
            }
            nativeClose(h);
            LIVE_HANDLES.decrementAndGet();
            System.err.println("[pdf_oxide] WARN: PdfDocument leaked — close() was not called. "
                    + "Use try-with-resources to manage document lifetime.");
        }
    }

    // ─────────────────────── native ────────────────────────

    private static native long nativeOpenPath(String path);

    private static native long nativeOpenBytes(byte[] bytes);

    private static native void nativeClose(long handle);

    private static native int nativePageCount(long handle);

    private static native int nativeVersion(long handle);

    private static native boolean nativeIsEncrypted(long handle);

    private static native boolean nativeHasStructureTree(long handle);

    private static native String nativeToPlainText(long handle);

    private static native String nativeExtractText(long handle, int pageIndex);

    private static native boolean nativeAuthenticate(long handle, byte[] password);

    private static native String nativeProducer(long handle);

    private static native String nativeCreator(long handle);

    private static native String nativeDocumentInfo(long handle);

    private static native String nativeViewerSettings(long handle);

    private static native String nativeOpenAction(long handle);

    private static native String nativeReadJson(
            long handle, String name, int pageIndex, @org.jspecify.annotations.Nullable String arg);

    private static native String nativeConvertWithOptions(
            long handle, int kind, int pageIndex, String optionsJson, boolean all);

    private static native String nativeExtractTextAuto(long handle, int pageIndex);

    private static native String nativeStructuredWarnings(long handle);

    private static native String nativeTakeStructuredWarnings(long handle);

    private static native String nativeExtractStructured(long handle, int pageIndex);

    private static native byte[] nativeRenderPng(long handle, int pageIndex, int dpi);

    private static native java.util.List<fyi.oxide.pdf.form.FormField> nativeFormFields(long handle);

    private static native java.util.List<fyi.oxide.pdf.search.SearchMatch> nativeSearch(
            long handle, String pattern, boolean caseInsensitive, boolean literal, boolean wholeWord, int maxResults);

    private static native void nativePrepareSearch(long handle);

    private static native void nativeClearSearchIndex(long handle);
}
