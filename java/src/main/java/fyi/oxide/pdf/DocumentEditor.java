/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import fyi.oxide.pdf.exception.PdfInvalidStateException;
import fyi.oxide.pdf.exception.PdfIoException;
import fyi.oxide.pdf.geometry.BBox;
import fyi.oxide.pdf.internal.NativeLoader;
import fyi.oxide.pdf.redaction.RedactResult;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.LongConsumer;
import java.util.function.LongFunction;

/**
 * Write-side counterpart to {@link PdfDocument}: form-fill,
 * destructive redaction (v0.3.50), signing, metadata scrubbing,
 * and incremental save.
 *
 * <p>{@link AutoCloseable} with idempotent close (calling {@code close()}
 * twice is safe). Unlike {@link PdfDocument}, this class does <b>not</b>
 * register a {@link java.lang.ref.Cleaner} backstop — callers
 * <b>must</b> close it explicitly (try-with-resources or a manual
 * {@code close()}) or the native handle leaks for the lifetime of the
 * JVM. Calls on one editor from several threads run one at a time, and
 * {@link #close()} waits for a call that is running; an editor that is never
 * closed is freed once it is unreachable. One editor per worker still gives
 * the most throughput.
 *
 * The shape of every method matches the locked design in
 * {@code docs/releases/plans/v0.3.53/api-design.md} §3.
 */
public final class DocumentEditor implements AutoCloseable {

    static {
        NativeLoader.ensureLoaded();
    }

    /** Frees a handle that was never closed once its owner is unreachable. */
    private static final Cleaner CLEANER = Cleaner.create();

    /** Handles not yet freed, across the JVM (tests read it). */
    private static final AtomicLong LIVE_HANDLES = new AtomicLong(0);

    /**
     * The native handle, shared with the {@link HandleCleaner}: whichever
     * of {@link #close()} and the cleaner zeroes it first frees it.
     */
    private final AtomicLong handleState;

    /**
     * Orders native calls against {@link #close()}: every call takes it
     * alone (the native side changes the object), so the handle is never
     * freed under a running call and two calls never overlap.
     */
    private final ReentrantLock callLock = new ReentrantLock();

    /** Cleaner registration for a handle that is never closed. */
    private final Cleaner.Cleanable cleanable;

    private DocumentEditor(long handle) {
        this.handleState = new AtomicLong(handle);
        LIVE_HANDLES.incrementAndGet();
        this.cleanable = CLEANER.register(this, new HandleCleaner(this.handleState));
    }

    // ────────────────────── factories ──────────────────────

    public static DocumentEditor open(Path path) {
        Objects.requireNonNull(path, "path");
        long h = nativeOpenPath(path.toAbsolutePath().toString());
        return new DocumentEditor(h);
    }

    public static DocumentEditor open(String path) {
        return open(Paths.get(Objects.requireNonNull(path, "path")));
    }

    public static DocumentEditor open(byte[] bytes) {
        Objects.requireNonNull(bytes, "bytes");
        long h = nativeOpenBytes(bytes);
        return new DocumentEditor(h);
    }

    // ─────────────────── form-fill (T10) ───────────────────

    /**
     * Set an AcroForm text field's value. The field must exist in the
     * document; non-existent or already-deleted fields throw
     * {@link fyi.oxide.pdf.exception.PdfException}.
     *
     * @param name the dot-separated AcroForm full field name.
     * @param value the new text value.
     * @return this editor (fluent chaining).
     */
    public DocumentEditor setFormField(String name, String value) {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(value, "value");
        runWithHandle(h -> nativeSetFormFieldText(h, name, value));
        return this;
    }

    /**
     * Set an AcroForm checkbox / radio-button field. The field must
     * exist in the document and must be a checkbox-shaped field.
     */
    public DocumentEditor setFormField(String name, boolean checked) {
        Objects.requireNonNull(name, "name");
        runWithHandle(h -> nativeSetFormFieldBoolean(h, name, checked));
        return this;
    }

    // ─────────────── destructive redaction (T11) ───────────────

    /**
     * Queue a redaction region for the given page. The redaction is
     * not applied until {@link #applyRedactionsDestructive()} runs.
     *
     * @param pageIndex 0-based page index.
     * @param region the rectangle in PDF user-space coordinates.
     * @return this editor (fluent chaining).
     */
    public DocumentEditor addRedaction(int pageIndex, BBox region) {
        Objects.requireNonNull(region, "region");
        runWithHandle(h -> nativeAddRedaction(h, pageIndex, region.x0(), region.y0(), region.x1(), region.y1()));
        return this;
    }

    /**
     * @return total redactions queued for the page (programmatic
     *         {@link #addRedaction} + any source {@code /Redact}
     *         annotations already in the document).
     * @param pageIndex 0-based page index.
     */
    public int redactionCount(int pageIndex) {
        return withHandle(h -> nativeRedactionCount(h, pageIndex));
    }

    /**
     * @return redaction count for page 0 only. Multi-page sum
     *         requires pageCount on DocumentEditor (deferred follow-
     *         up); use {@link #redactionCount(int)} per page instead.
     * @deprecated misleading semantics — does NOT sum across pages.
     *             Will be replaced by a proper whole-doc count when
     *             DocumentEditor gains a pageCount accessor.
     */
    @Deprecated
    public int redactionCount() {
        return redactionCount(0);
    }

    /**
     * Execute all queued redactions destructively per v0.3.50.
     * Uses default {@code RedactionOptions} which also scrub document
     * metadata, remove embedded files, drop JavaScript, and strip
     * hidden optional-content layers (the v0.3.50 safety
     * contract). The Rust core fail-closes on composite / Type0 /
     * unknown-font pages (throws {@link
     * fyi.oxide.pdf.exception.PdfUnsupportedException} rather than
     * risking a silent under-redaction).
     *
     * <p>Call {@link #save()} (or {@link #saveTo(Path)}) after
     * applying to obtain the redacted bytes.
     *
     * @return a {@link RedactResult} carrying the count of regions
     *         applied. {@code oracleVerified} is {@code false}: this
     *         binding does not run the extract-and-assert-absent check
     *         on the result, so it makes no claim that the redacted
     *         content is gone. A caller that needs the assurance
     *         extracts the saved file's text and checks it.
     */
    public RedactResult applyRedactionsDestructive() {
        int regions = withHandle(h -> nativeApplyRedactionsDestructive(h));
        return new RedactResult(regions, false);
    }

    /**
     * Scrub document metadata (Info dict, XMP, PieceInfo).
     *
     * <p>Implementation note: the underlying pdf_oxide API folds
     * metadata scrubbing into the redaction-apply pipeline (default
     * {@code RedactionOptions.scrub_metadata = true}). This method
     * therefore invokes {@link #applyRedactionsDestructive()} as a
     * no-op-if-empty pass, which scrubs metadata regardless of
     * whether any redaction regions are queued. Use
     * {@link #applyRedactionsDestructive()} directly if you also
     * have redactions to apply.
     */
    public DocumentEditor scrubMetadata() {
        runWithHandle(h -> nativeApplyRedactionsDestructive(h));
        return this;
    }

    // ─────────────────── save (T10/T11) ────────────────────

    public byte[] save() {
        return withHandle(h -> nativeSaveToBytes(h));
    }

    public void saveTo(Path out) {
        Objects.requireNonNull(out, "out");
        try {
            java.nio.file.Files.write(out, save());
        } catch (java.io.IOException e) {
            throw new PdfIoException("DocumentEditor.saveTo: " + out + ": " + e.getMessage(), e);
        }
    }

    /**
     * Saves as an incremental update: the original bytes unchanged, followed by
     * the appended changes, so earlier signatures stay valid.
     */
    public byte[] saveIncremental() {
        return withHandle(h -> nativeSaveIncremental(h));
    }

    public void saveIncrementalTo(Path out) {
        Objects.requireNonNull(out, "out");
        try {
            java.nio.file.Files.write(out, saveIncremental());
        } catch (java.io.IOException e) {
            throw new PdfIoException("DocumentEditor.saveIncrementalTo: " + out + ": " + e.getMessage(), e);
        }
    }

    // ─────────────────────── lifecycle ─────────────────────

    public boolean isOpen() {
        return handleState.get() != 0L;
    }

    /**
     * Free the native handle. Idempotent. Waits for a native call already
     * running on this object, so the handle is never freed under it.
     */
    @Override
    public void close() {
        callLock.lock();
        try {
            final long h = handleState.getAndSet(0L);
            if (h == 0L) {
                return;
            }
            nativeClose(h);
        } finally {
            callLock.unlock();
        }
        LIVE_HANDLES.decrementAndGet();
        cleanable.clean();
    }

    /** Runs {@code body} with the live handle while no other native call runs. */
    <T> T withHandle(LongFunction<T> body) {
        callLock.lock();
        try {
            return body.apply(checkHandle());
        } finally {
            // The cleaner must not free the handle while this call runs.
            callLock.unlock();
            // Unlocked first: the fence only keeps this object reachable past the
            // call above, and the lock is then released on every path.
            Reference.reachabilityFence(this);
        }
    }

    /** {@link #withHandle} for calls with no result. */
    void runWithHandle(LongConsumer body) {
        callLock.lock();
        try {
            body.accept(checkHandle());
        } finally {
            callLock.unlock();
            // Unlocked first: the fence only keeps this object reachable past the
            // call above, and the lock is then released on every path.
            Reference.reachabilityFence(this);
        }
    }

    /** Test-only: how many handles of this class are not yet freed. */
    static long liveHandleCount() {
        return LIVE_HANDLES.get();
    }

    /**
     * Cleaner action: holds the same {@link AtomicLong} as the object (not
     * the object), so a handle {@link #close()} already freed is skipped.
     */
    private static final class HandleCleaner implements Runnable {
        private final AtomicLong state;

        HandleCleaner(AtomicLong state) {
            this.state = state;
        }

        @Override
        public void run() {
            final long h = state.getAndSet(0L);
            if (h != 0L) {
                LIVE_HANDLES.decrementAndGet();
                nativeClose(h);
            }
        }
    }

    private long checkHandle() {
        final long h = handleState.get();
        if (h == 0L) {
            throw new PdfInvalidStateException("DocumentEditor has been closed");
        }
        return h;
    }

    // ─────────────────────── native ────────────────────────

    private static native long nativeOpenPath(String path);

    private static native long nativeOpenBytes(byte[] bytes);

    private static native void nativeSetFormFieldText(long handle, String name, String value);

    private static native void nativeSetFormFieldBoolean(long handle, String name, boolean checked);

    private static native void nativeAddRedaction(
            long handle, int pageIndex, double x0, double y0, double x1, double y1);

    private static native int nativeRedactionCount(long handle, int pageIndex);

    private static native int nativeApplyRedactionsDestructive(long handle);

    private static native byte[] nativeSaveToBytes(long handle);

    private static native byte[] nativeSaveIncremental(long handle);

    private static native void nativeClose(long handle);
}
