/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import fyi.oxide.pdf.exception.PdfInvalidStateException;
import fyi.oxide.pdf.internal.NativeLoader;
import fyi.oxide.pdf.split.SplitByBookmarksOptions;
import java.lang.ref.Cleaner;
import java.lang.ref.Reference;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;
import java.util.function.LongConsumer;
import java.util.function.LongFunction;

/**
 * Create / edit / save PDFs. Read-side concerns live on
 * {@link PdfDocument}; mutate concerns on {@link DocumentEditor};
 * creation + transformation (markdown→PDF, html→PDF, split) live
 * here.
 *
 * <p>{@code AutoCloseable} + idempotent close. Calls on one {@code Pdf}
 * from several threads run one at a time, and {@link #close()} waits for a
 * call that is running; a {@code Pdf} that is never closed is freed once it
 * is unreachable.
 *
 */
public final class Pdf implements AutoCloseable {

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

    private Pdf(long handle) {
        this.handleState = new AtomicLong(handle);
        LIVE_HANDLES.incrementAndGet();
        this.cleanable = CLEANER.register(this, new HandleCleaner(this.handleState));
    }

    // ────────────────────── factories ──────────────────────

    /**
     * Create a PDF from a Markdown source. The generated PDF has
     * pdf_oxide's default page size and margins; heading levels,
     * bold/italic, monospace code, lists, links, and inline images
     * (data: URIs supported) are rendered per pdf_oxide's markdown
     * pipeline (v0.3.52 markdown→PDF styling restored, an earlier report).
     */
    public static Pdf fromMarkdown(String markdown) {
        Objects.requireNonNull(markdown, "markdown");
        long h = nativeFromMarkdown(markdown);
        return new Pdf(h);
    }

    /** Create a PDF from plain text, laid out in pdf_oxide's default page size and margins. */
    public static Pdf fromText(String text) {
        Objects.requireNonNull(text, "text");
        long h = nativeFromText(text);
        return new Pdf(h);
    }

    /** Create a PDF from an HTML source. CSS is honored per pdf_oxide's html_css pipeline. */
    public static Pdf fromHtml(String html) {
        Objects.requireNonNull(html, "html");
        long h = nativeFromHtml(html);
        return new Pdf(h);
    }

    /**
     * Build a multi-page PDF from a list of JPEG/PNG image byte
     * arrays. Each image becomes a separate page. Format is
     * auto-detected from the magic bytes.
     *
     * @throws IllegalArgumentException if the list is empty.
     * @throws fyi.oxide.pdf.exception.PdfParseException if any
     *         image's bytes can't be decoded (unsupported format,
     *         malformed JPEG/PNG).
     */
    public static Pdf fromImages(List<byte[]> images) {
        Objects.requireNonNull(images, "images");
        if (images.isEmpty()) {
            throw new IllegalArgumentException("at least one image is required");
        }
        byte[][] arr = images.toArray(new byte[0][]);
        long h = nativeFromImages(arr);
        return new Pdf(h);
    }

    // ────────────────────── transforms ─────────────────────

    /**
     * Split this PDF at bookmark boundaries and return one byte array per
     * output document, in document order. This PDF is not modified.
     */
    public List<byte[]> splitByBookmarks(SplitByBookmarksOptions opts) {
        Objects.requireNonNull(opts, "opts");
        return java.util.Arrays.asList(splitByBookmarksFromBytes(save(), opts.level()));
    }

    /**
     * Static convenience — count the bookmark-split segments that
     * would result, without producing the output PDFs.
     *
     * @param sourcePdf the PDF bytes to plan-split.
     * @param level     bookmark depth level (1 = top-level only,
     *                  2 = top + first sub-level, etc.; 0 = all).
     * @return the number of segments the split would produce.
     */
    public static int planSplitByBookmarksCount(byte[] sourcePdf, int level) {
        Objects.requireNonNull(sourcePdf, "sourcePdf");
        return nativePlanSplitCount(sourcePdf, level);
    }

    /**
     * Static convenience — split a PDF at bookmark boundaries.
     *
     * @param sourcePdf the PDF bytes to split.
     * @param level     bookmark depth level (1 = top-level only).
     * @return a {@code byte[][]} with one element per output
     *         segment, in document order. Source is not modified.
     */
    public static byte[][] splitByBookmarksFromBytes(byte[] sourcePdf, int level) {
        Objects.requireNonNull(sourcePdf, "sourcePdf");
        return nativeSplitBytes(sourcePdf, level);
    }

    // ─────────────────────── output ────────────────────────

    /** @return a fresh {@code byte[]} containing the generated PDF. */
    public byte[] save() {
        return withHandle(h -> nativeSaveBytes(h));
    }

    /** Write the generated PDF bytes to the given path. */
    public void saveTo(Path out) {
        Objects.requireNonNull(out, "out");
        try {
            java.nio.file.Files.write(out, save());
        } catch (java.io.IOException e) {
            throw new fyi.oxide.pdf.exception.PdfIoException("saveTo: " + out + ": " + e.getMessage(), e);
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
            throw new PdfInvalidStateException("Pdf has been closed");
        }
        return h;
    }

    private static native long nativeFromMarkdown(String markdown);

    private static native long nativeFromText(String text);

    private static native long nativeFromHtml(String html);

    private static native long nativeFromImages(byte[][] images);

    private static native byte[] nativeSaveBytes(long handle);

    private static native void nativeClose(long handle);

    private static native int nativePlanSplitCount(byte[] sourcePdf, int level);

    private static native byte[][] nativeSplitBytes(byte[] sourcePdf, int level);
}
