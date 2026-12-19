package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import fyi.oxide.pdf.exception.PdfInvalidStateException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

/**
 * Closing a {@code Pdf} or a {@code DocumentEditor} waits for the native
 * call already running on it, so the handle is never freed under that call,
 * and two calls on one object never run together.
 */
class CreatorAndEditorCloseWaitsForRunningCallsTest {

    @Test
    void closingAPdfWaitsForARunningCall() throws Exception {
        Pdf pdf = Pdf.fromText("hello world");
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            CountDownLatch inside = new CountDownLatch(1);
            CountDownLatch release = new CountDownLatch(1);
            Future<Integer> running = pool.submit(() -> pdf.withHandle(h -> {
                inside.countDown();
                await(release);
                return 1;
            }));
            assertThat(inside.await(10, TimeUnit.SECONDS)).isTrue();
            Future<?> closing = pool.submit(pdf::close);
            Thread.sleep(200);
            assertThat(closing.isDone()).isFalse();
            assertThat(pdf.isOpen()).isTrue();
            release.countDown();
            assertThat(running.get(10, TimeUnit.SECONDS)).isEqualTo(1);
            closing.get(10, TimeUnit.SECONDS);
            assertThat(pdf.isOpen()).isFalse();
            assertThatThrownBy(pdf::save).isInstanceOf(PdfInvalidStateException.class);
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    void closingAnEditorWaitsForARunningCall() throws Exception {
        byte[] bytes;
        try (Pdf pdf = Pdf.fromText("hello world")) {
            bytes = pdf.save();
        }
        DocumentEditor editor = DocumentEditor.open(bytes);
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            CountDownLatch inside = new CountDownLatch(1);
            CountDownLatch release = new CountDownLatch(1);
            Future<Integer> running = pool.submit(() -> editor.withHandle(h -> {
                inside.countDown();
                await(release);
                return 1;
            }));
            assertThat(inside.await(10, TimeUnit.SECONDS)).isTrue();
            Future<?> closing = pool.submit(editor::close);
            Thread.sleep(200);
            assertThat(closing.isDone()).isFalse();
            release.countDown();
            assertThat(running.get(10, TimeUnit.SECONDS)).isEqualTo(1);
            closing.get(10, TimeUnit.SECONDS);
            assertThat(editor.isOpen()).isFalse();
            assertThatThrownBy(editor::save).isInstanceOf(PdfInvalidStateException.class);
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    void twoCallsOnOneEditorNeverOverlap() throws Exception {
        byte[] bytes;
        try (Pdf pdf = Pdf.fromText("hello world")) {
            bytes = pdf.save();
        }
        try (DocumentEditor editor = DocumentEditor.open(bytes)) {
            ExecutorService pool = Executors.newFixedThreadPool(2);
            try {
                AtomicInteger active = new AtomicInteger();
                AtomicInteger peak = new AtomicInteger();
                Runnable call = () -> editor.withHandle(h -> {
                    peak.accumulateAndGet(active.incrementAndGet(), Math::max);
                    try {
                        Thread.sleep(50);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                    active.decrementAndGet();
                    return null;
                });
                Future<?> a = pool.submit(call);
                Future<?> b = pool.submit(call);
                a.get(10, TimeUnit.SECONDS);
                b.get(10, TimeUnit.SECONDS);
                assertThat(peak.get()).isEqualTo(1);
            } finally {
                pool.shutdownNow();
            }
        }
    }

    @Test
    void unclosedObjectsAreFreedWhenCollected() throws Exception {
        long pdfsBefore = Pdf.liveHandleCount();
        long editorsBefore = DocumentEditor.liveHandleCount();
        byte[] bytes;
        try (Pdf pdf = Pdf.fromText("collected")) {
            bytes = pdf.save();
        }
        for (int i = 0; i < 20; i++) {
            Pdf.fromText("never closed");
            DocumentEditor.open(bytes);
        }
        // The Cleaner frees them once they are unreachable; give it a bounded
        // number of collections to run.
        for (int i = 0;
                i < 50 && (Pdf.liveHandleCount() > pdfsBefore || DocumentEditor.liveHandleCount() > editorsBefore);
                i++) {
            System.gc();
            Thread.sleep(50);
        }
        assertThat(Pdf.liveHandleCount()).isLessThanOrEqualTo(pdfsBefore);
        assertThat(DocumentEditor.liveHandleCount()).isLessThanOrEqualTo(editorsBefore);
    }

    private static void await(CountDownLatch latch) {
        try {
            latch.await(10, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }
}
