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

/** Closing a document waits for the native calls already running on it. */
class CloseWaitsForRunningCallsTest {

    private static PdfDocument sample() {
        try (Pdf pdf = Pdf.fromText("hello world")) {
            return PdfDocument.open(pdf.save());
        }
    }

    @Test
    void closeWaitsForARunningCallAndLaterCallsFail() throws Exception {
        PdfDocument doc = sample();
        ExecutorService pool = Executors.newFixedThreadPool(2);
        try {
            CountDownLatch inside = new CountDownLatch(1);
            CountDownLatch release = new CountDownLatch(1);
            Future<Integer> running = pool.submit(() -> doc.withHandle(ptr -> {
                inside.countDown();
                await(release);
                return 1;
            }));
            assertThat(inside.await(10, TimeUnit.SECONDS)).isTrue();

            Future<?> closing = pool.submit(doc::close);
            // close() must still be waiting while the call holds the handle.
            Thread.sleep(200);
            assertThat(closing.isDone()).isFalse();
            assertThat(doc.isOpen()).isTrue();

            release.countDown();
            assertThat(running.get(10, TimeUnit.SECONDS)).isEqualTo(1);
            closing.get(10, TimeUnit.SECONDS);
            assertThat(doc.isOpen()).isFalse();
            assertThatThrownBy(doc::pageCount).isInstanceOf(PdfInvalidStateException.class);
        } finally {
            release(pool);
        }
    }

    @Test
    void readsOverlapButExclusiveCallsDoNot() throws Exception {
        PdfDocument doc = sample();
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            CountDownLatch bothInside = new CountDownLatch(2);
            Future<?> a = pool.submit(() -> doc.withHandle(ptr -> overlap(bothInside)));
            Future<?> b = pool.submit(() -> doc.withHandle(ptr -> overlap(bothInside)));
            a.get(10, TimeUnit.SECONDS);
            b.get(10, TimeUnit.SECONDS);

            AtomicInteger active = new AtomicInteger();
            AtomicInteger peak = new AtomicInteger();
            Runnable exclusive = () -> doc.withExclusiveHandle(ptr -> {
                peak.accumulateAndGet(active.incrementAndGet(), Math::max);
                try {
                    Thread.sleep(50);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
                active.decrementAndGet();
                return null;
            });
            Future<?> c = pool.submit(exclusive);
            Future<?> d = pool.submit(exclusive);
            c.get(10, TimeUnit.SECONDS);
            d.get(10, TimeUnit.SECONDS);
            assertThat(peak.get()).isEqualTo(1);
        } finally {
            doc.close();
            release(pool);
        }
    }

    private static Object overlap(CountDownLatch bothInside) {
        bothInside.countDown();
        // Only returns once the other reader is inside too: shared reads overlap.
        await(bothInside);
        return null;
    }

    private static void await(CountDownLatch latch) {
        try {
            if (!latch.await(10, TimeUnit.SECONDS)) {
                throw new IllegalStateException("timed out");
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    private static void release(ExecutorService pool) {
        pool.shutdownNow();
    }
}
