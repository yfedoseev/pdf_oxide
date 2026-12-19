package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.charset.StandardCharsets;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executor;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;

/** How the async surface schedules its tasks: same-thread executors, cancelled futures. */
class AsyncSchedulingTest {

    /** A PDF of {@code pages} empty pages, written out by hand. */
    private static byte[] emptyPages(int pages) {
        StringBuilder out = new StringBuilder("%PDF-1.7\n");
        List<Integer> offsets = new ArrayList<>();
        offsets.add(out.length());
        out.append("1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        offsets.add(out.length());
        out.append("2 0 obj\n<< /Type /Pages /Count ").append(pages).append(" /Kids [");
        for (int i = 0; i < pages; i++) {
            out.append(i + 3).append(" 0 R ");
        }
        out.append("] >>\nendobj\n");
        for (int i = 0; i < pages; i++) {
            offsets.add(out.length());
            out.append(i + 3).append(" 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>\nendobj\n");
        }
        int xref = out.length();
        out.append("xref\n0 ").append(offsets.size() + 1).append("\n0000000000 65535 f \n");
        for (int off : offsets) {
            out.append(String.format("%010d 00000 n \n", off));
        }
        out.append("trailer\n<< /Size ").append(offsets.size() + 1).append(" /Root 1 0 R >>\nstartxref\n");
        out.append(xref).append("\n%%EOF\n");
        return out.toString().getBytes(StandardCharsets.ISO_8859_1);
    }

    @Test
    void aPageStreamOnASameThreadExecutorReadsEveryPageWithoutDeepeningTheStack() throws Exception {
        int pages = 30_000;
        byte[] data = emptyPages(pages);
        AtomicReference<Object> outcome = new AtomicReference<>();
        // A modest stack: one frame chain per page would overflow it long before the end.
        Thread runner = new Thread(
                null,
                () -> {
                    try (PdfDocument doc = PdfDocument.open(data)) {
                        outcome.set(doc.extractTextPagesAsync(Runnable::run).join());
                    } catch (Throwable t) {
                        outcome.set(t);
                    }
                },
                "same-thread-pages",
                4L * 1024 * 1024);
        runner.start();
        runner.join(TimeUnit.MINUTES.toMillis(5));
        assertThat(outcome.get()).isInstanceOf(List.class);
        assertThat((List<?>) outcome.get()).hasSize(pages);
    }

    @Test
    void aFutureCancelledBeforeItsTaskRunsNeverRunsItsBody() {
        ArrayDeque<Runnable> queued = new ArrayDeque<>();
        Executor manual = queued::add;
        AtomicBoolean ran = new AtomicBoolean();
        CompletableFuture<Integer> future = PdfExecutors.supply(manual, () -> {
            ran.set(true);
            return 1;
        });
        assertThat(future.cancel(false)).isTrue();
        while (!queued.isEmpty()) {
            queued.poll().run();
        }
        assertThat(ran).isFalse();
        assertThat(future).isCancelled();
    }

    @Test
    void aCancelledFutureLeavesTheDefaultPoolsQueue() throws Exception {
        ThreadPoolExecutor pool = (ThreadPoolExecutor) PdfExecutors.defaultExecutor();
        CountDownLatch busy = new CountDownLatch(PdfExecutors.defaultParallelism());
        CountDownLatch release = new CountDownLatch(1);
        List<CompletableFuture<Void>> blockers = new ArrayList<>();
        for (int i = 0; i < PdfExecutors.defaultParallelism(); i++) {
            blockers.add(CompletableFuture.runAsync(
                    () -> {
                        busy.countDown();
                        try {
                            release.await();
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                        }
                    },
                    pool));
        }
        try {
            assertThat(busy.await(30, TimeUnit.SECONDS)).isTrue();
            int before = pool.getQueue().size();
            CompletableFuture<Integer> waiting = PdfExecutors.supply(pool, () -> 1);
            assertThat(pool.getQueue().size()).isEqualTo(before + 1);
            waiting.cancel(false);
            assertThat(pool.getQueue().size()).isEqualTo(before);
        } finally {
            release.countDown();
            CompletableFuture.allOf(blockers.toArray(new CompletableFuture[0])).get(30, TimeUnit.SECONDS);
        }
    }
}
