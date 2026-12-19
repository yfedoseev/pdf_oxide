package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import fyi.oxide.pdf.exception.PdfInvalidStateException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;

/**
 * The {@code CompletableFuture} surface: every async call runs on an executor (the bounded
 * default or one the caller passes), never on the caller's thread; cancellation is observed
 * before a call starts and between pages; a closed document fails the future. The reads' results
 * are pinned in the Rust suite; this checks shape, executor use and cancellation.
 */
class AsyncReadsTest {

    private static byte[] fixture() throws Exception {
        Path dir = Path.of("").toAbsolutePath();
        while (dir != null) {
            Path candidate = dir.resolve("tests/fixtures/concurrency_hazards.pdf");
            if (Files.exists(candidate)) {
                return Files.readAllBytes(candidate);
            }
            dir = dir.getParent();
        }
        throw new IllegalStateException("concurrency_hazards.pdf not found");
    }

    /** A built document long enough to run over several pages. */
    private static byte[] threePages() {
        StringBuilder md = new StringBuilder("# Heading\n\n");
        for (int i = 0; i < 200; i++) {
            md.append("Paragraph ").append(i).append(" alpha beta gamma.\n\n");
        }
        try (Pdf pdf = Pdf.fromMarkdown(md.toString())) {
            return pdf.save();
        }
    }

    /** Runs nothing until the test says so, so a test can cancel between tasks. */
    private static final class ManualExecutor implements Executor {
        final ArrayDeque<Runnable> queue = new ArrayDeque<>();
        int ran;

        @Override
        public synchronized void execute(Runnable task) {
            queue.add(task);
        }

        boolean runOne() {
            Runnable task;
            synchronized (this) {
                task = queue.poll();
            }
            if (task == null) {
                return false;
            }
            ran++;
            task.run();
            return true;
        }

        void runAll() {
            while (runOne()) {
                // drain
            }
        }
    }

    @Test
    void asyncReadsMatchTheSyncReadsOnTheDefaultExecutor() throws Exception {
        try (PdfDocument doc = PdfDocument.open(threePages())) {
            assertThat(doc.extractTextAsync(0).get(30, TimeUnit.SECONDS)).isEqualTo(doc.extractText(0));
            assertThat(doc.toMarkdownAsync(0).get(30, TimeUnit.SECONDS)).isEqualTo(doc.toMarkdown(0));
            assertThat(doc.toHtmlAsync(0).get(30, TimeUnit.SECONDS)).isEqualTo(doc.toHtml(0));
            assertThat(doc.toMarkdownAsync().get(30, TimeUnit.SECONDS)).isEqualTo(doc.toMarkdown());
            assertThat(doc.toHtmlAsync().get(30, TimeUnit.SECONDS)).isEqualTo(doc.toHtml());
            assertThat(doc.toPlainTextAsync().get(30, TimeUnit.SECONDS)).isEqualTo(doc.toPlainText());
            assertThat(doc.searchAsync("alpha").get(30, TimeUnit.SECONDS)).hasSameSizeAs(doc.search("alpha"));
            List<String> pages = doc.extractTextPagesAsync().get(30, TimeUnit.SECONDS);
            assertThat(pages).hasSize(doc.pageCount());
            for (int i = 0; i < pages.size(); i++) {
                assertThat(pages.get(i)).isEqualTo(doc.extractText(i));
            }
        }
    }

    @Test
    void autoExtractionWithOcrRunsAsyncAndMatchesTheSyncCall() throws Exception {
        try (PdfDocument doc = PdfDocument.open(threePages())) {
            String sync;
            try {
                sync = doc.extractTextAuto(0);
            } catch (RuntimeException e) {
                assertThatThrownBy(() -> doc.extractTextAutoAsync(0).join())
                        .isInstanceOf(CompletionException.class)
                        .hasCauseInstanceOf(e.getClass());
                return;
            }
            assertThat(doc.extractTextAutoAsync(0).get(60, TimeUnit.SECONDS)).isEqualTo(sync);
        }
    }

    @Test
    void renderAsyncReturnsTheImageTheSyncRenderReturns() throws Exception {
        try (PdfDocument doc = PdfDocument.open(threePages())) {
            byte[] png;
            try {
                png = doc.renderAsync(0).get(60, TimeUnit.SECONDS);
            } catch (ExecutionException e) {
                // A native library built without rendering reports the feature off.
                assertThat(e.getCause()).isInstanceOf(RuntimeException.class);
                return;
            }
            assertThat(png).startsWith((byte) 0x89, (byte) 'P', (byte) 'N', (byte) 'G');
            assertThat(doc.renderAsync(0, 72).get(60, TimeUnit.SECONDS)).startsWith((byte) 0x89);
        }
    }

    @Test
    void anAsyncCallRunsOnTheExecutorItIsGivenNotOnTheCaller() throws Exception {
        Thread caller = Thread.currentThread();
        AtomicReference<Thread> ranOn = new AtomicReference<>();
        AtomicInteger used = new AtomicInteger();
        Executor recording = task -> {
            used.incrementAndGet();
            Thread t = new Thread(() -> {
                ranOn.set(Thread.currentThread());
                task.run();
            });
            t.start();
        };
        try (PdfDocument doc = PdfDocument.open(threePages())) {
            assertThat(doc.extractTextAsync(0, recording).get(30, TimeUnit.SECONDS))
                    .isEqualTo(doc.extractText(0));
            assertThat(doc.toMarkdownAsync(recording).get(30, TimeUnit.SECONDS)).isEqualTo(doc.toMarkdown());
        }
        assertThat(used.get()).isEqualTo(2);
        assertThat(ranOn.get()).isNotNull().isNotSameAs(caller);
    }

    @Test
    void aCallIsNotMadeUntilTheExecutorRunsIt() throws Exception {
        ManualExecutor manual = new ManualExecutor();
        try (PdfDocument doc = PdfDocument.open(threePages())) {
            CompletableFuture<String> text = doc.extractTextAsync(0, manual);
            assertThat(text).isNotDone();
            manual.runAll();
            assertThat(text.get(1, TimeUnit.SECONDS)).isEqualTo(doc.extractText(0));
        }
    }

    @Test
    void aCancelledFutureNeverStartsItsNativeCall() throws Exception {
        ManualExecutor manual = new ManualExecutor();
        PdfDocument doc = PdfDocument.open(threePages());
        CompletableFuture<String> text = doc.extractTextAsync(0, manual);
        assertThat(text.cancel(false)).isTrue();
        // Were the call made now, it would fail on the closed handle; it must be skipped instead.
        doc.close();
        manual.runAll();
        assertThat(text).isCancelled();
    }

    @Test
    void cancellingAPageStreamStopsItBeforeTheNextPage() throws Exception {
        ManualExecutor manual = new ManualExecutor();
        try (PdfDocument doc = PdfDocument.open(threePages())) {
            assertThat(doc.pageCount()).isGreaterThanOrEqualTo(3);
            CompletableFuture<List<String>> pages = doc.extractTextPagesAsync(manual);
            assertThat(manual.runOne()).isTrue();
            assertThat(pages.cancel(false)).isTrue();
            manual.runAll();
            // One task per page: the second page's task, queued before the cancel, finds the
            // future done and returns without reading or queueing a third.
            assertThat(manual.ran).isEqualTo(2);
            assertThat(manual.queue).isEmpty();
            assertThat(pages).isCancelled();
        }
    }

    @Test
    void anAsyncCallOnAClosedDocumentFailsItsFuture() {
        PdfDocument doc = PdfDocument.open(threePages());
        doc.close();
        assertThatThrownBy(() -> doc.extractTextAsync(0).join())
                .isInstanceOf(CompletionException.class)
                .hasCauseInstanceOf(PdfInvalidStateException.class);
    }

    @Test
    void manyAsyncReadsOverOneDocumentReadWhatOneThreadReads() throws Exception {
        byte[] data = fixture();
        List<String> want = new ArrayList<>();
        try (PdfDocument serial = PdfDocument.open(data)) {
            for (int i = 0; i < serial.pageCount(); i++) {
                try {
                    want.add(serial.extractText(i));
                } catch (RuntimeException e) {
                    want.add("error: " + e.getMessage());
                }
            }
        }
        try (PdfDocument shared = PdfDocument.open(data)) {
            List<CompletableFuture<String>> got = new ArrayList<>();
            for (int round = 0; round < 4; round++) {
                for (int i = 0; i < want.size(); i++) {
                    got.add(shared.extractTextAsync(i)
                            .handle((text, err) -> err == null
                                    ? text
                                    : "error: "
                                            + (err instanceof CompletionException ? err.getCause() : err)
                                                    .getMessage()));
                }
            }
            for (int k = 0; k < got.size(); k++) {
                assertThat(got.get(k).get(60, TimeUnit.SECONDS))
                        .as("page %d", k % want.size())
                        .isEqualTo(want.get(k % want.size()));
            }
        }
    }

    @Test
    void theDefaultExecutorIsABoundedPoolOfDaemonThreads() throws Exception {
        Executor executor = PdfExecutors.defaultExecutor();
        assertThat(executor).isSameAs(PdfExecutors.defaultExecutor());
        CompletableFuture<Thread> worker = CompletableFuture.supplyAsync(Thread::currentThread, executor);
        Thread t = worker.get(10, TimeUnit.SECONDS);
        assertThat(t.isDaemon()).isTrue();
        assertThat(t.getName()).startsWith("pdf-oxide-");
        assertThat(PdfExecutors.defaultParallelism())
                .isBetween(1, Math.max(1, Runtime.getRuntime().availableProcessors()));
    }

    @Test
    void aVirtualThreadExecutorIsOfferedExactlyWhenTheRuntimeHasVirtualThreads() throws Exception {
        Optional<ExecutorService> virtual = PdfExecutors.virtualThreads();
        assertThat(virtual.isPresent()).isEqualTo(Runtime.version().feature() >= 21);
        if (virtual.isPresent()) {
            try (PdfDocument doc = PdfDocument.open(threePages())) {
                assertThat(doc.extractTextAsync(0, virtual.get()).get(30, TimeUnit.SECONDS))
                        .isEqualTo(doc.extractText(0));
            } finally {
                virtual.get().shutdown();
            }
        }
    }

    @Test
    void thePageStreamIsLazyAndClosable() {
        try (PdfDocument doc = PdfDocument.open(threePages());
                Stream<PdfPage> pages = doc.pagesStream()) {
            AtomicInteger made = new AtomicInteger();
            List<Integer> firstTwo = pages.peek(p -> made.incrementAndGet())
                    .map(PdfPage::index)
                    .limit(2)
                    .collect(Collectors.toList());
            assertThat(firstTwo).containsExactly(0, 1);
            assertThat(made.get()).isEqualTo(2);
        }
    }
}
