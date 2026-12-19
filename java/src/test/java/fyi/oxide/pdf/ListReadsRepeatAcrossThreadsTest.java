package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.jupiter.api.Test;

/**
 * The list reads build their objects from classes and constructors the native library looks up
 * once and keeps for every later call. Reads started together on many threads before any has
 * resolved them, and reads repeated after, answer what one serial read answers.
 */
class ListReadsRepeatAcrossThreadsTest {

    private static byte[] fixture() throws Exception {
        Path dir = Path.of("").toAbsolutePath();
        while (dir != null) {
            Path candidate = dir.resolve("tests/fixtures/read_surface.pdf");
            if (Files.exists(candidate)) {
                return Files.readAllBytes(candidate);
            }
            dir = dir.getParent();
        }
        throw new IllegalStateException("read_surface.pdf not found");
    }

    /** Every list read of page 0, in one list. */
    private static List<Object> readAll(PdfDocument doc) {
        PdfPage page = doc.page(0);
        List<Object> out = new ArrayList<>();
        out.add(page.words());
        out.add(page.lines());
        out.add(page.chars());
        out.add(page.tables());
        // Annotations and matches have no equals: compared by their text.
        out.add(page.annotations().toString());
        out.add(doc.search("e").toString());
        out.add(doc.formFields());
        return out;
    }

    @Test
    void listReadsStartedTogetherColdAndRepeatedAnswerOneRead() throws Exception {
        // Surefire runs each test class in a JVM of its own (reuseForks is
        // false), so the native class cache is empty here: the eight
        // threads below are the first to resolve it, all at once.
        try (PdfDocument doc = PdfDocument.open(fixture())) {
            int threads = 8;
            CountDownLatch start = new CountDownLatch(1);
            ExecutorService pool = Executors.newFixedThreadPool(threads);
            List<List<Object>> concurrent = new ArrayList<>();
            try {
                List<Future<List<Object>>> results = new ArrayList<>();
                for (int t = 0; t < threads; t++) {
                    Callable<List<Object>> task = () -> {
                        start.await();
                        return readAll(doc);
                    };
                    results.add(pool.submit(task));
                }
                start.countDown();
                for (Future<List<Object>> r : results) {
                    concurrent.add(r.get());
                }
            } finally {
                pool.shutdownNow();
            }
            List<Object> serial = readAll(doc);
            assertThat((List<?>) serial.get(0)).isNotEmpty();
            assertThat((List<?>) serial.get(2)).isNotEmpty();
            for (List<Object> r : concurrent) {
                assertThat(r).isEqualTo(serial);
            }
            for (int i = 0; i < 3; i++) {
                assertThat(readAll(doc)).isEqualTo(serial);
            }
        }
    }
}
