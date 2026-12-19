package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.BiFunction;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Threads sharing one document read what one thread reads.
 *
 * <p>The Rust suite pins the semantics; this pins the binding used the way a Java caller uses it:
 * one {@link PdfDocument}, a thread pool, every page once, over a fixture carrying the hazards of
 * the concurrency defects that returned another page's text with no error.
 */
class ConcurrentReadsTest {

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

    private static BiFunction<PdfDocument, Integer, String> surface(String name) {
        switch (name) {
            case "extractText":
                return PdfDocument::extractText;
            case "toMarkdown":
                return PdfDocument::toMarkdown;
            case "toHtml":
                return PdfDocument::toHtml;
            default:
                throw new IllegalArgumentException(name);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"extractText", "toMarkdown", "toHtml"})
    void aThreadPoolOverOneDocumentReadsWhatOneThreadReads(String name) throws Exception {
        byte[] data = fixture();
        BiFunction<PdfDocument, Integer, String> surface = surface(name);
        // The fixture has a page-tree kid the file lacks: that page reports an
        // error, and it must be the same error on every thread.
        BiFunction<PdfDocument, Integer, String> read = (doc, page) -> {
            try {
                return surface.apply(doc, page);
            } catch (RuntimeException e) {
                return "error: " + e.getMessage();
            }
        };
        List<String> want = new ArrayList<>();
        try (PdfDocument serial = PdfDocument.open(data)) {
            for (int i = 0; i < serial.pageCount(); i++) {
                want.add(read.apply(serial, i));
            }
        }
        List<Integer> differ = new ArrayList<>();
        ExecutorService pool = Executors.newFixedThreadPool(8);
        try (PdfDocument shared = PdfDocument.open(data)) {
            List<Future<String>> got = new ArrayList<>();
            for (int i = 0; i < want.size(); i++) {
                final int page = i;
                got.add(pool.submit(() -> read.apply(shared, page)));
            }
            for (int i = 0; i < want.size(); i++) {
                if (!got.get(i).get().equals(want.get(i))) {
                    differ.add(i);
                }
            }
        } finally {
            pool.shutdown();
        }
        assertThat(differ)
                .as("%s: pages that differ from the serial read", name)
                .isEmpty();
    }
}
