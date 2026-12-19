// Cross-language benchmark — Java binding.
//
// Emits NDJSON matching the Rust baseline (bench/rust_bench.rs) so results
// can be aggregated and compared. A single-file program: run it with the
// binding's classes on the class path and the JNI library named by the
// `fyi.oxide.pdf.lib.path` property, as the binding's own tests do:
//
//   (cd java && mvn -q -P'!dev' compile dependency:build-classpath \
//        -Dmdep.includeScope=runtime -Dmdep.outputFile=$PWD/../java_cp.txt)
//   java -cp "java/target/classes:$(cat java_cp.txt)" \
//        -Dfyi.oxide.pdf.lib.path=$PWD/target/release/libpdf_oxide_jni.so \
//        bench/JavaBench.java bench_fixtures/tiny.pdf ...

import fyi.oxide.pdf.PdfDocument;
import fyi.oxide.pdf.PdfPage;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;

public final class JavaBench {
    private static final int ITERATIONS = 5;

    private JavaBench() {}

    /** The time a read of every page took and the items it read. */
    private record Timed(long ns, long items) {}

    private static Timed timeEveryPage(int pageCount, IntFunction<List<?>> read) {
        long start = System.nanoTime();
        long total = 0;
        for (int i = 0; i < pageCount; i++) {
            total += read.apply(i).size();
        }
        return new Timed(System.nanoTime() - start, total);
    }

    private static Map<String, Object> benchFixture(Path path) throws Exception {
        long size = Files.size(path);

        // Warm-up pass (not measured): the JIT and lazy initialisation are
        // amortised away, every read below once.
        try (PdfDocument warm = PdfDocument.open(path)) {
            warm.extractText(0);
            warm.search("the");
            PdfPage p = warm.page(0);
            p.words();
            p.chars();
            p.lines();
            p.tables();
        }

        long openTotal = 0;
        for (int i = 0; i < ITERATIONS; i++) {
            long start = System.nanoTime();
            try (PdfDocument doc = PdfDocument.open(path)) {
                openTotal += System.nanoTime() - start;
            }
        }

        Map<String, Object> out = new LinkedHashMap<>();
        try (PdfDocument doc = PdfDocument.open(path)) {
            int pageCount = doc.pageCount();

            long p0Total = 0;
            int textLen = 0;
            for (int i = 0; i < ITERATIONS; i++) {
                long start = System.nanoTime();
                String text = doc.extractText(0);
                p0Total += System.nanoTime() - start;
                // UTF-8 byte count, comparable with the other runners.
                textLen = text.getBytes(StandardCharsets.UTF_8).length;
            }

            long start = System.nanoTime();
            for (int i = 0; i < pageCount; i++) {
                doc.extractText(i);
            }
            long extractAllNs = System.nanoTime() - start;

            start = System.nanoTime();
            doc.search("the");
            long searchNs = System.nanoTime() - start;

            // The list reads, every page: one object per word, character,
            // line or table crosses the binding, where the reads above
            // return one string.
            Timed words = timeEveryPage(pageCount, i -> doc.page(i).words());
            Timed chars = timeEveryPage(pageCount, i -> doc.page(i).chars());
            Timed lines = timeEveryPage(pageCount, i -> doc.page(i).lines());
            Timed tables = timeEveryPage(pageCount, i -> doc.page(i).tables());

            out.put("language", "java");
            out.put("fixture", path.getFileName().toString());
            out.put("sizeBytes", size);
            out.put("openNs", openTotal / ITERATIONS);
            out.put("extractPage0Ns", p0Total / ITERATIONS);
            out.put("extractAllNs", extractAllNs);
            out.put("searchNs", searchNs);
            out.put("extractWordsNs", words.ns());
            out.put("extractCharsNs", chars.ns());
            out.put("extractLinesNs", lines.ns());
            out.put("extractTablesNs", tables.ns());
            renderPage0(doc, out);
            out.put("pageCount", pageCount);
            out.put("textLen", textLen);
            out.put("wordCount", words.items());
            out.put("charCount", chars.items());
            out.put("lineCount", lines.items());
            out.put("tableCount", tables.items());
        }
        return out;
    }

    /**
     * Page 0 rendered to PNG at the default 150 dpi (average) and the
     * PNG's size, when the JNI library was built with rendering; nothing
     * otherwise.
     */
    private static void renderPage0(PdfDocument doc, Map<String, Object> out) {
        byte[] png;
        try {
            png = doc.render(0);
        } catch (RuntimeException unsupported) {
            return;
        }
        long total = 0;
        for (int i = 0; i < ITERATIONS; i++) {
            long start = System.nanoTime();
            png = doc.render(0);
            total += System.nanoTime() - start;
        }
        out.put("renderPage0Ns", total / ITERATIONS);
        out.put("renderBytes", png.length);
    }

    private static String toJson(Map<String, Object> m) {
        StringBuilder sb = new StringBuilder("{");
        for (Map.Entry<String, Object> e : m.entrySet()) {
            if (sb.length() > 1) sb.append(',');
            sb.append('"').append(e.getKey()).append("\":");
            Object v = e.getValue();
            if (v instanceof String s) {
                sb.append('"').append(s.replace("\\", "\\\\").replace("\"", "\\\"")).append('"');
            } else {
                sb.append(v);
            }
        }
        return sb.append('}').toString();
    }

    public static void main(String[] args) {
        if (args.length == 0) {
            System.err.println("usage: java JavaBench.java <fixture.pdf>...");
            System.exit(1);
        }
        for (String arg : args) {
            try {
                System.out.println(toJson(benchFixture(Path.of(arg))));
            } catch (Exception e) {
                System.err.println("java_bench failed for " + arg + ": " + e);
                System.exit(2);
            }
        }
    }
}
