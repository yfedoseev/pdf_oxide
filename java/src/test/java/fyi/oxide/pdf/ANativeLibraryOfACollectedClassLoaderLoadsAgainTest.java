package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.File;
import java.lang.ref.WeakReference;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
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
 * An application server that undeploys an application drops its class loader; the JVM unloads
 * the native library once that loader is collected, and a redeploy loads it again from a new
 * loader. The library must not keep the first loader alive (a strong reference to one of its
 * classes would), or the redeploy fails with "already loaded in another classloader".
 *
 * <p>This class touches the binding only through reflection, so the test's own class loader never
 * loads the library.
 */
class ANativeLibraryOfACollectedClassLoaderLoadsAgainTest {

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

    /** A loader over this JVM's class path whose parent knows none of the binding's classes. */
    private static URLClassLoader freshLoader() throws Exception {
        List<URL> urls = new ArrayList<>();
        for (String entry : System.getProperty("java.class.path").split(File.pathSeparator)) {
            urls.add(Path.of(entry).toUri().toURL());
        }
        return new URLClassLoader(urls.toArray(new URL[0]), ClassLoader.getPlatformClassLoader());
    }

    /** Page 0's words, lines and characters, read through `loader`'s copy of the binding. */
    private static String readThrough(ClassLoader loader, byte[] pdf) throws Exception {
        Class<?> docClass = Class.forName("fyi.oxide.pdf.PdfDocument", true, loader);
        Object doc = docClass.getMethod("open", byte[].class).invoke(null, (Object) pdf);
        try {
            Object page = docClass.getMethod("page", int.class).invoke(doc, 0);
            Class<?> pageClass = page.getClass();
            StringBuilder out = new StringBuilder();
            for (String read : new String[] {"words", "lines", "chars", "tables"}) {
                Method m = pageClass.getMethod(read);
                out.append(m.invoke(page)).append('\n');
            }
            return out.toString();
        } finally {
            docClass.getMethod("close").invoke(doc);
        }
    }

    /** Read once through a fresh loader, then drop everything that loader made. */
    private static WeakReference<ClassLoader> readAndDrop(byte[] pdf, StringBuilder text) throws Exception {
        URLClassLoader loader = freshLoader();
        text.append(readThrough(loader, pdf));
        loader.close();
        return new WeakReference<>(loader);
    }

    @Test
    void theFirstLoaderIsCollectedAndASecondReadsColdOnManyThreads() throws Exception {
        byte[] pdf = fixture();
        StringBuilder first = new StringBuilder();
        WeakReference<ClassLoader> gone = readAndDrop(pdf, first);
        assertThat(first.toString()).contains("TextWord");
        for (int i = 0; i < 100 && gone.get() != null; i++) {
            System.gc();
            Thread.sleep(50);
        }
        assertThat(gone.get()).as("the first class loader was collected").isNull();

        // The second loader loads the library again; eight threads resolve
        // its classes at once.
        try (URLClassLoader second = freshLoader()) {
            int threads = 8;
            CountDownLatch start = new CountDownLatch(1);
            ExecutorService pool = Executors.newFixedThreadPool(threads);
            try {
                List<Future<String>> results = new ArrayList<>();
                for (int t = 0; t < threads; t++) {
                    Callable<String> task = () -> {
                        start.await();
                        return readThrough(second, pdf);
                    };
                    results.add(pool.submit(task));
                }
                start.countDown();
                for (Future<String> r : results) {
                    assertThat(r.get()).isEqualTo(first.toString());
                }
            } finally {
                pool.shutdownNow();
            }
        }
    }
}
