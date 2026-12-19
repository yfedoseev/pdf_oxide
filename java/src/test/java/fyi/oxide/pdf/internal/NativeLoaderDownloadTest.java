/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf.internal;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Stream;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The release download: a library is loaded only when its SHA-256 matches
 * the digest the jar carries, and the cache never holds a partial or
 * unverified file under the library's name.
 *
 * <p>No network and no native library: a {@code file:} directory stands in
 * for the GitHub Release, and the "library" is a few bytes. Nothing here
 * calls {@code System.load}.
 */
class NativeLoaderDownloadTest {

    private static final String LIB = "libpdf_oxide_jni.so";
    private static final String ASSET = "pdf_oxide_jni-linux-x86_64.so";

    @TempDir
    Path tmp;

    private Path release;
    private Path cache;
    private byte[] library;

    @BeforeEach
    void setUp() throws IOException {
        release = Files.createDirectories(tmp.resolve("release"));
        cache = tmp.resolve("cache");
        library = "not really a shared object".getBytes(StandardCharsets.UTF_8);
        Files.createDirectories(release.resolve("v" + NativeLoader.VERSION));
        Files.write(release.resolve("v" + NativeLoader.VERSION).resolve(ASSET), library);
    }

    private Map<String, String> digestsFor(byte[] bytes) throws IOException {
        final String table = "# pdf_oxide_jni " + NativeLoader.VERSION + "\n" + sha256(bytes) + "  " + ASSET + "\n";
        return NativeLoader.parseDigests(new ByteArrayInputStream(table.getBytes(StandardCharsets.UTF_8)));
    }

    private static String sha256(byte[] bytes) throws IOException {
        final Path f = Files.createTempFile("digest", ".bin");
        try {
            Files.write(f, bytes);
            return NativeLoader.sha256Quietly(f);
        } finally {
            Files.delete(f);
        }
    }

    private Path resolve(Map<String, String> digests, boolean offline) {
        return NativeLoader.resolveDownloaded(
                "Linux", "x86_64", LIB, digests, release.toUri().toString(), cache, offline);
    }

    private List<Path> cacheFiles() throws IOException {
        if (!Files.exists(cache)) {
            return new ArrayList<>();
        }
        try (Stream<Path> s = Files.walk(cache)) {
            final List<Path> files = new ArrayList<>();
            s.filter(Files::isRegularFile).forEach(files::add);
            return files;
        }
    }

    @Test
    void test_a_verified_download_lands_in_the_version_cache() throws IOException {
        final Path got = resolve(digestsFor(library), false);

        assertThat(got)
                .isEqualTo(cache.resolve(NativeLoader.VERSION)
                        .resolve("linux-x86_64")
                        .resolve(LIB));
        assertThat(Files.readAllBytes(got)).isEqualTo(library);
        assertThat(cacheFiles()).containsExactly(got);
    }

    @Test
    void test_a_download_whose_digest_differs_is_refused_and_not_cached() throws IOException {
        final Map<String, String> digests =
                digestsFor("the bytes the jar was built with".getBytes(StandardCharsets.UTF_8));

        assertThatThrownBy(() -> resolve(digests, false))
                .isInstanceOf(UnsatisfiedLinkError.class)
                .hasMessageContaining("SHA-256 mismatch")
                .hasMessageContaining("not loaded")
                .hasMessageContaining(NativeLoader.PROP_LIB_PATH);
        assertThat(cacheFiles()).isEmpty();
    }

    @Test
    void test_offline_refuses_to_download_and_names_the_remedies() throws IOException {
        assertThatThrownBy(() -> resolve(digestsFor(library), true))
                .isInstanceOf(UnsatisfiedLinkError.class)
                .hasMessageContaining(NativeLoader.PROP_OFFLINE)
                .hasMessageContaining(NativeLoader.PROP_LIB_PATH)
                .hasMessageContaining("fyi.oxide:pdf-oxide:" + NativeLoader.VERSION + ":linux-x86_64");
        assertThat(cacheFiles()).isEmpty();
    }

    @Test
    void test_a_verified_cached_copy_is_used_without_a_download_even_offline() throws IOException {
        final Map<String, String> digests = digestsFor(library);
        final Path first = resolve(digests, false);
        Files.delete(release.resolve("v" + NativeLoader.VERSION).resolve(ASSET));

        assertThat(resolve(digests, true)).isEqualTo(first);
    }

    @Test
    void test_a_corrupted_cached_copy_is_downloaded_again() throws IOException {
        final Map<String, String> digests = digestsFor(library);
        final Path cached = resolve(digests, false);
        Files.write(cached, "tampered".getBytes(StandardCharsets.UTF_8));

        assertThat(Files.readAllBytes(resolve(digests, false))).isEqualTo(library);
    }

    @Test
    void test_a_corrupted_cached_copy_is_not_used_offline() throws IOException {
        final Map<String, String> digests = digestsFor(library);
        final Path cached = resolve(digests, false);
        Files.write(cached, "tampered".getBytes(StandardCharsets.UTF_8));

        assertThatThrownBy(() -> resolve(digests, true)).isInstanceOf(UnsatisfiedLinkError.class);
    }

    @Test
    void test_a_jar_without_a_digest_table_never_downloads() throws IOException {
        assertThatThrownBy(() -> resolve(null, false))
                .isInstanceOf(UnsatisfiedLinkError.class)
                .hasMessageContaining("digest table");
        assertThat(cacheFiles()).isEmpty();
    }

    @Test
    void test_a_missing_asset_fails_loudly() throws IOException {
        Files.delete(release.resolve("v" + NativeLoader.VERSION).resolve(ASSET));

        assertThatThrownBy(() -> resolve(digestsFor(library), false))
                .isInstanceOf(UnsatisfiedLinkError.class)
                .hasMessageContaining(ASSET);
        assertThat(cacheFiles()).isEmpty();
    }

    @Test
    void test_a_platform_no_release_ships_names_the_path_override() {
        assertThatThrownBy(() -> NativeLoader.resolveDownloaded(
                        "Linux", "x86_64-musl", LIB, Map.of(), release.toUri().toString(), cache, false))
                .isInstanceOf(UnsatisfiedLinkError.class)
                .hasMessageContaining("x86_64-musl")
                .hasMessageContaining(NativeLoader.PROP_LIB_PATH);
    }

    @Test
    void test_concurrent_resolvers_all_get_the_one_verified_file() throws Exception {
        final Map<String, String> digests = digestsFor(library);
        final int n = 8;
        final ExecutorService pool = Executors.newFixedThreadPool(n);
        final CountDownLatch start = new CountDownLatch(1);
        try {
            final List<Future<Path>> results = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                final Callable<Path> task = () -> {
                    start.await();
                    return resolve(digests, false);
                };
                results.add(pool.submit(task));
            }
            start.countDown();
            final Path expected =
                    cache.resolve(NativeLoader.VERSION).resolve("linux-x86_64").resolve(LIB);
            for (Future<Path> f : results) {
                assertThat(f.get()).isEqualTo(expected);
            }
            assertThat(Files.readAllBytes(expected)).isEqualTo(library);
            assertThat(cacheFiles()).containsExactly(expected);
        } finally {
            pool.shutdownNow();
        }
    }

    @Test
    void test_a_malformed_download_url_fails_with_the_remedies() throws IOException {
        final Map<String, String> digests = digestsFor(library);

        assertThatThrownBy(() -> NativeLoader.resolveDownloaded(
                        "Linux", "x86_64", LIB, digests, "not a url with spaces", cache, false))
                .isInstanceOf(UnsatisfiedLinkError.class)
                .hasMessageContaining(NativeLoader.PROP_DOWNLOAD_URL)
                .hasMessageContaining(NativeLoader.PROP_LIB_PATH);
        assertThat(cacheFiles()).isEmpty();
    }

    @Test
    void test_the_asset_url_is_pinned_to_the_jar_version() {
        assertThat(NativeLoader.assetUri("https://example.invalid/releases/download/", ASSET)
                        .toString())
                .isEqualTo("https://example.invalid/releases/download/v" + NativeLoader.VERSION + "/" + ASSET);
        assertThat(NativeLoader.assetName("osx-aarch64", "libpdf_oxide_jni.dylib"))
                .isEqualTo("pdf_oxide_jni-osx-aarch64.dylib");
        assertThat(NativeLoader.assetName("windows-x86_64", "pdf_oxide_jni.dll"))
                .isEqualTo("pdf_oxide_jni-windows-x86_64.dll");
    }

    @Test
    void test_a_digest_table_for_another_version_is_refused() {
        final String table = "# pdf_oxide_jni 0.0.1\n" + "0".repeat(64) + "  " + ASSET + "\n";

        assertThatThrownBy(() ->
                        NativeLoader.parseDigests(new ByteArrayInputStream(table.getBytes(StandardCharsets.UTF_8))))
                .isInstanceOf(IOException.class)
                .hasMessageContaining("0.0.1");
    }

    @Test
    void test_a_malformed_digest_line_is_refused() {
        final String table = "# pdf_oxide_jni " + NativeLoader.VERSION + "\nnot-a-digest  " + ASSET + "\n";

        assertThatThrownBy(() ->
                        NativeLoader.parseDigests(new ByteArrayInputStream(table.getBytes(StandardCharsets.UTF_8))))
                .isInstanceOf(IOException.class);
    }
}
