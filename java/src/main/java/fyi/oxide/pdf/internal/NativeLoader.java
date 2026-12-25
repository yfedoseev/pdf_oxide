/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf.internal;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.Collections;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Loads the {@code pdf_oxide_jni} native library exactly once per JVM.
 *
 * <p>This class is package-public to {@code fyi.oxide.pdf.*} but is
 * considered internal API: invoke it indirectly by referencing any
 * public class in {@code fyi.oxide.pdf} (e.g. {@code PdfDocument})
 * — each one carries a {@code static { NativeLoader.ensureLoaded(); }}
 * initialiser. A class that asks while another thread is loading the
 * library waits until it is loaded, so the order of class-loading is
 * irrelevant; a load that failed is tried again by the next caller.
 *
 * <p><b>Resolution order</b> (first match wins):
 * <ol>
 *   <li>{@code -Dfyi.oxide.pdf.lib.path=<absolute path>} — explicit
 *       override; loaded via {@link System#load(String)}.</li>
 *   <li>{@code -Dfyi.oxide.pdf.use.systemlib=true} — loaded via
 *       {@link System#loadLibrary(String)} ({@code pdf_oxide_jni}).</li>
 *   <li>A library on the classpath at
 *       {@code /fyi/oxide/pdf/native/<OS>/<ARCH>/<libname>} — from the
 *       platform's classifier jar ({@code fyi.oxide:pdf-oxide:<version>:<classifier>})
 *       or a locally built jar. It is extracted to a UUID-suffixed temp
 *       file (multi-classloader safe — without the UUID, two web apps in
 *       the same JVM hit {@code UnsatisfiedLinkError}; see Apache Flink
 *       FLINK-5408 for the prior art) and loaded via
 *       {@link System#load(String)}.</li>
 *   <li>The release download: the library for this exact version, from
 *       the GitHub Release of {@code v<version>}, checked against the
 *       SHA-256 the jar carries in {@code /fyi/oxide/pdf/native/natives.sha256}
 *       and kept in a per-version cache. A file whose digest differs is
 *       never loaded. {@code -Dfyi.oxide.pdf.offline=true} refuses the
 *       download.</li>
 *   <li>Otherwise an {@link UnsatisfiedLinkError} naming the remedies.</li>
 * </ol>
 *
 * <p><b>Platforms</b> ({@code <OS>/<ARCH>}, classifier): {@code Linux/x86_64}
 * {@code linux-x86_64}, {@code Linux/aarch64} {@code linux-aarch64} (both
 * glibc), {@code Mac/x86_64} {@code osx-x86_64}, {@code Mac/aarch64}
 * {@code osx-aarch64}, {@code Windows/x86_64} {@code windows-x86_64}. No musl
 * (Alpine) library is shipped: on Alpine the loader looks for
 * {@code Linux/x86_64-musl}, finds none, and fails; build
 * {@code pdf_oxide_jni} there and pass {@code -Dfyi.oxide.pdf.lib.path=<path>}.
 *
 * <p><b>Tunables</b>:
 * <ul>
 *   <li>{@code -Dfyi.oxide.pdf.tempdir=<dir>} — overrides
 *       {@code java.io.tmpdir} for the extraction step. Useful in
 *       Docker non-root, Kubernetes read-only-root-filesystem, and
 *       FIPS-locked-tmp environments.</li>
 *   <li>{@code -Dfyi.oxide.pdf.cache.dir=<dir>} — the download cache.
 *       Default: {@code $XDG_CACHE_HOME/pdf-oxide} or
 *       {@code ~/.cache/pdf-oxide} on Linux,
 *       {@code ~/Library/Caches/pdf-oxide} on macOS,
 *       {@code %LOCALAPPDATA%\pdf-oxide\cache} on Windows. Each version
 *       has its own {@code <version>/<classifier>/} directory.</li>
 *   <li>{@code -Dfyi.oxide.pdf.download.url=<base>} — where releases are
 *       downloaded from (a mirror, or a {@code file:} directory); the
 *       asset is {@code <base>/v<version>/<asset>}. The SHA-256 check
 *       applies whatever the source.</li>
 *   <li>{@code -Dfyi.oxide.pdf.offline=true} — never download.</li>
 * </ul>
 *
 * <p><b>macOS note</b>: extracted {@code .dylib} files may be tagged
 * with the {@code com.apple.quarantine} xattr if the JAR was downloaded
 * by a browser. {@link System#load(String)} then fails with a cryptic
 * dlopen error. Either use the {@code -Dfyi.oxide.pdf.lib.path}
 * override or strip the xattr with {@code xattr -d com.apple.quarantine}.
 * Maven/Gradle dependency-resolution downloads don't tag the JAR.
 *
 */
public final class NativeLoader {

    private static final Logger LOG = LoggerFactory.getLogger(NativeLoader.class);

    /** Library base name; {@link System#mapLibraryName(String)} resolves it. */
    static final String LIB_NAME = "pdf_oxide_jni";

    /** Java package-rooted resource prefix for bundled natives. */
    static final String NATIVE_RESOURCE_ROOT = "/fyi/oxide/pdf/native";

    /** Implementation version; bumped lockstep with Cargo / Maven. */
    static final String VERSION = "0.3.82";

    /** System property: full path to a native library to load directly. */
    static final String PROP_LIB_PATH = "fyi.oxide.pdf.lib.path";

    /** System property: opt into {@link System#loadLibrary(String)}. */
    static final String PROP_USE_SYSTEM_LIB = "fyi.oxide.pdf.use.systemlib";

    /** System property: override the temp directory for resource extraction. */
    static final String PROP_TEMP_DIR = "fyi.oxide.pdf.tempdir";

    /** System property: {@code true} refuses the release download. */
    static final String PROP_OFFLINE = "fyi.oxide.pdf.offline";

    /** System property: the download cache's root directory. */
    static final String PROP_CACHE_DIR = "fyi.oxide.pdf.cache.dir";

    /** System property: the base URL releases are downloaded from. */
    static final String PROP_DOWNLOAD_URL = "fyi.oxide.pdf.download.url";

    /** This repository's releases; an asset is {@code <base>/v<version>/<asset>}. */
    static final String DEFAULT_DOWNLOAD_URL = "https://github.com/yfedoseev/pdf_oxide/releases/download";

    /**
     * The SHA-256 of every platform's release asset, written into the jar
     * when it is built ({@code scripts/stage_jvm_natives.py}). The same
     * text is published next to the assets as {@code pdf_oxide_jni.sha256}.
     */
    static final String DIGEST_RESOURCE = NATIVE_RESOURCE_ROOT + "/natives.sha256";

    /** A release asset is {@code pdf_oxide_jni-<classifier><extension>}. */
    static final String ASSET_PREFIX = "pdf_oxide_jni-";

    /** The largest download accepted; the real libraries are far smaller. */
    static final long MAX_DOWNLOAD_BYTES = 512L * 1024 * 1024;

    /** How long one download may take, headers and body together. */
    static final Duration DOWNLOAD_DEADLINE = Duration.ofMinutes(10);

    /**
     * {@code {OS dir, ARCH dir, classifier}} for every platform a release
     * ships. Kept in step with {@code PLATFORMS} in
     * {@code scripts/stage_jvm_natives.py} (a repository test compares them).
     */
    static final String[][] PLATFORMS = {
        {"Linux", "x86_64", "linux-x86_64"},
        {"Linux", "aarch64", "linux-aarch64"},
        {"Mac", "x86_64", "osx-x86_64"},
        {"Mac", "aarch64", "osx-aarch64"},
        {"Windows", "x86_64", "windows-x86_64"},
    };

    /**
     * The load, run once: a caller that arrives while it runs waits for it,
     * and one that fails is run again by the next caller.
     */
    private static final LoadOnce LOAD = new LoadOnce(NativeLoader::doLoad);

    private NativeLoader() {
        // Static-only.
    }

    /**
     * Loads the native library on first invocation; subsequent calls
     * are no-ops. Idempotent and thread-safe.
     *
     * @throws UnsatisfiedLinkError if the native library cannot be
     *         located or loaded. Wraps the underlying cause (IOException,
     *         dlopen failure, etc.) in the error's cause chain.
     */
    public static void ensureLoaded() {
        LOAD.ensure();
    }

    private static void doLoad() {
        // 1. Explicit override — only when the file actually exists. The Maven
        // build sets this property to a Linux `.so` default (pom.xml); on macOS
        // (`.dylib`) and Windows (`.dll`) that path is absent, so loading it
        // would hard-fail with UnsatisfiedLinkError even though the correct
        // platform native is bundled. Fall through to the bundled resource in
        // that case instead of failing.
        final String overridePath = System.getProperty(PROP_LIB_PATH);
        if (overridePath != null && !overridePath.isEmpty()) {
            if (Files.exists(Paths.get(overridePath))) {
                LOG.debug("Loading pdf_oxide_jni from -D{}={}", PROP_LIB_PATH, overridePath);
                System.load(overridePath);
                return;
            }
            LOG.warn(
                    "-D{}={} does not exist; looking for pdf_oxide_jni on the classpath and in the release instead",
                    PROP_LIB_PATH,
                    overridePath);
        }

        // 2. System library opt-in.
        if (Boolean.getBoolean(PROP_USE_SYSTEM_LIB)) {
            LOG.debug("Loading pdf_oxide_jni via System.loadLibrary({})", LIB_NAME);
            System.loadLibrary(LIB_NAME);
            return;
        }

        // 3. A library on the classpath (classifier jar or local build).
        final String osDir = detectOsDir();
        final String archDir = detectArchDir();
        final String libFileName = System.mapLibraryName(LIB_NAME);
        final String resourcePath = String.join("/", NATIVE_RESOURCE_ROOT, osDir, archDir, libFileName);
        final Map<String, String> digests = readBundledDigests();
        if (NativeLoader.class.getResource(resourcePath) != null) {
            loadBundled(digests);
            return;
        }

        // 4. The release download, verified against the jar's digests.
        final Path library = resolveDownloaded(
                osDir,
                archDir,
                libFileName,
                digests,
                System.getProperty(PROP_DOWNLOAD_URL, DEFAULT_DOWNLOAD_URL),
                resolveCacheRoot(),
                Boolean.getBoolean(PROP_OFFLINE));
        LOG.debug("Loading pdf_oxide_jni from the download cache: {}", library);
        final String classifier = classifierFor(osDir, archDir);
        final String expected = digests.get(assetName(classifier, libFileName));
        try (InputStream in = Files.newInputStream(library)) {
            loadPrivateCopy(in, expected, osDir, libFileName, "the download cache (" + library + ")");
        } catch (IOException e) {
            throw unavailable("reading the cached " + library + " failed: " + e, classifier, e);
        }
    }

    /**
     * Extracts the classpath library and loads it. When the jar carries a
     * digest table, a classpath library whose SHA-256 differs from this
     * version's (a classifier jar of another version, say) is refused.
     */
    private static void loadBundled(Map<String, String> digests) {
        final String osDir = detectOsDir();
        final String archDir = detectArchDir();
        final String libFileName = System.mapLibraryName(LIB_NAME);
        final String resourcePath = String.join("/", NATIVE_RESOURCE_ROOT, osDir, archDir, libFileName);

        LOG.debug("Loading pdf_oxide_jni from JAR resource: {}", resourcePath);

        final String classifier = classifierFor(osDir, archDir);
        final String expected =
                digests == null || classifier == null ? null : digests.get(assetName(classifier, libFileName));
        try (InputStream in = NativeLoader.class.getResourceAsStream(resourcePath)) {
            if (in == null) {
                final String muslNote = archDir.endsWith("-musl")
                        ? "No musl (Alpine) library is shipped; build pdf_oxide_jni on this system. "
                        : "";
                throw new UnsatisfiedLinkError("No bundled pdf_oxide_jni for " + osDir + "/" + archDir
                        + " (resource " + resourcePath + " not in JAR). " + muslNote
                        + "Use -D" + PROP_LIB_PATH + "=<path> to point at a "
                        + "locally-built library, or -D" + PROP_USE_SYSTEM_LIB
                        + "=true to load from the system path.");
            }
            loadPrivateCopy(in, expected, osDir, libFileName, "the classpath resource " + resourcePath);
        } catch (IOException e) {
            UnsatisfiedLinkError err = new UnsatisfiedLinkError(
                    "Failed to extract pdf_oxide_jni from " + resourcePath + ": " + e.getMessage());
            err.initCause(e);
            throw err;
        }
    }

    /**
     * Copies {@code source} to a UUID-named file of its own and loads that
     * file. Each class loader gets its own copy, because a JVM refuses to
     * load one library file into two class loaders (two web apps in one
     * container, say); see Apache Flink FLINK-5408 for the prior art. When
     * {@code expected} is given, the copy is loaded only if its SHA-256
     * matches.
     */
    private static void loadPrivateCopy(
            InputStream source, String expected, String osDir, String libFileName, String from) throws IOException {
        final Path tempDir = resolveTempDir();
        Files.createDirectories(tempDir);
        final Path tmp = tempDir.resolve("pdf-oxide-" + VERSION + "-" + UUID.randomUUID() + "-" + libFileName);
        final String actual;
        try (OutputStream out = Files.newOutputStream(tmp)) {
            actual = copyHashing(source, out, Long.MAX_VALUE);
        }
        tmp.toFile().setExecutable(true);
        tmp.toFile().deleteOnExit();
        if (expected != null && !expected.equals(actual)) {
            Files.deleteIfExists(tmp);
            throw new UnsatisfiedLinkError("pdf_oxide_jni from " + from + " has SHA-256 " + actual
                    + ", not the " + expected + " this jar (" + VERSION + ") was built with; it was not loaded. "
                    + "Use the classifier jar of version " + VERSION + ", or -D" + PROP_LIB_PATH + "=<path>.");
        }
        try {
            System.load(tmp.toAbsolutePath().toString());
        } catch (UnsatisfiedLinkError e) {
            // Annotate with the macOS-quarantine hint when applicable.
            if (osDir.equals("Mac") && e.getMessage() != null && e.getMessage().contains("dlopen")) {
                UnsatisfiedLinkError annotated =
                        new UnsatisfiedLinkError(e.getMessage() + " — if you downloaded the JAR via a browser, "
                                + "remove the quarantine xattr: "
                                + "xattr -d com.apple.quarantine " + tmp
                                + ", or use -D" + PROP_LIB_PATH + "=<path>.");
                annotated.initCause(e);
                throw annotated;
            }
            throw e;
        }
    }

    // ---------------------------------------------------------------
    // Release download
    // ---------------------------------------------------------------

    /** The classifier of {@code osDir/archDir}, or {@code null} if no release ships it. */
    static String classifierFor(String osDir, String archDir) {
        for (String[] p : PLATFORMS) {
            if (p[0].equals(osDir) && p[1].equals(archDir)) {
                return p[2];
            }
        }
        return null;
    }

    /** The release asset name: {@code pdf_oxide_jni-<classifier><extension of libFileName>}. */
    static String assetName(String classifier, String libFileName) {
        final int dot = libFileName.lastIndexOf('.');
        final String ext = dot < 0 ? "" : libFileName.substring(dot);
        return ASSET_PREFIX + classifier + ext;
    }

    /** {@code <base>/v<VERSION>/<asset>}: always this jar's own version. */
    static URI assetUri(String baseUrl, String asset) {
        String base = baseUrl;
        while (base.endsWith("/")) {
            base = base.substring(0, base.length() - 1);
        }
        return URI.create(base + "/v" + VERSION + "/" + asset);
    }

    /**
     * Parses a digest table: a {@code # pdf_oxide_jni <version>} header,
     * then {@code <sha256>  <asset>} lines. Refuses a table made for another
     * version, so a jar never trusts digests that were not built with it.
     */
    static Map<String, String> parseDigests(InputStream in) throws IOException {
        final Map<String, String> digests = new HashMap<>();
        String version = null;
        try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = r.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }
                if (line.startsWith("#")) {
                    final String[] words = line.substring(1).trim().split("\\s+");
                    if (words.length == 2 && words[0].equals(LIB_NAME)) {
                        version = words[1];
                    }
                    continue;
                }
                final String[] fields = line.split("\\s+");
                if (fields.length != 2 || !fields[0].matches("[0-9a-f]{64}")) {
                    throw new IOException("malformed digest line: " + line);
                }
                digests.put(fields[1].startsWith("*") ? fields[1].substring(1) : fields[1], fields[0]);
            }
        }
        if (!VERSION.equals(version)) {
            throw new IOException("the digest table is for version " + version + ", this jar is " + VERSION);
        }
        return Collections.unmodifiableMap(digests);
    }

    /** The digest table this jar was built with, or {@code null} if it has none. */
    private static Map<String, String> readBundledDigests() {
        try (InputStream in = NativeLoader.class.getResourceAsStream(DIGEST_RESOURCE)) {
            if (in == null) {
                return null;
            }
            return parseDigests(in);
        } catch (IOException e) {
            UnsatisfiedLinkError err = new UnsatisfiedLinkError(
                    "The jar's native digest table " + DIGEST_RESOURCE + " is unreadable: " + e.getMessage());
            err.initCause(e);
            throw err;
        }
    }

    /**
     * Returns a verified library for {@code osDir/archDir} in the cache,
     * downloading it first if the cache has no good copy.
     *
     * <p>The cached file is {@code <cacheRoot>/<VERSION>/<classifier>/<libFileName>}.
     * A download goes to a temp file in that directory and is moved into
     * place atomically only after its SHA-256 matches {@code digests}, so
     * no JVM ever sees a partial or unverified file under the final name.
     * The file is hashed again before it is returned.
     *
     * @throws UnsatisfiedLinkError when no verified library can be had;
     *         the message names the remedies
     */
    static Path resolveDownloaded(
            String osDir,
            String archDir,
            String libFileName,
            Map<String, String> digests,
            String baseUrl,
            Path cacheRoot,
            boolean offline) {
        final String classifier = classifierFor(osDir, archDir);
        if (classifier == null) {
            throw unavailable(osDir + "/" + archDir + " has no release library", null, null);
        }
        if (digests == null) {
            throw unavailable(
                    "this jar carries no native digest table (" + DIGEST_RESOURCE
                            + "), so it cannot verify a download; a jar built from source has none",
                    classifier,
                    null);
        }
        final String asset = assetName(classifier, libFileName);
        final String expected = digests.get(asset);
        if (expected == null) {
            throw unavailable("the jar's digest table has no entry for " + asset, classifier, null);
        }
        final Path dir = cacheRoot.resolve(VERSION).resolve(classifier);
        final Path target = dir.resolve(libFileName);

        if (Files.isRegularFile(target)) {
            if (expected.equals(sha256Quietly(target))) {
                return target;
            }
            LOG.warn("Cached {} does not match its SHA-256; downloading it again", target);
        }
        final URI uri;
        try {
            uri = assetUri(baseUrl, asset);
        } catch (IllegalArgumentException e) {
            throw unavailable("-D" + PROP_DOWNLOAD_URL + "=" + baseUrl + " is not a valid URL", classifier, e);
        }
        if (offline) {
            throw unavailable(
                    "-D" + PROP_OFFLINE + "=true forbids downloading " + uri + " and the cache at " + target
                            + " has no verified copy",
                    classifier,
                    null);
        }

        Path part = null;
        try {
            Files.createDirectories(dir);
            part = Files.createTempFile(dir, "." + libFileName + "-", ".part");
            final String actual;
            try (InputStream in = open(uri);
                    OutputStream out = Files.newOutputStream(part)) {
                actual = copyWithDeadline(in, out, uri);
            }
            if (!expected.equals(actual)) {
                throw unavailable(
                        "SHA-256 mismatch for " + uri + ": expected " + expected + ", got " + actual
                                + "; the file was not loaded",
                        classifier,
                        null);
            }
            publish(part, target, expected);
        } catch (IOException e) {
            throw unavailable("downloading " + uri + " into " + dir + " failed: " + e, classifier, e);
        } finally {
            if (part != null) {
                try {
                    Files.deleteIfExists(part);
                } catch (IOException ignored) {
                    // A leftover .part file is never loaded; the next download makes a new one.
                }
            }
        }
        if (!expected.equals(sha256Quietly(target))) {
            throw unavailable("the cached " + target + " changed after it was verified", classifier, null);
        }
        return target;
    }

    /**
     * Moves a verified download into place. Another JVM may have published
     * the same file meanwhile (on Windows a loaded library cannot be
     * replaced); a target that already holds the expected bytes is kept.
     */
    private static void publish(Path part, Path target, String expected) throws IOException {
        try {
            Files.move(part, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            if (Files.isRegularFile(target) && expected.equals(sha256Quietly(target))) {
                return;
            }
            throw e;
        }
        target.toFile().setExecutable(true);
    }

    private static InputStream open(URI uri) throws IOException {
        final String scheme = uri.getScheme() == null ? "" : uri.getScheme().toLowerCase(Locale.ROOT);
        if (scheme.equals("file")) {
            return Files.newInputStream(Paths.get(uri));
        }
        if (!scheme.equals("https") && !scheme.equals("http")) {
            throw new IOException("unsupported download URL scheme: " + uri);
        }
        final HttpClient client = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(30))
                .build();
        final HttpRequest request =
                HttpRequest.newBuilder(uri).timeout(DOWNLOAD_DEADLINE).GET().build();
        final HttpResponse<InputStream> response;
        try {
            response = client.send(request, HttpResponse.BodyHandlers.ofInputStream());
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IOException("interrupted", e);
        }
        if (response.statusCode() != 200) {
            response.body().close();
            throw new IOException("HTTP " + response.statusCode());
        }
        return response.body();
    }

    /**
     * Copies a download, failing if it is not complete within
     * {@link #DOWNLOAD_DEADLINE}: a daemon timer closes the stream at the
     * deadline, which ends a read that a stalled server would block forever.
     */
    private static String copyWithDeadline(InputStream in, OutputStream out, URI uri) throws IOException {
        final java.util.Timer timer = new java.util.Timer("pdf-oxide-download-deadline", true);
        final java.util.concurrent.atomic.AtomicBoolean expired = new java.util.concurrent.atomic.AtomicBoolean();
        timer.schedule(
                new java.util.TimerTask() {
                    @Override
                    public void run() {
                        expired.set(true);
                        try {
                            in.close();
                        } catch (IOException ignored) {
                            // The reader sees the close as an IOException either way.
                        }
                    }
                },
                DOWNLOAD_DEADLINE.toMillis());
        try {
            return copyHashing(in, out, MAX_DOWNLOAD_BYTES);
        } catch (IOException e) {
            if (expired.get()) {
                throw new IOException(uri + " did not finish within " + DOWNLOAD_DEADLINE, e);
            }
            throw e;
        } finally {
            timer.cancel();
        }
    }

    /** Copies {@code in} to {@code out}, at most {@code cap} bytes; returns the SHA-256. */
    private static String copyHashing(InputStream in, OutputStream out, long cap) throws IOException {
        final MessageDigest md = sha256();
        final byte[] buf = new byte[1 << 16];
        long total = 0;
        int n;
        while ((n = in.read(buf)) != -1) {
            total += n;
            if (total > cap) {
                throw new IOException("the library exceeds " + cap + " bytes");
            }
            md.update(buf, 0, n);
            out.write(buf, 0, n);
        }
        return hex(md.digest());
    }

    /** The SHA-256 of {@code file}, or {@code null} if it cannot be read. */
    static String sha256Quietly(Path file) {
        try (InputStream in = Files.newInputStream(file)) {
            final MessageDigest md = sha256();
            final byte[] buf = new byte[1 << 16];
            int n;
            while ((n = in.read(buf)) != -1) {
                md.update(buf, 0, n);
            }
            return hex(md.digest());
        } catch (IOException e) {
            return null;
        }
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 is required of every JVM", e);
        }
    }

    private static String hex(byte[] bytes) {
        final StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            sb.append(String.format(Locale.ROOT, "%02x", b));
        }
        return sb.toString();
    }

    /** The download cache root, honouring {@code -Dfyi.oxide.pdf.cache.dir}. */
    static Path resolveCacheRoot() {
        final String override = System.getProperty(PROP_CACHE_DIR);
        if (override != null && !override.isEmpty()) {
            return Paths.get(override);
        }
        final String home = System.getProperty("user.home", ".");
        switch (detectOsDir()) {
            case "Windows": {
                final String local = System.getenv("LOCALAPPDATA");
                final Path base =
                        local != null && !local.isEmpty() ? Paths.get(local) : Paths.get(home, "AppData", "Local");
                return base.resolve("pdf-oxide").resolve("cache");
            }
            case "Mac":
                return Paths.get(home, "Library", "Caches", "pdf-oxide");
            default: {
                final String xdg = System.getenv("XDG_CACHE_HOME");
                if (xdg != null && Paths.get(xdg).isAbsolute()) {
                    return Paths.get(xdg, "pdf-oxide");
                }
                return Paths.get(home, ".cache", "pdf-oxide");
            }
        }
    }

    /** An {@link UnsatisfiedLinkError} saying why, then every way to provide the library. */
    private static UnsatisfiedLinkError unavailable(String why, String classifier, Throwable cause) {
        final StringBuilder msg = new StringBuilder("pdf_oxide_jni " + VERSION + " is not available: ")
                .append(why)
                .append(". Remedies: pass -D")
                .append(PROP_LIB_PATH)
                .append("=<path to the library>");
        if (classifier != null) {
            msg.append("; add fyi.oxide:pdf-oxide:")
                    .append(VERSION)
                    .append(':')
                    .append(classifier)
                    .append(" (the platform's classifier jar: on Maven Central for X.Y.0 releases, and an asset of"
                            + " every GitHub Release) to the classpath; or allow the download from ")
                    .append(System.getProperty(PROP_DOWNLOAD_URL, DEFAULT_DOWNLOAD_URL))
                    .append(" (unset -D")
                    .append(PROP_OFFLINE)
                    .append(", or set -D")
                    .append(PROP_DOWNLOAD_URL)
                    .append("=<mirror>)");
        }
        msg.append('.');
        final UnsatisfiedLinkError err = new UnsatisfiedLinkError(msg.toString());
        if (cause != null) {
            err.initCause(cause);
        }
        return err;
    }

    /** Resolve the temp directory honoring the override knob. */
    private static Path resolveTempDir() {
        final String override = System.getProperty(PROP_TEMP_DIR);
        if (override != null && !override.isEmpty()) {
            return Paths.get(override);
        }
        return Paths.get(System.getProperty("java.io.tmpdir"));
    }

    /**
     * Map {@code os.name} into the bundled-resource OS segment.
     * Returns one of {@code Linux}, {@code Mac}, {@code Windows}.
     */
    static String detectOsDir() {
        final String osName = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (osName.startsWith("linux")) {
            return "Linux";
        }
        if (osName.startsWith("mac") || osName.contains("darwin")) {
            return "Mac";
        }
        if (osName.startsWith("windows")) {
            return "Windows";
        }
        throw new UnsatisfiedLinkError(
                "Unsupported OS: " + System.getProperty("os.name") + ". Bundled natives cover Linux, Mac and Windows; "
                        + "use -D" + PROP_LIB_PATH + "=<path> to load a locally-built library.");
    }

    /**
     * Map {@code os.arch} into the bundled-resource ARCH segment.
     * Returns one of {@code x86_64}, {@code aarch64}, or
     * {@code x86_64-musl} on Alpine Linux (detected from
     * {@code /etc/os-release}); no musl library is bundled, so the last
     * one always ends in the missing-resource error that names the
     * {@code -Dfyi.oxide.pdf.lib.path} override.
     */
    static String detectArchDir() {
        final String osArch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        final String arch;
        if (osArch.equals("amd64") || osArch.equals("x86_64") || osArch.equals("x64")) {
            arch = "x86_64";
        } else if (osArch.equals("aarch64") || osArch.equals("arm64")) {
            arch = "aarch64";
        } else {
            throw new UnsatisfiedLinkError("Unsupported architecture: " + System.getProperty("os.arch")
                    + ". Bundled natives cover x86_64 and aarch64; use -D" + PROP_LIB_PATH
                    + "=<path> to load a locally-built library.");
        }

        // musl detection on Linux: best-effort. Users on Alpine /
        // distroless-musl images can also opt in explicitly via
        // -Dfyi.oxide.pdf.tempdir + -Dfyi.oxide.pdf.lib.path. The
        // /etc/os-release check below is intentionally cheap and may
        // false-negative on minimal containers; that's acceptable
        // because the override knob covers them.
        if ("x86_64".equals(arch) && "Linux".equals(detectOsDir()) && isMusl()) {
            return "x86_64-musl";
        }
        return arch;
    }

    /**
     * Best-effort musl detection. Reads {@code /etc/os-release} and
     * looks for {@code alpine} as the ID. Returns false on any error
     * (treating glibc as the safe default — the override knob is the
     * escape hatch).
     */
    private static boolean isMusl() {
        try {
            final Path osRelease = Paths.get("/etc/os-release");
            if (!Files.isReadable(osRelease)) {
                return false;
            }
            for (String line : Files.readAllLines(osRelease)) {
                final String lower = line.toLowerCase(Locale.ROOT);
                if (lower.startsWith("id=alpine") || lower.startsWith("id=\"alpine\"")) {
                    return true;
                }
            }
            return false;
        } catch (IOException e) {
            return false;
        }
    }
}
