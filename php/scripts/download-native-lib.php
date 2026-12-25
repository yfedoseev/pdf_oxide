<?php

declare(strict_types=1);

/**
 * Download, verify and install the platform's `libpdf_oxide` native library
 * from the GitHub Release matching this package's version.
 *
 * Run by the package's Composer plugin after `composer install` /
 * `composer update`, by `NativeLibrary` on first use when the library is
 * missing, or by hand:
 *
 *     php vendor/oxide/pdf-oxide/scripts/download-native-lib.php
 *
 * Steps:
 *   1. Detect (os, arch) and map it to one of `linux-x86_64`,
 *      `linux-aarch64`, `darwin-x86_64`, `darwin-arm64`, `windows-x64`.
 *   2. Download `native-manifest.json` from the release. The release
 *      workflow writes it from the archives it uploads
 *      (`scripts/generate_native_manifest.py`).
 *   3. Download `libpdf_oxide-<tag>-<platform>.tar.gz` and compare its
 *      SHA-256 with the manifest entry for this platform.
 *   4. Extract only the library file into a staging directory, then move it
 *      to `<package-root>/lib/<platform>/`, where
 *      `NativeLibrary::getSearchPaths()` looks first.
 *
 * Every failure — no manifest, a manifest for another version, no entry for
 * this platform, a malformed or mismatching checksum, a failed download or
 * extraction — exits non-zero with the reason and manual-install
 * instructions, and leaves nothing in `lib/`. There is no way to skip
 * verification: an unverified binary is never installed.
 *
 * Environment:
 *   PDF_OXIDE_SKIP_DOWNLOAD=1          do nothing (install the library yourself)
 *   PDF_OXIDE_NATIVE_VERSION=vX.Y.Z    fetch another release
 *   PDF_OXIDE_NATIVE_BASE_URL=<url>    fetch from a mirror laid out as
 *                                      `<url>/<tag>/<asset>` (default: the
 *                                      project's GitHub Releases)
 */

const PACKAGE_VERSION_DEFAULT = 'v0.3.82';
const RELEASE_BASE_URL = 'https://github.com/yfedoseev/pdf_oxide/releases/download';
const MANIFEST_NAME = 'native-manifest.json';

/**
 * Top-level entry point.
 */
function main(): int
{
    $skip = getenv('PDF_OXIDE_SKIP_DOWNLOAD');
    $skip = is_string($skip) ? strtolower(trim($skip)) : '';
    if ($skip === '1' || $skip === 'true') {
        say(STDOUT, "[pdf_oxide] PDF_OXIDE_SKIP_DOWNLOAD={$skip} — skipping native-lib download.\n");
        return 0;
    }
    if (!in_array($skip, ['', '0', 'false'], true)) {
        say(STDERR, "[pdf_oxide] error: PDF_OXIDE_SKIP_DOWNLOAD is set to {$skip}; use 1 or true to skip "
            . "the download, 0 or false (or leave it unset) to download.\n");
        return 1;
    }

    // `<package-root>` is the Composer package root: `vendor/oxide/pdf-oxide/`
    // for a consumer (the package is published from a split of `php/`), and
    // `php/` in a checkout of the monorepo. This file is
    // `<package-root>/scripts/download-native-lib.php`.
    // `NativeLibrary::getSearchPaths()` reaches the same directory as
    // two levels up from `src/FFI/NativeLibrary.php`.
    $packageRoot = dirname(__DIR__);
    $version = getenv('PDF_OXIDE_NATIVE_VERSION') ?: PACKAGE_VERSION_DEFAULT;
    $baseUrl = rtrim(getenv('PDF_OXIDE_NATIVE_BASE_URL') ?: RELEASE_BASE_URL, '/');

    try {
        $platform = detectPlatform();
    } catch (RuntimeException $e) {
        say(STDERR, "[pdf_oxide] Platform detection failed: " . $e->getMessage() . "\n");
        printManualInstall($version);
        return 1;
    }

    say(STDOUT, "[pdf_oxide] Detected platform: {$platform['key']} (lib: {$platform['lib_name']})\n");

    $libDir = $packageRoot . '/lib/' . $platform['key'];
    $libPath = $libDir . '/' . $platform['lib_name'];

    if (is_file($libPath)) {
        say(STDOUT, "[pdf_oxide] Native library already present at {$libPath} — nothing to do.\n");
        return 0;
    }

    try {
        $work = makeWorkDir();
    } catch (RuntimeException $e) {
        say(STDERR, "[pdf_oxide] " . $e->getMessage() . "\n");
        return 1;
    }
    try {
        $expected = fetchExpectedEntry($baseUrl, $version, $platform['key'], $work);
        $archiveUrl = "{$baseUrl}/{$version}/{$expected['file']}";
        $archive = $work . '/archive.tar.gz';

        say(STDOUT, "[pdf_oxide] Downloading: {$archiveUrl}\n");
        if (! downloadFile($archiveUrl, $archive)) {
            throw new RuntimeException("download failed: {$archiveUrl}");
        }

        $actual = hash_file('sha256', $archive);
        if ($actual === false || ! hash_equals($expected['sha256'], $actual)) {
            throw new RuntimeException(sprintf(
                "checksum mismatch for %s — refusing to install.\n  expected %s\n  got      %s",
                $expected['file'],
                $expected['sha256'],
                $actual === false ? '(unreadable)' : $actual,
            ));
        }
        say(STDOUT, "[pdf_oxide] sha256 ok ({$actual})\n");

        $stage = $work . '/stage';
        if (! mkdir($stage, 0o700, true)) {
            throw new RuntimeException("could not create {$stage}");
        }
        if (! extractLibrary($archive, $stage, $platform['lib_name'])) {
            throw new RuntimeException("archive {$expected['file']} does not contain {$platform['lib_name']}");
        }

        if (! is_dir($libDir) && ! mkdir($libDir, 0o755, true) && ! is_dir($libDir)) {
            throw new RuntimeException("could not create {$libDir}");
        }
        if (! rename($stage . '/' . $platform['lib_name'], $libPath)) {
            throw new RuntimeException("could not move the library into {$libDir}");
        }

        say(STDOUT, "[pdf_oxide] Installed native library to {$libPath}\n");
        return 0;
    } catch (RuntimeException $e) {
        say(STDERR, "[pdf_oxide] error: " . $e->getMessage() . "\n");
        printManualInstall($version);
        return 1;
    } finally {
        removeTree($work);
    }
}

/**
 * Detect the current platform.
 *
 * @return array{key:string, lib_name:string}
 * @throws RuntimeException for unsupported (os, arch) combos.
 */
function detectPlatform(): array
{
    $os = strtolower(php_uname('s'));
    $arch = strtolower(php_uname('m'));

    // Normalize architecture aliases.
    $normArch = match (true) {
        $arch === 'x86_64' || $arch === 'amd64' => 'x86_64',
        $arch === 'aarch64' || $arch === 'arm64' => 'aarch64',
        default => $arch,
    };

    if (str_contains($os, 'linux')) {
        $key = match ($normArch) {
            'x86_64' => 'linux-x86_64',
            'aarch64' => 'linux-aarch64',
            default => throw new RuntimeException("Unsupported Linux arch: {$arch}"),
        };
        return ['key' => $key, 'lib_name' => 'libpdf_oxide.so'];
    }

    if (str_contains($os, 'darwin')) {
        $key = match ($normArch) {
            'x86_64' => 'darwin-x86_64',
            'aarch64' => 'darwin-arm64',
            default => throw new RuntimeException("Unsupported macOS arch: {$arch}"),
        };
        return ['key' => $key, 'lib_name' => 'libpdf_oxide.dylib'];
    }

    if (str_contains($os, 'windows') || str_contains($os, 'win')) {
        if ($normArch !== 'x86_64') {
            throw new RuntimeException("Unsupported Windows arch: {$arch} (only x64 is shipped)");
        }
        return ['key' => 'windows-x64', 'lib_name' => 'pdf_oxide.dll'];
    }

    throw new RuntimeException("Unsupported OS: {$os}");
}

/**
 * Download the release's checksum manifest and return the entry for
 * `$platformKey`. Format (see scripts/generate_native_manifest.py):
 *
 *   {"version": "vX.Y.Z",
 *    "platforms": {"linux-x86_64": {"file": "...tar.gz", "sha256": "<hex>"}, ...}}
 *
 * @return array{file:string, sha256:string}
 * @throws RuntimeException when the manifest is missing, unreadable, for
 *         another version, or has no well-formed entry for the platform.
 */
function fetchExpectedEntry(string $baseUrl, string $version, string $platformKey, string $work): array
{
    $url = "{$baseUrl}/{$version}/" . MANIFEST_NAME;
    $path = $work . '/' . MANIFEST_NAME;
    say(STDOUT, "[pdf_oxide] Fetching checksums: {$url}\n");
    if (! downloadFile($url, $path)) {
        throw new RuntimeException(
            "could not download the checksum manifest " . MANIFEST_NAME . " from {$url}; "
            . "the native library cannot be verified, so it is not installed",
        );
    }
    $raw = file_get_contents($path);
    try {
        $manifest = json_decode($raw === false ? '' : $raw, true, 512, JSON_THROW_ON_ERROR);
    } catch (\JsonException $e) {
        throw new RuntimeException(MANIFEST_NAME . " from {$url} is not valid JSON: " . $e->getMessage());
    }
    if (! is_array($manifest) || ! isset($manifest['platforms']) || ! is_array($manifest['platforms'])) {
        throw new RuntimeException(MANIFEST_NAME . " from {$url} has no `platforms` table");
    }
    $published = $manifest['version'] ?? null;
    if ($published !== $version) {
        throw new RuntimeException(sprintf(
            "%s from %s is for %s, not %s",
            MANIFEST_NAME,
            $url,
            is_string($published) ? $published : '(no version)',
            $version,
        ));
    }
    $entry = $manifest['platforms'][$platformKey] ?? null;
    if (! is_array($entry)) {
        throw new RuntimeException(MANIFEST_NAME . " for {$version} has no entry for {$platformKey}");
    }
    $file = $entry['file'] ?? null;
    $sha = $entry['sha256'] ?? null;
    $expectedFile = "libpdf_oxide-{$version}-{$platformKey}.tar.gz";
    if ($file !== $expectedFile) {
        throw new RuntimeException(sprintf(
            "%s entry for %s names %s, expected %s",
            MANIFEST_NAME,
            $platformKey,
            is_string($file) ? $file : '(nothing)',
            $expectedFile,
        ));
    }
    if (! is_string($sha) || preg_match('/\A[0-9a-f]{64}\z/', $sha) !== 1) {
        throw new RuntimeException(
            MANIFEST_NAME . " entry for {$platformKey} has no valid sha256 (want 64 lowercase hex digits)",
        );
    }
    return ['file' => $file, 'sha256' => $sha];
}

/**
 * Download a URL to a local file. Uses `curl` when available (`-f` fails on
 * HTTP errors); falls back to PHP's `https` / `file` stream wrappers. Only
 * `https` and `file` URLs are fetched, redirects included.
 */
function downloadFile(string $url, string $dest): bool
{
    $curlBin = trim((string) @shell_exec('command -v curl'));
    if ($curlBin !== '') {
        $cmd = sprintf(
            '%s -fsSL --proto =https,file --proto-redir =https --retry 3 -o %s %s',
            escapeshellarg($curlBin),
            escapeshellarg($dest),
            escapeshellarg($url),
        );
        $rc = 0;
        $out = [];
        exec($cmd . ' 2>&1', $out, $rc);
        if ($rc === 0 && is_file($dest) && filesize($dest) > 0) {
            return true;
        }
        say(STDERR, "[pdf_oxide] curl failed (rc={$rc}) for {$url}: " . implode("\n", $out) . "\n");
        @unlink($dest);
        return false;
    }

    $scheme = strtolower((string) parse_url($url, PHP_URL_SCHEME));
    if ($scheme !== 'https' && $scheme !== 'file') {
        say(STDERR, "[pdf_oxide] refusing to download over {$scheme}: {$url}\n");
        return false;
    }
    // Redirects are followed here, one at a time, so that every hop is
    // checked: PHP's own redirect handling would follow https to plain http.
    $ctx = stream_context_create([
        'http' => [
            'follow_location' => 0,
            'ignore_errors' => true,
            'timeout' => 60,
            'user_agent' => 'pdf_oxide-php-installer/0.3.82',
        ],
    ]);
    for ($hop = 0; $hop <= 5; $hop++) {
        $data = @file_get_contents($url, false, $ctx);
        $headers = function_exists('http_get_last_response_headers')
            ? (http_get_last_response_headers() ?? [])
            : ($http_response_header ?? []);
        $status = 0;
        $location = null;
        foreach ($headers as $line) {
            if (preg_match('#^HTTP/\S+\s+(\d{3})#', $line, $m)) {
                $status = (int) $m[1];
                $location = null;
            } elseif (stripos($line, 'Location:') === 0) {
                $location = trim(substr($line, 9));
            }
        }
        if ($status >= 300 && $status < 400 && $location !== null) {
            if (!preg_match('#^[a-zA-Z][a-zA-Z0-9+.-]*://#', $location)) {
                $parts = parse_url($url);
                $origin = $parts['scheme'] . '://' . $parts['host']
                    . (isset($parts['port']) ? ':' . $parts['port'] : '');
                $location = str_starts_with($location, '/')
                    ? $origin . $location
                    : $origin . '/' . $location;
            }
            if (strtolower((string) parse_url($location, PHP_URL_SCHEME)) !== 'https') {
                say(STDERR, "[pdf_oxide] refusing a redirect that leaves https: {$location}\n");
                return false;
            }
            $url = $location;
            continue;
        }
        if ($scheme === 'https' && $status !== 200) {
            return false;
        }
        if ($data === false || $data === '') {
            return false;
        }
        return file_put_contents($dest, $data) === strlen($data);
    }
    say(STDERR, "[pdf_oxide] too many redirects for {$url}\n");
    return false;
}

/**
 * Extract only `$libName` from the archive into `$destDir`. The release
 * archives hold the library at their root; nothing else in an archive is
 * written to disk.
 */
function extractLibrary(string $archive, string $destDir, string $libName): bool
{
    $tarBin = trim((string) @shell_exec('command -v tar'));
    if ($tarBin !== '') {
        $cmd = sprintf(
            '%s -xzf %s -C %s %s 2>&1',
            escapeshellarg($tarBin),
            escapeshellarg($archive),
            escapeshellarg($destDir),
            escapeshellarg($libName),
        );
        $rc = 0;
        $out = [];
        exec($cmd, $out, $rc);
        if ($rc === 0) {
            $lib = $destDir . '/' . $libName;
            return is_file($lib) && ! is_link($lib);
        }
        say(STDERR, "[pdf_oxide] tar failed (rc={$rc}): " . implode("\n", $out) . "\n");
        return false;
    }

    // PharData fallback (Windows hosts without `tar`).
    try {
        $phar = new \PharData($archive);
        $phar->extractTo($destDir, $libName, true);
        return is_file($destDir . '/' . $libName);
    } catch (\Throwable $e) {
        say(STDERR, "[pdf_oxide] PharData extract failed: " . $e->getMessage() . "\n");
        return false;
    }
}

/**
 * Write to a stream with any credentials removed from URLs in the text.
 *
 * A mirror URL may carry a user and password or a token in its query; this
 * script's output is shown by Composer, logged by CI, and summarised into
 * the exception `NativeLibrary` throws, so none of it may contain them.
 *
 * @param resource $stream
 */
function say($stream, string $text): void
{
    fwrite($stream, scrubSecrets($text));
}

/**
 * Remove the userinfo (`user:pass@`) and the query and fragment of every
 * URL in `$text`.
 */
function scrubSecrets(string $text): string
{
    $text = (string) preg_replace('~\b([a-z][a-z0-9+.-]*://)[^/\s@]*@~i', '$1', $text);
    return (string) preg_replace('~\b([a-z][a-z0-9+.-]*://[^\s?#]*)[?#]\S*~i', '$1', $text);
}

function makeWorkDir(): string
{
    $dir = sys_get_temp_dir() . '/pdf_oxide_' . bin2hex(random_bytes(8));
    if (! mkdir($dir, 0o700, true)) {
        throw new RuntimeException("could not create a temporary directory in " . sys_get_temp_dir());
    }
    return $dir;
}

function removeTree(string $path): void
{
    if (is_link($path) || is_file($path)) {
        @unlink($path);
        return;
    }
    if (! is_dir($path)) {
        return;
    }
    foreach (scandir($path) ?: [] as $entry) {
        if ($entry !== '.' && $entry !== '..') {
            removeTree($path . '/' . $entry);
        }
    }
    @rmdir($path);
}

function printManualInstall(string $version): void
{
    say(STDERR, "\n[pdf_oxide] Manual install instructions:\n");
    say(STDERR, "  1. Download libpdf_oxide-{$version}-<platform>.tar.gz and native-manifest.json from\n");
    say(STDERR, "       https://github.com/yfedoseev/pdf_oxide/releases/tag/{$version}\n");
    say(STDERR, "     and check the archive's SHA-256 against the manifest.\n");
    say(STDERR, "  2. Extract the library (libpdf_oxide.so / .dylib / pdf_oxide.dll) into\n");
    say(STDERR, "       vendor/oxide/pdf-oxide/lib/<platform>/\n");
    say(STDERR, "     or point PDF_OXIDE_LIB_PATH at it.\n");
    say(STDERR, "  Set PDF_OXIDE_SKIP_DOWNLOAD=1 to stop this installer from running.\n\n");
}

// Only run main() when invoked as the entry script (allows the file to
// be `require`d for testing).
if (PHP_SAPI === 'cli' && realpath($_SERVER['SCRIPT_FILENAME'] ?? '') === __FILE__) {
    exit(main());
}
