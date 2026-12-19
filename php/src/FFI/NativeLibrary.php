<?php

declare(strict_types=1);

namespace PdfOxide\FFI;

use FFI;
use RuntimeException;

/**
 * Loads and manages the native pdf_oxide library via FFI.
 *
 * Handles platform-specific library loading and caching.
 */
class NativeLibrary
{
    /**
     * The cached FFI instance.
     */
    private static ?FFI $ffi = null;

    /**
     * Whether the library has been initialized.
     */
    private static bool $initialized = false;

    /**
     * Get or create the FFI instance.
     *
     * @throws RuntimeException if library cannot be loaded
     */
    public static function getInstance(): FFI
    {
        if (self::$ffi !== null) {
            return self::$ffi;
        }

        self::$ffi = self::loadLibrary();
        self::$initialized = true;

        // Register cleanup on shutdown
        register_shutdown_function([self::class, 'cleanup']);

        return self::$ffi;
    }

    /**
     * Whether the native library is loaded, without loading it.
     */
    public static function isLoaded(): bool
    {
        return self::$ffi !== null;
    }

    /**
     * Shutdown hook: drop the cached FFI instance so PHP's GC can
     * unmap the dlopen'd cdylib before request teardown. Idempotent;
     * safe to call from `register_shutdown_function`.
     */
    public static function cleanup(): void
    {
        self::$ffi = null;
        self::$initialized = false;
    }

    /**
     * Load the native PDF Oxide library.
     *
     * @throws RuntimeException if library cannot be loaded
     */
    private static function loadLibrary(): FFI
    {
        // Check if FFI extension is available
        if (!extension_loaded('ffi')) {
            throw new RuntimeException(
                'FFI extension is not loaded. Install it with: php -m | grep ffi'
            );
        }

        $headerPath = self::getHeaderPath();
        if (!file_exists($headerPath)) {
            throw new RuntimeException("C header not found at: {$headerPath}");
        }

        $libraryPath = self::findLibrary();
        if (!file_exists($libraryPath)) {
            throw new RuntimeException("PDF Oxide library not found. Searched: {$libraryPath}");
        }

        try {
            $header = file_get_contents($headerPath);
            $ffi = FFI::cdef($header, $libraryPath);
        } catch (\FFI\Exception $e) {
            // The default ffi.enable=preload allows FFI::cdef only in the CLI.
            $hint = str_contains($e->getMessage(), 'ffi.enable')
                ? ' Set ffi.enable=true in the php.ini of this SAPI (php-fpm, mod_php, ...);'
                    . ' the default "preload" allows FFI::cdef only in the CLI.'
                : '';
            throw new RuntimeException(
                "Failed to load PDF Oxide library: " . $e->getMessage() . $hint,
                0,
                $e
            );
        }

        $mismatch = self::versionMismatch(self::loadedVersion($ffi), $libraryPath);
        if ($mismatch !== null) {
            throw new RuntimeException($mismatch);
        }
        return $ffi;
    }

    /** The version the loaded library reports (`pdf_oxide_version()`). */
    private static function loadedVersion(FFI $ffi): string
    {
        /** @var mixed $ptr */
        $ptr = $ffi->pdf_oxide_version();
        if ($ptr === null) {
            return '(unknown)';
        }
        $version = FFI::string($ptr);
        $ffi->free_string($ptr);
        return $version;
    }

    /**
     * Why the library at `$path` cannot be used with this package, or null.
     * A library of another version (an exported development build in
     * PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR, a stale system copy) does not
     * match the header this package binds, so it is refused rather than
     * called.
     */
    private static function versionMismatch(string $loaded, string $path): ?string
    {
        $expected = \PdfOxide\Pdf::VERSION;
        if ($loaded === $expected) {
            return null;
        }
        return "The pdf_oxide native library at {$path} is version {$loaded}, but this package is "
            . "version {$expected}. Point PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR at a {$expected} "
            . 'library, or unset them to use the one the package installed.';
    }

    /**
     * Get the C header file path.
     */
    private static function getHeaderPath(): string
    {
        // Try multiple locations
        $candidates = [
            // Relative to this file: `<package-root>/include/` (the split
            // package a consumer installs, or `php/` in a checkout)
            __DIR__ . '/../../include/pdf_oxide.h',
            // Installed in /usr/include
            '/usr/include/pdf_oxide.h',
            '/usr/local/include/pdf_oxide.h',
        ];

        foreach ($candidates as $path) {
            $real = realpath($path);
            if ($real !== false && file_exists($real)) {
                return $real;
            }
        }

        // Return the primary location (for error reporting)
        return $candidates[0];
    }

    /**
     * Find the native library file for the current platform.
     *
     * @throws RuntimeException if library cannot be found
     */
    private static function findLibrary(): string
    {
        $platform = self::detectPlatform();
        $libName = self::getLibraryName($platform);

        $fromEnvironment = self::libraryFromEnvironment($libName);
        if ($fromEnvironment !== null) {
            return $fromEnvironment;
        }

        // The package's copy, a source checkout's build, then the system.
        $searchPaths = self::searchOrder($platform);

        foreach ($searchPaths as $basePath) {
            $fullPath = rtrim($basePath, '/') . '/' . $libName;
            if (file_exists($fullPath) && is_readable($fullPath)) {
                return (string) realpath($fullPath);
            }
        }

        // First-use fallback for installs where the package's Composer plugin
        // did not run (plugins not allowed, `--no-plugins`, `--no-scripts`):
        // run the same downloading, verifying installer once. Opt out with
        // PDF_OXIDE_SKIP_DOWNLOAD=1, the switch the installer reads too (e.g.
        // air-gapped hosts). CLI only: under a web SAPI PHP_BINARY is not a
        // CLI interpreter that can run it.
        $downloadReport = '';
        $skipDownload = self::downloadIsSkipped();
        if ($skipDownload) {
            $downloadReport = "\nPDF_OXIDE_SKIP_DOWNLOAD=1 is set, so it was not downloaded.\n";
        } elseif (PHP_SAPI === 'cli') {
            [$downloaded, $downloadReport] = self::attemptLazyDownload();
            if ($downloaded) {
                $platformKey = self::detectPlatformKey($platform);
                $stagedPath = dirname(__DIR__, 2) . '/lib/' . $platformKey . '/' . $libName;
                if (file_exists($stagedPath) && is_readable($stagedPath)) {
                    return (string) realpath($stagedPath);
                }
            }
        }

        throw new RuntimeException(
            sprintf(
                'PDF Oxide library not found for %s. Searched paths: %s.%s '
                . 'Run `php vendor/oxide/pdf-oxide/scripts/download-native-lib.php` '
                . 'to fetch and verify the prebuilt library for your platform, '
                . 'or set PDF_OXIDE_LIB_PATH to a library you built (or PDF_OXIDE_LIB_DIR to its directory).',
                $platform,
                implode(', ', $searchPaths),
                $downloadReport === '' || $skipDownload
                    ? $downloadReport
                    : "\nThe first-use download failed (full report on STDERR):\n" . $downloadReport . "\n"
            )
        );
    }

    /**
     * The library the environment names, in the order every binding reads it:
     * `PDF_OXIDE_LIB_PATH` (the file; an error when it is not a readable
     * file), then `PDF_OXIDE_LIB_DIR` (a directory holding `$libName`).
     * `PDF_OXIDE_CDYLIB_PATH`, the former name of the first, is read only when
     * `PDF_OXIDE_LIB_PATH` is unset, with a deprecation notice.
     *
     * @throws RuntimeException when a named file is missing
     */
    private static function libraryFromEnvironment(string $libName): ?string
    {
        $path = getenv('PDF_OXIDE_LIB_PATH');
        $name = 'PDF_OXIDE_LIB_PATH';
        $former = getenv('PDF_OXIDE_CDYLIB_PATH');
        $former = is_string($former) ? $former : '';
        if (!is_string($path) || $path === '') {
            $path = $former;
            $name = 'PDF_OXIDE_CDYLIB_PATH';
            if ($path !== '') {
                self::warnOnce('PDF_OXIDE_CDYLIB_PATH is deprecated; set PDF_OXIDE_LIB_PATH instead.');
            }
        } elseif ($former !== '' && $former !== $path) {
            self::warnOnce(
                "PDF_OXIDE_CDYLIB_PATH ({$former}) differs from PDF_OXIDE_LIB_PATH ({$path}); "
                . 'PDF_OXIDE_LIB_PATH wins. Unset PDF_OXIDE_CDYLIB_PATH.'
            );
        }
        if ($path !== '') {
            if (!is_file($path) || !is_readable($path)) {
                throw new RuntimeException("{$name} is set to {$path}, which is not a readable file.");
            }
            return (string) realpath($path);
        }
        $dir = getenv('PDF_OXIDE_LIB_DIR');
        if (is_string($dir) && $dir !== '') {
            $candidate = rtrim($dir, '/\\') . DIRECTORY_SEPARATOR . $libName;
            if (is_file($candidate) && is_readable($candidate)) {
                return (string) realpath($candidate);
            }
        }
        return null;
    }

    /**
     * Whether the package may not download the native library:
     * `PDF_OXIDE_SKIP_DOWNLOAD`, `1`/`true` to skip and `0`/`false` to
     * download. When it is unset, the former first-use-only switch
     * `PDF_OXIDE_AUTO_DOWNLOAD=0` (deprecated) skips. Any other value of
     * either is an error rather than a guess.
     *
     * @throws RuntimeException on a value that is not one of those
     */
    private static function downloadIsSkipped(): bool
    {
        $skip = self::switchValue('PDF_OXIDE_SKIP_DOWNLOAD', getenv('PDF_OXIDE_SKIP_DOWNLOAD'));
        $auto = self::switchValue('PDF_OXIDE_AUTO_DOWNLOAD', getenv('PDF_OXIDE_AUTO_DOWNLOAD'));
        if ($skip !== null) {
            if ($auto !== null && $auto === $skip) {
                self::warnOnce(
                    'PDF_OXIDE_AUTO_DOWNLOAD (deprecated) disagrees with PDF_OXIDE_SKIP_DOWNLOAD; '
                    . 'PDF_OXIDE_SKIP_DOWNLOAD wins. Unset PDF_OXIDE_AUTO_DOWNLOAD.'
                );
            }
            return $skip;
        }
        if ($auto !== null) {
            self::warnOnce('PDF_OXIDE_AUTO_DOWNLOAD is deprecated; set PDF_OXIDE_SKIP_DOWNLOAD=1 instead.');
            return !$auto;
        }
        return false;
    }

    /**
     * A boolean switch: true for `1`/`true`, false for `0`/`false`, null
     * when unset or empty.
     *
     * @param string|false $raw the variable's value, as getenv() returns it
     * @throws RuntimeException on any other value
     */
    private static function switchValue(string $name, string|false $raw): ?bool
    {
        if ($raw === false || trim($raw) === '') {
            return null;
        }
        $value = strtolower(trim($raw));
        if ($value === '1' || $value === 'true') {
            return true;
        }
        if ($value === '0' || $value === 'false') {
            return false;
        }
        throw new RuntimeException("{$name} is set to {$raw}; use 1 or true, or 0 or false.");
    }

    /**
     * Raise a deprecation notice once. The record of what was raised is kept
     * in memory only: in the CLI that is once per process; under php-fpm or
     * mod_php, where PHP clears static state after every request, it is once
     * per request, or once per server when APCu is enabled. Nothing is
     * written to disk.
     */
    private static function warnOnce(string $message): void
    {
        static $emitted = [];
        $key = 'pdf_oxide:notice:' . md5($message);
        if (isset($emitted[$key])) {
            return;
        }
        $emitted[$key] = true;
        if (function_exists('apcu_enabled') && apcu_enabled() && !apcu_add($key, true)) {
            return;
        }
        trigger_error($message, E_USER_DEPRECATED);
    }

    /**
     * Run the bundled installer in a child process.
     *
     * Its full output goes to STDERR; the returned summary is only its
     * `[pdf_oxide] error:` lines, for the exception. Both have credentials
     * removed from any URL (a mirror URL may carry a password or token).
     *
     * @return array{0:bool,1:string} whether it exited 0, and the summary
     */
    private static function attemptLazyDownload(): array
    {
        $script = dirname(__DIR__, 2) . '/scripts/download-native-lib.php';
        if (!is_file($script)) {
            return [false, 'the installer script is missing from the package'];
        }
        if (defined('STDERR')) {
            fwrite(STDERR, "[pdf_oxide] Fetching native library on first use (set PDF_OXIDE_SKIP_DOWNLOAD=1 to disable)...\n");
        }
        $cmd = escapeshellarg(PHP_BINARY) . ' ' . escapeshellarg($script) . ' 2>&1';
        $rc = 0;
        $out = [];
        exec($cmd, $out, $rc);
        $lines = array_map([self::class, 'scrubSecrets'], $out);
        if ($rc !== 0 && defined('STDERR')) {
            fwrite(STDERR, implode("\n", $lines) . "\n");
        }
        $errors = array_values(array_filter(
            $lines,
            static fn(string $line): bool => str_starts_with($line, '[pdf_oxide] error: '),
        ));
        $summary = $errors === []
            ? "the installer exited with status {$rc}"
            : implode("\n", $errors);
        return [$rc === 0, $summary];
    }

    /**
     * Remove the userinfo (`user:pass@`) and the query and fragment of every
     * URL in `$text`.
     */
    private static function scrubSecrets(string $text): string
    {
        $text = (string) preg_replace('~\b([a-z][a-z0-9+.-]*://)[^/\s@]*@~i', '$1', $text);
        return (string) preg_replace('~\b([a-z][a-z0-9+.-]*://[^\s?#]*)[?#]\S*~i', '$1', $text);
    }

    /**
     * Detect the current platform.
     *
     * @return string One of: 'linux', 'macos', 'windows'
     */
    private static function detectPlatform(): string
    {
        $os = php_uname('s');

        if (stripos($os, 'Linux') !== false) {
            return 'linux';
        }
        if (stripos($os, 'Darwin') !== false) {
            return 'macos';
        }
        if (stripos($os, 'Windows') !== false) {
            return 'windows';
        }

        throw new RuntimeException("Unsupported platform: {$os}");
    }

    /**
     * Platform key matching the layout used by
     * `scripts/download-native-lib.php` (e.g. `linux-x86_64`).
     * Falls back to the coarse platform name when the architecture is
     * unknown, which leaves the generic <package-root>/lib search path
     * as the next-best candidate.
     */
    private static function detectPlatformKey(string $platform): string
    {
        $arch = strtolower(php_uname('m'));
        $normArch = match (true) {
            $arch === 'x86_64' || $arch === 'amd64' => 'x86_64',
            $arch === 'aarch64' || $arch === 'arm64' => 'aarch64',
            default => $arch,
        };
        return match ($platform) {
            'linux' => 'linux-' . $normArch,
            'macos' => 'darwin-' . ($normArch === 'aarch64' ? 'arm64' : $normArch),
            'windows' => 'windows-x64',
            default => $platform,
        };
    }

    /**
     * Get the library filename for a platform.
     */
    private static function getLibraryName(string $platform): string
    {
        return match ($platform) {
            'linux' => 'libpdf_oxide.so',
            'macos' => 'libpdf_oxide.dylib',
            'windows' => 'pdf_oxide.dll',
            default => throw new RuntimeException("Unknown platform: {$platform}"),
        };
    }

    /**
     * Directories searched after the environment, in order: the package's
     * own copy, the build of a source checkout (`target/release` of the
     * monorepo, the parent of `php/`), then the system's library directories.
     *
     * @return list<string>
     */
    private static function searchOrder(string $platform): array
    {
        $paths = self::getSearchPaths($platform);
        $packageRoot = dirname(__DIR__, 2);
        $package = [$packageRoot . '/lib/' . self::detectPlatformKey($platform), $packageRoot . '/lib', $packageRoot . '/bin'];
        $system = array_values(array_filter($paths, static fn(string $p): bool => !in_array($p, $package, true)));
        return [...$package, dirname($packageRoot) . '/target/release', ...$system];
    }

    /**
     * Get library search paths for a platform.
     *
     * @return string[] Array of paths to search
     */
    private static function getSearchPaths(string $platform): array
    {
        $packageRoot = dirname(__DIR__, 2);
        $platformKey = self::detectPlatformKey($platform);
        $paths = [
            // Composer post-install staging:
            //   <package-root>/lib/<platform-key>/<libname>
            // (see scripts/download-native-lib.php).
            $packageRoot . '/lib/' . $platformKey,
            // Generic project-root fallbacks.
            $packageRoot . '/lib',
            $packageRoot . '/bin',
        ];

        // Platform-specific paths
        switch ($platform) {
            case 'linux':
                $paths = array_merge($paths, [
                    '/usr/lib',
                    '/usr/local/lib',
                    '/usr/lib/x86_64-linux-gnu',
                    '/usr/lib64',
                ]);
                // Add LD_LIBRARY_PATH
                if ($ldPath = getenv('LD_LIBRARY_PATH')) {
                    $paths = array_merge($paths, explode(':', $ldPath));
                }
                break;

            case 'macos':
                $paths = array_merge($paths, [
                    '/usr/local/lib',
                    '/opt/homebrew/lib',
                    '/usr/lib',
                ]);
                // Add DYLD_LIBRARY_PATH
                if ($dyldPath = getenv('DYLD_LIBRARY_PATH')) {
                    $paths = array_merge($paths, explode(':', $dyldPath));
                }
                break;

            case 'windows':
                $paths = array_merge($paths, [
                    'C:\\Program Files\\pdf_oxide',
                    'C:\\Program Files (x86)\\pdf_oxide',
                ]);
                // Add PATH
                if ($path = getenv('PATH')) {
                    $paths = array_merge($paths, explode(';', $path));
                }
                break;
        }

        return array_filter($paths, fn($p) => !empty($p));
    }

}
