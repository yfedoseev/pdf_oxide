<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Packaging;

use PHPUnit\Framework\TestCase;

/**
 * `composer require oxide/pdf-oxide` in someone else's project must leave
 * them with a native library, or fail saying why.
 *
 * Composer runs the `scripts` of the root package only, so a dependency's
 * `post-install-cmd` never fires for a consumer. These tests install the
 * package the way a consumer does — as a dependency of a throwaway project,
 * from a path repository holding what Packagist would serve, with Packagist
 * itself switched off — against a local `file://` release, then load the
 * library from the consumer's `vendor/`.
 */
final class ConsumerInstallTest extends TestCase
{
    private ReleaseFixture $release;
    private string $package;
    private string $consumer;
    private string $composer;

    protected function setUp(): void
    {
        $composer = trim((string) shell_exec('command -v composer'));
        if ($composer === '') {
            self::markTestSkipped('composer is not on PATH; the consumer-install tests need it');
        }
        $this->composer = $composer;
        $this->release = new ReleaseFixture();
        $this->package = self::copyPackage();
        $this->consumer = ReleaseFixture::makeTempDir('pdf_oxide_consumer_');
        file_put_contents($this->consumer . '/composer.json', json_encode([
            'name' => 'example/consumer',
            'type' => 'project',
            'minimum-stability' => 'dev',
            'require' => ['oxide/pdf-oxide' => '*@dev'],
            'repositories' => [
                ['type' => 'path', 'url' => $this->package, 'options' => ['symlink' => false]],
                ['packagist.org' => false],
            ],
            'config' => ['allow-plugins' => ['oxide/pdf-oxide' => true]],
        ], JSON_THROW_ON_ERROR | JSON_PRETTY_PRINT | JSON_UNESCAPED_SLASHES));
    }

    protected function tearDown(): void
    {
        if (isset($this->release)) {
            $this->release->remove();
            ReleaseFixture::removeTree($this->package);
            ReleaseFixture::removeTree($this->consumer);
        }
    }

    public function test_consumer_install_fetches_verifies_and_loads_the_native_library(): void
    {
        $library = self::builtLibrary();
        $this->release->addArchive($library);
        $this->release->addManifest();

        [$rc, $out] = $this->composerInstall();

        self::assertSame(0, $rc, $out);
        $installed = $this->vendorLibrary();
        self::assertFileExists($installed, "composer install left no native library in vendor/\n{$out}");
        self::assertSame(hash_file('sha256', $library), hash_file('sha256', $installed));

        [$rc, $out] = $this->firstUse(['PDF_OXIDE_SKIP_DOWNLOAD' => '1']);
        self::assertSame(0, $rc, $out);
        self::assertStringContainsString('loaded', $out);
    }

    public function test_consumer_install_fails_loudly_when_the_library_cannot_be_verified(): void
    {
        $this->release->addArchive(self::builtLibrary());
        // No manifest in the release.

        [$rc, $out] = $this->composerInstall();

        self::assertNotSame(0, $rc, "composer install succeeded without a verifiable library\n{$out}");
        self::assertStringContainsString('native-manifest.json', $out);
        self::assertFileDoesNotExist($this->vendorLibrary());
    }

    public function test_first_use_download_reports_why_it_failed(): void
    {
        $this->release->addArchive(self::builtLibrary());
        // No manifest: the first-use download must fail, and say so.

        [$rc, $out] = $this->composerInstall(['PDF_OXIDE_SKIP_DOWNLOAD' => '1']);
        self::assertSame(0, $rc, $out);
        self::assertFileDoesNotExist($this->vendorLibrary());

        [$rc, $out] = $this->firstUse([]);

        self::assertNotSame(0, $rc, $out);
        self::assertStringContainsString('native-manifest.json', $out);
        self::assertStringContainsString('download-native-lib.php', $out);
    }

    public function test_first_use_failure_does_not_reveal_mirror_credentials(): void
    {
        [$rc, $out] = $this->composerInstall(['PDF_OXIDE_SKIP_DOWNLOAD' => '1']);
        self::assertSame(0, $rc, $out);

        // Nothing listens on the discard port, so the download fails at once.
        [$rc, $out] = $this->firstUse([
            'PDF_OXIDE_NATIVE_BASE_URL' => 'https://mirroruser:s3cr3tpass@127.0.0.1:9/mirror?token=t0kenvalue',
        ]);

        self::assertNotSame(0, $rc, $out);
        self::assertStringContainsString('native-manifest.json', $out);
        foreach (['mirroruser', 's3cr3tpass', 't0kenvalue'] as $secret) {
            self::assertStringNotContainsString($secret, $out);
        }
    }

    /**
     * What Packagist serves for this package: the split of php/ that
     * scripts/split_php_package.sh makes (php/ at the root, plus the license
     * and notice files), minus local build and test state.
     */
    private static function copyPackage(): string
    {
        $repo = dirname(__DIR__, 3);
        $dest = ReleaseFixture::makeTempDir('pdf_oxide_pkg_');
        foreach (scandir($repo . '/php') ?: [] as $entry) {
            if (in_array($entry, ['.', '..', 'vendor', 'tests', 'lib', 'composer.lock'], true)) {
                continue;
            }
            self::copyTree($repo . '/php/' . $entry, $dest . '/' . $entry);
        }
        foreach (['LICENSE-MIT', 'LICENSE-APACHE', 'NOTICE'] as $file) {
            copy($repo . '/' . $file, $dest . '/' . $file);
        }
        return $dest;
    }

    private static function copyTree(string $from, string $to): void
    {
        if (is_file($from)) {
            copy($from, $to);
            return;
        }
        mkdir($to, 0o755, true);
        foreach (scandir($from) ?: [] as $entry) {
            if ($entry !== '.' && $entry !== '..') {
                self::copyTree($from . '/' . $entry, $to . '/' . $entry);
            }
        }
    }

    private static function builtLibrary(): string
    {
        $lib = defined('PDF_OXIDE_NATIVE_LIB') ? constant('PDF_OXIDE_NATIVE_LIB') : null;
        if (! is_string($lib) || ! is_file($lib)) {
            self::markTestSkipped(
                'no built cdylib: set PDF_OXIDE_LIB_PATH or build target/release/libpdf_oxide.*',
            );
        }
        return $lib;
    }

    private function vendorLibrary(): string
    {
        return $this->consumer . '/vendor/oxide/pdf-oxide/lib/'
            . $this->release->platformKey . '/' . $this->release->libName;
    }

    /**
     * @param array<string,string> $env
     * @return array{0:int,1:string}
     */
    private function composerInstall(array $env = []): array
    {
        return ReleaseFixture::exec(
            escapeshellarg($this->composer) . ' install --no-interaction --no-progress',
            $env + $this->releaseEnv() + [
                'PDF_OXIDE_SKIP_DOWNLOAD' => '',
                'COMPOSER_HOME' => $this->consumer . '/.composer-home',
                'COMPOSER_CACHE_DIR' => $this->consumer . '/.composer-cache',
                'COMPOSER_NO_INTERACTION' => '1',
            ],
            $this->consumer,
        );
    }

    /**
     * Load the library from the consumer project, through the public API.
     *
     * @param array<string,string> $env
     * @return array{0:int,1:string}
     */
    private function firstUse(array $env): array
    {
        $script = '<?php require "vendor/autoload.php";'
            . ' try { PdfOxide\Pdf::prefetchAvailable(); echo "loaded\n"; }'
            . ' catch (Throwable $e) { fwrite(STDERR, $e->getMessage() . "\n"); exit(1); }';
        file_put_contents($this->consumer . '/first_use.php', $script);
        return ReleaseFixture::exec(
            escapeshellarg(PHP_BINARY) . ' first_use.php',
            $env + $this->releaseEnv() + [
                'PDF_OXIDE_SKIP_DOWNLOAD' => '',
                'PDF_OXIDE_AUTO_DOWNLOAD' => '',
                'PDF_OXIDE_LIB_PATH' => '',
                'PDF_OXIDE_LIB_DIR' => '',
                'LD_LIBRARY_PATH' => '',
                'DYLD_LIBRARY_PATH' => '',
            ],
            $this->consumer,
        );
    }

    /** @return array<string,string> */
    private function releaseEnv(): array
    {
        return [
            'PDF_OXIDE_NATIVE_BASE_URL' => $this->release->baseUrl(),
            'PDF_OXIDE_NATIVE_VERSION' => $this->release->tag,
        ];
    }
}
