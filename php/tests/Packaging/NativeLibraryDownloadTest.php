<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Packaging;

use PHPUnit\Framework\TestCase;

/**
 * The installer that fetches the native library must authenticate what it
 * fetched before it puts it where the loader looks.
 *
 * Each test runs the shipped `scripts/download-native-lib.php` from a
 * throwaway package directory against a local release (see ReleaseFixture),
 * so the checks run on the real script with no network. The archive holds a
 * placeholder file: these tests are about what gets installed, not about
 * loading it (the consumer-install test loads a real library).
 */
final class NativeLibraryDownloadTest extends TestCase
{
    private ReleaseFixture $release;
    private string $package;
    private string $payload;

    protected function setUp(): void
    {
        $this->release = new ReleaseFixture();
        $this->package = ReleaseFixture::makeTempDir('pdf_oxide_pkg_');
        mkdir($this->package . '/scripts', 0o755, true);
        copy(
            dirname(__DIR__, 2) . '/scripts/download-native-lib.php',
            $this->package . '/scripts/download-native-lib.php',
        );
        $this->payload = $this->release->root . '/payload.bin';
        file_put_contents($this->payload, "placeholder library bytes\n" . random_bytes(64));
        $this->release->addArchive($this->payload);
    }

    protected function tearDown(): void
    {
        $this->release->remove();
        ReleaseFixture::removeTree($this->package);
    }

    public function test_verified_archive_installs_the_library(): void
    {
        $this->release->addManifest();

        [$rc, $out] = $this->install();

        self::assertSame(0, $rc, $out);
        self::assertFileExists($this->installedLibrary(), $out);
        self::assertSame(
            hash_file('sha256', $this->payload),
            hash_file('sha256', $this->installedLibrary()),
        );
    }

    public function test_install_fails_when_the_release_has_no_checksum_manifest(): void
    {
        [$rc, $out] = $this->install();

        self::assertNotSame(0, $rc, $out);
        self::assertStringContainsString('native-manifest.json', $out);
        self::assertNothingInstalled();
    }

    public function test_install_refuses_an_archive_whose_checksum_does_not_match(): void
    {
        $this->release->addManifest();
        $manifest = $this->release->readManifest();
        $manifest['platforms'][$this->release->platformKey]['sha256'] = str_repeat('0', 64);
        $this->release->writeManifest($manifest);

        [$rc, $out] = $this->install();

        self::assertNotSame(0, $rc, $out);
        self::assertStringContainsStringIgnoringCase('checksum mismatch', $out);
        self::assertNothingInstalled();
    }

    public function test_install_refuses_a_manifest_without_an_entry_for_this_platform(): void
    {
        $this->release->addManifest();
        $manifest = $this->release->readManifest();
        unset($manifest['platforms'][$this->release->platformKey]);
        $manifest['platforms']['some-other-platform'] = [
            'file' => 'libpdf_oxide-other.tar.gz',
            'sha256' => str_repeat('a', 64),
        ];
        $this->release->writeManifest($manifest);

        [$rc, $out] = $this->install();

        self::assertNotSame(0, $rc, $out);
        self::assertStringContainsString($this->release->platformKey, $out);
        self::assertNothingInstalled();
    }

    public function test_install_refuses_a_manifest_published_for_another_version(): void
    {
        $this->release->addManifest();
        $manifest = $this->release->readManifest();
        $manifest['version'] = 'v0.0.1';
        $this->release->writeManifest($manifest);

        [$rc, $out] = $this->install();

        self::assertNotSame(0, $rc, $out);
        self::assertStringContainsString('v0.0.1', $out);
        self::assertNothingInstalled();
    }

    public function test_install_refuses_a_checksum_that_is_not_a_sha256_digest(): void
    {
        $this->release->addManifest();
        $manifest = $this->release->readManifest();
        $manifest['platforms'][$this->release->platformKey]['sha256'] = '';
        $this->release->writeManifest($manifest);

        [$rc, $out] = $this->install();

        self::assertNotSame(0, $rc, $out);
        self::assertNothingInstalled();
    }

    public function test_installer_output_does_not_reveal_mirror_credentials(): void
    {
        [$rc, $out] = ReleaseFixture::exec(
            sprintf(
                '%s %s',
                escapeshellarg(PHP_BINARY),
                escapeshellarg($this->package . '/scripts/download-native-lib.php'),
            ),
            [
                'PDF_OXIDE_SKIP_DOWNLOAD' => '',
                'PDF_OXIDE_NATIVE_BASE_URL' => 'https://mirroruser:s3cr3tpass@127.0.0.1:9/mirror?token=t0kenvalue',
                'PDF_OXIDE_NATIVE_VERSION' => $this->release->tag,
            ],
        );

        self::assertNotSame(0, $rc, $out);
        self::assertStringContainsString('native-manifest.json', $out);
        foreach (['mirroruser', 's3cr3tpass', 't0kenvalue'] as $secret) {
            self::assertStringNotContainsString($secret, $out);
        }
        self::assertNothingInstalled();
    }

    /** @return array{0:int,1:string} */
    private function install(): array
    {
        return ReleaseFixture::exec(
            sprintf(
                '%s %s',
                escapeshellarg(PHP_BINARY),
                escapeshellarg($this->package . '/scripts/download-native-lib.php'),
            ),
            [
                'PDF_OXIDE_SKIP_DOWNLOAD' => '',
                'PDF_OXIDE_NATIVE_BASE_URL' => $this->release->baseUrl(),
                'PDF_OXIDE_NATIVE_VERSION' => $this->release->tag,
            ],
        );
    }

    private function installedLibrary(): string
    {
        return $this->package . '/lib/' . $this->release->platformKey . '/' . $this->release->libName;
    }

    private function assertNothingInstalled(): void
    {
        self::assertFileDoesNotExist($this->installedLibrary());
        $dir = dirname($this->installedLibrary());
        if (is_dir($dir)) {
            self::assertSame(['.', '..'], scandir($dir), 'installer left files behind');
        }
    }
}
