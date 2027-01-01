<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Packaging;

use PdfOxide\Pdf;
use RuntimeException;

/**
 * A local stand-in for a GitHub Release: a directory laid out as
 * `<base>/<tag>/<asset>` and reached through a `file://` base URL, so the
 * installer runs its real download, verify and extract steps without the
 * network.
 *
 * The archive and the checksum manifest are made the way the release
 * workflow makes them: the archive holds just the library at its root, and
 * the manifest is written by `scripts/generate_native_manifest.py`.
 */
final class ReleaseFixture
{
    public readonly string $root;
    public readonly string $tag;
    public readonly string $platformKey;
    public readonly string $libName;

    public function __construct()
    {
        $this->root = self::makeTempDir('pdf_oxide_release_');
        $this->tag = 'v' . Pdf::VERSION;
        [$this->platformKey, $this->libName] = self::platform();
        mkdir($this->releaseDir(), 0o755, true);
    }

    public function baseUrl(): string
    {
        return 'file://' . $this->root;
    }

    public function releaseDir(): string
    {
        return $this->root . '/' . $this->tag;
    }

    public function archiveName(): string
    {
        return sprintf('libpdf_oxide-%s-%s.tar.gz', $this->tag, $this->platformKey);
    }

    public function archivePath(): string
    {
        return $this->releaseDir() . '/' . $this->archiveName();
    }

    public function manifestPath(): string
    {
        return $this->releaseDir() . '/native-manifest.json';
    }

    /** Pack `$libraryFile` under the platform's library name. */
    public function addArchive(string $libraryFile): void
    {
        $stage = self::makeTempDir('pdf_oxide_stage_');
        copy($libraryFile, $stage . '/' . $this->libName);
        self::run(sprintf(
            'tar -czf %s -C %s %s',
            escapeshellarg($this->archivePath()),
            escapeshellarg($stage),
            escapeshellarg($this->libName),
        ));
        self::removeTree($stage);
    }

    /** Write the manifest with the release workflow's generator. */
    public function addManifest(): void
    {
        $generator = dirname(__DIR__, 3) . '/scripts/generate_native_manifest.py';
        if (! is_file($generator)) {
            throw new RuntimeException("manifest generator missing: {$generator}");
        }
        self::run(sprintf(
            'python3 %s --version %s --dir %s --platforms %s',
            escapeshellarg($generator),
            escapeshellarg($this->tag),
            escapeshellarg($this->releaseDir()),
            escapeshellarg($this->platformKey),
        ));
    }

    /** @param array<string,mixed> $manifest */
    public function writeManifest(array $manifest): void
    {
        file_put_contents(
            $this->manifestPath(),
            json_encode($manifest, JSON_THROW_ON_ERROR | JSON_PRETTY_PRINT),
        );
    }

    /** @return array<string,mixed> */
    public function readManifest(): array
    {
        $raw = file_get_contents($this->manifestPath());
        if ($raw === false) {
            throw new RuntimeException('cannot read manifest');
        }
        $data = json_decode($raw, true, 512, JSON_THROW_ON_ERROR);
        if (! is_array($data)) {
            throw new RuntimeException('manifest is not an object');
        }
        return $data;
    }

    public function remove(): void
    {
        self::removeTree($this->root);
    }

    /**
     * The platform key and library file name the installer uses here.
     *
     * @return array{0:string,1:string}
     */
    public static function platform(): array
    {
        $os = strtolower(php_uname('s'));
        $arch = strtolower(php_uname('m'));
        $arch = match ($arch) {
            'amd64', 'x86_64' => 'x86_64',
            'arm64', 'aarch64' => 'aarch64',
            default => $arch,
        };
        if (str_contains($os, 'linux')) {
            return ['linux-' . $arch, 'libpdf_oxide.so'];
        }
        if (str_contains($os, 'darwin')) {
            return ['darwin-' . ($arch === 'aarch64' ? 'arm64' : $arch), 'libpdf_oxide.dylib'];
        }
        return ['windows-x64', 'pdf_oxide.dll'];
    }

    public static function makeTempDir(string $prefix): string
    {
        $dir = sys_get_temp_dir() . '/' . $prefix . bin2hex(random_bytes(6));
        if (! mkdir($dir, 0o755, true)) {
            throw new RuntimeException("cannot create {$dir}");
        }
        return $dir;
    }

    public static function removeTree(string $path): void
    {
        if (is_link($path) || is_file($path)) {
            unlink($path);
            return;
        }
        if (! is_dir($path)) {
            return;
        }
        foreach (scandir($path) ?: [] as $entry) {
            if ($entry !== '.' && $entry !== '..') {
                self::removeTree($path . '/' . $entry);
            }
        }
        rmdir($path);
    }

    /**
     * Run a command; return [exit code, combined output].
     *
     * @param array<string,string> $env
     * @return array{0:int,1:string}
     */
    public static function exec(string $command, array $env = [], ?string $cwd = null): array
    {
        $proc = proc_open(
            $command . ' 2>&1',
            [0 => ['pipe', 'r'], 1 => ['pipe', 'w']],
            $pipes,
            $cwd,
            array_merge(getenv(), $env),
        );
        if (! is_resource($proc)) {
            throw new RuntimeException("cannot start: {$command}");
        }
        fclose($pipes[0]);
        $out = stream_get_contents($pipes[1]);
        fclose($pipes[1]);
        $rc = proc_close($proc);
        return [$rc, $out === false ? '' : $out];
    }

    private static function run(string $command): void
    {
        [$rc, $out] = self::exec($command);
        if ($rc !== 0) {
            throw new RuntimeException("command failed ({$rc}): {$command}\n{$out}");
        }
    }
}
