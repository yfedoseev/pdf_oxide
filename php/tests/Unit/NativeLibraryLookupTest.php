<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Tests\Unit;

use PdfOxide\FFI\NativeLibrary;
use PHPUnit\Framework\TestCase;
use ReflectionMethod;
use RuntimeException;

/**
 * The loader looks for the native library where every binding looks:
 * PDF_OXIDE_LIB_PATH (the file), then PDF_OXIDE_LIB_DIR (a directory
 * holding it), then the package and the system. Only the lookup runs here;
 * nothing is loaded, so no native library is needed.
 */
final class NativeLibraryLookupTest extends TestCase
{
    private const VARS = [
        'PDF_OXIDE_LIB_PATH',
        'PDF_OXIDE_LIB_DIR',
        'PDF_OXIDE_CDYLIB_PATH',
        'PDF_OXIDE_SKIP_DOWNLOAD',
        'PDF_OXIDE_AUTO_DOWNLOAD',
    ];

    /** @var array<string, string|false> */
    private array $saved = [];

    private string $dir;

    protected function setUp(): void
    {
        foreach (self::VARS as $name) {
            $this->saved[$name] = getenv($name);
            putenv($name);
        }
        // No test here may reach the first-use download.
        putenv('PDF_OXIDE_SKIP_DOWNLOAD=1');
        $this->dir = sys_get_temp_dir() . '/pdf_oxide_lookup_' . bin2hex(random_bytes(6));
        mkdir($this->dir);
    }

    protected function tearDown(): void
    {
        foreach ($this->saved as $name => $value) {
            putenv($value === false ? $name : "{$name}={$value}");
        }
        foreach (glob($this->dir . '/*') ?: [] as $file) {
            unlink($file);
        }
        rmdir($this->dir);
    }

    private static function find(): string
    {
        $m = new ReflectionMethod(NativeLibrary::class, 'findLibrary');
        return (string) $m->invoke(null);
    }

    private static function libName(): string
    {
        $platform = (new ReflectionMethod(NativeLibrary::class, 'detectPlatform'))->invoke(null);
        return (string) (new ReflectionMethod(NativeLibrary::class, 'getLibraryName'))->invoke(null, $platform);
    }

    private function touch(string $name): string
    {
        $path = $this->dir . '/' . $name;
        file_put_contents($path, '');
        return (string) realpath($path);
    }

    public function testTheLibraryPathVariableNamesTheFileLoaded(): void
    {
        $lib = $this->touch('custom-name.so');
        putenv("PDF_OXIDE_LIB_PATH={$lib}");
        $this->assertSame($lib, self::find());
    }

    public function testALibraryPathThatDoesNotExistFailsNamingIt(): void
    {
        putenv("PDF_OXIDE_LIB_PATH={$this->dir}/absent.so");
        $this->expectException(RuntimeException::class);
        $this->expectExceptionMessage('PDF_OXIDE_LIB_PATH');
        self::find();
    }

    public function testTheLibraryDirVariableNamesTheDirectoryLookedIn(): void
    {
        $lib = $this->touch(self::libName());
        putenv("PDF_OXIDE_LIB_DIR={$this->dir}");
        $this->assertSame($lib, self::find());
    }

    public function testTheLibraryPathWinsOverTheLibraryDir(): void
    {
        $this->touch(self::libName());
        $lib = $this->touch('chosen.so');
        putenv("PDF_OXIDE_LIB_DIR={$this->dir}");
        putenv("PDF_OXIDE_LIB_PATH={$lib}");
        $this->assertSame($lib, self::find());
    }

    public function testTheFormerPathNameStillWorksAndIsDeprecated(): void
    {
        $lib = $this->touch('old-name.so');
        putenv("PDF_OXIDE_CDYLIB_PATH={$lib}");
        $deprecations = [];
        set_error_handler(static function (int $no, string $msg) use (&$deprecations): bool {
            $deprecations[] = $msg;
            return true;
        }, E_USER_DEPRECATED);
        try {
            $this->assertSame($lib, self::find());
        } finally {
            restore_error_handler();
        }
        $this->assertCount(1, $deprecations);
        $this->assertStringContainsString('PDF_OXIDE_LIB_PATH', $deprecations[0]);
    }

    public function testSkipDownloadAlsoStopsTheFirstUseDownload(): void
    {
        putenv('PDF_OXIDE_AUTO_DOWNLOAD');
        putenv('PDF_OXIDE_SKIP_DOWNLOAD=1');
        putenv("PDF_OXIDE_LIB_DIR={$this->dir}");
        // The skip stays outside the try: PHPUnit's skip is itself a
        // RuntimeException, and the catch below would take it for the refusal.
        try {
            self::find();
        } catch (RuntimeException $e) {
            $this->assertStringContainsString('PDF_OXIDE_SKIP_DOWNLOAD=1', $e->getMessage());
            return;
        }
        $this->markTestSkipped('a native library is installed where the package looks');
    }

    public function testTheFormerDownloadSwitchStillWorksAndIsDeprecated(): void
    {
        putenv('PDF_OXIDE_SKIP_DOWNLOAD');
        putenv('PDF_OXIDE_AUTO_DOWNLOAD=0');
        putenv("PDF_OXIDE_LIB_DIR={$this->dir}");
        $deprecations = [];
        set_error_handler(static function (int $no, string $msg) use (&$deprecations): bool {
            $deprecations[] = $msg;
            return true;
        }, E_USER_DEPRECATED);
        $found = true;
        try {
            self::find();
        } catch (RuntimeException $e) {
            $found = false;
            $this->assertStringContainsString('PDF_OXIDE_SKIP_DOWNLOAD=1', $e->getMessage());
        } finally {
            restore_error_handler();
        }
        if ($found) {
            $this->markTestSkipped('a native library is installed where the package looks');
        }
        $this->assertCount(1, $deprecations);
        $this->assertStringContainsString('PDF_OXIDE_SKIP_DOWNLOAD', $deprecations[0]);
    }
    public function testALibraryOfAnotherVersionIsRefusedNamingBoth(): void
    {
        $m = new ReflectionMethod(NativeLibrary::class, 'versionMismatch');
        $msg = $m->invoke(null, '0.3.70', '/opt/dev/libpdf_oxide.so');
        $this->assertIsString($msg);
        $this->assertStringContainsString('0.3.70', $msg);
        $this->assertStringContainsString(\PdfOxide\Pdf::VERSION, $msg);
        $this->assertStringContainsString('/opt/dev/libpdf_oxide.so', $msg);
        $this->assertNull($m->invoke(null, \PdfOxide\Pdf::VERSION, '/opt/dev/libpdf_oxide.so'));
    }


    private static function skipped(): bool
    {
        return (bool) (new ReflectionMethod(NativeLibrary::class, 'downloadIsSkipped'))->invoke(null);
    }

    public function testSkipDownloadTakesTrueAndFalseAsWellAsOneAndZero(): void
    {
        putenv('PDF_OXIDE_AUTO_DOWNLOAD');
        foreach (['1' => true, 'true' => true, '0' => false, 'false' => false] as $value => $want) {
            putenv("PDF_OXIDE_SKIP_DOWNLOAD={$value}");
            $this->assertSame($want, self::skipped(), "PDF_OXIDE_SKIP_DOWNLOAD={$value}");
        }
    }

    public function testSkipDownloadTrueWithTheFormerSwitchAgreeingSkipsWithoutAConflict(): void
    {
        putenv('PDF_OXIDE_SKIP_DOWNLOAD=true');
        putenv('PDF_OXIDE_AUTO_DOWNLOAD=0');
        $this->assertTrue(self::skipped());
    }

    public function testAnUnknownSkipDownloadValueFailsNamingTheVariable(): void
    {
        putenv('PDF_OXIDE_SKIP_DOWNLOAD=yes please');
        $this->expectException(RuntimeException::class);
        $this->expectExceptionMessage('PDF_OXIDE_SKIP_DOWNLOAD');
        self::skipped();
    }

    public function testAnUnknownFormerSwitchValueFailsNamingTheVariable(): void
    {
        putenv('PDF_OXIDE_SKIP_DOWNLOAD');
        putenv('PDF_OXIDE_AUTO_DOWNLOAD=off');
        $this->expectException(RuntimeException::class);
        $this->expectExceptionMessage('PDF_OXIDE_AUTO_DOWNLOAD');
        self::skipped();
    }

    public function testTheInstallerReadsSkipDownloadTheSameWay(): void
    {
        $script = dirname(__DIR__, 2) . '/scripts/download-native-lib.php';
        foreach (['true' => 0, 'maybe' => 1] as $value => $wantRc) {
            // The variable is handed to the child as its environment, not as
            // a `VAR=value cmd` prefix, which only a POSIX shell reads.
            $env = getenv();
            $env['PDF_OXIDE_SKIP_DOWNLOAD'] = $value;
            // stderr to a file, not a second pipe: reading one pipe to its end
            // while the other fills would block the child.
            $errFile = tempnam(sys_get_temp_dir(), 'pdfoxide-install-');
            $this->assertIsString($errFile);
            $proc = proc_open([PHP_BINARY, $script], [1 => ['pipe', 'w'], 2 => ['file', $errFile, 'w']], $pipes, null, $env);
            $this->assertIsResource($proc);
            $out = stream_get_contents($pipes[1]);
            fclose($pipes[1]);
            $rc = proc_close($proc);
            $out .= (string) file_get_contents($errFile);
            unlink($errFile);
            $this->assertSame($wantRc, $rc, "PDF_OXIDE_SKIP_DOWNLOAD={$value}: {$out}");
            $this->assertStringContainsString('PDF_OXIDE_SKIP_DOWNLOAD', (string) $out);
        }
    }


    /** @return list<string> the deprecation notices `$fn` raises */
    private static function notices(callable $fn): array
    {
        $notices = [];
        set_error_handler(static function (int $no, string $msg) use (&$notices): bool {
            $notices[] = $msg;
            return true;
        }, E_USER_DEPRECATED);
        try {
            $fn();
        } finally {
            restore_error_handler();
        }
        return $notices;
    }

    public function testTheNewPathNameWinsAndADifferentFormerValueIsNamed(): void
    {
        $new = $this->touch('new.so');
        $old = $this->touch('old.so');
        putenv("PDF_OXIDE_LIB_PATH={$new}");
        putenv("PDF_OXIDE_CDYLIB_PATH={$old}");
        $found = null;
        $notices = self::notices(static function () use (&$found): void {
            $found = self::find();
        });
        $this->assertSame($new, $found);
        $this->assertCount(1, $notices);
        $this->assertStringContainsString('PDF_OXIDE_CDYLIB_PATH', $notices[0]);
        $this->assertStringContainsString('PDF_OXIDE_LIB_PATH', $notices[0]);
    }

    public function testADeprecationIsRaisedOnceAndLeavesNoFileBehind(): void
    {
        $before = glob(sys_get_temp_dir() . '/pdf_oxide-*') ?: [];
        $warn = new ReflectionMethod(NativeLibrary::class, 'warnOnce');
        $message = 'a notice only this test raises ' . bin2hex(random_bytes(4));
        $notices = self::notices(static function () use ($warn, $message): void {
            $warn->invoke(null, $message);
            $warn->invoke(null, $message);
        });
        $this->assertSame([$message], $notices);
        $this->assertSame($before, glob(sys_get_temp_dir() . '/pdf_oxide-*') ?: []);
    }


    public function testThePackageAndTheCheckoutAreSearchedBeforeTheSystem(): void
    {
        $platform = (new ReflectionMethod(NativeLibrary::class, 'detectPlatform'))->invoke(null);
        /** @var list<string> $dirs */
        $dirs = (new ReflectionMethod(NativeLibrary::class, 'searchOrder'))->invoke(null, $platform);
        $packageRoot = dirname(__DIR__, 2);
        $checkout = array_search(dirname($packageRoot) . '/target/release', $dirs, true);
        $this->assertIsInt($checkout);
        // Every directory of the package comes before the checkout's build,
        // and every other one — the system's, which differ by platform
        // (Windows takes them from PATH) — comes after it.
        foreach ($dirs as $i => $dir) {
            if (str_starts_with($dir, $packageRoot . '/')) {
                $this->assertLessThan($checkout, $i, $dir);
            } elseif ($i !== $checkout) {
                $this->assertGreaterThan($checkout, $i, $dir);
            }
        }
        $this->assertGreaterThan($checkout + 1, count($dirs), 'the system directories are searched too');
    }

}
