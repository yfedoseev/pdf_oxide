<?php

/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide\Composer;

use Composer\Composer;
use Composer\EventDispatcher\EventSubscriberInterface;
use Composer\IO\IOInterface;
use Composer\Plugin\PluginInterface;
use Composer\Script\ScriptEvents;
use RuntimeException;

/**
 * Installs the native `libpdf_oxide` library when a project installs or
 * updates this package.
 *
 * Composer runs the `scripts` section of the root package only, so a
 * `post-install-cmd` declared by this package never runs in a consumer's
 * project. A plugin's event subscribers do run there (once the consumer allows
 * the plugin under `config.allow-plugins`, which Composer asks for on first
 * install). After every `composer install` / `composer update` this runs
 * `scripts/download-native-lib.php` from the installed package, which
 * downloads the library for this package's version, checks it against the
 * release's checksum manifest and puts it in the package's `lib/<platform>/`.
 *
 * If the installer fails the Composer command fails with it: a project is
 * never left looking installed with a library that is missing or unverified.
 * `PDF_OXIDE_SKIP_DOWNLOAD=1` opts out (the installer then does nothing), for
 * hosts that provide the library themselves.
 */
final class NativeLibraryPlugin implements PluginInterface, EventSubscriberInterface
{
    private const PACKAGE_NAME = 'oxide/pdf-oxide';
    /**
     * The installer, relative to the installed package's root: `scripts/` in
     * the package published from the split of `php/`, `php/scripts/` in the
     * package published from the monorepo's root `composer.json`.
     */
    private const INSTALLERS = ['scripts/download-native-lib.php', 'php/scripts/download-native-lib.php'];

    private ?Composer $composer = null;
    private ?IOInterface $io = null;

    public function activate(Composer $composer, IOInterface $io): void
    {
        $this->composer = $composer;
        $this->io = $io;
    }

    public function deactivate(Composer $composer, IOInterface $io): void {}

    public function uninstall(Composer $composer, IOInterface $io): void {}

    /** @return array<string,string> */
    public static function getSubscribedEvents(): array
    {
        return [
            ScriptEvents::POST_INSTALL_CMD => 'installNativeLibrary',
            ScriptEvents::POST_UPDATE_CMD => 'installNativeLibrary',
        ];
    }

    public function installNativeLibrary(): void
    {
        if ($this->composer === null || $this->io === null) {
            return;
        }
        $package = $this->composer->getRepositoryManager()
            ->getLocalRepository()
            ->findPackage(self::PACKAGE_NAME, '*');
        if ($package === null) {
            // Being removed in this run.
            return;
        }
        $root = $this->composer->getInstallationManager()->getInstallPath($package);
        if ($root === null || $root === '') {
            throw new RuntimeException(self::PACKAGE_NAME . ': cannot locate the installed package');
        }
        $root = rtrim($root, '/\\');
        $installer = null;
        foreach (self::INSTALLERS as $candidate) {
            if (is_file($root . '/' . $candidate)) {
                $installer = $root . '/' . $candidate;
                break;
            }
        }
        if ($installer === null) {
            throw new RuntimeException(
                self::PACKAGE_NAME . ": native-library installer missing under {$root} (looked for "
                . implode(' and ', self::INSTALLERS) . ')',
            );
        }

        $this->io->write('<info>' . self::PACKAGE_NAME . ': installing the native library</info>');
        $rc = 0;
        passthru(escapeshellarg(PHP_BINARY) . ' ' . escapeshellarg($installer), $rc);
        if ($rc !== 0) {
            throw new RuntimeException(
                self::PACKAGE_NAME . ': the native library could not be installed or verified (see the'
                . ' messages above). Fix the cause and run `composer install` again, or install the'
                . ' library yourself and set PDF_OXIDE_SKIP_DOWNLOAD=1.',
            );
        }
    }
}
