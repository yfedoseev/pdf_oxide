<?php
/**
 * 02 — Convert formats (PHP)
 *
 * Converts the first page of a PDF to Markdown, HTML and plain text.
 *
 *   php main.php ../../../tests/fixtures/simple.pdf
 */

declare(strict_types=1);

use PdfOxide\PdfDocument;

// Locate the Composer autoloader (repo-root vendor/ or php/vendor/).
$autoloads = [
    __DIR__ . '/../../../vendor/autoload.php',
    __DIR__ . '/../../../php/vendor/autoload.php',
];
$loaded = false;
foreach ($autoloads as $a) {
    if (is_file($a)) {
        require $a;
        $loaded = true;
        break;
    }
}
if (!$loaded) {
    fwrite(STDERR, "Composer autoloader not found; run `composer install`.\n");
    exit(1);
}

$path = $argv[1] ?? null;
if ($path === null) {
    fwrite(STDERR, "usage: php main.php <pdf>\n");
    exit(1);
}

$doc = PdfDocument::open($path);
echo "Pages: {$doc->pageCount()}\n";
echo "--- Markdown (page 1) ---\n" . $doc->toMarkdown(0) . "\n";
echo "--- HTML (page 1) ---\n" . $doc->toHtml(0) . "\n";
echo "--- Plain text (page 1) ---\n" . $doc->toPlainTextWithOptions(0, []) . "\n";
$doc->close();
