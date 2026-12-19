<?php
/**
 * 03 — Create a PDF (PHP)
 *
 * Builds a PDF from Markdown, writes it, and reads it back.
 *
 *   php main.php [out.pdf]
 */

declare(strict_types=1);

use PdfOxide\Pdf;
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

$out = $argv[1] ?? "created.pdf";
$markdown = "# Hello from pdf_oxide\n\nThis PDF was built from **Markdown**.\n";

$pdf = Pdf::fromMarkdown($markdown);
$pdf->saveTo($out);
$pdf->close();
echo "Created: {$out}\n";

$doc = PdfDocument::open($out);
echo "Pages: {$doc->pageCount()}\n";
echo "Text: " . trim($doc->extractText(0)) . "\n";
$doc->close();
