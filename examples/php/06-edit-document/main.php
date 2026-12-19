<?php
/**
 * 06 — Edit a document (PHP)
 *
 * Prints the document information, sets the producer, redacts a region of the first page (the content under it is removed, not covered), and saves the result.
 *
 *   php main.php ../../../tests/fixtures/simple.pdf edited.pdf
 */

declare(strict_types=1);

use PdfOxide\DocumentEditor;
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

$input = $argv[1] ?? null;
$output = $argv[2] ?? null;
if ($input === null || $output === null) {
    fwrite(STDERR, "usage: php main.php <in.pdf> <out.pdf>\n");
    exit(1);
}

$doc = PdfDocument::open($input);
$info = $doc->documentInfo();
echo "Title:    " . ($info->title ?? "(none)") . "\n";
echo "Author:   " . ($info->author ?? "(none)") . "\n";
echo "Producer: " . ($info->producer ?? "(none)") . "\n";
$doc->close();

$editor = DocumentEditor::open($input);
$editor->setProducer("pdf_oxide example");
// The region covers the first line of the sample document (x 90-240, y 690-730).
$editor->addRedaction(0, 90.0, 690.0, 240.0, 730.0);
$removed = $editor->applyRedactionsDestructive(false);
echo "Glyphs removed: {$removed}\n";
$editor->saveTo($output);
$editor->close();

$edited = PdfDocument::open($output);
echo "Saved {$output} ({$edited->pageCount()} pages)\n";
$edited->close();
