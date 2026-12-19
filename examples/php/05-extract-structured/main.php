<?php
/**
 * 05 — Extract structured content (PHP)
 *
 * Prints the first words of each page with their positions and fonts.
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
$pages = $doc->pageCount();
echo "Pages: {$pages}\n";
for ($i = 0; $i < $pages; $i++) {
    $words = $doc->words($i);
    echo "--- Page " . ($i + 1) . ": " . count($words) . " words ---\n";
    foreach (array_slice($words, 0, 5) as $w) {
        printf("  \"%s\" at (%.1f, %.1f) %.1f x %.1f, %s %.1f pt\n", $w->text, $w->x, $w->y, $w->width, $w->height, $w->fontName, $w->fontSize);
    }
}
$doc->close();
