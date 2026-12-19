<?php
/**
 * 04 — Search text (PHP)
 *
 * Finds every occurrence of a term and prints where each one is.
 *
 *   php main.php ../../../tests/fixtures/simple.pdf PDF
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
$term = $argv[2] ?? null;
if ($path === null || $term === null) {
    fwrite(STDERR, "usage: php main.php <pdf> <term>\n");
    exit(1);
}

$doc = PdfDocument::open($path);
$matches = $doc->search($term);
echo "Matches for \"{$term}\": " . count($matches) . "\n";
foreach ($matches as $m) {
    $b = $m["bbox"];
    printf("  page %d: \"%s\" at (%.1f, %.1f) %.1f x %.1f\n", $m["page"] + 1, $m["text"], $b["x"], $b["y"], $b["width"], $b["height"]);
}
$doc->close();
