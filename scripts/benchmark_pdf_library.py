#!/usr/bin/env python3
"""
Benchmark our PDF library on 356 PDFs to measure real quality.

Measures:
- Success rate
- Processing time per PDF
- Output size
- Errors and failure modes
- Quality assessment (where possible)
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TypedDict


# What one timed call does and how it runs: stated beside every figure, so a
# number is read for the work and process model it measures.
WORK = "to_markdown_all, one call per document (open excluded)"
PROCESS_MODEL = "in-process, sequential, no warm-up"


def nearest_rank(sorted_times, q):
    """The q-quantile of `sorted_times` by nearest rank: the smallest value
    with at least q of the values at or below it (index ceil(q*n) - 1).

    >>> nearest_rank([1, 2, 3, 4], 0.5)
    2
    >>> nearest_rank(list(range(1, 101)), 0.99)
    99
    """
    n = len(sorted_times)
    return sorted_times[min(n - 1, max(0, math.ceil(q * n) - 1))]


def percentile_lines(results):
    """The work, process model and percentile lines (none without times).

    >>> percentile_lines({"time_percentiles": {}})
    []
    """
    lines = []
    tp = results.get("time_percentiles") or {}
    if tp:
        lines.append(f"Work: {WORK}")
        lines.append(f"Process model: {PROCESS_MODEL}")
        lines.append(
            "Time per document (nearest rank): "
            f"mean {results['avg_time'] * 1000:.1f}ms, "
            + ", ".join(
                f"{k} {tp[k] * 1000:.1f}ms" for k in ("p50", "p90", "p95", "p99", "min", "max")
            )
        )
    return lines


def slowest_lines(results):
    """The slowest documents with the work each did.

    >>> slowest_lines({"per_pdf_stats": []})
    []
    """
    lines = []
    # The tail decides a batch consumer's timeout, so the slowest documents
    # are listed with the work they did: a regression there is invisible in
    # the mean and the median.
    slowest = sorted(
        (st for st in results["per_pdf_stats"] if st.get("success")),
        key=lambda st: st["time"],
        reverse=True,
    )[: results.get("slowest_n", 10)]
    if slowest:
        lines.append(f"Slowest {len(slowest)}:")
        lines.append(f"  {'time':>9}  {'pages':>5}  {'ms/page':>8}  document")
        for st in slowest:
            pages = st.get("page_count") or 0
            per_page = st["time"] * 1000 / pages if pages else float("nan")
            lines.append(f"  {st['time'] * 1000:7.1f}ms  {pages:5d}  {per_page:8.2f}  {st['path']}")
    return lines


def benchmark_pdf_oxide(pdf_files, output_dir):
    """Benchmark our Rust PDF library."""
    import pdf_oxide

    class BenchmarkResult(TypedDict, total=False):
        library: str
        version: str
        timestamp: str
        total_pdfs: int
        successful: int
        failed: int
        total_time: float
        total_output_size: int
        total_chars: int
        total_pages: int
        errors: list[str]
        times: list[float]
        per_pdf_stats: list[dict]
        avg_time: float
        avg_time_per_page: float
        avg_output_size: float
        avg_chars: float
        success_rate: float
        time_percentiles: dict[str, float]

    results: BenchmarkResult = {
        "library": "pdf_oxide",
        "version": getattr(pdf_oxide, "__version__", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "total_pdfs": len(pdf_files),
        "successful": 0,
        "failed": 0,
        "total_time": 0.0,
        "total_output_size": 0,
        "total_chars": 0,
        "total_pages": 0,
        "errors": [],
        "times": [],
        "per_pdf_stats": [],
    }

    print(f"\n{'=' * 70}")
    print(f"Benchmarking pdf_oxide on {len(pdf_files)} PDFs")
    print(f"{'=' * 70}\n")

    for i, pdf_path in enumerate(pdf_files, 1):
        pdf_stat = {
            "filename": pdf_path.name,
            "category": pdf_path.parent.name,
            "path": str(pdf_path),
            "success": False,
            "time": 0.0,
            "output_size": 0,
            "page_count": 0,
            "char_count": 0,
            "error": None,
        }

        try:
            # Open PDF and get page count
            doc = pdf_oxide.PdfDocument(str(pdf_path))
            page_count = doc.page_count()
            pdf_stat["page_count"] = page_count

            # Extract text with timing
            start_time = time.perf_counter()
            markdown = doc.to_markdown_all(
                detect_headings=False
            )  # Disable heading detection for consistency
            elapsed = time.perf_counter() - start_time

            output_size = len(markdown)
            char_count = len(markdown.strip())

            pdf_stat["success"] = True
            pdf_stat["time"] = elapsed
            pdf_stat["output_size"] = output_size
            pdf_stat["char_count"] = char_count

            results["successful"] += 1
            results["total_time"] += elapsed
            results["total_output_size"] += output_size
            results["total_chars"] += char_count
            results["total_pages"] += page_count
            results["times"].append(elapsed)

            # Save output
            output_file = output_dir / f"{pdf_path.stem}.md"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                f.write(f"# {pdf_path.name}\n\n")
                f.write(f"**Category**: {pdf_path.parent.name}\n")
                f.write(f"**Pages**: {page_count}\n")
                f.write(f"**Processing Time**: {elapsed:.3f}s\n")
                f.write(f"**Characters**: {char_count:,}\n\n")
                f.write("---\n\n")
                f.write(markdown)

            # Progress indicator
            progress = (i / len(pdf_files)) * 100
            time_per_pdf = elapsed * 1000  # ms
            print(
                f"[{i:3d}/{len(pdf_files)}] ({progress:5.1f}%) ✓ {pdf_path.parent.name:20s}/{pdf_path.name:40s} | {page_count:3d}p | {time_per_pdf:6.1f}ms | {char_count:7,}c"
            )

        except Exception as e:
            pdf_stat["success"] = False
            pdf_stat["error"] = str(e)

            results["failed"] += 1
            error_msg = f"{pdf_path}: {e!s}"
            results["errors"].append(error_msg)

            print(
                f"[{i:3d}/{len(pdf_files)}] ({(i / len(pdf_files)) * 100:5.1f}%) ✗ {pdf_path.parent.name:20s}/{pdf_path.name:40s} | ERROR: {str(e)[:60]}"
            )

        results["per_pdf_stats"].append(pdf_stat)

    # Calculate statistics
    if results["successful"] > 0:
        results["avg_time"] = results["total_time"] / results["successful"]
        results["avg_time_per_page"] = (
            results["total_time"] / results["total_pages"] if results["total_pages"] > 0 else 0
        )
        results["avg_output_size"] = results["total_output_size"] / results["successful"]
        results["avg_chars"] = results["total_chars"] / results["successful"]
        results["success_rate"] = (results["successful"] / results["total_pdfs"]) * 100

        # Time percentiles
        sorted_times = sorted(results["times"])
        results["time_percentiles"] = {
            "p50": nearest_rank(sorted_times, 0.50),
            "p90": nearest_rank(sorted_times, 0.90),
            "p95": nearest_rank(sorted_times, 0.95),
            "p99": nearest_rank(sorted_times, 0.99),
            "min": sorted_times[0],
            "max": sorted_times[-1],
        }
    else:
        results["avg_time"] = 0
        results["avg_time_per_page"] = 0
        results["avg_output_size"] = 0
        results["avg_chars"] = 0
        results["success_rate"] = 0
        results["time_percentiles"] = {}

    return results


def print_summary(results):
    """Print benchmark summary."""
    print(f"\n{'=' * 70}")
    print("Benchmark Results Summary")
    print(f"{'=' * 70}\n")

    print(f"Library: {results['library']}")
    print(f"Version: {results['version']}")
    print(f"Timestamp: {results['timestamp']}")
    print()

    print("📊 Success Rate:")
    print(
        f"  Successful: {results['successful']}/{results['total_pdfs']} ({results['success_rate']:.1f}%)"
    )
    print(
        f"  Failed: {results['failed']}/{results['total_pdfs']} ({100 - results['success_rate']:.1f}%)"
    )
    print()

    print("⏱️  Performance:")
    print(f"  Total time: {results['total_time']:.2f}s")
    print(f"  Avg time/PDF: {results['avg_time'] * 1000:.1f}ms")
    print(f"  Avg time/page: {results['avg_time_per_page'] * 1000:.1f}ms")

    for line in percentile_lines(results):
        print(f"  {line}")
    print()

    print("📄 Output:")
    print(f"  Total pages: {results['total_pages']:,}")
    print(f"  Total output: {results['total_output_size']:,} bytes")
    print(f"  Total chars: {results['total_chars']:,}")
    print(f"  Avg output/PDF: {results['avg_output_size']:,.0f} bytes")
    print(f"  Avg chars/PDF: {results['avg_chars']:,.0f}")
    print()

    for line in slowest_lines(results):
        print(line)
    print()

    if results["errors"]:
        print(f"❌ Errors ({len(results['errors'])}):")
        for error in results["errors"][:10]:  # Show first 10
            print(f"  - {error}")
        if len(results["errors"]) > 10:
            print(f"  ... and {len(results['errors']) - 10} more")
        print()

    print(f"{'=' * 70}\n")


def analyze_failures(results):
    """Analyze failure patterns."""
    print(f"\n{'=' * 70}")
    print("Failure Analysis")
    print(f"{'=' * 70}\n")

    if results["failed"] == 0:
        print("✅ No failures!")
        return

    # Group errors by category
    error_categories = {}
    for stat in results["per_pdf_stats"]:
        if not stat["success"] and stat["error"]:
            category = stat["category"]
            if category not in error_categories:
                error_categories[category] = []
            error_categories[category].append({"file": stat["filename"], "error": stat["error"]})

    print("Failures by category:")
    for category, errors in sorted(error_categories.items()):
        print(f"  {category}: {len(errors)} failures")
        for err in errors[:3]:  # Show first 3
            print(f"    - {err['file']}: {err['error'][:80]}")
        if len(errors) > 3:
            print(f"    ... and {len(errors) - 3} more")
    print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark pdf_oxide on PDF corpus")
    parser.add_argument(
        "--pdfs",
        default="test_datasets/pdfs",
        help="Directory containing PDFs to test (default: test_datasets/pdfs)",
    )
    parser.add_argument(
        "--output",
        default="benchmark_results",
        help="Output directory for results (default: benchmark_results)",
    )
    parser.add_argument("--limit", type=int, help="Limit number of PDFs to test (default: all)")
    parser.add_argument("--save-json", action="store_true", help="Save detailed JSON results")
    parser.add_argument(
        "--slowest",
        type=int,
        default=10,
        help="How many of the slowest documents the summary lists (default: 10)",
    )

    args = parser.parse_args()

    # Check if library is available
    try:
        import pdf_oxide  # noqa: F401

        print("✓ pdf_oxide available")
    except ImportError:
        print("✗ pdf_oxide NOT installed")
        print("\nPlease install with: maturin develop --release")
        sys.exit(1)

    # Find all PDFs
    pdf_dir = Path(args.pdfs)
    if not pdf_dir.exists():
        print(f"Error: PDF directory not found: {pdf_dir}")
        sys.exit(1)

    pdf_files = sorted(pdf_dir.rglob("*.pdf"))
    if not pdf_files:
        print(f"Error: No PDFs found in {pdf_dir}")
        sys.exit(1)

    if args.limit:
        pdf_files = pdf_files[: args.limit]
        print(f"Limiting to first {args.limit} PDFs")

    print(f"Found {len(pdf_files)} PDFs to test")

    # Create output directory
    output_dir = Path(args.output) / "pdf_oxide"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run benchmark
    results = benchmark_pdf_oxide(pdf_files, output_dir)
    results["slowest_n"] = args.slowest

    # Print summary
    print_summary(results)

    # Analyze failures
    analyze_failures(results)

    # Save JSON results
    if args.save_json:
        json_file = Path(args.output) / "pdf_oxide_benchmark.json"
        with open(json_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"✓ Detailed results saved to: {json_file}")

    # Save summary
    summary_file = Path(args.output) / "pdf_oxide_summary.txt"
    with open(summary_file, "w") as f:
        f.write("PDF Library Benchmark Results\n")
        f.write(f"{'=' * 70}\n\n")
        f.write(f"Timestamp: {results['timestamp']}\n")
        f.write(f"Version: {results['version']}\n\n")
        f.write(
            f"Success: {results['successful']}/{results['total_pdfs']} ({results['success_rate']:.1f}%)\n"
        )
        f.write(f"Failed: {results['failed']}\n")
        f.write(f"Total time: {results['total_time']:.2f}s\n")
        f.write(f"Avg time/PDF: {results['avg_time'] * 1000:.1f}ms\n")
        f.write(f"Avg time/page: {results['avg_time_per_page'] * 1000:.1f}ms\n")
        f.write(f"Total pages: {results['total_pages']:,}\n")
        f.write(f"Total output: {results['total_chars']:,} chars\n")
        f.write("\n")
        for line in percentile_lines(results) + slowest_lines(results):
            f.write(line + "\n")
    print(f"✓ Summary saved to: {summary_file}\n")


if __name__ == "__main__":
    main()
