"""Binding READMEs follow the shared template.

python3 -m unittest scripts/test_check_binding_readmes.py
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_binding_readmes", HERE / "check_binding_readmes.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

OPS = {
    "bindings": {
        "lang": {
            "examples": [
                {"path": "lang/examples/basic.x", "ops": ["open", "extract-text"]},
                {"path": "examples/lang/02-convert", "ops": ["convert"]},
            ]
        }
    }
}

EXAMPLE = """// setup the CI needs
// readme-quickstart:begin
    doc = open("in.pdf")
    print(doc.text(0))
// readme-quickstart:end
"""

GOOD = """# pdf_oxide for Lang

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme).

## Install

```
lang add pdf_oxide@0.3.79
```

## Quick start

<!-- quickstart: lang/examples/basic.x -->
```lang
doc = open("in.pdf")
print(doc.text(0))
```

## API map

Names follow [the contract](../docs/BINDING_API_CONTRACT.md).

## Concurrency and async

A document may be read from several threads at once; every call blocks the
calling thread until the native call returns.

## Examples

<!-- examples:begin -->
- [`lang/examples/basic.x`](../lang/examples/basic.x) — open, extract-text
- [`examples/lang/02-convert`](../examples/lang/02-convert) — convert
<!-- examples:end -->

## Platform notes

Linux and macOS.
"""


class Readme(unittest.TestCase):
    def check(self, readme, example=EXAMPLE):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "lang/examples").mkdir(parents=True)
            (root / "lang/examples/basic.x").write_text(example)
            (root / "lang/README.md").write_text(readme)
            return gate.problems("lang", "lang/README.md", OPS, "0.3.79", root=root)

    def assert_fails(self, readme, words, example=EXAMPLE):
        errs = self.check(readme, example)
        self.assertTrue(any(words in e for e in errs), errs)

    def test_a_readme_following_the_template_passes(self):
        self.assertEqual(self.check(GOOD), [])

    def test_a_missing_section_fails(self):
        self.assert_fails(
            GOOD.replace("## Concurrency and async", "## Threads"), "no `## Concurrency"
        )

    def test_sections_out_of_order_fail(self):
        moved = GOOD.replace("## Install\n", "## Platform notes\n", 1).replace(
            "## Platform notes\n\nLinux", "## Install\n\nLinux"
        )
        self.assert_fails(moved, "out of the template's order")

    def test_a_header_without_the_main_readme_link_fails(self):
        self.assert_fails(
            GOOD.replace("https://github.com/yfedoseev/pdf_oxide#readme", "x"), "header"
        )

    def test_a_quick_start_that_drifts_from_its_example_fails(self):
        self.assert_fails(
            GOOD.replace("print(doc.text(0))", "print(doc.txt(0))", 1), "differs from"
        )

    def test_a_quick_start_without_a_source_fails(self):
        self.assert_fails(
            GOOD.replace("<!-- quickstart: lang/examples/basic.x -->\n", ""), "no code block"
        )

    def test_a_quick_start_from_a_file_ci_does_not_run_fails(self):
        self.assert_fails(
            GOOD.replace("quickstart: lang/examples/basic.x", "quickstart: lang/other.x"),
            "not one of",
        )

    def test_a_whole_file_is_the_quick_start_without_markers(self):
        whole = 'doc = open("in.pdf")\nprint(doc.text(0))\n'
        self.assertEqual(self.check(GOOD, example=whole), [])

    def test_an_api_map_without_the_contract_link_fails(self):
        self.assert_fails(
            GOOD.replace("../docs/BINDING_API_CONTRACT.md", "x"), "BINDING_API_CONTRACT"
        )

    def test_an_empty_concurrency_section_fails(self):
        cut = GOOD.split("## Concurrency and async\n")[1].split("## Examples")[0]
        self.assert_fails(GOOD.replace(cut, "\nTBD.\n\n"), "says nothing")

    def test_an_example_list_that_drifts_fails(self):
        self.assert_fails(
            GOOD.replace(" — convert\n", " — convert, render\n"), "example list differs"
        )

    def test_a_stale_version_pin_fails(self):
        self.assert_fails(GOOD.replace("pdf_oxide@0.3.79", "pdf_oxide@0.3.52"), "0.3.52")

    def test_another_tools_version_passes(self):
        self.assertEqual(
            self.check(GOOD.replace("Linux and macOS.", "Zig 0.15.1; jni-rs 0.22; Python 3.12.1.")),
            [],
        )

    def test_a_pin_newer_than_the_crate_fails(self):
        self.assert_fails(GOOD.replace("pdf_oxide@0.3.79", "pdf_oxide@0.3.80"), "0.3.80")

    def test_a_two_part_pin_fails(self):
        for pin in ("^0.3", "~> 0.3", "0.3"):
            self.assert_fails(GOOD.replace("pdf_oxide@0.3.79", f"pdf_oxide@{pin}"), "0.3")

    def test_a_pin_of_another_minor_in_the_install_snippet_fails(self):
        self.assert_fails(GOOD.replace("pdf_oxide@0.3.79", "pdf_oxide@0.4.0"), "0.4.0")

    def test_a_version_joined_to_a_file_name_is_checked(self):
        self.assert_fails(GOOD.replace("pdf_oxide@0.3.79", "pdfoxide_0.3.52.tar.gz"), "0.3.52")

    def test_a_speed_figure_fails(self):
        for claim in ("median 0.8 ms on a corpus", "5× faster than the leaders"):
            self.assert_fails(GOOD.replace("Linux and macOS.", claim), "speed")


class Tree(unittest.TestCase):
    def test_every_binding_readme_follows_the_template(self):
        self.assertTrue(gate.TEMPLATE.is_file(), f"{gate.TEMPLATE} is missing")
        ops = json.loads(gate.OPERATIONS.read_text())
        version = gate.canonical_version()
        errs = []
        for binding, rel in gate.READMES.items():
            errs += gate.problems(binding, rel, ops, version)
        self.assertEqual(errs, [])


if __name__ == "__main__":
    unittest.main()
