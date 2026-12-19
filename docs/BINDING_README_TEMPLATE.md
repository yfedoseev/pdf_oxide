# Binding README template

Every language binding's README (`<binding>/README.md`) follows this template,
derived from the main [README](../README.md). `scripts/check_binding_readmes.py`
checks it in CI; its docstring lists exactly what it checks. The main README
covers what all bindings share (what pdf_oxide is, why, performance, the
feature list, licence, citation); a binding README covers how this language
uses it, and links back instead of copying the rest.

The required `##` sections come in this order. A binding may add sections of
its own between them (an error model, a build-from-source walkthrough, a
facade's coverage) when its surface genuinely differs.

## Header

```markdown
# pdf_oxide for <Language>

<one sentence: what the package is and how it reaches the Rust core>

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF
toolkit with one Rust core and bindings for 20 languages. Supported platforms,
features and the licence are described there.
```

Badges, if any, go between the title and the sentence. The link to the main
README is required.

## `## Install`

The package-manager command or manifest line. A version in it is the release
version: `scripts/sync_version.py` rewrites install lines from `Cargo.toml`
on every release, and the check fails on any `0.Y.Z` older than `Cargo.toml`.
Prefer a line with no version (`pip install pdf_oxide`) where the package
manager allows it. How to get the native library, when the package does not
bundle it, belongs here too.

## `## Quick start`

One short program that opens a PDF and extracts text, marked with the example
file it comes from:

````markdown
<!-- quickstart: examples/<lang>/01-extract-text/main.<ext> -->
```<lang>
...the file's text...
```
````

The code block is the file's text exactly, or the part of it between a line
holding `readme-quickstart:begin` and one holding `readme-quickstart:end`
(dedented). The file must be one of the binding's examples in
`examples/operations.json`, which a CI step runs and checks the output of, so
the README cannot show code that does not run. Change the example, then copy
it into the README.

## `## API map`

A link to [`docs/BINDING_API_CONTRACT.md`](BINDING_API_CONTRACT.md), the
names every binding exposes, and the binding's own listing (generated docs,
type stubs, a header). Per-language notes only where the surface differs from
the contract: what is not bound, a facade over another binding, casing.

## `## Concurrency and async`

Per the contract's "Async and concurrency" section: whether a document may be
used from several threads (or processes, tasks, isolates) at once, whether a
call blocks, and the language's async story (an async API, or how to run
calls off the main thread).

## `## Examples`

The list is rendered from `examples/operations.json`; run
`scripts/check_binding_readmes.py --write` after changing that file:

```markdown
<!-- examples:begin -->
<!-- examples:end -->
```

## `## Platform notes`

Language-specific caveats only: native-library lookup (see
[`ENVIRONMENT_VARIABLES.md`](ENVIRONMENT_VARIABLES.md)), toolchain versions,
build and test commands for contributors, layout of the binding's directory.
