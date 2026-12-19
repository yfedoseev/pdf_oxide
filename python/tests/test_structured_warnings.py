"""Structured diagnostics as typed records.

Python is the one binding with no parse step: ``structured_warnings()`` already
returns ``list[dict]``, and a ``dict`` is native. What was missing was the
*shape* — nothing told a type checker or an editor what keys an entry has, and
the package ships ``py.typed``, so tooling was trusting an annotation that did
not exist.

The release-safety property is the same as everywhere else: the Rust
``WarningCategory`` is ``#[non_exhaustive]`` and gains variants in minor
releases. ``PdfWarning.category`` is therefore annotated ``str``, not a
``Literal`` union, and ``WarningCategory`` is a class of ``str`` constants and
not an ``enum.Enum``. Both choices are load-bearing, and both are pinned below
— an ``Enum`` would raise on an unknown token at construction, which is exactly
the minor-release crash this issue exists to prevent.

Loaded by file path rather than ``from pdf_oxide.warnings import ...``: the
package ``__init__`` imports the compiled extension, which is not present in a
source checkout, and this module deliberately has no native dependency.
"""

from __future__ import annotations

import enum
import importlib.util
import sys
import typing
from pathlib import Path

import pytest


_MODULE_PATH = Path(__file__).resolve().parents[1] / "pdf_oxide" / "warnings.py"


def _load():
    spec = importlib.util.spec_from_file_location("pdf_oxide_warnings", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec: the module uses `from __future__ import
    # annotations`, so every annotation is a string, and `get_type_hints`
    # resolves them against `sys.modules[cls.__module__].__dict__`. Without
    # this the lookup raises NameError on `Optional` rather than returning the
    # hints the tests below assert on.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


warnings_module = _load()
PdfWarning = warnings_module.PdfWarning
WarningCategory = warnings_module.WarningCategory


def test_pdf_warning_declares_the_wire_shape() -> None:
    """The TypedDict keys are exactly what ``structured_warnings()`` emits.

    The producer is ``src/python.rs``'s ``structured_warnings``, which sets
    ``category``, ``page``, ``message`` and ``spec_section`` on each entry. If
    that gains a key, this test is where the stub falls out of date.
    """
    assert sorted(PdfWarning.__annotations__) == [
        "category",
        "message",
        "page",
        "spec_section",
    ]


def test_unknown_warning_category_is_representable() -> None:
    """The one that matters: a token from a future release is an ordinary value.

    Nothing here should be able to reject it — not construction, not lookup.
    """
    entry: PdfWarning = {
        "category": "a_category_from_a_future_release",
        "page": 3,
        "message": "something new happened",
        "spec_section": "9.9.9",
    }
    assert entry["category"] == "a_category_from_a_future_release"
    assert entry["page"] == 3


def test_category_is_not_a_closed_enum() -> None:
    """``WarningCategory`` must not be an ``Enum``.

    ``WarningCategory("a_new_token")`` on an ``Enum`` raises ``ValueError``.
    That is the minor-release crash this issue is about, so the type itself is
    pinned rather than only the annotation.
    """
    assert not isinstance(WarningCategory, enum.EnumMeta)
    assert not (isinstance(WarningCategory, type) and issubclass(WarningCategory, enum.Enum))


def test_category_annotation_is_open() -> None:
    """``category`` is ``str``, never a ``Literal`` union.

    A ``Literal`` would type-error on every token added in a minor release.
    """
    hints = typing.get_type_hints(PdfWarning)
    assert hints["category"] is str
    assert typing.get_origin(hints["category"]) is not typing.Literal


def test_page_and_spec_section_are_optional() -> None:
    """A document-scoped warning (xref recovery, trailer parse) has no page,
    and the spec section is optional everywhere.

    ``None`` and ``0`` are different answers, so the annotation must admit
    ``None`` rather than defaulting a missing page to zero.
    """
    hints = typing.get_type_hints(PdfWarning)
    assert type(None) in typing.get_args(hints["page"])
    assert int in typing.get_args(hints["page"])
    assert type(None) in typing.get_args(hints["spec_section"])

    scoped: PdfWarning = {
        "category": WarningCategory.XREF_RECOVERY,
        "page": None,
        "message": "Xref table corrupt; reconstructing",
        "spec_section": None,
    }
    assert scoped["page"] is None


def test_known_tokens_match_the_rust_snake_case_names() -> None:
    """The constants are the wire tokens, not prettified names.

    ``WarningCategory`` is ``#[serde(rename_all = "snake_case")]`` on the Rust
    side, so a constant that did not match would compare unequal against every
    real warning and silently never fire.
    """
    assert WarningCategory.SPEC_VIOLATION == "spec_violation"
    assert WarningCategory.TO_UNICODE_MISSING == "to_unicode_missing"
    assert WarningCategory.XREF_RECOVERY == "xref_recovery"
    assert WarningCategory.OPERATOR_CAP_EXCEEDED == "operator_cap_exceeded"
    assert WarningCategory.TYPE3_FONT == "type3_font"
    assert WarningCategory.EOF_PREMATURE == "eof_premature"
    assert WarningCategory.ENCRYPTION == "encryption"
    assert WarningCategory.FONT == "font"


def test_the_module_is_typed_inline_and_needs_no_stub() -> None:
    """No ``warnings.pyi`` sits beside this module, and none should.

    The issue asked for "a ``.pyi`` stub — none exists today". Checking why
    turned up ``.gitignore``:59, ``*.pyi``, commented *"should be generated by
    `pdm stub_gen`"*: stubs in this repo are generated artefacts for the
    **compiled** extension, which has no inline annotations because it is Rust.
    ``warnings.py`` is ordinary Python and annotated inline, and the package
    ships ``py.typed``, which makes those annotations the authority. A
    hand-written stub next to it would be redundant on the day it landed and
    would SHADOW the real annotations the day it drifted.

    So the assertion is the inverse of the obvious one: the annotations are
    present and resolvable, and no stub competes with them.
    """
    assert not _MODULE_PATH.with_suffix(".pyi").exists(), (
        "a stub beside an inline-annotated module shadows it; delete it"
    )
    assert (_MODULE_PATH.parent / "py.typed").exists(), (
        "py.typed is what makes the inline annotations authoritative"
    )
    # Resolvable, not merely present: `from __future__ import annotations`
    # makes every annotation a string, and a typo surfaces only here.
    assert typing.get_type_hints(PdfWarning)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
