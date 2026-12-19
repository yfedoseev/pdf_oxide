"""The wheel check refuses a typed wheel with no stubs, and an empty search."""

import importlib.util
import zipfile
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_wheel_stubs.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_wheel_stubs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wheel(path: Path, names: list[str]) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name in names:
            z.writestr(name, "")
    return path


def test_a_typed_wheel_without_stubs_fails(tmp_path):
    check = _load()
    wheel = _wheel(tmp_path / "w-1.whl", ["pdf_oxide/__init__.py", "pdf_oxide/py.typed"])
    assert check.main([str(wheel)]) == 1


def test_a_typed_wheel_with_stubs_passes(tmp_path):
    check = _load()
    _wheel(
        tmp_path / "w-2.whl",
        ["pdf_oxide/__init__.py", "pdf_oxide/py.typed", "pdf_oxide/pdf_oxide.pyi"],
    )
    assert check.main([str(tmp_path)]) == 0


def test_stubs_without_the_marker_fail(tmp_path):
    check = _load()
    wheel = _wheel(tmp_path / "w-3.whl", ["pdf_oxide/pdf_oxide.pyi"])
    assert check.main([str(wheel)]) == 1


def test_an_empty_search_fails(tmp_path):
    assert _load().main([str(tmp_path)]) == 1
