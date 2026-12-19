"""The Rust-side log gate follows Python's logging configuration.

Records below every configured logger's level are dropped before they cross
into Python, instead of being formatted and offered to `logging` only to be
discarded; a record any logger asked for still arrives.
"""

import subprocess
import sys


def run(program: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_the_default_level_is_warn():
    assert run("import pdf_oxide; print(pdf_oxide.get_log_level())") == "warn"


def test_a_level_configured_before_import_is_followed():
    program = (
        "import logging; logging.basicConfig(level=logging.DEBUG)\n"
        "import pdf_oxide; print(pdf_oxide.get_log_level())"
    )
    assert run(program) == "debug"


def test_a_level_configured_after_import_takes_effect_through_setup_logging():
    program = (
        "import logging, pdf_oxide\n"
        "logging.getLogger('pdf_oxide').setLevel(logging.INFO)\n"
        "pdf_oxide.setup_logging()\n"
        "print(pdf_oxide.get_log_level())"
    )
    assert run(program) == "info"


def test_set_log_level_still_sets_the_level():
    program = "import pdf_oxide\npdf_oxide.set_log_level('trace')\nprint(pdf_oxide.get_log_level())"
    assert run(program) == "trace"


def test_a_child_logger_set_lower_than_its_parent_is_followed():
    program = (
        "import logging\n"
        "logging.getLogger('pdf_oxide.fonts').setLevel(logging.DEBUG)\n"
        "import pdf_oxide; print(pdf_oxide.get_log_level())"
    )
    assert run(program) == "debug"


def test_setup_logging_keeps_a_level_set_explicitly():
    program = (
        "import logging, pdf_oxide\n"
        "pdf_oxide.set_log_level('debug')\n"
        "pdf_oxide.setup_logging()\n"
        "print(pdf_oxide.get_log_level())"
    )
    assert run(program) == "debug"


def test_logging_configured_after_import_applies_through_setup_logging():
    program = (
        "import logging, pdf_oxide\n"
        "logging.basicConfig(level=logging.DEBUG)\n"
        "pdf_oxide.setup_logging()\n"
        "print(pdf_oxide.get_log_level())"
    )
    assert run(program) == "debug"
