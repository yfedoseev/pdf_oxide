"""Importing pdf_oxide must not change how the user configured logging."""

import subprocess
import sys


PROGRAM = """
import logging
targets = ["pdf_oxide.parser", "pdf_oxide.content", "pdf_oxide.fonts", "pdf_oxide.document"]
for t in targets:
    logging.getLogger(t).propagate = True
import pdf_oxide
for t in targets:
    assert logging.getLogger(t).propagate is True, t
    assert any(isinstance(h, logging.NullHandler) for h in logging.getLogger(t).handlers), t
pdf_oxide.quiet_logs()
for t in targets:
    assert logging.getLogger(t).propagate is False, t
print("ok")
"""


def test_import_keeps_the_users_propagation_and_quiet_logs_is_opt_in():
    out = subprocess.run(
        [sys.executable, "-c", PROGRAM], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
