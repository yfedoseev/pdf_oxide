"""The release-archive license check, on synthetic workflows.

python3 -m unittest scripts/test_check_release_archives.py
"""

import importlib.util
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "check_release_archives", HERE / "check_release_archives.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

WORKFLOW = """\
jobs:
  build:
    steps:
      - name: Create archive
        run: |
          {body}
      - name: Unrelated
        run: echo hello
"""


def workflow(body):
    return WORKFLOW.format(body=body)


class ReleaseArchives(unittest.TestCase):
    def test_a_tarball_without_the_texts_is_reported(self):
        self.assertEqual(len(gate.check(workflow("tar czf out.tar.gz bin"))), 1)

    def test_a_tarball_with_both_texts_passes(self):
        body = "tar czf out.tar.gz bin LICENSE-MIT LICENSE-APACHE"
        self.assertEqual(gate.check(workflow(body)), [])

    def test_one_text_is_not_enough(self):
        problems = gate.check(workflow("tar -czf o.tgz bin LICENSE-MIT"))
        self.assertEqual(len(problems), 1)
        self.assertIn("LICENSE-APACHE", problems[0])

    def test_a_zip_and_a_windows_archive_are_archives_too(self):
        self.assertEqual(len(gate.check(workflow("zip -r out.zip dir"))), 1)
        self.assertEqual(
            len(gate.check(workflow("Compress-Archive -Path a -DestinationPath b"))), 1
        )

    def test_a_comment_naming_the_texts_does_not_count(self):
        body = "# LICENSE-MIT LICENSE-APACHE\n          tar czf o.tgz bin"
        self.assertEqual(len(gate.check(workflow(body))), 1)

    def test_a_copy_beside_the_binaries_does_not_count(self):
        body = "cp LICENSE-MIT LICENSE-APACHE .\n          tar czf o.tgz bin"
        self.assertEqual(len(gate.check(workflow(body))), 1)

    def test_every_spelling_of_an_archive_command_is_read(self):
        for body in (
            "tar -cz -f o.tgz bin",
            "tar --create --file o.tar bin",
            'tar -C "$tmp" -czf "$tgz" lib',
            "zip -qr o.zip bin",
            "7z a o.zip bin",
        ):
            self.assertEqual(len(gate.check(workflow(body))), 1, body)

    def test_a_continued_command_is_read_whole(self):
        body = "tar czf o.tgz bin \\\n            LICENSE-MIT LICENSE-APACHE"
        self.assertEqual(gate.check(workflow(body)), [])

    def test_a_step_that_builds_no_archive_is_left_alone(self):
        for body in ("tar xzf in.tar.gz", "tar -xz -C bin code", "tar -xzf - | cat x"):
            self.assertEqual(gate.check(workflow(body)), [], body)

    def test_the_exempt_step_is_left_alone(self):
        name = next(iter(gate.EXEMPT))
        text = workflow("zip -r out.zip dir").replace("Create archive", name)
        self.assertEqual(gate.check(text), [])


if __name__ == "__main__":
    unittest.main()
