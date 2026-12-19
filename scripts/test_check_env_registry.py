"""The environment-variable registry lists every variable the code reads.

python3 -m unittest scripts/test_check_env_registry.py
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_env_registry", HERE / "check_env_registry.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def entry(name, read_by, **kw):
    e = {
        "name": name,
        "purpose": "p",
        "default": "unset",
        "status": "supported",
        "kind": "runtime",
        "read_by": read_by,
    }
    e.update(kw)
    return e


class Scan(unittest.TestCase):
    def scan(self, files):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rel, text in files.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text)
            return gate.scan(list(files), root=root)

    def test_reads_are_found_in_every_language(self):
        found = self.scan(
            {
                "a.rs": 'let v = std::env::var("RS_VAR");',
                "b.py": 'os.environ.get("PY_VAR")',
                "c.php": "getenv('PHP_VAR')",
                "d.rb": "ENV['RB_VAR']",
                "e.jl": 'get(ENV, "JL_VAR", "")',
                "f.dart": "Platform.environment['DART_VAR']",
                "g.go": 'os.Getenv("GO_VAR")',
                "h.cs": 'Environment.GetEnvironmentVariable("CS_VAR")',
                "i.ts": "process.env.TS_VAR",
                "j.sbt": 'sys.env.getOrElse("SBT_VAR", "x")',
                "configure": 'if [ -n "${PDF_OXIDE_SH_VAR:-}" ]; then echo "$HOME"; fi',
            }
        )
        self.assertEqual(
            sorted(found),
            sorted(
                [
                    "RS_VAR",
                    "PY_VAR",
                    "PHP_VAR",
                    "RB_VAR",
                    "JL_VAR",
                    "DART_VAR",
                    "GO_VAR",
                    "CS_VAR",
                    "TS_VAR",
                    "SBT_VAR",
                    "PDF_OXIDE_SH_VAR",
                ]
            ),
        )

    def test_reads_in_workflows_configs_and_extensionless_scripts_are_found(self):
        found = self.scan(
            {
                ".github/workflows/w.yml": "run: echo $PDF_OXIDE_YML_VAR\n",
                "conf/c.toml": 'x = "${PDF_OXIDE_TOML_VAR}"\n',
                "hooks/pre-commit": "#!/bin/sh\necho ${PDF_OXIDE_HOOK_VAR}\n",
            }
        )
        self.assertEqual(
            sorted(found), ["PDF_OXIDE_HOOK_VAR", "PDF_OXIDE_TOML_VAR", "PDF_OXIDE_YML_VAR"]
        )

    def test_indirect_and_implicit_reads_are_found(self):
        found = self.scan(
            {
                "a.rs": 'const NAME: &str = "RS_CONST_VAR";\nlet v = std::env::var(NAME);\n',
                "b.rs": "for (k, v) in std::env::vars() {}\n",
                "c.rs": "fn main() { env_logger::init(); }\n",
                "d.py": 'if "PY_IN_VAR" in os.environ:\n    pass\n',
                "e.js": "const { JS_DESTR_A, JS_DESTR_B: renamed } = process.env;\n",
                "f.go": 'p := os.ExpandEnv("$GO_EXP_VAR/x")\nall := os.Environ()\n',
                "g.php": "$x = $_SERVER['PHP_SERVER_VAR'];\n",
                "h.zig": 'const v = std.posix.getenv("ZIG_POSIX_VAR");\n',
            }
        )
        for name in (
            "RS_CONST_VAR",
            "*",
            "RUST_LOG",
            "PY_IN_VAR",
            "JS_DESTR_A",
            "JS_DESTR_B",
            "GO_EXP_VAR",
            "PHP_SERVER_VAR",
            "ZIG_POSIX_VAR",
        ):
            self.assertIn(name, found)
        self.assertEqual(found["*"], ["b.rs", "f.go"])

    def test_a_file_of_an_unknown_kind_is_not_read(self):
        self.assertEqual(self.scan({"notes.txt": 'getenv("X_VAR")'}), {})


class Problems(unittest.TestCase):
    def test_an_unlisted_read_fails(self):
        errs = gate.problems({"variables": []}, {"NEW_VAR": ["a.rs"]})
        self.assertTrue(any("NEW_VAR" in e and "not listed" in e for e in errs), errs)

    def test_a_listed_variable_nobody_reads_fails(self):
        errs = gate.problems({"variables": [entry("OLD_VAR", ["a.rs"])]}, {})
        self.assertTrue(any("OLD_VAR" in e and "no file reads it" in e for e in errs), errs)

    def test_read_by_must_name_exactly_the_readers(self):
        errs = gate.problems({"variables": [entry("V", ["a.rs"])]}, {"V": ["a.rs", "b.py"]})
        self.assertTrue(any("read_by" in e for e in errs), errs)

    def test_a_deprecated_name_read_outside_its_alias_readers_fails(self):
        reg = {
            "variables": [
                entry("NEW", ["a.rs"]),
                entry(
                    "OLD",
                    ["a.rs", "b.py"],
                    status="deprecated",
                    replaced_by="NEW",
                    alias_readers=["a.rs"],
                ),
            ]
        }
        errs = gate.problems(reg, {"NEW": ["a.rs"], "OLD": ["a.rs", "b.py"]})
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("b.py", errs[0])

    def test_a_deprecated_name_without_a_registered_replacement_fails(self):
        reg = {"variables": [entry("OLD", ["a.rs"], status="deprecated", alias_readers=["a.rs"])]}
        errs = gate.problems(reg, {"OLD": ["a.rs"]})
        self.assertTrue(any("replaced_by" in e for e in errs), errs)

    def test_an_entry_without_a_purpose_fails(self):
        errs = gate.problems({"variables": [entry("V", ["a.rs"], purpose="")]}, {"V": ["a.rs"]})
        self.assertTrue(any("purpose" in e for e in errs), errs)

    def test_a_complete_registry_passes(self):
        self.assertEqual(gate.problems({"variables": [entry("V", ["a.rs"])]}, {"V": ["a.rs"]}), [])


class Tree(unittest.TestCase):
    def test_the_tree_matches_its_registry(self):
        self.assertTrue(gate.REGISTRY.exists(), f"{gate.REGISTRY} is missing")
        import json

        registry = json.loads(gate.REGISTRY.read_text())
        self.assertEqual(gate.problems(registry, gate.scan()), [])
        self.assertEqual(gate.DOC.read_text(), gate.render(registry))


class CorpusRoots(unittest.TestCase):
    """scripts/corpus_env.py reads the one corpus-root name and its old aliases."""

    def load(self):
        sp = importlib.util.spec_from_file_location("corpus_env", HERE / "corpus_env.py")
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        return mod

    def roots(self, env, fn="corpus_roots"):
        import contextlib
        import io

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            got = getattr(self.load(), fn)(env)
        return got, err.getvalue()

    def test_the_corpus_variable_is_a_path_list(self):
        sep = __import__("os").pathsep
        got, err = self.roots({"PDF_OXIDE_CORPUS": f"/a/one{sep}/b/two"})
        self.assertEqual(got, [Path("/a/one"), Path("/b/two")])
        self.assertEqual(err, "")

    def test_the_old_root_name_still_works_and_warns(self):
        got, err = self.roots({"PDF_OXIDE_TESTS_DIR": "/old"})
        self.assertEqual(got, [Path("/old")])
        self.assertIn("PDF_OXIDE_TESTS_DIR is deprecated", err)
        self.assertIn("PDF_OXIDE_CORPUS", err)

    def test_the_old_named_list_still_works_and_warns(self):
        got, err = self.roots({"PDF_OXIDE_CORPORA": "vera=/v:js=/j"}, "named_corpora")
        self.assertEqual(got, {"vera": Path("/v"), "js": Path("/j")})
        self.assertIn("PDF_OXIDE_CORPORA is deprecated", err)

    def test_corpora_are_named_by_their_last_component(self):
        got, _ = self.roots({"PDF_OXIDE_CORPUS": "/x/vera"}, "named_corpora")
        self.assertEqual(got, {"vera": Path("/x/vera")})

    def test_the_new_name_wins_and_a_different_old_value_is_named(self):
        got, err = self.roots({"PDF_OXIDE_CORPUS": "/new", "PDF_OXIDE_TESTS_DIR": "/old"})
        self.assertEqual(got, [Path("/new")])
        self.assertIn("PDF_OXIDE_TESTS_DIR", err)
        self.assertIn("PDF_OXIDE_CORPUS", err)

    def test_an_old_name_set_to_the_same_value_is_quiet(self):
        got, err = self.roots({"PDF_OXIDE_CORPUS": "/same", "PDF_OXIDE_TESTS_DIR": "/same"})
        self.assertEqual(got, [Path("/same")])
        self.assertEqual(err, "")

    def test_roots_and_named_corpora_read_the_same_variable(self):
        env = {"PDF_OXIDE_TESTS_DIR": "/t/one", "PDF_OXIDE_CORPORA": "x=/c/two"}
        roots, _ = self.roots(env)
        named, _ = self.roots(env, "named_corpora")
        self.assertEqual(sorted(named.values()), roots)

    def test_two_roots_with_one_folder_name_are_both_kept(self):
        sep = __import__("os").pathsep
        named, _ = self.roots({"PDF_OXIDE_CORPUS": f"/a/pdfs{sep}/b/pdfs"}, "named_corpora")
        self.assertEqual(sorted(named.values()), [Path("/a/pdfs"), Path("/b/pdfs")])

    def test_a_deprecation_is_warned_once_per_process(self):
        import contextlib
        import io

        mod = self.load()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            mod.corpus_roots({"PDF_OXIDE_TESTS_DIR": "/old"})
            mod.corpus_roots({"PDF_OXIDE_TESTS_DIR": "/old"})
        self.assertEqual(err.getvalue().count("deprecated"), 1, err.getvalue())

    def shell(self, env):
        import subprocess

        script = '. "$1"; printf "%s" "$CORPUS_ROOT"'
        r = subprocess.run(
            ["sh", "-c", script, "sh", str(HERE / "corpus_env.sh")],
            env={"PATH": "/usr/bin:/bin", **env},
            capture_output=True,
            text=True,
        )
        return r.returncode, r.stdout, r.stderr

    def test_the_shell_helper_reads_the_new_name_and_the_old_one_with_a_warning(self):
        self.assertEqual(self.shell({"PDF_OXIDE_CORPUS": "/a:/b"})[:2], (0, "/a"))
        rc, out, err = self.shell({"PDF_OXIDE_TESTS_DIR": "/old"})
        self.assertEqual((rc, out), (0, "/old"))
        self.assertIn("deprecated", err)

    def test_the_shell_helper_names_both_when_they_disagree(self):
        rc, out, err = self.shell({"PDF_OXIDE_CORPUS": "/new", "PDF_OXIDE_TESTS_DIR": "/old"})
        self.assertEqual((rc, out), (0, "/new"))
        self.assertIn("PDF_OXIDE_TESTS_DIR", err)

    def test_the_shell_helper_fails_naming_the_variable_when_unset(self):
        rc, _, err = self.shell({})
        self.assertNotEqual(rc, 0)
        self.assertIn("PDF_OXIDE_CORPUS", err)

    def test_no_corpus_named_exits_naming_the_variable(self):
        with self.assertRaises(SystemExit) as cm:
            self.roots({})
        self.assertIn("PDF_OXIDE_CORPUS", str(cm.exception.code))


class Loaders(unittest.TestCase):
    def problems(self, name, text):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / name).write_text(text)
            reg = {"native_loaders": [{"binding": "x", "file": name}]}
            return gate.loader_problems(reg, root=Path(d))

    def test_a_loader_reading_the_path_then_the_dir_passes(self):
        text = "p = getenv('PDF_OXIDE_LIB_PATH');\nd = getenv('PDF_OXIDE_LIB_DIR');\n"
        self.assertEqual(self.problems("l.php", text), [])

    def test_a_loader_reading_neither_fails(self):
        errs = self.problems("l.php", "p = getenv('LD_LIBRARY_PATH');\n")
        self.assertEqual(len(errs), 2, errs)

    def test_a_loader_reading_the_dir_first_fails(self):
        text = 'd = ENV["PDF_OXIDE_LIB_DIR"]\np = ENV["PDF_OXIDE_LIB_PATH"]\n'
        errs = self.problems("l.rb", text)
        self.assertTrue(any("before" in e for e in errs), errs)

    def test_a_listed_loader_that_does_not_exist_fails(self):
        reg = {"native_loaders": [{"binding": "x", "file": "nowhere.cs"}]}
        self.assertTrue(gate.loader_problems(reg, root=HERE))

    def test_every_listed_loader_in_the_tree_reads_both_in_order(self):
        import json

        self.assertEqual(gate.loader_problems(json.loads(gate.REGISTRY.read_text())), [])


if __name__ == "__main__":
    unittest.main()
