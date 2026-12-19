"""Where the private PDF corpus is: `PDF_OXIDE_CORPUS`.

The corpus is private and not distributed. `PDF_OXIDE_CORPUS` names its
root(s), separated like `PATH` (`:`; `;` on Windows). A script that needs one
root uses the first; a script that reports per corpus names each root by its
last path component (by its last two when two roots share a folder name).

The names used before are read only when `PDF_OXIDE_CORPUS` is unset, in this
order, with a deprecation warning: `PDF_OXIDE_TESTS_DIR` (one root) and
`PDF_OXIDE_CORPORA` (`name=path` pairs separated by `:`). When the new name
is set and an old one is set to something else, the new name wins and the
warning names both. Each warning is printed once per process.
"""

import os
import sys
from pathlib import Path


_warned = set()


def _warn_once(message):
    if message not in _warned:
        _warned.add(message)
        print(f"warning: {message}", file=sys.stderr)


def _pairs(raw):
    return [
        (name, Path(path))
        for name, _, path in (entry.partition("=") for entry in raw.split(":") if entry)
    ]


def _named(env):
    """(name or None, root) pairs from the variable that wins."""
    new = env.get("PDF_OXIDE_CORPUS", "")
    old_dir = env.get("PDF_OXIDE_TESTS_DIR", "")
    old_list = env.get("PDF_OXIDE_CORPORA", "")
    if new:
        roots = [Path(p) for p in new.split(os.pathsep) if p]
        if old_dir and [Path(old_dir)] != roots:
            _warn_once(
                f"PDF_OXIDE_TESTS_DIR ({old_dir}) differs from PDF_OXIDE_CORPUS ({new}); "
                "PDF_OXIDE_CORPUS wins. Unset PDF_OXIDE_TESTS_DIR."
            )
        if old_list and [p for _, p in _pairs(old_list)] != roots:
            _warn_once(
                f"PDF_OXIDE_CORPORA ({old_list}) differs from PDF_OXIDE_CORPUS ({new}); "
                "PDF_OXIDE_CORPUS wins. Unset PDF_OXIDE_CORPORA."
            )
        return [(None, r) for r in roots]
    if old_dir:
        _warn_once(
            "PDF_OXIDE_TESTS_DIR is deprecated; set PDF_OXIDE_CORPUS to the corpus root(s) instead"
        )
        return [(None, Path(old_dir))]
    if old_list:
        _warn_once(
            "PDF_OXIDE_CORPORA is deprecated; set PDF_OXIDE_CORPUS to the corpus root(s) instead"
        )
        return _pairs(old_list)
    sys.exit("PDF_OXIDE_CORPUS must name the corpus root(s), separated like PATH")


def corpus_roots(env=None):
    """The corpus roots, in order. Exits naming the variable when none is set."""
    return [root for _, root in _named(os.environ if env is None else env)]


def corpus_root(env=None):
    """The first corpus root."""
    return corpus_roots(env)[0]


def named_corpora(env=None):
    """Each corpus root by name; exits when two roots would share a name."""
    named = {}
    pairs = _named(os.environ if env is None else env)
    last = [root.name for _, root in pairs]
    for given, root in pairs:
        name = given or root.name
        if given is None and last.count(root.name) > 1:
            name = "/".join(root.parts[-2:])
        if name in named:
            sys.exit(f"two corpus roots are both named {name}: {named[name]} and {root}")
        named[name] = root
    return named
