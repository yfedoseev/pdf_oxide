"""Every public name of the native module is reachable from the package.

``pdf_oxide/__init__.py`` lists the native names it re-exports, and a name
left off the list (``TsaClient``, ``Timestamp``, ``prefetch_models``, ...)
existed only as ``pdf_oxide.pdf_oxide.<name>``. The shipped timestamp
example reached for ``pdf_oxide.Timestamp``, caught the AttributeError, and
reported the signatures feature as missing although it was compiled in.
"""

import pdf_oxide
import pdf_oxide.pdf_oxide as native


def test_every_public_native_name_is_exported():
    public = [name for name in dir(native) if not name.startswith("_")]
    missing = [name for name in public if not hasattr(pdf_oxide, name)]
    assert missing == []
    unlisted = [name for name in public if name not in pdf_oxide.__all__]
    assert unlisted == []
