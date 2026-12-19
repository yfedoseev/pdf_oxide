"""BlendMode, LineCap and LineJoin constants are values, like Align's.

``Align.LEFT`` is a class attribute, but ``BlendMode.NORMAL`` was a static
method: passing ``BlendMode.NORMAL`` without parentheses handed the builder
a function and raised TypeError. The older call form still works.
"""

import pdf_oxide


def test_constants_are_values_and_the_call_form_still_works():
    for cls, names in [
        (pdf_oxide.BlendMode, ["NORMAL", "MULTIPLY", "SCREEN"]),
        (pdf_oxide.LineCap, ["BUTT", "ROUND", "SQUARE"]),
        (pdf_oxide.LineJoin, ["MITER", "ROUND", "BEVEL"]),
    ]:
        for name in names:
            value = getattr(cls, name)
            assert isinstance(value, cls), f"{cls.__name__}.{name}"
            assert repr(value()) == repr(value), f"{cls.__name__}.{name}()"


def test_a_blend_mode_constant_is_accepted_without_parentheses():
    pdf_oxide.ExtGState().blend_mode(pdf_oxide.BlendMode.MULTIPLY)
