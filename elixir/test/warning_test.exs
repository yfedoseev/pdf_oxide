defmodule PdfOxide.WarningTest do
  @moduledoc """
  Structured diagnostics as native structs.

  The NIF hands warnings across as a JSON array because JSON is the right WIRE
  format — it is the frozen contract, and fields can be added without touching a
  NIF signature. It is the wrong API format: returning the string would push the
  parsing burden onto every Elixir application.

  The release-safety property is the unknown category. Rust's `WarningCategory`
  is `#[non_exhaustive]` and gains variants in minor releases, so `category` is a
  binary and not an atom. An atom would be worse here than in most languages:
  `String.to_atom/1` on tokens from future releases leaks into the atom table,
  which is never garbage collected, and `String.to_existing_atom/1` raises
  instead.

  These drive `parse/1` directly rather than a live document, so they need no
  NIF and can feed a category that does not exist yet.
  """
  use ExUnit.Case, async: true

  alias PdfOxide.Warning

  describe "parse/1" do
    test "an unknown category deserialises verbatim" do
      raw =
        ~s([{"category":"a_category_from_a_future_release","page":3,) <>
          ~s("message":"something new happened","spec_section":"9.9.9"}])

      assert {:ok, [w]} = Warning.parse(raw)
      assert w.category == "a_category_from_a_future_release"
      assert w.page == 3
      assert is_binary(w.category), "category must stay a binary, never an atom"
    end

    test "returns structs, not a string" do
      raw =
        ~s([{"category":"spec_violation","page":0,) <>
          ~s("message":"SPEC VIOLATION: No newline after stream keyword",) <>
          ~s("spec_section":"7.3.8.1"}])

      assert {:ok, [%Warning{} = w]} = Warning.parse(raw)
      assert w.category == "spec_violation"
      assert w.page == 0
      assert w.spec_section == "7.3.8.1"
      refute Warning.document_scoped?(w)
    end

    test "a document-scoped warning has no page" do
      # nil and 0 are different answers: xref recovery and trailer parse belong
      # to the document, not to a page.
      raw =
        ~s([{"category":"xref_recovery","page":null,) <>
          ~s("message":"Xref table corrupt; reconstructing","spec_section":null}])

      assert {:ok, [w]} = Warning.parse(raw)
      assert is_nil(w.page)
      assert is_nil(w.spec_section)
      assert Warning.document_scoped?(w)
    end

    test "every empty payload is no warnings, not an error" do
      # A clean document is the common case. If this returned an error tuple,
      # callers would learn to ignore it and stop noticing the real ones.
      for raw <- [nil, "", "[]", "null"] do
        assert {:ok, []} = Warning.parse(raw), "for #{inspect(raw)}"
      end
    end

    test "unknown fields are ignored, not just unknown categories" do
      raw =
        ~s([{"category":"font","page":1,"message":"m","spec_section":null,) <>
          ~s("severity":"advisory","introduced_in":"0.4.0"}])

      assert {:ok, [w]} = Warning.parse(raw)
      assert w.category == "font"
      assert w.page == 1
    end

    test "a malformed payload is an error, not a crash" do
      # Without this, every permissive case above could be satisfied by a parse
      # that never fails and returns nothing.
      assert {:error, _} = Warning.parse(~s([{"category":))
      assert {:error, :expected_json_array} = Warning.parse(~s({"category":"font"}))
    end

    test "order and per-entry pages survive" do
      raw =
        ~s([{"category":"type3_font","page":0,"message":"a","spec_section":null},) <>
          ~s({"category":"encryption","page":2,"message":"b","spec_section":null},) <>
          ~s({"category":"font","page":null,"message":"c","spec_section":null}])

      assert {:ok, [a, b, c]} = Warning.parse(raw)
      assert Enum.map([a, b, c], & &1.message) == ["a", "b", "c"]
      assert b.page == 2
      assert is_nil(c.page)
    end
  end

  describe "parse!/1" do
    test "raises on a malformed payload" do
      assert_raise ArgumentError, fn -> Warning.parse!(~s([{"category":)) end
    end

    test "returns the list directly on success" do
      assert [%Warning{category: "font"}] =
               Warning.parse!(~s([{"category":"font","page":0,"message":"m"}]))
    end
  end

  describe "categories/0" do
    test "holds the snake_case wire tokens" do
      # WarningCategory is #[serde(rename_all = "snake_case")] on the Rust side,
      # so a prettified name would compare unequal against every real warning.
      cats = Warning.categories()
      assert "spec_violation" in cats
      assert "to_unicode_missing" in cats
      assert "operator_cap_exceeded" in cats
      assert Enum.all?(cats, &is_binary/1)
    end
  end

  describe "String.Chars" do
    test "omits the page when there is none" do
      paged = %Warning{category: "font", page: 4, message: "m"}
      scoped = %Warning{category: "xref_recovery", page: nil, message: "m"}

      assert to_string(paged) =~ "p4"
      assert to_string(scoped) == "[xref_recovery] m"
    end
  end
end
