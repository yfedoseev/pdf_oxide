defmodule PdfOxideAWrongPasswordIsRefusedTest do
  # open_with_password refuses a password that opens the document with
  # neither its user nor its owner password: `{:error, 1}`, never a document
  # that is still locked.
  use ExUnit.Case, async: true

  @locked Path.expand("../../tests/fixtures/password_locked.pdf", __DIR__)

  test "a wrong password is {:error, 1}" do
    assert {:error, 1} = PdfOxide.open_with_password(@locked, "wrong")
  end

  test "the user password opens the document" do
    assert {:ok, doc} = PdfOxide.open_with_password(@locked, "user-secret")
    assert {:ok, text} = PdfOxide.extract_text(doc, 0)
    assert text =~ "Behind a password"
  end
end
