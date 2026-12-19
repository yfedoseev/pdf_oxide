defmodule PdfOxideSigningIntoAnExistingSignatureFieldTest do
  # A document prepared for signing is signed into its own empty signature
  # field by name; a field the document does not have is `{:error, code}`.
  use ExUnit.Case, async: true

  @fixtures Path.expand("../../tests/fixtures", __DIR__)

  setup do
    pdf = File.read!(Path.join(@fixtures, "empty_signature_field.pdf"))

    {:ok, cert} =
      PdfOxide.certificate_from_bytes(
        File.read!(Path.join(@fixtures, "test_signing.p12")),
        "testpass"
      )

    on_exit(fn -> PdfOxide.certificate_close(cert) end)
    {:ok, pdf: pdf, cert: cert}
  end

  test "signing into the named field round-trips", %{pdf: pdf, cert: cert} do
    assert {:ok, signed} = PdfOxide.sign_bytes_into_field(pdf, cert, "Approval", "Approved")
    assert {:ok, doc} = PdfOxide.open_from_bytes(signed)
    assert PdfOxide.signature_count(doc) == {:ok, 1}
  end

  test "a field the document does not have is an error", %{pdf: pdf, cert: cert} do
    assert {:error, code} = PdfOxide.sign_bytes_into_field(pdf, cert, "Missing")
    assert is_integer(code) and code != 0
  end
end
