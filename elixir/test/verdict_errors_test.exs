defmodule PdfOxideVerdictErrorsTest do
  # A verdict that cannot be reached is `{:error, code}`, never `{:ok, -1}`.
  use ExUnit.Case, async: true

  # A one-page PDF whose only signature field holds `contents_hex` as /Contents.
  defp signed_pdf(contents_hex) do
    objects = [
      "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>",
      "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
      "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>",
      "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Sig1) /Rect [0 0 0 0] /P 3 0 R /V 5 0 R >>",
      "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached " <>
        "/ByteRange [0 10 20 10] /Contents <#{contents_hex}> >>"
    ]

    {body, offsets} =
      objects
      |> Enum.with_index(1)
      |> Enum.reduce({"%PDF-1.7\n", []}, fn {obj, i}, {acc, offs} ->
        {acc <> "#{i} 0 obj\n#{obj}\nendobj\n", offs ++ [byte_size(acc)]}
      end)

    xref = byte_size(body)
    entries = Enum.map_join(offsets, "", &(String.pad_leading("#{&1}", 10, "0") <> " 00000 n \n"))

    body <>
      "xref\n0 #{length(objects) + 1}\n0000000000 65535 f \n" <>
      entries <>
      "trailer\n<< /Size #{length(objects) + 1} /Root 1 0 R >>\nstartxref\n#{xref}\n%%EOF\n"
  end

  test "test_signature_verify_of_an_unparseable_signature_is_an_error" do
    {:ok, doc} = PdfOxide.open_from_bytes(signed_pdf("3082"))
    {:ok, sig} = PdfOxide.signature(doc, 0)
    assert {:error, code} = PdfOxide.signature_verify(sig)
    assert code != 0
  end

  test "test_a_document_without_signatures_verifies_to_minus_one_without_an_error" do
    {:ok, pdf} = PdfOxide.from_markdown("# p\n\nbody\n")
    {:ok, bytes} = PdfOxide.to_bytes(pdf)
    {:ok, doc} = PdfOxide.open_from_bytes(bytes)
    assert {:ok, -1} = PdfOxide.verify_all_signatures(doc)
  end
end
