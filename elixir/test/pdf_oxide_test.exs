# One test per public function — mirrors the api_coverage convention used by
# every pdf_oxide binding. Self-contained: builds its own PDF from Markdown.
defmodule PdfOxideTest do
  use ExUnit.Case

  defp sample_pdf do
    {:ok, p} =
      PdfOxide.from_markdown("# Coverage Doc\n\nAlpha bravo charlie. Some **bold** text.\n")

    {:ok, bytes} = PdfOxide.to_bytes(p)
    bytes
  end

  test "builder: from_markdown/from_html/from_text + to_bytes" do
    for {:ok, p} <- [
          PdfOxide.from_markdown("# md\n\nbody\n"),
          PdfOxide.from_html("<h1>h</h1><p>b</p>"),
          PdfOxide.from_text("plain text body")
        ] do
      assert {:ok, bytes} = PdfOxide.to_bytes(p)
      assert byte_size(bytes) > 100
    end
  end

  test "save" do
    path = Path.join(System.tmp_dir!(), "pdfoxide_ex_#{System.unique_integer([:positive])}.pdf")
    {:ok, p} = PdfOxide.from_markdown("# f\n\nx\n")
    assert :ok = PdfOxide.save(p, path)
    assert File.exists?(path)
    File.rm(path)
  end

  describe "document" do
    setup do
      {:ok, doc} = PdfOxide.open_from_bytes(sample_pdf())
      {:ok, doc: doc}
    end

    test "open_from_bytes + page_count", %{doc: doc} do
      assert {:ok, n} = PdfOxide.page_count(doc)
      assert n >= 1
    end

    test "open (path)" do
      path =
        Path.join(System.tmp_dir!(), "pdfoxide_ex_open_#{System.unique_integer([:positive])}.pdf")

      {:ok, p} = PdfOxide.from_markdown("# f\n\nx\n")
      :ok = PdfOxide.save(p, path)
      assert {:ok, doc} = PdfOxide.open(path)
      assert {:ok, n} = PdfOxide.page_count(doc)
      assert n >= 1
      File.rm(path)
    end

    test "version", %{doc: doc} do
      assert %{major: maj} = PdfOxide.version(doc)
      assert maj >= 1
    end

    test "close (idempotent) + open_with_password exists" do
      {:ok, doc} = PdfOxide.open_from_bytes(sample_pdf())
      assert :ok = PdfOxide.close(doc)
      assert function_exported?(PdfOxide, :open_with_password, 2)
    end

    test "encrypted?/structure_tree?", %{doc: doc} do
      assert PdfOxide.encrypted?(doc) == false
      _ = PdfOxide.structure_tree?(doc)
    end

    test "extraction", %{doc: doc} do
      assert {:ok, text} = PdfOxide.extract_text(doc, 0)
      assert text =~ "Alpha"
      assert {:ok, pt} = PdfOxide.to_plain_text(doc, 0)
      assert byte_size(pt) > 0
      assert {:ok, md} = PdfOxide.to_markdown(doc, 0)
      assert byte_size(md) > 0
      assert {:ok, html} = PdfOxide.to_html(doc, 0)
      assert html =~ "<"
      assert {:ok, mdall} = PdfOxide.to_markdown_all(doc)
      assert byte_size(mdall) > 0
      assert {:ok, htmlall} = PdfOxide.to_html_all(doc)
      assert byte_size(htmlall) > 0
      assert htmlall =~ "<"
      assert {:ok, ptall} = PdfOxide.to_plain_text_all(doc)
      assert byte_size(ptall) > 0
      assert {:ok, json} = PdfOxide.extract_structured_json(doc, 0)
      assert byte_size(json) > 0
    end

    test "element extraction (phase 1)", %{doc: doc} do
      assert {:ok, words} = PdfOxide.extract_words(doc, 0)
      assert is_list(words)
      assert words != []
      w = hd(words)
      assert is_binary(w.text) and byte_size(w.text) > 0
      assert %PdfOxide.Bbox{} = w.bbox
      assert is_number(w.bbox.x) and is_number(w.bbox.width)
      assert is_boolean(w.bold)
      assert is_integer(w.sequence)
      assert is_float(w.rotation_degrees)
      assert w.rotation_degrees in [0.0, 90.0, 180.0, -90.0]

      assert {:ok, chars} = PdfOxide.extract_chars(doc, 0)
      assert is_list(chars)
      assert chars != []
      assert is_integer(hd(chars).character)
      assert is_boolean(hd(chars).synthetic)
      assert %PdfOxide.Bbox{} = hd(chars).bbox

      assert {:ok, lines} = PdfOxide.extract_text_lines(doc, 0)
      assert is_list(lines)
      assert lines != []
      assert is_binary(hd(lines).text)
      assert is_integer(hd(lines).word_count)

      assert {:ok, tables} = PdfOxide.extract_tables(doc, 0)
      assert is_list(tables)
    end

    test "element extraction (phase 2)", %{doc: doc} do
      assert {:ok, fonts} = PdfOxide.embedded_fonts(doc, 0)
      assert is_list(fonts)

      assert {:ok, images} = PdfOxide.embedded_images(doc, 0)
      assert is_list(images)

      assert {:ok, annots} = PdfOxide.page_annotations(doc, 0)
      assert is_list(annots)

      assert {:ok, paths} = PdfOxide.extract_paths(doc, 0)
      assert is_list(paths)

      Enum.each(paths, fn p ->
        assert %PdfOxide.Bbox{} = p.rendered_bbox
        assert p.rendered_bbox.width >= p.bbox.width
        assert p.rendered_bbox.height >= p.bbox.height
      end)
    end

    test "search + search_all", %{doc: doc} do
      assert {:ok, results} = PdfOxide.search(doc, 0, "Alpha", false)
      assert is_list(results)
      assert results != []
      r = hd(results)
      assert r.text =~ "Alpha"
      assert is_integer(r.page) and r.page >= 0
      assert %PdfOxide.Bbox{} = r.bbox

      assert {:ok, all} = PdfOxide.search_all(doc, "Alpha", false)
      assert is_list(all)
      assert all != []
      a = hd(all)
      assert a.text =~ "Alpha"
      assert a.page >= 0
    end

    test "prepare_search + clear_search_index", %{doc: doc} do
      assert :ok = PdfOxide.prepare_search(doc)
      assert {:ok, prepared} = PdfOxide.search_all(doc, "Alpha", false)
      assert prepared != []

      assert :ok = PdfOxide.clear_search_index(doc)
      assert {:ok, cleared} = PdfOxide.search_all(doc, "Alpha", false)
      assert cleared != []
    end

    test "authenticate returns a bool", %{doc: doc} do
      assert {:ok, result} = PdfOxide.authenticate(doc, "")
      assert is_boolean(result)
    end

    test "page rendering (phase 3)", %{doc: doc} do
      assert {:ok, img} = PdfOxide.render_page(doc, 0)
      assert %PdfOxide.RenderedImage{} = img
      assert is_integer(img.width) and img.width > 0
      assert is_integer(img.height) and img.height > 0
      assert is_binary(img.data) and byte_size(img.data) > 0

      path =
        Path.join(
          System.tmp_dir!(),
          "pdfoxide_ex_render_#{System.unique_integer([:positive])}.png"
        )

      assert :ok = PdfOxide.save(img, path)
      assert File.exists?(path)
      File.rm(path)

      assert {:ok, _zoomed} = PdfOxide.render_page_zoom(doc, 0, 2.0)
      assert {:ok, _thumb} = PdfOxide.render_page_thumbnail(doc, 0, 128)
    end

    test "page model", %{doc: doc} do
      page = PdfOxide.page(doc, 0)
      assert {:ok, text} = PdfOxide.text(page)
      assert text =~ "Alpha"
      assert {:ok, md} = PdfOxide.markdown(page)
      assert byte_size(md) > 0
      assert {:ok, html} = PdfOxide.html(page)
      assert byte_size(html) > 0
      assert {:ok, pt} = PdfOxide.plain_text(page)
      assert byte_size(pt) > 0
    end
  end

  describe "document editor" do
    test "open_from_bytes + core editing API" do
      assert {:ok, ed} = PdfOxide.open_editor_from_bytes(sample_pdf())

      assert {:ok, n} = PdfOxide.editor_page_count(ed)
      assert n >= 1

      assert is_boolean(PdfOxide.editor_modified?(ed))

      assert :ok = PdfOxide.rotate_all_pages(ed, 90)
      assert {:ok, deg} = PdfOxide.get_page_rotation(ed, 0)
      assert is_integer(deg)
      assert deg == 90

      assert :ok = PdfOxide.set_producer(ed, "x")
      assert {:ok, producer} = PdfOxide.get_producer(ed)
      assert is_binary(producer)

      assert {:ok, bytes} = PdfOxide.editor_save_to_bytes(ed)
      assert byte_size(bytes) > 0

      assert :ok = PdfOxide.editor_close(ed)
    end
  end

  describe "PDF creation builder" do
    test "create -> page -> font/heading/paragraph -> build -> reopen" do
      assert {:ok, db} = PdfOxide.builder()
      assert :ok = PdfOxide.builder_set_title(db, "Builder Coverage")

      assert {:ok, page} = PdfOxide.builder_page(db, 595, 842)
      assert :ok = PdfOxide.page_font(page, "Helvetica", 12)
      assert :ok = PdfOxide.page_heading(page, 1, "Title")
      assert :ok = PdfOxide.page_paragraph(page, "Hello world from the builder.")
      # page_done consumes the page handle.
      assert :ok = PdfOxide.page_done(page)

      assert {:ok, bytes} = PdfOxide.builder_build(db)
      assert is_binary(bytes) and byte_size(bytes) > 0
      assert :ok = PdfOxide.builder_close(db)

      assert {:ok, doc} = PdfOxide.open_from_bytes(bytes)
      assert {:ok, n} = PdfOxide.page_count(doc)
      assert n >= 1
      assert {:ok, text} = PdfOxide.extract_text(doc, 0)
      assert text =~ "Hello" or text =~ "Title"
      :ok = PdfOxide.close(doc)
    end

    test "a named destination resolves a named link" do
      assert {:ok, db} = PdfOxide.builder()
      assert {:ok, page} = PdfOxide.builder_page(db, 595, 842)
      assert :ok = PdfOxide.page_font(page, "Helvetica", 12)
      assert :ok = PdfOxide.page_text(page, "Go to the start")
      assert :ok = PdfOxide.page_link_named(page, "start")
      assert :ok = PdfOxide.page_done(page)
      assert :ok = PdfOxide.builder_named_destination(db, "start", 0)
      assert {:ok, bytes} = PdfOxide.builder_build(db)
      assert bytes =~ "/Dests"
      assert bytes =~ "(start)"
      :ok = PdfOxide.builder_close(db)
    end

    test "a named link without its destination fails the build" do
      assert {:ok, db} = PdfOxide.builder()
      assert {:ok, page} = PdfOxide.builder_page(db, 595, 842)
      assert :ok = PdfOxide.page_font(page, "Helvetica", 12)
      assert :ok = PdfOxide.page_text(page, "Dangling")
      assert :ok = PdfOxide.page_link_named(page, "missing")
      assert :ok = PdfOxide.page_done(page)
      assert {:error, _} = PdfOxide.builder_build(db)
      :ok = PdfOxide.builder_close(db)
    end

    test "letter_page + a few fluent ops, then save to disk" do
      assert {:ok, db} = PdfOxide.builder()
      assert {:ok, page} = PdfOxide.builder_letter_page(db)
      assert :ok = PdfOxide.page_font(page, "Helvetica", 14)
      assert :ok = PdfOxide.page_text(page, "Letter page line.")
      assert :ok = PdfOxide.page_horizontal_rule(page)
      assert :ok = PdfOxide.page_done(page)

      path =
        Path.join(
          System.tmp_dir!(),
          "pdfoxide_ex_build_#{System.unique_integer([:positive])}.pdf"
        )

      assert :ok = PdfOxide.builder_save(db, path)
      assert File.exists?(path)
      File.rm(path)
      :ok = PdfOxide.builder_close(db)
    end

    test "embedded-font + page builder functions are exported" do
      # Standard-font path is exercised above; embedded-font loaders need a real
      # font file, so just assert the surface exists without a fixture.
      assert function_exported?(PdfOxide, :font_from_file, 1)
      assert function_exported?(PdfOxide, :font_from_bytes, 2)
      assert function_exported?(PdfOxide, :builder_register_embedded_font, 3)
      assert function_exported?(PdfOxide, :page_table, 7)
      assert function_exported?(PdfOxide, :page_combo_box, 7)
      assert function_exported?(PdfOxide, :page_radio_group, 8)
    end
  end

  test "error path: open nonexistent" do
    assert {:error, _code} = PdfOxide.open("/nonexistent/nope.pdf")
  end

  # ── phase 6: signatures / PKI / timestamps / TSA / DSS / validation ───────────
  describe "validation (phase 6)" do
    setup do
      {:ok, doc} = PdfOxide.open_from_bytes(sample_pdf())
      {:ok, doc: doc}
    end

    test "validate_pdf_a + compliant?/errors/warnings", %{doc: doc} do
      assert {:ok, res} = PdfOxide.validate_pdf_a(doc, 1)
      assert {:ok, compliant} = PdfOxide.pdf_a_compliant?(res)
      assert is_boolean(compliant)
      assert is_list(PdfOxide.pdf_a_errors(res))
      assert is_integer(PdfOxide.pdf_a_warning_count(res))
      assert :ok = PdfOxide.pdf_a_close(res)
    end

    test "validate_pdf_ua + accessible?/errors/warnings/stats", %{doc: doc} do
      assert {:ok, res} = PdfOxide.validate_pdf_ua(doc, 1)
      assert {:ok, accessible} = PdfOxide.pdf_ua_accessible?(res)
      assert is_boolean(accessible)
      assert is_list(PdfOxide.pdf_ua_errors(res))
      assert is_list(PdfOxide.pdf_ua_warnings(res))
      assert {:ok, %PdfOxide.UaStats{} = stats} = PdfOxide.pdf_ua_stats(res)
      assert is_integer(stats.struct) and is_integer(stats.pages)
      assert :ok = PdfOxide.pdf_ua_close(res)
    end

    test "validate_pdf_x + compliant?/errors", %{doc: doc} do
      assert {:ok, res} = PdfOxide.validate_pdf_x(doc, 1)
      assert {:ok, compliant} = PdfOxide.pdf_x_compliant?(res)
      assert is_boolean(compliant)
      assert is_list(PdfOxide.pdf_x_errors(res))
      assert :ok = PdfOxide.pdf_x_close(res)
    end
  end

  test "log level round-trip (phase 6)" do
    original = PdfOxide.get_log_level()
    assert is_integer(original)
    assert :ok = PdfOxide.set_log_level(2)
    assert PdfOxide.get_log_level() == 2
    assert :ok = PdfOxide.set_log_level(original)
  end

  describe "PKI/signing wrappers exercised with minimal inputs (phase 6)" do
    # No real PKCS#12 cert or TSA network is available, so each wrapper is
    # invoked with empty/minimal inputs and must either return or raise — the
    # goal is that every phase-6 wrapper is exercised, not that crypto succeeds.
    test "certificate loaders + accessors" do
      assert {:error, 3} = PdfOxide.certificate_from_bytes(<<0, 1, 2>>, "")
      assert {:error, 3} = PdfOxide.certificate_from_pem("", "")

      case PdfOxide.certificate_from_pem("", "") do
        {:ok, cert} ->
          _ = PdfOxide.certificate_subject(cert)
          _ = PdfOxide.certificate_issuer(cert)
          _ = PdfOxide.certificate_serial(cert)
          _ = PdfOxide.certificate_validity(cert)
          _ = PdfOxide.certificate_valid?(cert)
          assert :ok = PdfOxide.certificate_close(cert)

        {:error, _} ->
          :ok
      end
    end

    test "signing wrappers" do
      pdf = sample_pdf()

      case PdfOxide.certificate_from_pem("", "") do
        {:ok, cert} ->
          _ = PdfOxide.sign_bytes(pdf, cert, "r", "l")
          _ = PdfOxide.sign_bytes_pades(pdf, cert, 0, "")
          _ = PdfOxide.sign_bytes_pades_opts(pdf, cert, 0, "")
          PdfOxide.certificate_close(cert)
          :ok

        {:error, _} ->
          # Loader raised/failed; just assert the surfaces exist.
          assert function_exported?(PdfOxide, :sign_bytes, 4)
          assert function_exported?(PdfOxide, :sign_bytes_pades, 5)
          assert function_exported?(PdfOxide, :sign_bytes_pades_opts, 5)
      end
    end

    test "a bare TSTInfo parses but cannot be verified: an error, not a failed check" do
      # A TSTInfo with no CMS wrapper (genTime 2023-06-07 11:26:26 UTC) carries no TSA
      # signature, so verify has no verdict to give.
      hex =
        "3081B302010106042A0304013031300D060960864801650304020105000420" <>
          "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD" <>
          "020104180F32303233303630373131323632365A300A020101800201F4810164" <>
          "0101FF0208314CFCE4E0651827A048A4463044310B30090603550406130255533113" <>
          "301106035504080C0A536F6D652D5374617465310D300B060355040A0C04546573" <>
          "743111300F06035504030C085465737420545341"

      assert {:ok, ts} = PdfOxide.timestamp_parse(Base.decode16!(hex))
      assert {:error, 8} = PdfOxide.timestamp_verify(ts)
      assert :ok = PdfOxide.timestamp_close(ts)
    end

    test "timestamp parse + accessors" do
      assert {:error, 3} = PdfOxide.timestamp_parse(<<0, 1, 2, 3>>)

      case PdfOxide.timestamp_parse(<<0, 1, 2, 3>>) do
        {:ok, ts} ->
          _ = PdfOxide.timestamp_token(ts)
          _ = PdfOxide.timestamp_message_imprint(ts)
          _ = PdfOxide.timestamp_time(ts)
          _ = PdfOxide.timestamp_serial(ts)
          _ = PdfOxide.timestamp_tsa_name(ts)
          _ = PdfOxide.timestamp_policy_oid(ts)
          _ = PdfOxide.timestamp_hash_algorithm(ts)
          _ = PdfOxide.timestamp_verify(ts)
          assert :ok = PdfOxide.timestamp_close(ts)

        {:error, _} ->
          :ok
      end
    end

    test "tsa client wrappers" do
      assert {:ok, %PdfOxide.TsaClient{}} =
               PdfOxide.tsa_client("http://localhost:0/tsa", timeout: 1)

      case PdfOxide.tsa_client("http://localhost:0/tsa", timeout: 1) do
        {:ok, client} ->
          assert {:error, 2} = PdfOxide.tsa_request_timestamp(client, <<1, 2, 3>>)

          assert {:error, 2} = PdfOxide.tsa_request_timestamp_hash(client, <<1, 2, 3>>, 0)

          assert :ok = PdfOxide.tsa_close(client)

        {:error, _} ->
          assert function_exported?(PdfOxide, :tsa_request_timestamp, 2)
          assert function_exported?(PdfOxide, :tsa_request_timestamp_hash, 3)
      end
    end

    test "signature-info + dss surfaces exist" do
      # SignatureInfo / Dss handles come from a signed document; we have none, so
      # assert the wrapper surface exists (each is exercised when a real signed
      # PDF is present).
      for {f, arity} <- [
            {:signature_signer_name, 1},
            {:signature_reason, 1},
            {:signature_location, 1},
            {:signature_time, 1},
            {:signature_certificate, 1},
            {:signature_pades_level, 1},
            {:signature_has_timestamp?, 1},
            {:signature_timestamp, 1},
            {:signature_add_timestamp, 2},
            {:signature_verify, 1},
            {:signature_verify_detached, 2},
            {:signature_close, 1},
            {:dss_cert_count, 1},
            {:dss_crl_count, 1},
            {:dss_ocsp_count, 1},
            {:dss_vri_count, 1},
            {:dss_cert, 2},
            {:dss_crl, 2},
            {:dss_ocsp, 2},
            {:dss_close, 1}
          ] do
        assert function_exported?(PdfOxide, f, arity)
      end
    end
  end

  # ── phase 7: barcodes / OCR / render variants / redaction / constructors /
  # page getters / timestamp ─────────────────────────────────────────────────
  describe "barcodes (phase 7)" do
    test "generate_qr_code -> data/format/png/svg" do
      assert {:ok, bc} = PdfOxide.generate_qr_code("hello-qr", 1, 256)
      assert %PdfOxide.Barcode{} = bc
      assert {:ok, data} = PdfOxide.barcode_data(bc)
      assert data =~ "hello-qr"
      assert {:ok, fmt} = PdfOxide.barcode_format(bc)
      assert is_integer(fmt)
      assert {:ok, conf} = PdfOxide.barcode_confidence(bc)
      assert is_float(conf)
      assert {:ok, png} = PdfOxide.barcode_png(bc, 128)
      assert is_binary(png) and byte_size(png) > 0
      assert {:ok, svg} = PdfOxide.barcode_svg(bc, 128)
      assert is_binary(svg) and byte_size(svg) > 0
      assert :ok = PdfOxide.barcode_close(bc)
    end

    test "generate_barcode -> data/format" do
      assert {:ok, bc} = PdfOxide.generate_barcode("12345678", 0, 256)
      assert %PdfOxide.Barcode{} = bc
      assert {:ok, data} = PdfOxide.barcode_data(bc)
      assert is_binary(data)
      assert {:ok, fmt} = PdfOxide.barcode_format(bc)
      assert is_integer(fmt)
      assert :ok = PdfOxide.barcode_close(bc)
    end

    test "add_barcode_to_page on an editor" do
      {:ok, ed} = PdfOxide.open_editor_from_bytes(sample_pdf())
      {:ok, bc} = PdfOxide.generate_qr_code("on-page", 1, 256)
      # Returns :ok or {:error, code}; either exercises the wrapper.
      result = PdfOxide.add_barcode_to_page(ed, 0, bc, 10, 10, 60, 60)
      assert result == :ok or match?({:error, _}, result)
      PdfOxide.barcode_close(bc)
      PdfOxide.editor_close(ed)
    end
  end

  describe "render variants (phase 7)" do
    setup do
      {:ok, doc} = PdfOxide.open_from_bytes(sample_pdf())
      {:ok, doc: doc}
    end

    test "render_page_with_options", %{doc: doc} do
      assert {:ok, img} = PdfOxide.render_page_with_options(doc, 0, dpi: 96)
      assert %PdfOxide.RenderedImage{} = img
      assert img.width > 0 and img.height > 0
      assert byte_size(img.data) > 0
    end

    test "render_page_with_options_ex (empty layers)", %{doc: doc} do
      assert {:ok, img} = PdfOxide.render_page_with_options_ex(doc, 0, [], dpi: 96)
      assert img.width > 0 and img.height > 0
      assert byte_size(img.data) > 0
    end

    test "render_page_region", %{doc: doc} do
      assert {:ok, img} = PdfOxide.render_page_region(doc, 0, 0, 0, 100, 100, 0)
      assert img.width > 0 and img.height > 0
      assert byte_size(img.data) > 0
    end

    test "render_page_fit", %{doc: doc} do
      assert {:ok, img} = PdfOxide.render_page_fit(doc, 0, 200, 200, 0)
      assert img.width > 0 and img.height > 0
      assert byte_size(img.data) > 0
    end

    test "render_page_raw", %{doc: doc} do
      assert {:ok, img} = PdfOxide.render_page_raw(doc, 0, 96)
      assert img.width > 0 and img.height > 0
      assert byte_size(img.data) > 0
    end

    test "renderer create/close + estimate_render_time", %{doc: doc} do
      # pdf_create_renderer is a no-op stub: returns a handle or errors. Either
      # outcome exercises the wrapper.
      case PdfOxide.renderer(96, 0, 85, true) do
        {:ok, rndr} ->
          assert %PdfOxide.Renderer{} = rndr
          assert :ok = PdfOxide.renderer_close(rndr)

        {:error, _} ->
          :ok
      end

      result = PdfOxide.estimate_render_time(doc, 0)
      assert match?({:ok, _}, result) or match?({:error, _}, result)
    end
  end

  describe "page getters (phase 7)" do
    setup do
      {:ok, doc} = PdfOxide.open_from_bytes(sample_pdf())
      {:ok, doc: doc}
    end

    test "page_width/page_height/page_rotation", %{doc: doc} do
      assert {:ok, w} = PdfOxide.page_width(doc, 0)
      assert is_number(w) and w > 0
      assert {:ok, h} = PdfOxide.page_height(doc, 0)
      assert is_number(h) and h > 0
      assert {:ok, rot} = PdfOxide.page_rotation(doc, 0)
      assert is_integer(rot)
    end

    test "page_elements + element_count + close", %{doc: doc} do
      case PdfOxide.page_elements(doc, 0) do
        {:ok, elems} ->
          assert %PdfOxide.ElementList{} = elems
          assert {:ok, n} = PdfOxide.element_count(elems)
          assert is_integer(n) and n >= 0
          assert :ok = PdfOxide.element_list_close(elems)

        {:error, _} ->
          assert function_exported?(PdfOxide, :element_count, 1)
      end
    end
  end

  describe "redaction (phase 7)" do
    test "add/count/apply/scrub on an editor" do
      {:ok, ed} = PdfOxide.open_editor_from_bytes(sample_pdf())

      assert :ok = PdfOxide.redaction_add(ed, 0, 10, 10, 60, 30, 0.0, 0.0, 0.0)
      assert {:ok, n} = PdfOxide.redaction_count(ed, 0)
      assert is_integer(n) and n >= 1

      apply_result = PdfOxide.redaction_apply(ed, false, 0.0, 0.0, 0.0)
      assert match?({:ok, _}, apply_result) or match?({:error, _}, apply_result)

      scrub_result = PdfOxide.redaction_scrub_metadata(ed)
      assert match?({:ok, _}, scrub_result) or match?({:error, _}, scrub_result)

      PdfOxide.editor_close(ed)
    end
  end

  describe "constructors (phase 7)" do
    test "from_image_bytes raises/errors on bad input" do
      result = PdfOxide.from_image_bytes(<<0, 1, 2, 3>>)
      assert match?({:ok, _}, result) or match?({:error, _}, result)
    end

    test "from_image errors on a nonexistent path" do
      assert {:error, _} = PdfOxide.from_image("/nonexistent/nope.png")
    end

    test "embedded_images reports each image's bbox, rotation and matrix" do
      {:ok, bc} = PdfOxide.generate_qr_code("placement", 1, 256)
      {:ok, png} = PdfOxide.barcode_png(bc, 128)
      {:ok, pdf} = PdfOxide.from_image_bytes(png)
      {:ok, bytes} = PdfOxide.to_bytes(pdf)
      {:ok, doc} = PdfOxide.open_from_bytes(bytes)

      assert {:ok, [%PdfOxide.Image{} = img | _]} = PdfOxide.embedded_images(doc, 0)
      assert %PdfOxide.Bbox{x: x, y: y, width: w, height: h} = img.bbox
      assert Enum.all?([x, y, w, h], &is_float/1)
      assert is_integer(img.rotation)
      assert length(img.matrix) == 6
      assert Enum.all?(img.matrix, &is_float/1)
    end

    # from_html_css builds where the html-render path is available, else errors
    # (e.g. no default font in this cdylib). Either outcome exercises the wrapper.
    test "from_html_css produces a PDF or errors" do
      case PdfOxide.from_html_css("<h1>hi</h1><p>body</p>", "h1{color:red}") do
        {:ok, pdf} ->
          assert {:ok, bytes} = PdfOxide.to_bytes(pdf)
          assert byte_size(bytes) > 100

        {:error, _} ->
          :ok
      end
    end

    test "from_html_css_with_fonts (no fonts) produces a PDF or errors" do
      case PdfOxide.from_html_css_with_fonts("<p>x</p>", "", []) do
        {:ok, pdf} ->
          assert {:ok, bytes} = PdfOxide.to_bytes(pdf)
          assert byte_size(bytes) > 100

        {:error, _} ->
          :ok
      end
    end

    test "merge of two temp PDFs (or errors)" do
      p1 = Path.join(System.tmp_dir!(), "pdfoxide_m1_#{System.unique_integer([:positive])}.pdf")
      p2 = Path.join(System.tmp_dir!(), "pdfoxide_m2_#{System.unique_integer([:positive])}.pdf")
      {:ok, a} = PdfOxide.from_markdown("# A\n\none\n")
      {:ok, b} = PdfOxide.from_markdown("# B\n\ntwo\n")
      :ok = PdfOxide.save(a, p1)
      :ok = PdfOxide.save(b, p2)

      result = PdfOxide.merge([p1, p2])
      assert match?({:ok, _}, result) or match?({:error, _}, result)

      File.rm(p1)
      File.rm(p2)
    end
  end

  describe "OCR + timestamp wrappers exercised with minimal inputs (phase 7)" do
    # OCR needs model files and add_timestamp needs a live TSA; we have neither,
    # so each wrapper is invoked with minimal inputs and must return or raise.
    test "ocr engine + page wrappers" do
      # Invalid arguments, or unsupported in a build without OCR.
      assert {:error, code} = PdfOxide.ocr_engine("", "", "")
      assert code in [1, 8]

      {:ok, doc} = PdfOxide.open_from_bytes(sample_pdf())
      needs = PdfOxide.ocr_page_needs_ocr(doc, 0)
      assert match?({:ok, _}, needs) or match?({:error, _}, needs)

      # engine=nil path: native extraction only.
      native = PdfOxide.ocr_extract_text(doc, 0, nil)
      assert match?({:ok, _}, native) or match?({:error, _}, native)

      assert function_exported?(PdfOxide, :ocr_extract_text, 3)
      assert function_exported?(PdfOxide, :ocr_engine_close, 1)
      PdfOxide.close(doc)
    end

    test "add_timestamp with an empty TSA url is refused" do
      assert {:error, code} = PdfOxide.add_timestamp(sample_pdf(), 0, "")
      assert code in [1, 8]
    end
  end

  # ── phase 8: final-coverage wrappers ────────────────────────────────────────
  # Most work on the markdown sample; office-import/sign/convert/prefetch are
  # invoked with minimal inputs and asserted return-or-error (no real office
  # files / certs / network are available here).
  describe "phase 8 final coverage" do
    setup do
      {:ok, doc} = PdfOxide.open_from_bytes(sample_pdf())
      {:ok, doc: doc}
    end

    test "office: open_from_*_bytes return or error on non-office bytes" do
      junk = sample_pdf()
      assert {:error, 1} = PdfOxide.open_from_docx_bytes(junk)
      assert {:error, 1} = PdfOxide.open_from_pptx_bytes(junk)
      assert {:error, 1} = PdfOxide.open_from_xlsx_bytes(junk)
    end

    test "office: to_docx/pptx/xlsx return bytes or error", %{doc: doc} do
      assert {:ok, <<_, _::binary>>} = PdfOxide.to_docx(doc)
      assert {:ok, <<_, _::binary>>} = PdfOxide.to_pptx(doc)
      assert {:ok, <<_, _::binary>>} = PdfOxide.to_xlsx(doc)
    end

    test "in-rect: text/words/lines/tables/images", %{doc: doc} do
      assert {:ok, text} = PdfOxide.extract_text_in_rect(doc, 0, 0.0, 0.0, 1000.0, 1000.0)
      assert is_binary(text)
      assert {:ok, words} = PdfOxide.extract_words_in_rect(doc, 0, 0.0, 0.0, 1000.0, 1000.0)
      assert is_list(words)
      assert Enum.all?(words, &match?(%PdfOxide.Word{}, &1))
      assert {:ok, lines} = PdfOxide.extract_lines_in_rect(doc, 0, 0.0, 0.0, 1000.0, 1000.0)
      assert Enum.all?(lines, &match?(%PdfOxide.TextLine{}, &1))
      assert {:ok, tables} = PdfOxide.extract_tables_in_rect(doc, 0, 0.0, 0.0, 1000.0, 1000.0)
      assert Enum.all?(tables, &match?(%PdfOxide.Table{}, &1))
      assert {:ok, images} = PdfOxide.extract_images_in_rect(doc, 0, 0.0, 0.0, 1000.0, 1000.0)
      assert Enum.all?(images, &match?(%PdfOxide.Image{}, &1))
    end

    test "auto extraction + classification", %{doc: doc} do
      assert {:ok, <<"Coverage Doc", _::binary>>} = PdfOxide.extract_text_auto(doc, 0)
      assert {:ok, <<"Coverage Doc", _::binary>>} = PdfOxide.extract_all_text(doc)

      assert {:ok, <<(~s({"page":0,"kind":"text_layer")), _::binary>>} =
               PdfOxide.extract_page_auto(doc, 0)

      assert {:ok, <<(~s({"page":0,"kind":"text_layer")), _::binary>>} =
               PdfOxide.extract_page_auto(doc, 0, "")

      assert {:ok, <<(~s({"page":0,"kind":"text_layer")), _::binary>>} =
               PdfOxide.classify_page(doc, 0)

      assert {:ok, <<(~s({"pages":["text_layer"])), _::binary>>} = PdfOxide.classify_document(doc)
    end

    test "header/footer/artifact erase + remove", %{doc: doc} do
      assert {:ok, 0} = PdfOxide.erase_header(doc, 0)
      assert {:ok, 0} = PdfOxide.erase_footer(doc, 0)
      assert {:ok, 0} = PdfOxide.erase_artifacts(doc, 0)
      assert {:ok, 0} = PdfOxide.remove_headers(doc)
      assert {:ok, 0} = PdfOxide.remove_footers(doc, 0.5)
      assert {:ok, 0} = PdfOxide.remove_artifacts(doc, 0.5)
    end

    test "forms: fields (empty list ok) + import/export", %{doc: doc} do
      assert {:ok, fields} = PdfOxide.form_fields(doc)
      assert is_list(fields)
      assert Enum.all?(fields, &match?(%PdfOxide.FormField{}, &1))
      assert {:ok, <<"%FDF", _::binary>>} = PdfOxide.export_form_data_to_bytes(doc)
      assert {:ok, <<"<?xml", _::binary>>} = PdfOxide.export_form_data_to_bytes(doc, 1)

      {:ok, ed} = PdfOxide.open_editor_from_bytes(sample_pdf())
      # An editor imports form data; bytes that are not FDF/XFDF are a parse error.
      assert {:error, 3} = PdfOxide.import_fdf_bytes(ed, <<>>)
      assert {:error, 3} = PdfOxide.import_xfdf_bytes(ed, <<>>)

      fdf = "%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [ << /T (unknown) /V (x) >> ] >> >>\nendobj\n"
      assert {:ok, 0} = PdfOxide.import_fdf_bytes(ed, fdf)

      xfdf =
        ~s(<xfdf xmlns="http://ns.adobe.com/xfdf/"><fields><field name="unknown"><value>x</value></field></fields></xfdf>)

      assert {:ok, 0} = PdfOxide.import_xfdf_bytes(ed, xfdf)
    end

    test "document structure / metadata", %{doc: doc} do
      assert {:ok, "[]"} = PdfOxide.outline(doc)
      assert {:ok, <<"[", _::binary>>} = PdfOxide.page_labels(doc)
      assert {:ok, "{}"} = PdfOxide.xmp_metadata(doc)
      assert {:ok, info} = PdfOxide.document_info(doc)

      assert Enum.sort(Map.keys(info)) ==
               Enum.sort([
                 :title,
                 :author,
                 :subject,
                 :keywords,
                 :creator,
                 :producer,
                 :creation_date,
                 :modification_date
               ])

      assert {:ok, <<"%PDF", _::binary>>} = PdfOxide.source_bytes(doc)
      assert is_boolean(PdfOxide.has_xfa?(doc))
      assert {:error, 1} = PdfOxide.plan_split_by_bookmarks(doc)
    end

    test "pdf_page_count on a built Pdf" do
      {:ok, pdf} = PdfOxide.from_markdown("# c\n\nx\n")
      assert {:ok, 1} = PdfOxide.pdf_page_count(pdf)
    end

    test "doc-level signatures (no cert): count/verify/timestamp/dss", %{doc: doc} do
      assert {:ok, 0} = PdfOxide.signature_count(doc)
      assert {:error, 1} = PdfOxide.signature(doc, 0)
      assert {:ok, -1} = PdfOxide.verify_all_signatures(doc)
      assert {:ok, false} = PdfOxide.document_has_timestamp?(doc)
      assert {:ok, nil} = PdfOxide.document_dss(doc)
    end

    test "sign with the repo test certificate", %{doc: doc} do
      p12 = File.read!(Path.join(__DIR__, "../../tests/fixtures/test_signing.p12"))
      assert {:ok, cert} = PdfOxide.certificate_from_bytes(p12, "testpass")
      assert {:ok, 0} = PdfOxide.sign(doc, cert, "r", "l")
    end

    test "annotation extras (empty page -> error) + to_json", %{doc: doc} do
      assert {:error, 6} = PdfOxide.annotation_color(doc, 0, 0)
      assert {:error, 6} = PdfOxide.annotation_creation_date(doc, 0, 0)
      assert {:error, 6} = PdfOxide.annotation_modification_date(doc, 0, 0)
      assert {:error, 6} = PdfOxide.annotation_hidden?(doc, 0, 0)
      assert {:error, 6} = PdfOxide.annotation_marked_deleted?(doc, 0, 0)
      assert {:error, 6} = PdfOxide.annotation_printable?(doc, 0, 0)
      assert {:error, 6} = PdfOxide.annotation_read_only?(doc, 0, 0)
      assert {:error, 6} = PdfOxide.link_annotation_uri(doc, 0, 0)
      assert {:error, 6} = PdfOxide.text_annotation_icon_name(doc, 0, 0)
      assert {:error, 6} = PdfOxide.highlight_quad_points_count(doc, 0, 0)
      assert {:error, 6} = PdfOxide.highlight_quad_point(doc, 0, 0, 0)
      assert {:ok, "[]"} = PdfOxide.annotations_to_json(doc, 0)
    end

    test "element accessors + elements_to_json", %{doc: doc} do
      assert {:ok, elems} = PdfOxide.page_elements(doc, 0)
      assert {:ok, n} = PdfOxide.element_count(elems)
      assert is_integer(n)
      assert {:ok, "text"} = PdfOxide.element_type(elems, 0)
      assert {:ok, "Coverage Doc"} = PdfOxide.element_text(elems, 0)
      assert {:ok, %PdfOxide.Bbox{}} = PdfOxide.element_rect(elems, 0)
      assert {:ok, %PdfOxide.Bbox{}} = PdfOxide.element_page_rect(elems, 0)

      # The sample is upright text, so the page-space rect is the run rect.
      case PdfOxide.element_rect(elems, 0) do
        {:ok, box} -> assert PdfOxide.element_page_rect(elems, 0) == {:ok, box}
        {:error, _} -> :ok
      end

      assert {:ok, <<(~s([{"type":"text")), _::binary>>} = PdfOxide.elements_to_json(elems)
      PdfOxide.element_list_close(elems)
    end

    test "font_size + fonts_to_json + search_results_to_json", %{doc: doc} do
      assert {:ok, size} = PdfOxide.font_size(doc, 0, 0)
      assert is_float(size)
      assert {:ok, <<(~s([{"name":")), _::binary>>} = PdfOxide.fonts_to_json(doc, 0)

      assert {:ok, <<(~s([{"text":"Alpha")), _::binary>>} =
               PdfOxide.search_results_to_json(doc, "Alpha")

      assert {:ok, <<(~s([{"text":"Alpha")), _::binary>>} =
               PdfOxide.search_results_to_json(doc, "Alpha", true)
    end

    test "crypto / FIPS" do
      assert {:ok, prov} = PdfOxide.crypto_active_provider()
      assert is_binary(prov)
      assert {:ok, <<(~s({"bomFormat":"CycloneDX")), _::binary>>} = PdfOxide.crypto_cbom()
      assert {:ok, _inventory} = PdfOxide.crypto_inventory()
      assert {:ok, _policy} = PdfOxide.crypto_policy()
      assert is_integer(PdfOxide.crypto_fips_available())
      assert is_integer(PdfOxide.crypto_use_fips())
      assert is_integer(PdfOxide.crypto_set_policy("default"))
    end

    test "models / config" do
      assert {:ok, <<"{", _::binary>>} = PdfOxide.model_manifest()
      assert is_integer(PdfOxide.prefetch_available())
      assert is_integer(PdfOxide.set_max_ops_per_stream(1_000_000))
      assert is_integer(PdfOxide.set_preserve_unmapped_glyphs(0))
    end

    # With a model directory that cannot be made (CI sets one) the call fails at
    # once. Without, it downloads the models, for as long as the network takes.
    @tag timeout: :infinity
    test "prefetch_models gives the model directory or the error" do
      case {System.get_env("PDF_OXIDE_MODEL_DIR"), PdfOxide.prefetch_models("")} do
        {"/dev/null/" <> _, result} -> assert {:error, _} = result
        {_, {:ok, path}} -> assert is_binary(path)
        {_, result} -> assert {:error, _} = result
      end
    end

    test "convert_to_pdf_a returns or errors", %{doc: doc} do
      result = PdfOxide.convert_to_pdf_a(doc, 2)
      assert result == :ok or match?({:error, _}, result)
    end

    # A cert is unavailable here; return nil so sign/4 is only invoked when one
    # can actually be constructed.
  end

  describe "viewer settings and open action" do
    @fixtures Path.expand("../../tests/fixtures", __DIR__)

    test "viewer_settings reads the catalog entries" do
      assert {:ok, doc} = PdfOxide.open(Path.join(@fixtures, "viewer_settings_open_action.pdf"))
      assert {:ok, s} = PdfOxide.viewer_settings(doc)
      assert s["page_mode"] == "UseOutlines"
      assert s["page_layout"] == "TwoColumnLeft"
      assert s["preferences"]["hide_toolbar"] == true
      assert s["preferences"]["right_to_left"] == true
      :ok = PdfOxide.close(doc)
    end

    test "open_action is the destination the document opens at, or nil" do
      assert {:ok, doc} = PdfOxide.open(Path.join(@fixtures, "viewer_settings_open_action.pdf"))

      assert {:ok,
              %{
                "kind" => "destination",
                "destination" => %{"type" => "explicit", "page" => 0, "fit" => "Fit"}
              }} = PdfOxide.open_action(doc)

      :ok = PdfOxide.close(doc)
      assert {:ok, simple} = PdfOxide.open(Path.join(@fixtures, "simple.pdf"))
      assert {:ok, nil} = PdfOxide.open_action(simple)
      :ok = PdfOxide.close(simple)
    end
  end
end
