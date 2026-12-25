/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * A page with more elements than a JNI local-reference table holds is read
 * whole. The native list builders kept every element's references alive until
 * the call returned, so a dense page (a broadsheet, an OCR layer) exceeded
 * the table: a fatal error on Android, a capacity warning under
 * {@code -Xcheck:jni}.
 */
class DensePageTest {

    private static final int WORDS = 70_000;

    /** One page of {@code WORDS} two-letter words in 1 pt type. */
    private static byte[] densePage() {
        StringBuilder content = new StringBuilder("BT /F1 1 Tf\n");
        int perLine = 500;
        for (int line = 0; line * perLine < WORDS; line++) {
            content.append("1 0 0 1 10 ").append(780 - line * 2).append(" Tm (");
            for (int w = 0; w < perLine && line * perLine + w < WORDS; w++) {
                content.append("ab ");
            }
            content.append(") Tj\n");
        }
        content.append("ET\n");
        String stream = content.toString();
        List<String> objects = new ArrayList<>();
        objects.add("<< /Type /Catalog /Pages 2 0 R >>");
        objects.add("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        objects.add("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1600 800] /Contents 4 0 R "
                + "/Resources << /Font << /F1 5 0 R >> >> >>");
        objects.add("<< /Length " + stream.length() + " >>\nstream\n" + stream + "endstream");
        objects.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
        StringBuilder pdf = new StringBuilder("%PDF-1.7\n");
        List<Integer> offsets = new ArrayList<>();
        for (int i = 0; i < objects.size(); i++) {
            offsets.add(pdf.length());
            pdf.append(i + 1).append(" 0 obj\n").append(objects.get(i)).append("\nendobj\n");
        }
        int xref = pdf.length();
        int n = objects.size() + 1;
        pdf.append("xref\n0 ").append(n).append("\n0000000000 65535 f \n");
        for (int off : offsets) {
            pdf.append(String.format("%010d 00000 n \n", off));
        }
        pdf.append("trailer\n<< /Size ")
                .append(n)
                .append(" /Root 1 0 R >>\nstartxref\n")
                .append(xref)
                .append("\n%%EOF\n");
        return pdf.toString().getBytes(StandardCharsets.ISO_8859_1);
    }

    @Test
    void aPageWithMoreWordsThanTheLocalReferenceTableIsReadWhole() {
        try (PdfDocument doc = PdfDocument.open(densePage())) {
            PdfPage page = doc.page(0);
            assertThat(page.words()).hasSizeGreaterThanOrEqualTo(WORDS);
            assertThat(page.chars()).hasSizeGreaterThanOrEqualTo(2 * WORDS);
        }
    }
}
