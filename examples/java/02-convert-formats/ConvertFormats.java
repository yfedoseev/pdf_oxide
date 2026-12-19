// 02 — Convert formats (Java)
//
// Converts the first page of a PDF to Markdown, HTML and plain text.
//
//   javac -cp pdf_oxide.jar ConvertFormats.java
//   java  -cp pdf_oxide.jar:. ConvertFormats ../../../tests/fixtures/simple.pdf

import fyi.oxide.pdf.PdfDocument;
import java.util.Map;

public final class ConvertFormats {
    public static void main(String[] args) {
        if (args.length < 1) {
            System.err.println("usage: java ConvertFormats <pdf>");
            System.exit(1);
        }
        try (PdfDocument doc = PdfDocument.open(args[0])) {
            System.out.println("Pages: " + doc.pageCount());
            System.out.println("--- Markdown (page 1) ---");
            System.out.println(doc.toMarkdown(0));
            System.out.println("--- HTML (page 1) ---");
            System.out.println(doc.toHtml(0));
            System.out.println("--- Plain text (page 1) ---");
            System.out.println(doc.toPlainText(0, Map.of()));
        }
    }
}
