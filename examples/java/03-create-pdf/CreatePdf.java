// 03 — Create a PDF (Java)
//
// Builds a PDF from Markdown, writes it, and reads it back.
//
//   javac -cp pdf_oxide.jar CreatePdf.java
//   java  -cp pdf_oxide.jar:. CreatePdf [out.pdf]

import fyi.oxide.pdf.Pdf;
import fyi.oxide.pdf.PdfDocument;
import java.nio.file.Path;

public final class CreatePdf {
    public static void main(String[] args) {
        Path out = Path.of(args.length > 0 ? args[0] : "created.pdf");
        String markdown = "# Hello from pdf_oxide\n\nThis PDF was built from **Markdown**.\n";
        try (Pdf pdf = Pdf.fromMarkdown(markdown)) {
            pdf.saveTo(out);
        }
        System.out.println("Created: " + out);
        try (PdfDocument doc = PdfDocument.open(out)) {
            System.out.println("Pages: " + doc.pageCount());
            System.out.println("Text: " + doc.extractText(0).trim());
        }
    }
}
