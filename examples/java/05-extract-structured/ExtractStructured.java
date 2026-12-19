// 05 — Extract structured content (Java)
//
// Prints the first words of each page with their positions, and the tables
// found on each page.
//
//   javac -cp pdf_oxide.jar ExtractStructured.java
//   java  -cp pdf_oxide.jar:. ExtractStructured ../../../tests/fixtures/simple.pdf

import fyi.oxide.pdf.PdfDocument;
import fyi.oxide.pdf.PdfPage;
import fyi.oxide.pdf.table.Table;
import fyi.oxide.pdf.text.TextWord;
import java.util.List;

public final class ExtractStructured {
    public static void main(String[] args) {
        if (args.length < 1) {
            System.err.println("usage: java ExtractStructured <pdf>");
            System.exit(1);
        }
        try (PdfDocument doc = PdfDocument.open(args[0])) {
            int pages = doc.pageCount();
            System.out.println("Pages: " + pages);
            for (int i = 0; i < pages; i++) {
                PdfPage page = doc.page(i);
                List<TextWord> words = page.words();
                System.out.println("--- Page " + (i + 1) + ": " + words.size() + " words ---");
                for (TextWord w : words.subList(0, Math.min(5, words.size()))) {
                    System.out.println("  \"" + w.text() + "\" at " + w.bbox());
                }
                List<Table> tables = page.tables();
                System.out.println("  tables: " + tables.size());
                for (Table t : tables) {
                    System.out.println("    " + t.rows() + " x " + t.cols() + " at " + t.bbox());
                }
            }
        }
    }
}
