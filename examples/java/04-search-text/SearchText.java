// 04 — Search text (Java)
//
// Finds every occurrence of a term and prints where each one is.
//
//   javac -cp pdf_oxide.jar SearchText.java
//   java  -cp pdf_oxide.jar:. SearchText ../../../tests/fixtures/simple.pdf PDF

import fyi.oxide.pdf.PdfDocument;
import fyi.oxide.pdf.search.SearchMatch;
import java.util.List;

public final class SearchText {
    public static void main(String[] args) {
        if (args.length < 2) {
            System.err.println("usage: java SearchText <pdf> <term>");
            System.exit(1);
        }
        try (PdfDocument doc = PdfDocument.open(args[0])) {
            List<SearchMatch> matches = doc.search(args[1]);
            System.out.println("Matches for \"" + args[1] + "\": " + matches.size());
            for (SearchMatch m : matches) {
                System.out.println("  page " + (m.pageIndex() + 1) + ": \"" + m.text() + "\" at " + m.bbox());
            }
        }
    }
}
