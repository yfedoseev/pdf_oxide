// 06 — Edit a document (Java)
//
// Prints the document information, redacts a region of the first page
// (the content under it is removed, not covered), and saves the result.
//
//   javac -cp pdf_oxide.jar EditDocument.java
//   java  -cp pdf_oxide.jar:. EditDocument ../../../tests/fixtures/simple.pdf edited.pdf

import fyi.oxide.pdf.DocumentEditor;
import fyi.oxide.pdf.PdfDocument;
import fyi.oxide.pdf.geometry.BBox;
import fyi.oxide.pdf.metadata.DocumentInfo;
import fyi.oxide.pdf.redaction.RedactResult;
import java.nio.file.Path;

public final class EditDocument {
    public static void main(String[] args) {
        if (args.length < 2) {
            System.err.println("usage: java EditDocument <in.pdf> <out.pdf>");
            System.exit(1);
        }
        try (PdfDocument doc = PdfDocument.open(args[0])) {
            DocumentInfo info = doc.documentInfo();
            System.out.println("Title:    " + info.title().orElse("(none)"));
            System.out.println("Author:   " + info.author().orElse("(none)"));
            System.out.println("Producer: " + info.producer().orElse("(none)"));
        }
        Path out = Path.of(args[1]);
        try (DocumentEditor editor = DocumentEditor.open(args[0])) {
            // The region covers the first line of the sample document.
            editor.addRedaction(0, new BBox(90, 690, 240, 730));
            RedactResult result = editor.applyRedactionsDestructive();
            System.out.println("Redacted regions: " + result.regionsApplied());
            editor.saveTo(out);
        }
        try (PdfDocument edited = PdfDocument.open(out)) {
            System.out.println("Saved " + out + " (" + edited.pageCount() + " pages)");
        }
    }
}
