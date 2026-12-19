// 07 — Forms and annotations (Java)
//
// Lists the form fields of a PDF and the annotations of each page.
//
//   javac -cp pdf_oxide.jar FormsAnnotations.java
//   java  -cp pdf_oxide.jar:. FormsAnnotations ../../../tests/fixtures/simple.pdf

import fyi.oxide.pdf.PdfDocument;
import fyi.oxide.pdf.annotation.Annotation;
import fyi.oxide.pdf.form.FormField;
import java.util.List;

public final class FormsAnnotations {
    public static void main(String[] args) {
        if (args.length < 1) {
            System.err.println("usage: java FormsAnnotations <pdf>");
            System.exit(1);
        }
        try (PdfDocument doc = PdfDocument.open(args[0])) {
            List<FormField> fields = doc.formFields();
            System.out.println("Form fields: " + fields.size());
            for (FormField f : fields) {
                System.out.println("  " + f.name() + " (" + f.type() + ") = " + f.value().orElse(""));
            }
            for (int i = 0; i < doc.pageCount(); i++) {
                List<Annotation> annots = doc.page(i).annotations();
                System.out.println("Page " + (i + 1) + " annotations: " + annots.size());
                for (Annotation a : annots) {
                    System.out.println("  " + a.type() + " at " + a.bbox() + ": " + a.contents().orElse(""));
                }
            }
        }
    }
}
