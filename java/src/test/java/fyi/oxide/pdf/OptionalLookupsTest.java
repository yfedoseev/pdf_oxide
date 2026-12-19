package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import fyi.oxide.pdf.diagnostic.PdfWarning;
import fyi.oxide.pdf.geometry.Color;
import fyi.oxide.pdf.text.TextStyle;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;

/** A value that is normally absent is read as an {@code Optional}, not as {@code null}. */
class OptionalLookupsTest {

    @Test
    void aSpanStyleWithoutAFontNameReadsAsEmpty() {
        TextStyle none = new TextStyle(null, 10, Color.BLACK, false, false);
        TextStyle named = new TextStyle("Helvetica", 10, Color.BLACK, false, false);
        assertThat(none.fontName()).isEqualTo(Optional.empty());
        assertThat(named.fontName()).contains("Helvetica");
    }

    @Test
    void aDocumentScopedWarningHasNoPageAndAPageWarningHasOne() {
        PdfWarning document = new PdfWarning("xref_recovery", null, "rebuilt", null);
        PdfWarning page = new PdfWarning("spec_violation", 3, "bad operand", "8.4.1");
        assertThat(document.pageIndex()).isEqualTo(OptionalInt.empty());
        assertThat(document.specClause()).isEqualTo(Optional.empty());
        assertThat(page.pageIndex()).isEqualTo(OptionalInt.of(3));
        assertThat(page.specClause()).contains("8.4.1");
    }
}
