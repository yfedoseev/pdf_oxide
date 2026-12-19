package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import fyi.oxide.pdf.geometry.BBox;
import fyi.oxide.pdf.search.SearchMatch;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * A search match carries the box of each text run it touches and whether those
 * boxes were measured. Surface only: the measuring is tested in Rust.
 */
class SearchMatchRunBoxesTest {

    @Test
    void aMatchAcrossTwoLinesHasABoxOnEachLine() {
        try (Pdf pdf = Pdf.fromText("One Two\nThree Four");
                PdfDocument doc = PdfDocument.open(pdf.save())) {
            List<SearchMatch> hits = doc.search("Two Three", false, false, 0);
            assertThat(hits).hasSize(1);
            SearchMatch m = hits.get(0);
            assertThat(m.spanBoxes()).hasSize(2);
            for (BBox b : m.spanBoxes()) {
                assertThat(b.width()).isPositive();
                assertThat(b.x0()).isGreaterThanOrEqualTo(m.bbox().x0() - 0.01);
                assertThat(b.x1()).isLessThanOrEqualTo(m.bbox().x1() + 0.01);
            }
            assertThat(m.bboxFromGlyphs()).isTrue();
        }
    }

    @Test
    void aMatchBuiltWithOneBoxHasThatBox() {
        BBox box = new BBox(1, 2, 3, 4);
        SearchMatch m = new SearchMatch(0, box, "x");
        assertThat(m.spanBoxes()).containsExactly(box);
        assertThat(m.bboxFromGlyphs()).isFalse();
    }
}
