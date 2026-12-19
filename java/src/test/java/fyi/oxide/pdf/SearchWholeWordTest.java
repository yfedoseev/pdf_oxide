package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;

import fyi.oxide.pdf.search.SearchOptions;
import org.junit.jupiter.api.Test;

/** The options overload of search honours every option, whole-word included. */
class SearchWholeWordTest {

    private static PdfDocument sample() {
        try (Pdf pdf = Pdf.fromText("cat category catalog cat")) {
            return PdfDocument.open(pdf.save());
        }
    }

    @Test
    void wholeWordMatchesOnlyTheStandaloneWord() {
        try (PdfDocument doc = sample()) {
            assertThat(doc.search("cat", SearchOptions.builder().build())).hasSize(4);
            assertThat(doc.search(
                            "cat", SearchOptions.builder().withWholeWord(true).build()))
                    .hasSize(2);
        }
    }

    @Test
    void thePositionalOverloadStillMatchesInsideWords() {
        try (PdfDocument doc = sample()) {
            assertThat(doc.search("cat", true, false, 0)).hasSize(4);
        }
    }

    @Test
    void wholeWordAppliesToEveryAlternativeOfARegex() {
        try (Pdf pdf = Pdf.fromText("cat hotdog category dog");
                PdfDocument doc = PdfDocument.open(pdf.save())) {
            SearchOptions options =
                    SearchOptions.builder().withRegex(true).withWholeWord(true).build();
            assertThat(doc.search("cat|dog", options)).hasSize(2);
        }
    }
}
