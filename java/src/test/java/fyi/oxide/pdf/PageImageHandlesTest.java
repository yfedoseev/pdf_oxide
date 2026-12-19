package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import fyi.oxide.pdf.geometry.BBox;
import fyi.oxide.pdf.image.ImageHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;

/**
 * The images a page paints are listed with their size and placement without
 * decoding them. Surface only: the reading is tested in Rust.
 */
class PageImageHandlesTest {

    private static byte[] fixture() throws Exception {
        Path dir = Path.of("").toAbsolutePath();
        while (dir != null) {
            Path candidate = dir.resolve("tests/fixtures/image_placements.pdf");
            if (Files.exists(candidate)) {
                return Files.readAllBytes(candidate);
            }
            dir = dir.getParent();
        }
        throw new IllegalStateException("image_placements.pdf not found");
    }

    @Test
    void imageHandlesListThePaintedImages() throws Exception {
        try (PdfDocument doc = PdfDocument.open(fixture())) {
            List<ImageHandle> got = doc.page(0).imageHandles();
            assertThat(got).hasSize(3);
            ImageHandle first = got.get(0);
            assertThat(first.width()).isEqualTo(16);
            assertThat(first.height()).isEqualTo(16);
            assertThat(first.colorSpace()).isEqualTo("DeviceGray");
            assertThat(first.bitsPerComponent()).isEqualTo(8);
            assertThat(first.matrix()).containsExactly(200, 0, 0, 100, 50, 60);
            assertThat(first.bbox()).isEqualTo(new BBox(50, 60, 250, 160));
            assertThat(got.get(1).rotation()).isEqualTo(90);
            assertThat(first.isInline()).isFalse();
            assertThat(got.get(2).isInline()).isTrue();
            assertThatThrownBy(() -> doc.page(9).imageHandles()).isInstanceOf(RuntimeException.class);
        }
    }
}
