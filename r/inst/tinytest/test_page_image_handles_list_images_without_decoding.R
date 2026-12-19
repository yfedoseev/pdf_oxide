# The images a page paints are listed with their size and placement without
# decoding them. Surface only: the reading is tested in Rust.
library(pdfoxide)

fixture <- normalizePath(file.path("..", "..", "..", "tests", "fixtures", "image_placements.pdf"),
                         mustWork = FALSE)
if (!file.exists(fixture)) exit_file("the repository's image_placements.pdf fixture is not present")

doc <- pdf_open(fixture)
got <- pdf_page_image_handles(doc, 0)
expect_equal(length(got), 3L)
first <- got[[1]]
expect_equal(first$width, 16L)
expect_equal(first$height, 16L)
expect_equal(first$bits_per_component, 8L)
expect_equal(first$colorspace, "DeviceGray")
expect_equal(first$matrix, c(200, 0, 0, 100, 50, 60))
expect_equal(unlist(first$bbox), c(x = 50, y = 60, width = 200, height = 100))
expect_equal(got[[2]]$rotation, 90L)
expect_false(first$inline)
expect_true(got[[3]]$inline)
expect_error(pdf_page_image_handles(doc, 9))
