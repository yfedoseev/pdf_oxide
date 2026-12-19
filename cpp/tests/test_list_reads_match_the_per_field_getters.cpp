// The word, character, line and table reads (one native call per list)
// answer, field for field, what the per-field C getters answer on the same
// page. A record field the header and the library disagree on, or one the
// binding reads from the wrong place, fails here.
#include <pdf_oxide/pdf_oxide.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_failures = 0;
static int g_absent = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

/// A fixture under tests/fixtures, found from this file's own path.
static std::string fixture(const char* name) {
    std::string here = __FILE__;
    return here.substr(0, here.rfind("/cpp/tests/")) + "/tests/fixtures/" + name;
}

static std::string take(char* s) {
    std::string out = s ? s : "";
    if (s)
        free_string(s);
    return out;
}

static void check_page(const std::string& path, int page) {
    auto doc = pdf_oxide::Document::open(path);
    int32_t code = 0;
    PdfDocument* raw = pdf_document_open(path.c_str(), &code);
    CHECK(raw != nullptr);

    auto words = doc.extract_words(page);
    FfiWordList* wl = pdf_document_extract_words(raw, page, &code);
    CHECK(static_cast<int32_t>(words.size()) == pdf_oxide_word_count(wl));
    for (int32_t i = 0; i < static_cast<int32_t>(words.size()); ++i) {
        const auto& w = words[i];
        float x, y, wd, h;
        pdf_oxide_word_get_bbox(wl, i, &x, &y, &wd, &h, &code);
        CHECK(w.text == take(pdf_oxide_word_get_text(wl, i, &code)));
        CHECK(w.font_name == take(pdf_oxide_word_get_font_name(wl, i, &code)));
        CHECK(w.bbox.x == x && w.bbox.y == y && w.bbox.width == wd &&
              w.bbox.height == h);
        CHECK(w.font_size == pdf_oxide_word_get_font_size(wl, i, &code));
        CHECK(w.bold == pdf_oxide_word_is_bold(wl, i, &code));
        CHECK(w.sequence == pdf_oxide_word_get_sequence(wl, i, &code));
        CHECK(w.rotation_degrees == pdf_oxide_word_get_rotation(wl, i, &code));
    }
    pdf_oxide_word_list_free(wl);

    auto chars = doc.extract_chars(page);
    FfiCharList* cl =
        pdf_document_extract_chars_with_reading_order(raw, page, 0, &code);
    CHECK(static_cast<int32_t>(chars.size()) == pdf_oxide_char_count(cl));
    for (int32_t i = 0; i < static_cast<int32_t>(chars.size()); ++i) {
        const auto& c = chars[i];
        float x, y, wd, h, v, m[6], rgb[3];
        pdf_oxide_char_get_bbox(cl, i, &x, &y, &wd, &h, &code);
        CHECK(c.character == pdf_oxide_char_get_char(cl, i, &code));
        CHECK(c.bbox.x == x && c.bbox.y == y && c.bbox.width == wd &&
              c.bbox.height == h);
        CHECK(c.font_name == take(pdf_oxide_char_get_font_name(cl, i, &code)));
        CHECK(c.font_size == pdf_oxide_char_get_font_size(cl, i, &code));
        CHECK(c.synthetic == pdf_oxide_char_get_synthetic(cl, i, &code));
        CHECK(c.ascent == pdf_oxide_char_get_ascent(cl, i, &code));
        CHECK(c.descent == pdf_oxide_char_get_descent(cl, i, &code));
        CHECK(c.rendered_advance == pdf_oxide_char_get_rendered_advance(cl, i, &code));
        CHECK(c.sequence == pdf_oxide_char_get_sequence(cl, i, &code));
        bool has_m = pdf_oxide_char_get_matrix(cl, i, m, &code);
        CHECK(c.matrix.has_value() == has_m);
        if (has_m)
            CHECK(std::equal(c.matrix->begin(), c.matrix->end(), m));
        bool has_fa = pdf_oxide_char_get_font_ascent(cl, i, &v, &code);
        CHECK(c.font_ascent.has_value() == has_fa && (!has_fa || *c.font_ascent == v));
        bool has_fd = pdf_oxide_char_get_font_descent(cl, i, &v, &code);
        CHECK(c.font_descent.has_value() == has_fd &&
              (!has_fd || *c.font_descent == v));
        pdf_oxide_char_get_color(cl, i, rgb, &code);
        CHECK(std::equal(c.color.begin(), c.color.end(), rgb));
        bool has_s = pdf_oxide_char_get_stroke_color(cl, i, rgb, &code);
        CHECK(c.stroke_color.has_value() == has_s);
        if (has_s)
            CHECK(std::equal(c.stroke_color->begin(), c.stroke_color->end(), rgb));
        CHECK(c.render_mode == pdf_oxide_char_get_render_mode(cl, i, &code));
    }
    pdf_oxide_char_list_free(cl);

    auto lines = doc.extract_text_lines(page);
    FfiTextLineList* ll = pdf_document_extract_text_lines(raw, page, &code);
    CHECK(static_cast<int32_t>(lines.size()) == pdf_oxide_line_count(ll));
    for (int32_t i = 0; i < static_cast<int32_t>(lines.size()); ++i) {
        float x, y, wd, h;
        pdf_oxide_line_get_bbox(ll, i, &x, &y, &wd, &h, &code);
        CHECK(lines[i].text == take(pdf_oxide_line_get_text(ll, i, &code)));
        CHECK(lines[i].bbox.x == x && lines[i].bbox.y == y &&
              lines[i].bbox.width == wd && lines[i].bbox.height == h);
        CHECK(lines[i].word_count == pdf_oxide_line_get_word_count(ll, i, &code));
    }
    pdf_oxide_line_list_free(ll);

    auto tables = doc.extract_tables(page);
    FfiTableList* tl = pdf_document_extract_tables(raw, page, &code);
    CHECK(static_cast<int32_t>(tables.size()) == pdf_oxide_table_count(tl));
    for (int32_t i = 0; i < static_cast<int32_t>(tables.size()); ++i) {
        const auto& t = tables[i];
        CHECK(t.row_count == pdf_oxide_table_get_row_count(tl, i, &code));
        CHECK(t.col_count == pdf_oxide_table_get_col_count(tl, i, &code));
        CHECK(t.has_header == pdf_oxide_table_has_header(tl, i, &code));
        for (int32_t r = 0; r < t.row_count; ++r) {
            for (int32_t c = 0; c < t.col_count; ++c) {
                code = 0;
                char* cell = pdf_oxide_table_get_cell_text(tl, i, r, c, &code);
                const std::string& read =
                    t.cells[static_cast<size_t>(r) * t.col_count + c];
                if (cell == nullptr) {
                    // A cell past the end of a short row: the getter answers
                    // code 6, the list read an empty cell.
                    CHECK(code == 6);
                    CHECK(read.empty());
                    ++g_absent;
                } else {
                    CHECK(read == take(cell));
                }
            }
        }
    }
    pdf_oxide_table_list_free(tl);
    pdf_document_free(raw);
}

int main() {
    check_page(fixture("read_surface.pdf"), 0);
    check_page(fixture("multi_column_table.pdf"), 0);
    // The second fixture has a table, so the cell comparison ran.
    auto doc = pdf_oxide::Document::open(fixture("multi_column_table.pdf"));
    CHECK(!doc.extract_tables(0).empty());
    // A merged cell leaves its row short of the table's columns.
    check_page(fixture("merged_cell_table.pdf"), 0);
    CHECK(g_absent == 2);
    if (g_failures == 0)
        std::printf("list reads match the per-field getters\n");
    return g_failures == 0 ? 0 : 1;
}
