// The core reads a string up to its first NUL. One with a NUL inside throws
// pdf_oxide::Error: passed on, a password would be cut short (to nothing, when
// it starts with the NUL) and a path would name another file.
#include <pdf_oxide/pdf_oxide.hpp>

#include <cstdio>
#include <string>

using namespace std::string_literals;

static int g_failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)
#define CHECK_REFUSED(expr)                                                            \
    do {                                                                               \
        std::string what;                                                              \
        try {                                                                          \
            (void)(expr);                                                              \
        } catch (const pdf_oxide::Error& e) {                                          \
            what = e.what();                                                           \
        }                                                                              \
        CHECK(what.find("NUL") != std::string::npos);                                  \
    } while (0)

int main() {
    auto pdf = pdf_oxide::Pdf::from_text("private text");
    auto bytes = pdf.to_bytes();

    auto editor = pdf_oxide::DocumentEditor::open_from_bytes(bytes);
    CHECK_REFUSED(editor.save_encrypted_to_bytes("\0secret"s, "owner"));
    CHECK_REFUSED(editor.save_encrypted_to_bytes("user", "ow\0ner"s));

    const std::string path = "strings_with_a_nul_are_refused.pdf";
    std::remove(path.c_str());
    CHECK_REFUSED(pdf.save(path + "\0.txt"s));
    CHECK_REFUSED(pdf_oxide::Document::open(path + "\0.txt"s));
    std::FILE* written = std::fopen(path.c_str(), "rb");
    CHECK(written == nullptr);
    if (written != nullptr)
        std::fclose(written);

    CHECK_REFUSED(pdf_oxide::Pdf::from_text("cut\0here"s));
    auto builder = pdf_oxide::DocumentBuilder::create();
    auto page = builder.letter_page();
    CHECK_REFUSED(page.text("cut\0here"s));
    CHECK_REFUSED(page.combo_box("name", 10, 10, 50, 20, {"a", "b\0c"s}));

    // Bytes have a length: a NUL among them is data.
    for (char c : "\n%\0\n"s)
        bytes.push_back(static_cast<std::uint8_t>(c));
    auto doc = pdf_oxide::Document::open_from_bytes(bytes);
    CHECK(doc.extract_text(0).find("private text") != std::string::npos);

    if (g_failures == 0)
        std::printf("ok\n");
    return g_failures == 0 ? 0 : 1;
}
