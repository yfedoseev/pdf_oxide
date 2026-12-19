// A document prepared for signing is signed into its own empty signature
// field by name; a field the document does not have throws pdf_oxide::Error.
#include <pdf_oxide/pdf_oxide.hpp>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static std::vector<std::uint8_t> fixture(const std::string& name) {
    std::string here = __FILE__;
    std::string dir = here.substr(0, here.find_last_of('/'));
    std::ifstream in(dir + "/../../tests/fixtures/" + name, std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

int main() {
    const auto pdf = fixture("empty_signature_field.pdf");
    const auto p12 = fixture("test_signing.p12");
    CHECK(!pdf.empty() && !p12.empty());
    auto cert = pdf_oxide::Certificate::load_from_bytes(p12, "testpass");

    const auto signed_pdf =
        pdf_oxide::sign_bytes_into_field(pdf, cert, "Approval", "Approved");
    auto doc = pdf_oxide::Document::open_from_bytes(signed_pdf);
    CHECK(doc.get_signature_count() == 1);

    bool threw = false;
    try {
        (void)pdf_oxide::sign_bytes_into_field(pdf, cert, "Missing");
    } catch (const pdf_oxide::Error&) {
        threw = true;
    }
    CHECK(threw);

    if (g_failures == 0)
        std::printf("ok\n");
    return g_failures == 0 ? 0 : 1;
}
