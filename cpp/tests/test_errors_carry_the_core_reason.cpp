// A failure thrown as pdf_oxide::Error carries the reason the core gave, after
// the error code, and exposes it on its own.
#include <pdf_oxide/pdf_oxide.hpp>

#include <cstdint>
#include <cstdio>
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

int main() {
    const std::string text = "this is not a pdf";
    const std::vector<std::uint8_t> not_a_pdf(text.begin(), text.end());
    bool threw = false;
    try {
        pdf_oxide::Document::open_from_bytes(not_a_pdf);
    } catch (const pdf_oxide::Error& e) {
        threw = true;
        const std::string what = e.what();
        CHECK(e.code() == 3);
        CHECK(!e.reason().empty());
        CHECK(what.find("(error code 3): " + e.reason()) != std::string::npos);
    }
    CHECK(threw);

    // An error the binding detects itself (code 0) carries no core reason,
    // even right after a native failure on this thread.
    const pdf_oxide::Error synthetic(0, "nothing failed natively");
    CHECK(synthetic.reason().empty());

    if (g_failures == 0)
        std::printf("errors carry the core reason: OK\n");
    return g_failures == 0 ? 0 : 1;
}
