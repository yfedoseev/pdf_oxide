// open_with_password refuses a password that opens the document with neither
// its user nor its owner password: pdf_oxide::Error with code 1, never a
// document that is still locked.
#include <pdf_oxide/pdf_oxide.hpp>

#include <cstdio>
#include <string>

static int g_failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

int main() {
    std::string here = __FILE__;
    const std::string locked = here.substr(0, here.find_last_of('/')) +
                               "/../../tests/fixtures/password_locked.pdf";

    int code = 0;
    try {
        (void)pdf_oxide::Document::open_with_password(locked, "wrong");
    } catch (const pdf_oxide::Error& e) {
        code = e.code();
    }
    CHECK(code == 1);

    auto doc = pdf_oxide::Document::open_with_password(locked, "user-secret");
    CHECK(doc.extract_text(0).find("Behind a password") != std::string::npos);

    if (g_failures == 0)
        std::printf("ok\n");
    return g_failures == 0 ? 0 : 1;
}
