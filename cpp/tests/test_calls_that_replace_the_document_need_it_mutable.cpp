// Signing and PDF/A conversion replace the document in place, so they cannot
// be called through a const Document: a const reference is what code sharing
// a document between readers holds, and these calls must not run beside one.
#include <pdf_oxide/pdf_oxide.hpp>

#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>

using pdf_oxide::Document;

template <typename T, typename = void> struct can_convert_to_pdf_a : std::false_type {};
template <typename T>
struct can_convert_to_pdf_a<
    T, std::void_t<decltype(std::declval<T>().convert_to_pdf_a(0))>> : std::true_type {
};

template <typename T, typename = void> struct can_sign : std::false_type {};
template <typename T>
struct can_sign<T, std::void_t<decltype(std::declval<T>().sign(
                       std::declval<const pdf_oxide::Certificate&>()))>>
    : std::true_type {};

static_assert(
    !can_convert_to_pdf_a<const Document&>::value,
    "PDF/A conversion replaces the document; a const Document must not allow it");
static_assert(can_convert_to_pdf_a<Document&>::value, "a Document converts to PDF/A");
static_assert(!can_sign<const Document&>::value,
              "signing replaces the document; a const Document must not allow it");
static_assert(can_sign<Document&>::value, "a Document signs");

int main() {
    std::printf("ok\n");
    return 0;
}
