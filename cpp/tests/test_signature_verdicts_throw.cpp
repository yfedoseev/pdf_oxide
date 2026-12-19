// A signature verdict that cannot be reached throws pdf_oxide::Error with the
// C ABI's error code; it is never returned as a -1 "answer".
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

// A one-page PDF whose only signature field holds `contents_hex` as /Contents.
static std::vector<std::uint8_t> signed_pdf(const std::string& contents_hex) {
    const std::vector<std::string> objects = {
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>",
        // One object's dictionary, split over two literals for width.
        // NOLINTNEXTLINE(bugprone-suspicious-missing-comma)
        "<< /Type /Annot /Subtype /Widget /FT /Sig /T (Sig1) /Rect [0 0 0 0] /P 3 0 R "
        "/V 5 0 R >>",
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached "
        "/ByteRange [0 10 20 10] /Contents <" +
            contents_hex + "> >>",
    };
    std::string out = "%PDF-1.7\n";
    std::vector<std::size_t> offsets;
    for (std::size_t i = 0; i < objects.size(); ++i) {
        offsets.push_back(out.size());
        out += std::to_string(i + 1) + " 0 obj\n" + objects[i] + "\nendobj\n";
    }
    const std::size_t xref = out.size();
    out += "xref\n0 " + std::to_string(objects.size() + 1) + "\n0000000000 65535 f \n";
    for (std::size_t o : offsets) {
        char line[32];
        std::snprintf(line, sizeof line, "%010zu 00000 n \n", o);
        out += line;
    }
    out += "trailer\n<< /Size " + std::to_string(objects.size() + 1) +
           " /Root 1 0 R >>\nstartxref\n" + std::to_string(xref) + "\n%%EOF\n";
    return std::vector<std::uint8_t>(out.begin(), out.end());
}

int main() {
    const auto bytes = signed_pdf("3082"); // a CMS blob that does not parse
    auto doc = pdf_oxide::Document::open_from_bytes(bytes);
    auto sig = doc.get_signature(0);

    bool threw = false;
    try {
        (void)sig.verify();
    } catch (const pdf_oxide::Error&) {
        threw = true;
    }
    CHECK(threw); // verify

    if (g_failures == 0) {
        std::printf("ok: signature verdict errors throw\n");
        return 0;
    }
    return 1;
}
