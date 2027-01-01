/* pdf_oxide — Elixir NIF over the C ABI.
 *
 * Extraction is CPU-bound, so every text-producing NIF is scheduled on a DIRTY
 * CPU scheduler (ERL_NIF_DIRTY_JOB_CPU_BOUND) — a plain NIF would block the
 * BEAM scheduler. Document/Pdf handles are NIF resources freed by their
 * destructors; returned C strings/buffers become Elixir binaries and the C
 * buffer is freed via free_string; non-success C-ABI codes return
 * {:error, code}. */
#include <erl_nif.h>
#include <stdatomic.h>
#include <string.h>
#include <pdf_oxide_c/pdf_oxide.h>

static ErlNifResourceType *DOC_RES;
static ErlNifResourceType *PDF_RES;
static ErlNifResourceType *IMG_RES;
static ErlNifResourceType *EDIT_RES;
static ErlNifResourceType *DBLD_RES;
static ErlNifResourceType *PBLD_RES;
static ErlNifResourceType *FONT_RES;
/* phase 6 — digital signatures / PKI / timestamps / TSA / validation. The
 * native handles are opaque (void* / FfiSignatureInfo* / FfiPdf{A,X}Results* /
 * FfiUaResults*); each is wrapped in its own resource type whose dtor frees it
 * via the matching pdf_*_free entry point, and a closed handle (NULL) raises
 * badarg. */
static ErlNifResourceType *CERT_RES;
static ErlNifResourceType *SIG_RES;
static ErlNifResourceType *TS_RES;
static ErlNifResourceType *TSA_RES;
static ErlNifResourceType *DSS_RES;
static ErlNifResourceType *PDFA_RES;
static ErlNifResourceType *PDFUA_RES;
static ErlNifResourceType *PDFX_RES;
/* phase 7 — barcodes/QR, OCR engine, renderer, element list. Each opaque
 * native handle (FfiBarcodeImage* / void* OCR engine / void* renderer /
 * FfiElementList*) is wrapped in its own resource type whose dtor frees it via
 * its matching pdf_*_free entry point; a closed handle (NULL) raises badarg. */
static ErlNifResourceType *BARCODE_RES;
static ErlNifResourceType *OCR_RES;
static ErlNifResourceType *RENDERER_RES;
static ErlNifResourceType *ELEMS_RES;

/* Every resource pairs its native handle with a guard that counts the NIF
 * calls using it. A close (or the last of those calls after a close) frees the
 * handle only once no call is using it, so closing on one scheduler never frees
 * a handle a dirty NIF on another is still reading. `state` holds the number of
 * calls in flight in its upper bits, a close request in bit 0, and in bit 1
 * that one call has the handle to itself (a call that replaces the document). */
typedef struct { atomic_uint state; } HandleGuard;
#define GUARD_CLOSING 1u
#define GUARD_EXCL 2u
#define GUARD_CALL 4u

/* Count one more call using `g`: 1 when pinned, 0 when a close was requested,
 * -1 when a call has the handle to itself (the caller answers busy). */
static int guard_pin(HandleGuard *g) {
    unsigned int s = atomic_load(&g->state);
    do {
        if (s & GUARD_CLOSING) return 0;
        if (s & GUARD_EXCL) return -1;
    } while (!atomic_compare_exchange_weak(&g->state, &s, s + GUARD_CALL));
    return 1;
}

/* Take `g` to the calling (already pinned) call alone: 1 when no other call
 * is using it, and until `guard_release_exclusive` no other call can start on
 * it; 0 when another call is using it. Refusing instead of waiting keeps a
 * scheduler from blocking on another call. */
static int guard_claim_exclusive(HandleGuard *g) {
    unsigned int expected = GUARD_CALL;
    return atomic_compare_exchange_strong(&g->state, &expected, GUARD_CALL | GUARD_EXCL);
}

static void guard_release_exclusive(HandleGuard *g) {
    atomic_fetch_and(&g->state, ~GUARD_EXCL);
}

/* Request a close of `g`: 1 when the caller is to free the handle now (no call
 * has it pinned and no close came first), 0 when a pinned call frees it later
 * or it was already closed. */
static int guard_request_close(HandleGuard *g) {
    unsigned int prev = atomic_fetch_or(&g->state, GUARD_CLOSING);
    return (prev & GUARD_CLOSING) == 0 && prev / GUARD_CALL == 0;
}

/* Claim `g` for a call that consumes its handle: 1 when that call (already
 * pinned) is the only one using it, and the handle is then marked closing so no
 * other call can start on it; 0 when another call is using it or a close came
 * first. The consuming call nulls the handle once the library has taken it;
 * otherwise its unpin frees it, so a handle a failed consume left behind is
 * closed, never shared with a call that ran beside the consume. */
static int guard_claim_sole(HandleGuard *g) {
    unsigned int expected = GUARD_CALL;
    return atomic_compare_exchange_strong(&g->state, &expected, GUARD_CALL | GUARD_CLOSING);
}

typedef struct { PdfDocument *h; HandleGuard guard; } DocRes;
typedef struct { Pdf *h; HandleGuard guard; } PdfRes;
typedef struct { FfiRenderedImage *h; HandleGuard guard; } ImgRes;
typedef struct { DocumentEditor *h; HandleGuard guard; } EditRes;
typedef struct { FfiDocumentBuilder *h; HandleGuard guard; } DBldRes;
/* A page holds a reference to its document builder's resource, so the builder
 * outlives every page made from it and a page commit can pin it. */
typedef struct { FfiPageBuilder *h; HandleGuard guard; DBldRes *parent; } PBldRes;
typedef struct { EmbeddedFont *h; HandleGuard guard; } FontRes;
typedef struct { void *h; HandleGuard guard; } CertRes;
typedef struct { FfiSignatureInfo *h; HandleGuard guard; } SigRes;
typedef struct { void *h; HandleGuard guard; } TsRes;
typedef struct { void *h; HandleGuard guard; } TsaRes;
typedef struct { void *h; HandleGuard guard; } DssRes;
typedef struct { FfiPdfAResults *h; HandleGuard guard; } PdfARes;
typedef struct { FfiUaResults *h; HandleGuard guard; } PdfUaRes;
typedef struct { FfiPdfXResults *h; HandleGuard guard; } PdfXRes;
typedef struct { FfiBarcodeImage *h; HandleGuard guard; } BarcodeRes;
typedef struct { void *h; HandleGuard guard; } OcrRes;
typedef struct { void *h; HandleGuard guard; } RendererRes;
typedef struct { FfiElementList *h; HandleGuard guard; } ElemsRes;

static void doc_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DocRes *r = (DocRes *)obj;
    if (r->h) { pdf_document_free(r->h); r->h = NULL; }
}
static void pdf_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    PdfRes *r = (PdfRes *)obj;
    if (r->h) { pdf_free(r->h); r->h = NULL; }
}
static void img_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    ImgRes *r = (ImgRes *)obj;
    if (r->h) { pdf_rendered_image_free(r->h); r->h = NULL; }
}
static void edit_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    EditRes *r = (EditRes *)obj;
    if (r->h) { document_editor_free(r->h); r->h = NULL; }
}
static void dbld_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DBldRes *r = (DBldRes *)obj;
    if (r->h) { pdf_document_builder_free(r->h); r->h = NULL; }
}
static void pbld_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    PBldRes *r = (PBldRes *)obj;
    if (r->h) { pdf_page_builder_free(r->h); r->h = NULL; }
    if (r->parent) { enif_release_resource(r->parent); r->parent = NULL; }
}
static void font_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    FontRes *r = (FontRes *)obj;
    if (r->h) { pdf_embedded_font_free(r->h); r->h = NULL; }
}
static void cert_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    CertRes *r = (CertRes *)obj;
    if (r->h) { pdf_certificate_free(r->h); r->h = NULL; }
}
static void sig_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    SigRes *r = (SigRes *)obj;
    if (r->h) { pdf_signature_free(r->h); r->h = NULL; }
}
static void ts_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    TsRes *r = (TsRes *)obj;
    if (r->h) { pdf_timestamp_free(r->h); r->h = NULL; }
}
static void tsa_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    TsaRes *r = (TsaRes *)obj;
    if (r->h) { pdf_tsa_client_free(r->h); r->h = NULL; }
}
static void dss_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    DssRes *r = (DssRes *)obj;
    if (r->h) { pdf_dss_free(r->h); r->h = NULL; }
}
static void pdfa_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    PdfARes *r = (PdfARes *)obj;
    if (r->h) { pdf_pdf_a_results_free(r->h); r->h = NULL; }
}
static void pdfua_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    PdfUaRes *r = (PdfUaRes *)obj;
    if (r->h) { pdf_pdf_ua_results_free(r->h); r->h = NULL; }
}
static void pdfx_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    PdfXRes *r = (PdfXRes *)obj;
    if (r->h) { pdf_pdf_x_results_free(r->h); r->h = NULL; }
}
static void barcode_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    BarcodeRes *r = (BarcodeRes *)obj;
    if (r->h) { pdf_barcode_free(r->h); r->h = NULL; }
}
static void ocr_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    OcrRes *r = (OcrRes *)obj;
    if (r->h) { pdf_ocr_engine_free(r->h); r->h = NULL; }
}
static void renderer_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    RendererRes *r = (RendererRes *)obj;
    if (r->h) { pdf_renderer_free(r->h); r->h = NULL; }
}
static void elems_dtor(ErlNifEnv *env, void *obj) {
    (void)env;
    ElemsRes *r = (ElemsRes *)obj;
    if (r->h) { pdf_oxide_elements_free(r->h); r->h = NULL; }
}

/* A new resource with no handle, no call in flight and no close requested. */
static void *alloc_res(ErlNifResourceType *type, size_t size) {
    void *p = enif_alloc_resource(type, size);
    if (p) memset(p, 0, size);
    return p;
}

static int load(ErlNifEnv *env, void **priv, ERL_NIF_TERM info) {
    (void)priv; (void)info;
    int flags = ERL_NIF_RT_CREATE | ERL_NIF_RT_TAKEOVER;
    DOC_RES = enif_open_resource_type(env, NULL, "pdf_oxide_doc", doc_dtor, flags, NULL);
    PDF_RES = enif_open_resource_type(env, NULL, "pdf_oxide_pdf", pdf_dtor, flags, NULL);
    IMG_RES = enif_open_resource_type(env, NULL, "pdf_oxide_img", img_dtor, flags, NULL);
    EDIT_RES = enif_open_resource_type(env, NULL, "pdf_oxide_editor", edit_dtor, flags, NULL);
    DBLD_RES = enif_open_resource_type(env, NULL, "pdf_oxide_doc_builder", dbld_dtor, flags, NULL);
    PBLD_RES = enif_open_resource_type(env, NULL, "pdf_oxide_page_builder", pbld_dtor, flags, NULL);
    FONT_RES = enif_open_resource_type(env, NULL, "pdf_oxide_embedded_font", font_dtor, flags, NULL);
    CERT_RES = enif_open_resource_type(env, NULL, "pdf_oxide_certificate", cert_dtor, flags, NULL);
    SIG_RES = enif_open_resource_type(env, NULL, "pdf_oxide_signature", sig_dtor, flags, NULL);
    TS_RES = enif_open_resource_type(env, NULL, "pdf_oxide_timestamp", ts_dtor, flags, NULL);
    TSA_RES = enif_open_resource_type(env, NULL, "pdf_oxide_tsa_client", tsa_dtor, flags, NULL);
    DSS_RES = enif_open_resource_type(env, NULL, "pdf_oxide_dss", dss_dtor, flags, NULL);
    PDFA_RES = enif_open_resource_type(env, NULL, "pdf_oxide_pdf_a_results", pdfa_dtor, flags, NULL);
    PDFUA_RES = enif_open_resource_type(env, NULL, "pdf_oxide_pdf_ua_results", pdfua_dtor, flags, NULL);
    PDFX_RES = enif_open_resource_type(env, NULL, "pdf_oxide_pdf_x_results", pdfx_dtor, flags, NULL);
    BARCODE_RES = enif_open_resource_type(env, NULL, "pdf_oxide_barcode", barcode_dtor, flags, NULL);
    OCR_RES = enif_open_resource_type(env, NULL, "pdf_oxide_ocr_engine", ocr_dtor, flags, NULL);
    RENDERER_RES = enif_open_resource_type(env, NULL, "pdf_oxide_renderer", renderer_dtor, flags, NULL);
    ELEMS_RES = enif_open_resource_type(env, NULL, "pdf_oxide_element_list", elems_dtor, flags, NULL);
    return (DOC_RES && PDF_RES && IMG_RES && EDIT_RES && DBLD_RES && PBLD_RES && FONT_RES &&
            CERT_RES && SIG_RES && TS_RES && TSA_RES && DSS_RES &&
            PDFA_RES && PDFUA_RES && PDFX_RES &&
            BARCODE_RES && OCR_RES && RENDERER_RES && ELEMS_RES) ? 0 : 1;
}

static ERL_NIF_TERM err_tuple(ErlNifEnv *env, int32_t code) {
    return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_int(env, code));
}

/* Read an iolist/binary argument into a NUL-terminated C string (caller frees).
 * NULL for another term, and for a string with a NUL inside: the core would
 * read it only up to there. Callers answer NULL with badarg; an optional string
 * may also be an atom (nil), which is no value. */
static char *term_to_cstr(ErlNifEnv *env, ERL_NIF_TERM term) {
    ErlNifBinary bin;
    if (!enif_inspect_iolist_as_binary(env, term, &bin)) return NULL;
    if (bin.size && memchr(bin.data, 0, bin.size)) return NULL;
    char *s = enif_alloc(bin.size + 1);
    if (!s) return NULL;
    memcpy(s, bin.data, bin.size);
    s[bin.size] = '\0';
    return s;
}

/* Wrap a returned C string into {:ok, binary}, freeing it via free_string. */
static ERL_NIF_TERM ok_string(ErlNifEnv *env, char *s, int32_t code) {
    /* NULL with a success code is "no value" ({:ok, nil}); only a non-zero code
     * is an error. */
    if (!s && code == 0) return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_atom(env, "nil"));
    if (!s) return err_tuple(env, code);
    ERL_NIF_TERM bin;
    size_t n = strlen(s);
    unsigned char *buf = enif_make_new_binary(env, n, &bin);
    memcpy(buf, s, n);
    free_string(s);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), bin);
}

/* Take an owned C string into an Elixir binary term, freeing it via
 * free_string. A NULL string (e.g. an empty cell) becomes an empty binary. */
static ERL_NIF_TERM take_string(ErlNifEnv *env, char *s) {
    ERL_NIF_TERM bin;
    if (!s) {
        enif_make_new_binary(env, 0, &bin);
        return bin;
    }
    size_t n = strlen(s);
    unsigned char *buf = enif_make_new_binary(env, n, &bin);
    memcpy(buf, s, n);
    free_string(s);
    return bin;
}

/* The bytes a borrowing getter answered (`p`, `len`, its error `code`),
 * copied once into `*out`. Answers the error to report: the getter's code, or
 * ERR_INVALID_ARG (1) for 2 GiB or more, which every binding refuses. */
static int32_t borrowed_bytes(ErlNifEnv *env, const uint8_t *p, size_t len, int32_t code,
                              ERL_NIF_TERM *out) {
    if (code != 0) return code;
    if (len > (size_t)INT32_MAX) return 1;
    size_t n = p ? len : 0;
    unsigned char *buf = enif_make_new_binary(env, n, out);
    if (n) memcpy(buf, p, n);
    return 0;
}

/* ── builder ──────────────────────────────────────────────────────────────── */
#define BUILD_NIF(name, cfn)                                                    \
    static ERL_NIF_TERM name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {\
        (void)argc;                                                            \
        char *in = term_to_cstr(env, a[0]);                                    \
        if (!in) return enif_make_badarg(env);                                 \
        int32_t code = 0;                                                      \
        Pdf *h = cfn(in, &code);                                               \
        enif_free(in);                                                         \
        if (!h) return err_tuple(env, code);                                   \
        PdfRes *r = alloc_res(PDF_RES, sizeof(PdfRes));              \
        r->h = h;                                                              \
        ERL_NIF_TERM term = enif_make_resource(env, r);                        \
        enif_release_resource(r);                                              \
        return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);         \
    }
BUILD_NIF(from_markdown, pdf_from_markdown)
BUILD_NIF(from_html, pdf_from_html)
BUILD_NIF(from_text, pdf_from_text)

static ERL_NIF_TERM pdf_save_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PdfRes *r;
    if (!enif_get_resource(env, a[0], PDF_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    char *path = term_to_cstr(env, a[1]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_save(r->h, path, &code);
    enif_free(path);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pdf_save_bytes_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PdfRes *r;
    if (!enif_get_resource(env, a[0], PDF_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t len = 0, code = 0;
    uint8_t *p = pdf_save_to_bytes(r->h, &len, &code);
    if (!p) return err_tuple(env, code);
    size_t n = len < 0 ? 0 : (size_t)len;
    ERL_NIF_TERM bin;
    unsigned char *buf = enif_make_new_binary(env, n, &bin);
    memcpy(buf, p, n);
    free_bytes(p);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), bin);
}

/* ── document ─────────────────────────────────────────────────────────────── */
static ERL_NIF_TERM make_doc(ErlNifEnv *env, PdfDocument *h) {
    DocRes *r = alloc_res(DOC_RES, sizeof(DocRes));
    r->h = h;
    ERL_NIF_TERM term = enif_make_resource(env, r);
    enif_release_resource(r);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM doc_open(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *path = term_to_cstr(env, a[0]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    PdfDocument *h = pdf_document_open(path, &code);
    enif_free(path);
    return h ? make_doc(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM doc_open_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    PdfDocument *h = pdf_document_open_from_bytes(bin.data, bin.size, &code);
    return h ? make_doc(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM doc_open_pw(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *path = term_to_cstr(env, a[0]);
    char *pw = term_to_cstr(env, a[1]);
    if (!path || !pw) { enif_free(path); enif_free(pw); return enif_make_badarg(env); }
    int32_t code = 0;
    PdfDocument *h = pdf_document_open_with_password(path, pw, &code);
    enif_free(path); enif_free(pw);
    return h ? make_doc(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM doc_page_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t n = pdf_document_get_page_count(r->h, &code);
    if (n < 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, n));
}

static ERL_NIF_TERM doc_version(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    uint8_t maj = 0, min = 0;
    pdf_document_get_version(r->h, &maj, &min);
    return enif_make_tuple2(env, enif_make_int(env, maj), enif_make_int(env, min));
}

static ERL_NIF_TERM doc_is_encrypted(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    return enif_make_atom(env, pdf_document_is_encrypted(r->h) ? "true" : "false");
}

static ERL_NIF_TERM doc_has_tree(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    return enif_make_atom(env, pdf_document_has_structure_tree(r->h) ? "true" : "false");
}

/* page-text family — generated, all dirty CPU-bound. */
#define PAGE_NIF(name, call)                                                     \
    static ERL_NIF_TERM name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {\
        (void)argc;                                                            \
        DocRes *r;                                                             \
        int page;                                                             \
        if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||             \
            !enif_get_int(env, a[1], &page) || page < 0)                                   \
            return enif_make_badarg(env);                                      \
        if (!r->h) return enif_make_badarg(env);                               \
        int32_t code = 0;                                                      \
        { char *text_ = call; return ok_string(env, text_, code); }                   \
    }
PAGE_NIF(doc_extract_text, pdf_document_extract_text(r->h, page, &code))
PAGE_NIF(doc_to_plain_text, pdf_document_to_plain_text(r->h, page, &code))
PAGE_NIF(doc_to_markdown, pdf_document_to_markdown(r->h, page, &code))
PAGE_NIF(doc_to_html, pdf_document_to_html(r->h, page, &code))
PAGE_NIF(doc_struct_json, pdf_document_extract_structured_to_json(r->h, page, &code))
/* The Separation and DeviceN ink names a page uses, as a JSON array. */
static ERL_NIF_TERM doc_page_inks_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) || !enif_get_int(env, a[1], &page) ||
        page < 0)
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    char *json = pdf_document_get_page_inks_json(r->h, page, &code);
    return ok_string(env, json, code);
}

/* The document's optional-content group names as a JSON array. */
static ERL_NIF_TERM doc_layers_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    char *json = pdf_document_get_layers_json(r->h, &code);
    return ok_string(env, json, code);
}

/* The version of the native library this NIF is linked against. */
static ERL_NIF_TERM library_version(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    (void)a;
    char *v = pdf_oxide_version();
    return ok_string(env, v, v ? 0 : 5);
}

static ERL_NIF_TERM doc_to_markdown_all(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_document_to_markdown_all(r->h, &code); return ok_string(env, text_, code); }
}

static ERL_NIF_TERM doc_to_html_all(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_document_to_html_all(r->h, &code); return ok_string(env, text_, code); }
}

static ERL_NIF_TERM doc_to_plain_text_all(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_document_to_plain_text_all(r->h, &code); return ok_string(env, text_, code); }
}

/* authenticate returns a plain bool: false is a legitimate "wrong password"
 * outcome, not a failure, so always return {:ok, bool}. */
static ERL_NIF_TERM doc_authenticate(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    char *pw = term_to_cstr(env, a[1]);
    if (!pw) return enif_make_badarg(env);
    int32_t code = 0;
    bool ok = pdf_document_authenticate(r->h, pw, &code);
    enif_free(pw);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, ok ? "true" : "false"));
}

/* ── element extraction (phase 1) ───────────────────────────────────────────
 * Each extractor returns a NULL list on error; the list owns its elements and
 * is freed once via pdf_oxide_X_list_free after every element has been read.
 * Owned char* fields are copied into binaries and freed via free_string. All
 * are dirty CPU-bound (extraction parses page content). */

/* Read the doc resource + page index from args[0]/args[1]. */
#define GET_DOC_PAGE                                                            \
    DocRes *r;                                                                  \
    int page;                                                                   \
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||                  \
        !enif_get_int(env, a[1], &page) || page < 0)                                        \
        return enif_make_badarg(env);                                           \
    if (!r->h) return enif_make_badarg(env);

/* ── whole-list records ──────────────────────────────────────────────────────
 * pdf_oxide_*_list_records answer every word, character, line or table of a
 * list in one call: an array of plain structs whose strings are borrowed from
 * the list (pointer and length, no NUL) until it is freed. */

/* A string borrowed from a list as a binary; an empty one for an absent string
 * (a table cell past the end of its row), as take_string gives for NULL. */
static ERL_NIF_TERM borrowed_binary(ErlNifEnv *env, PdfOxideStr s) {
    ERL_NIF_TERM bin;
    size_t n = s.ptr ? s.len : 0;
    unsigned char *buf = enif_make_new_binary(env, n, &bin);
    if (n) memcpy(buf, s.ptr, n);
    return bin;
}

/* The words of a list as {:ok, [10-tuple]}; frees the list. */
static ERL_NIF_TERM words_term(ErlNifEnv *env, FfiWordList *list) {
    int32_t n = 0, code = 0;
    const PdfOxideWordRecord *recs = pdf_oxide_word_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_word_list_free(list);
        return err_tuple(env, code);
    }
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        const PdfOxideWordRecord *w = &recs[i];
        ERL_NIF_TERM item = enif_make_tuple(env, 10, borrowed_binary(env, w->text),
                                            enif_make_double(env, w->x), enif_make_double(env, w->y),
                                            enif_make_double(env, w->width), enif_make_double(env, w->height),
                                            borrowed_binary(env, w->font_name),
                                            enif_make_double(env, w->font_size),
                                            enif_make_atom(env, w->is_bold ? "true" : "false"),
                                            enif_make_int64(env, w->sequence),
                                            enif_make_double(env, w->rotation_degrees));
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_word_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

/* The lines of a list as {:ok, [6-tuple]}; frees the list. */
static ERL_NIF_TERM lines_term(ErlNifEnv *env, FfiTextLineList *list) {
    int32_t n = 0, code = 0;
    const PdfOxideLineRecord *recs = pdf_oxide_line_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_line_list_free(list);
        return err_tuple(env, code);
    }
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        const PdfOxideLineRecord *l = &recs[i];
        ERL_NIF_TERM item = enif_make_tuple6(env, borrowed_binary(env, l->text),
                                             enif_make_double(env, l->x), enif_make_double(env, l->y),
                                             enif_make_double(env, l->width), enif_make_double(env, l->height),
                                             enif_make_int(env, l->word_count));
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_line_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

/* The tables of a list as {:ok, [{rows, cols, header, grid}]}; frees the list. */
static ERL_NIF_TERM tables_term(ErlNifEnv *env, FfiTableList *list) {
    int32_t n = 0, code = 0;
    const PdfOxideTableRecord *recs = pdf_oxide_table_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_table_list_free(list);
        return err_tuple(env, code);
    }
    ERL_NIF_TERM tables = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        const PdfOxideTableRecord *t = &recs[i];
        int32_t rr = t->row_count < 0 ? 0 : t->row_count;
        int32_t cc = t->col_count < 0 ? 0 : t->col_count;
        ERL_NIF_TERM grid = enif_make_list(env, 0);
        for (int32_t row = rr - 1; row >= 0; row--) {
            ERL_NIF_TERM line = enif_make_list(env, 0);
            for (int32_t col = cc - 1; col >= 0; col--) {
                ERL_NIF_TERM cell = borrowed_binary(env, t->cells[(size_t)row * cc + col]);
                line = enif_make_list_cell(env, cell, line);
            }
            grid = enif_make_list_cell(env, line, grid);
        }
        ERL_NIF_TERM item = enif_make_tuple4(env, enif_make_int(env, rr),
                                             enif_make_int(env, cc),
                                             enif_make_atom(env, t->has_header ? "true" : "false"),
                                             grid);
        tables = enif_make_list_cell(env, item, tables);
    }
    pdf_oxide_table_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), tables);
}

/* A list of `n` floats. */
static ERL_NIF_TERM float_list(ErlNifEnv *env, const float *v, int n) {
    ERL_NIF_TERM t[6];
    for (int k = 0; k < n; k++) t[k] = enif_make_double(env, v[k]);
    return enif_make_list_from_array(env, t, (unsigned)n);
}

/* The characters of a list as {:ok, [8-tuple]}, or with `metrics` as
 * {:ok, [18-tuple]}; frees the list. */
static ERL_NIF_TERM chars_term(ErlNifEnv *env, FfiCharList *list, bool metrics) {
    int32_t n = 0, code = 0;
    const PdfOxideCharRecord *recs = pdf_oxide_char_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_char_list_free(list);
        return err_tuple(env, code);
    }
    ERL_NIF_TERM items = enif_make_list(env, 0);
    ERL_NIF_TERM nil = enif_make_atom(env, "nil");
    for (int32_t i = n - 1; i >= 0; i--) {
        const PdfOxideCharRecord *ch = &recs[i];
        ERL_NIF_TERM item;
        if (!metrics) {
            item = enif_make_tuple8(env, enif_make_uint(env, ch->character),
                                    enif_make_double(env, ch->x), enif_make_double(env, ch->y),
                                    enif_make_double(env, ch->width), enif_make_double(env, ch->height),
                                    borrowed_binary(env, ch->font_name),
                                    enif_make_double(env, ch->font_size),
                                    enif_make_atom(env, ch->synthetic ? "true" : "false"));
        } else {
            ERL_NIF_TERM f[18] = {
                enif_make_uint(env, ch->character), enif_make_double(env, ch->x),
                enif_make_double(env, ch->y), enif_make_double(env, ch->width),
                enif_make_double(env, ch->height), borrowed_binary(env, ch->font_name),
                enif_make_double(env, ch->font_size),
                enif_make_atom(env, ch->synthetic ? "true" : "false"),
                enif_make_double(env, ch->ascent), enif_make_double(env, ch->descent),
                enif_make_double(env, ch->rendered_advance),
                ch->has_matrix ? float_list(env, ch->matrix, 6) : nil,
                enif_make_uint64(env, ch->sequence),
                ch->has_font_ascent ? enif_make_double(env, ch->font_ascent) : nil,
                ch->has_font_descent ? enif_make_double(env, ch->font_descent) : nil,
                float_list(env, ch->color, 3),
                ch->has_stroke_color ? float_list(env, ch->stroke_color, 3) : nil,
                enif_make_uint(env, ch->render_mode)};
            item = enif_make_tuple_from_array(env, f, 18);
        }
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_char_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

static ERL_NIF_TERM doc_extract_chars(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiCharList *list = pdf_document_extract_chars(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    return chars_term(env, list, false);
}

/* Chars in a reading order with their metrics, read without the fonts'
 * /ToUnicode when the fourth argument is false: each an 18-tuple {cp, x, y,
 * w, h, font, size, synthetic, ascent, descent, advance, matrix | nil,
 * sequence, font_ascent | nil, font_descent | nil, color, stroke_color | nil,
 * render_mode}. */
static ERL_NIF_TERM doc_extract_chars_with_options(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int order = 0;
    if (!enif_get_int(env, a[2], &order)) return enif_make_badarg(env);
    bool use_to_unicode = enif_is_identical(a[3], enif_make_atom(env, "true"));
    int32_t code = 0;
    FfiCharList *list =
        pdf_document_extract_chars_with_options(r->h, page, order, use_to_unicode, &code);
    if (!list) return err_tuple(env, code);
    return chars_term(env, list, true);
}

/* The text spans of a page in a reading order as the elements JSON. */
static ERL_NIF_TERM doc_spans_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int order = 0;
    if (!enif_get_int(env, a[2], &order)) return enif_make_badarg(env);
    int32_t code = 0;
    FfiElementList *list = pdf_page_get_elements_with_reading_order(r->h, page, order, &code);
    if (!list) return err_tuple(env, code);
    code = 0;
    char *json = pdf_oxide_elements_to_json(list, &code);
    pdf_oxide_elements_free(list);
    if (!json) return err_tuple(env, code);
    return ok_string(env, json, code);
}

/* One read of pdf_document_read_json: {ref, name, page (-1 for the
 * document), arg | nil}. */
static ERL_NIF_TERM doc_read_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page = 0;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) || !enif_get_int(env, a[2], &page))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    char *arg = NULL;
    if (!enif_is_atom(env, a[3])) {
        arg = term_to_cstr(env, a[3]);
        if (!arg) { enif_free(name); return enif_make_badarg(env); }
    }
    int32_t code = 0;
    char *json = pdf_document_read_json(r->h, name, page, arg, &code);
    enif_free(name);
    if (arg) enif_free(arg);
    if (!json) return err_tuple(env, code);
    return ok_string(env, json, code);
}

/* One _with_options conversion: {ref, kind 0 md | 1 html | 2 text, page,
 * options_json, all}: every page when `all` is true, else page `page` (a
 * negative one reaches the C ABI, which refuses it). */
static ERL_NIF_TERM doc_convert_with_options(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int kind = 0, page = 0;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) || !enif_get_int(env, a[1], &kind) ||
        !enif_get_int(env, a[2], &page))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    if (!enif_is_atom(env, a[4])) return enif_make_badarg(env);
    bool all = enif_is_identical(a[4], enif_make_atom(env, "true"));
    char *opts = term_to_cstr(env, a[3]);
    if (!opts) return enif_make_badarg(env);
    int32_t code = 0;
    char *s = NULL;
    if (!all) {
        s = kind == 0 ? pdf_document_to_markdown_with_options(r->h, page, opts, &code)
          : kind == 1 ? pdf_document_to_html_with_options(r->h, page, opts, &code)
                      : pdf_document_to_plain_text_with_options(r->h, page, opts, &code);
    } else {
        s = kind == 0 ? pdf_document_to_markdown_all_with_options(r->h, opts, &code)
          : kind == 1 ? pdf_document_to_html_all_with_options(r->h, opts, &code)
                      : pdf_document_to_plain_text_all_with_options(r->h, opts, &code);
    }
    enif_free(opts);
    if (!s) return err_tuple(env, code);
    return ok_string(env, s, code);
}

static ERL_NIF_TERM doc_extract_words(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiWordList *list = pdf_document_extract_words(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    return words_term(env, list);
}

static ERL_NIF_TERM doc_extract_text_lines(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiTextLineList *list = pdf_document_extract_text_lines(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    return lines_term(env, list);
}

static ERL_NIF_TERM doc_extract_tables(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiTableList *list = pdf_document_extract_tables(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    return tables_term(env, list);
}

/* ── element extraction (phase 2) ───────────────────────────────────────────
 * Same shape as phase 1: each extractor returns a NULL list on error; the list
 * owns its elements and is freed once via its *_free after every element has
 * been read. Owned char* fields are copied into binaries and freed via
 * free_string; image bytes are freed via free_bytes. All are dirty CPU-bound. */

static ERL_NIF_TERM doc_embedded_fonts(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiFontList *list = pdf_document_get_embedded_fonts(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    int32_t n = pdf_oxide_font_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0;
        ERL_NIF_TERM name = take_string(env, pdf_oxide_font_get_name(list, i, &c));
        ERL_NIF_TERM type = take_string(env, pdf_oxide_font_get_type(list, i, &c));
        ERL_NIF_TERM enc = take_string(env, pdf_oxide_font_get_encoding(list, i, &c));
        bool embedded = pdf_oxide_font_is_embedded(list, i, &c) != 0;
        bool subset = pdf_oxide_font_is_subset(list, i, &c) != 0;
        ERL_NIF_TERM item = enif_make_tuple5(env, name, type, enc,
                                             enif_make_atom(env, embedded ? "true" : "false"),
                                             enif_make_atom(env, subset ? "true" : "false"));
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_font_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

/* Where image `i` is drawn: `out[0]` is `{x, y, width, height}` or `nil` when
 * the image has no placement, `out[1]` its rotation in degrees and `out[2]` the
 * placement matrix `[a, b, c, d, e, f]`. Returns 0, or the error code of the
 * accessor that failed. */
static int32_t image_placement(ErlNifEnv *env, const FfiImageList *list, int32_t i,
                               ERL_NIF_TERM out[3]) {
    int32_t c = 0;
    float bx = 0, by = 0, bw = 0, bh = 0;
    bool has_bbox = pdf_oxide_image_get_bbox(list, i, &bx, &by, &bw, &bh, &c);
    if (c != 0) return c;
    out[0] = has_bbox
                 ? enif_make_tuple4(env, enif_make_double(env, bx), enif_make_double(env, by),
                                    enif_make_double(env, bw), enif_make_double(env, bh))
                 : enif_make_atom(env, "nil");
    int32_t rotation = pdf_oxide_image_get_rotation(list, i, &c);
    if (c != 0) return c;
    out[1] = enif_make_int(env, rotation);
    float m[6] = {0};
    pdf_oxide_image_get_matrix(list, i, m, &c);
    if (c != 0) return c;
    ERL_NIF_TERM cells[6];
    for (int k = 0; k < 6; k++) cells[k] = enif_make_double(env, m[k]);
    out[2] = enif_make_list_from_array(env, cells, 6);
    return 0;
}

static ERL_NIF_TERM doc_embedded_images(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiImageList *list = pdf_document_get_embedded_images(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    int32_t n = pdf_oxide_image_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0;
        ERL_NIF_TERM placement[3];
        int32_t pcode = image_placement(env, list, i, placement);
        if (pcode != 0) {
            pdf_oxide_image_list_free(list);
            return err_tuple(env, pcode);
        }
        int32_t w = pdf_oxide_image_get_width(list, i, &c);
        int32_t h = pdf_oxide_image_get_height(list, i, &c);
        int32_t bpc = pdf_oxide_image_get_bits_per_component(list, i, &c);
        ERL_NIF_TERM format = take_string(env, pdf_oxide_image_get_format(list, i, &c));
        ERL_NIF_TERM colorspace = take_string(env, pdf_oxide_image_get_colorspace(list, i, &c));
        size_t dlen = 0;
        int32_t dc = 0;
        const uint8_t *p = pdf_oxide_image_get_data_borrowed(list, i, &dlen, &dc);
        ERL_NIF_TERM data;
        int32_t derr = borrowed_bytes(env, p, dlen, dc, &data);
        if (derr != 0) {
            pdf_oxide_image_list_free(list);
            return err_tuple(env, derr);
        }
        ERL_NIF_TERM item = enif_make_tuple9(env, enif_make_int(env, w),
                                             enif_make_int(env, h),
                                             enif_make_int(env, bpc),
                                             format, colorspace, data,
                                             placement[0], placement[1], placement[2]);
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_image_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

/* The images a page paints, read without decoding any of them: a list of
 * `{width, height, bits_per_component, colorspace, {x, y, width, height},
 * rotation, matrix, inline}`. */
static ERL_NIF_TERM doc_page_image_handles(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiImageHandleList *list = pdf_document_get_image_handles(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    int32_t n = pdf_oxide_image_handle_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0, w = 0, h = 0, bpc = 0, rot = 0;
        float bx = 0, by = 0, bw = 0, bh = 0, m[6] = {0};
        bool inl = false;
        w = pdf_oxide_image_handle_get_width(list, i, &c);
        if (c == 0) h = pdf_oxide_image_handle_get_height(list, i, &c);
        if (c == 0) bpc = pdf_oxide_image_handle_get_bits_per_component(list, i, &c);
        if (c == 0) pdf_oxide_image_handle_get_bbox(list, i, &bx, &by, &bw, &bh, &c);
        if (c == 0) rot = pdf_oxide_image_handle_get_rotation(list, i, &c);
        if (c == 0) pdf_oxide_image_handle_get_matrix(list, i, m, &c);
        if (c == 0) inl = pdf_oxide_image_handle_is_inline(list, i, &c);
        char *cs = c == 0 ? pdf_oxide_image_handle_get_colorspace(list, i, &c) : NULL;
        if (c != 0 || !cs) {
            pdf_oxide_image_handle_list_free(list);
            return err_tuple(env, c != 0 ? c : 5);
        }
        ERL_NIF_TERM colorspace = take_string(env, cs);
        ERL_NIF_TERM cells[6];
        for (int k = 0; k < 6; k++) cells[k] = enif_make_double(env, m[k]);
        ERL_NIF_TERM items_of[8] = {
            enif_make_int(env, w),
            enif_make_int(env, h),
            enif_make_int(env, bpc),
            colorspace,
            enif_make_tuple4(env, enif_make_double(env, bx), enif_make_double(env, by),
                             enif_make_double(env, bw), enif_make_double(env, bh)),
            enif_make_int(env, rot),
            enif_make_list_from_array(env, cells, 6),
            enif_make_atom(env, inl ? "true" : "false"),
        };
        items = enif_make_list_cell(env, enif_make_tuple_from_array(env, items_of, 8), items);
    }
    pdf_oxide_image_handle_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

static ERL_NIF_TERM doc_page_annotations(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiAnnotationList *list = pdf_document_get_page_annotations(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    int32_t n = pdf_oxide_annotation_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0;
        ERL_NIF_TERM type = take_string(env, pdf_oxide_annotation_get_type(list, i, &c));
        ERL_NIF_TERM subtype = take_string(env, pdf_oxide_annotation_get_subtype(list, i, &c));
        ERL_NIF_TERM content = take_string(env, pdf_oxide_annotation_get_content(list, i, &c));
        ERL_NIF_TERM author = take_string(env, pdf_oxide_annotation_get_author(list, i, &c));
        float x = 0, y = 0, w = 0, h = 0;
        pdf_oxide_annotation_get_rect(list, i, &x, &y, &w, &h, &c);
        float bw = pdf_oxide_annotation_get_border_width(list, i, &c);
        ERL_NIF_TERM item = enif_make_tuple(env, 9, type, subtype, content, author,
                                            enif_make_double(env, x), enif_make_double(env, y),
                                            enif_make_double(env, w), enif_make_double(env, h),
                                            enif_make_double(env, bw));
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_annotation_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

static ERL_NIF_TERM doc_extract_paths(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiPathList *list = pdf_document_extract_paths(r->h, page, &code);
    if (!list) return err_tuple(env, code);
    int32_t n = pdf_oxide_path_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0;
        float x = 0, y = 0, w = 0, h = 0;
        pdf_oxide_path_get_bbox(list, i, &x, &y, &w, &h, &c);
        float rx = 0, ry = 0, rw = 0, rh = 0;
        pdf_oxide_path_get_rendered_bbox(list, i, &rx, &ry, &rw, &rh, &c);
        float sw = pdf_oxide_path_get_stroke_width(list, i, &c);
        bool stroke = pdf_oxide_path_has_stroke(list, i, &c);
        bool fill = pdf_oxide_path_has_fill(list, i, &c);
        int32_t ops = pdf_oxide_path_get_operation_count(list, i, &c);
        ERL_NIF_TERM item = enif_make_tuple(env, 12,
                                            enif_make_double(env, x), enif_make_double(env, y),
                                            enif_make_double(env, w), enif_make_double(env, h),
                                            enif_make_double(env, rx), enif_make_double(env, ry),
                                            enif_make_double(env, rw), enif_make_double(env, rh),
                                            enif_make_double(env, sw),
                                            enif_make_atom(env, stroke ? "true" : "false"),
                                            enif_make_atom(env, fill ? "true" : "false"),
                                            enif_make_int(env, ops));
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_path_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

/* Build the {:ok, [search-result tuples]} term from an owned results handle and
 * free it via pdf_oxide_search_result_free (NOT _list_free). */
static ERL_NIF_TERM search_results_term(ErlNifEnv *env, FfiSearchResults *list) {
    int32_t n = pdf_oxide_search_result_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0;
        ERL_NIF_TERM text = take_string(env, pdf_oxide_search_result_get_text(list, i, &c));
        int32_t pg = pdf_oxide_search_result_get_page(list, i, &c);
        float x = 0, y = 0, w = 0, h = 0;
        pdf_oxide_search_result_get_bbox(list, i, &x, &y, &w, &h, &c);
        /* One box per text run the match touches (one per line). */
        int32_t nb = pdf_oxide_search_result_get_span_box_count(list, i, &c);
        ERL_NIF_TERM boxes = enif_make_list(env, 0);
        for (int32_t b = nb - 1; b >= 0; b--) {
            float bx = 0, by = 0, bw = 0, bh = 0;
            pdf_oxide_search_result_get_span_box(list, i, b, &bx, &by, &bw, &bh, &c);
            boxes = enif_make_list_cell(env,
                                        enif_make_tuple4(env, enif_make_double(env, bx),
                                                         enif_make_double(env, by),
                                                         enif_make_double(env, bw),
                                                         enif_make_double(env, bh)),
                                        boxes);
        }
        bool measured = pdf_oxide_search_result_get_bbox_from_glyphs(list, i, &c);
        ERL_NIF_TERM fields[8] = {text, enif_make_int(env, pg),
                                  enif_make_double(env, x), enif_make_double(env, y),
                                  enif_make_double(env, w), enif_make_double(env, h),
                                  boxes, enif_make_atom(env, measured ? "true" : "false")};
        ERL_NIF_TERM item = enif_make_tuple_from_array(env, fields, 8);
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_search_result_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

static ERL_NIF_TERM doc_search_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page) || page < 0)
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    char *term = term_to_cstr(env, a[2]);
    if (!term) return enif_make_badarg(env);
    bool case_sensitive = enif_is_identical(a[3], enif_make_atom(env, "true"));
    int32_t code = 0;
    FfiSearchResults *list = pdf_document_search_page(r->h, page, term, case_sensitive, &code);
    enif_free(term);
    if (!list) return err_tuple(env, code);
    return search_results_term(env, list);
}

static ERL_NIF_TERM doc_search_all(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    char *term = term_to_cstr(env, a[1]);
    if (!term) return enif_make_badarg(env);
    bool case_sensitive = enif_is_identical(a[2], enif_make_atom(env, "true"));
    int32_t code = 0;
    FfiSearchResults *list = pdf_document_search_all(r->h, term, case_sensitive, &code);
    enif_free(term);
    if (!list) return err_tuple(env, code);
    return search_results_term(env, list);
}

/* Build the search index for every page up front, instead of the lazy
 * per-page build doc_search_page/doc_search_all otherwise do on first use. */
static ERL_NIF_TERM doc_prepare_search(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    pdf_document_prepare_search(r->h, &code);
    return code == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

/* Drop the cached search index, if any, freeing its memory. doc_search_page/
 * doc_search_all rebuild it lazily on next use. */
static ERL_NIF_TERM doc_clear_search_index(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    pdf_document_clear_search_index(r->h, &code);
    return code == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

/* ── page rendering (phase 3) ────────────────────────────────────────────────
 * Each render returns an FfiRenderedImage handle (NULL on error). The handle is
 * wrapped in an IMG_RES resource whose destructor frees it via
 * pdf_rendered_image_free; the live handle is kept so save/3 can call
 * pdf_save_rendered_image. width/height/data are read once into the returned
 * tuple; data bytes are copied into a binary and freed via free_bytes. All are
 * dirty CPU-bound (rendering rasterises the page). */

/* Read width/height/data from a rendered-image handle and return
 * {:ok, {ref, width, height, data}}, keeping the handle live in IMG_RES. */
static ERL_NIF_TERM make_rendered_image(ErlNifEnv *env, FfiRenderedImage *h) {
    int32_t c = 0;
    int32_t w = pdf_get_rendered_image_width(h, &c);
    int32_t hgt = pdf_get_rendered_image_height(h, &c);
    size_t dlen = 0;
    int32_t dc = 0;
    const uint8_t *p = pdf_get_rendered_image_data_borrowed(h, &dlen, &dc);
    ERL_NIF_TERM data;
    int32_t derr = borrowed_bytes(env, p, dlen, dc, &data);
    if (derr != 0) {
        pdf_rendered_image_free(h);
        return err_tuple(env, derr);
    }
    ImgRes *r = alloc_res(IMG_RES, sizeof(ImgRes));
    r->h = h;
    ERL_NIF_TERM ref = enif_make_resource(env, r);
    enif_release_resource(r);
    ERL_NIF_TERM tuple = enif_make_tuple4(env, ref, enif_make_int(env, w < 0 ? 0 : w),
                                          enif_make_int(env, hgt < 0 ? 0 : hgt), data);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), tuple);
}

static ERL_NIF_TERM doc_render_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, format;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_int(env, a[2], &format))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiRenderedImage *h = pdf_render_page(r->h, page_index, format, &code);
    if (!h) return err_tuple(env, code);
    return make_rendered_image(env, h);
}

static ERL_NIF_TERM doc_render_page_zoom(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, format;
    double zoom;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_double(env, a[2], &zoom) ||
        !enif_get_int(env, a[3], &format))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiRenderedImage *h = pdf_render_page_zoom(r->h, page_index, (float)zoom, format, &code);
    if (!h) return err_tuple(env, code);
    return make_rendered_image(env, h);
}

static ERL_NIF_TERM doc_render_page_thumbnail(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, size, format;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_int(env, a[2], &size) ||
        !enif_get_int(env, a[3], &format))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiRenderedImage *h = pdf_render_page_thumbnail(r->h, page_index, size, format, &code);
    if (!h) return err_tuple(env, code);
    return make_rendered_image(env, h);
}

/* Save a rendered image to a file path via the live handle. Returns :ok or
 * {:error, code}. */
static ERL_NIF_TERM img_save(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ImgRes *r;
    if (!enif_get_resource(env, a[0], IMG_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    char *path = term_to_cstr(env, a[1]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_save_rendered_image(r->h, path, &code);
    enif_free(path);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

/* Explicit, idempotent close: free the native handle now and null it so the GC
 * destructor is a no-op and later use raises (badarg). */
static ERL_NIF_TERM doc_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_document_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}
static ERL_NIF_TERM pdf_close_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PdfRes *r;
    if (!enif_get_resource(env, a[0], PDF_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── document editor ──────────────────────────────────────────────────────────
 * A DocumentEditor handle wraps an owned native editor, freed by the GC dtor
 * (edit_dtor) or eagerly by editor_close/1. Every accessor first reads the
 * EDIT_RES resource and NULL-guards r->h (a closed handle raises badarg). int32
 * C return values are status codes: a non-zero status OR a set error_code is a
 * failure → {:error, code}; bool-ish is_* queries return {:ok, bool}. String
 * returns become binaries (free_string); byte returns become binaries
 * (free_bytes). All are dirty CPU-bound (editing parses/rewrites the file). */

/* Read the editor resource into r and NULL-guard its handle. */
#define GET_EDIT                                                                 \
    EditRes *r;                                                                  \
    if (!enif_get_resource(env, a[0], EDIT_RES, (void **)&r))                    \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM make_editor(ErlNifEnv *env, DocumentEditor *h) {
    EditRes *r = alloc_res(EDIT_RES, sizeof(EditRes));
    r->h = h;
    ERL_NIF_TERM term = enif_make_resource(env, r);
    enif_release_resource(r);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

/* Wrap an owned byte buffer into {:ok, binary}, freeing it via free_bytes. */
static ERL_NIF_TERM ok_bytes(ErlNifEnv *env, uint8_t *p, size_t n, int32_t code) {
    if (!p) return err_tuple(env, code);
    ERL_NIF_TERM bin;
    unsigned char *buf = enif_make_new_binary(env, n, &bin);
    if (n) memcpy(buf, p, n);
    free_bytes(p);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), bin);
}

static ERL_NIF_TERM editor_open(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *path = term_to_cstr(env, a[0]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    DocumentEditor *h = document_editor_open(path, &code);
    enif_free(path);
    return h ? make_editor(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM editor_open_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    DocumentEditor *h = document_editor_open_from_bytes(bin.data, bin.size, &code);
    return h ? make_editor(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM editor_is_modified(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    return enif_make_atom(env, document_editor_is_modified(r->h) ? "true" : "false");
}

static ERL_NIF_TERM editor_source_path(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    { char *text_ = document_editor_get_source_path(r->h, &code); return ok_string(env, text_, code); }
}

static ERL_NIF_TERM editor_version(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    uint8_t maj = 0, min = 0;
    document_editor_get_version(r->h, &maj, &min);
    return enif_make_tuple2(env, enif_make_int(env, maj), enif_make_int(env, min));
}

static ERL_NIF_TERM editor_page_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    int32_t n = document_editor_get_page_count(r->h, &code);
    if (n < 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, n));
}

static ERL_NIF_TERM editor_get_producer(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    { char *text_ = document_editor_get_producer(r->h, &code); return ok_string(env, text_, code); }
}

static ERL_NIF_TERM editor_set_producer(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *value = term_to_cstr(env, a[1]);
    if (!value) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_set_producer(r->h, value, &code);
    enif_free(value);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_get_creation_date(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    { char *text_ = document_editor_get_creation_date(r->h, &code); return ok_string(env, text_, code); }
}

static ERL_NIF_TERM editor_set_creation_date(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *date = term_to_cstr(env, a[1]);
    if (!date) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_set_creation_date(r->h, date, &code);
    enif_free(date);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_save(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *path = term_to_cstr(env, a[1]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_save(r->h, path, &code);
    enif_free(path);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_save_to_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t *p = document_editor_save_to_bytes(r->h, &len, &code);
    return ok_bytes(env, p, (size_t)len, code);
}

static ERL_NIF_TERM editor_save_to_bytes_with_options(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    bool compress = enif_is_identical(a[1], enif_make_atom(env, "true"));
    bool gc = enif_is_identical(a[2], enif_make_atom(env, "true"));
    bool linearize = enif_is_identical(a[3], enif_make_atom(env, "true"));
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t *p = document_editor_save_to_bytes_with_options(r->h, compress, gc, linearize, &len, &code);
    return ok_bytes(env, p, (size_t)len, code);
}

static ERL_NIF_TERM editor_extract_pages_to_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned count = 0;
    if (!enif_get_list_length(env, a[1], &count)) return enif_make_badarg(env);
    int32_t *pages = NULL;
    if (count > 0) {
        pages = enif_alloc(count * sizeof(int32_t));
        if (!pages) return enif_make_badarg(env);
        ERL_NIF_TERM list = a[1], head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            int v;
            if (!enif_get_int(env, head, &v)) { enif_free(pages); return enif_make_badarg(env); }
            pages[i++] = (int32_t)v;
        }
    }
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t *p = document_editor_extract_pages_to_bytes(r->h, pages, (uintptr_t)count, &len, &code);
    if (pages) enif_free(pages);
    return ok_bytes(env, p, (size_t)len, code);
}

static ERL_NIF_TERM editor_convert_to_pdf_a(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int level;
    if (!enif_get_int(env, a[1], &level)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_convert_to_pdf_a(r->h, level, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_save_encrypted_to_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *user_pw = term_to_cstr(env, a[1]);
    char *owner_pw = term_to_cstr(env, a[2]);
    if (!user_pw || !owner_pw) { enif_free(user_pw); enif_free(owner_pw); return enif_make_badarg(env); }
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t *p = document_editor_save_encrypted_to_bytes(r->h, user_pw, owner_pw, &len, &code);
    enif_free(user_pw); enif_free(owner_pw);
    return ok_bytes(env, p, (size_t)len, code);
}

static ERL_NIF_TERM editor_merge_from_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[1], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_merge_from_bytes(r->h, bin.data, bin.size, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_embed_file(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[2], &bin)) { enif_free(name); return enif_make_badarg(env); }
    int32_t code = 0;
    int rc = document_editor_embed_file(r->h, name, bin.data, bin.size, &code);
    enif_free(name);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_apply_page_redactions(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_apply_page_redactions(r->h, (uintptr_t)page, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_apply_all_redactions(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    int rc = document_editor_apply_all_redactions(r->h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_rotate_all_pages(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int degrees;
    if (!enif_get_int(env, a[1], &degrees)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_rotate_all_pages(r->h, degrees, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_rotate_page_by(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    int degrees;
    if (!enif_get_ulong(env, a[1], &page) || !enif_get_int(env, a[2], &degrees))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_rotate_page_by(r->h, (uintptr_t)page, degrees, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

/* Build {:ok, {x, y, w, h}} from the four out-params (crop/media box). */
static ERL_NIF_TERM box_getter(ErlNifEnv *env, EditRes *r, unsigned long page,
                               int32_t (*cfn)(DocumentEditor *, uintptr_t, double *,
                                              double *, double *, double *, int32_t *)) {
    double x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    int rc = cfn(r->h, (uintptr_t)page, &x, &y, &w, &h, &code);
    if (rc != 0) return err_tuple(env, code);
    ERL_NIF_TERM box = enif_make_tuple4(env, enif_make_double(env, x), enif_make_double(env, y),
                                        enif_make_double(env, w), enif_make_double(env, h));
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), box);
}

static ERL_NIF_TERM editor_get_media_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    return box_getter(env, r, page, document_editor_get_page_media_box);
}

static ERL_NIF_TERM editor_get_crop_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    return box_getter(env, r, page, document_editor_get_page_crop_box);
}

/* Set a crop/media box from (page, x, y, w, h). */
static ERL_NIF_TERM box_setter(ErlNifEnv *env, const ERL_NIF_TERM a[], EditRes *r,
                               int32_t (*cfn)(DocumentEditor *, uintptr_t, double,
                                              double, double, double, int32_t *)) {
    unsigned long page;
    double x, y, w, h;
    if (!enif_get_ulong(env, a[1], &page) ||
        !enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = cfn(r->h, (uintptr_t)page, x, y, w, h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_set_media_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    return box_setter(env, a, r, document_editor_set_page_media_box);
}

static ERL_NIF_TERM editor_set_crop_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    return box_setter(env, a, r, document_editor_set_page_crop_box);
}

static ERL_NIF_TERM editor_erase_regions(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    /* a[2] is a list of {x, y, w, h} tuples flattened into doubles. */
    unsigned count = 0;
    if (!enif_get_list_length(env, a[2], &count)) return enif_make_badarg(env);
    double *rects = NULL;
    if (count > 0) {
        rects = enif_alloc(count * 4 * sizeof(double));
        if (!rects) return enif_make_badarg(env);
        ERL_NIF_TERM list = a[2], head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            int arity;
            const ERL_NIF_TERM *quad;
            if (!enif_get_tuple(env, head, &arity, &quad) || arity != 4) {
                enif_free(rects); return enif_make_badarg(env);
            }
            for (int j = 0; j < 4; j++) {
                if (!enif_get_double(env, quad[j], &rects[i * 4 + j])) {
                    enif_free(rects); return enif_make_badarg(env);
                }
            }
            i++;
        }
    }
    int32_t code = 0;
    int rc = document_editor_erase_regions(r->h, (uintptr_t)page, rects, (uintptr_t)count, &code);
    if (rects) enif_free(rects);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_clear_erase_regions(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_clear_erase_regions(r->h, (uintptr_t)page, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_is_marked_for_flatten(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    int32_t v = document_editor_is_page_marked_for_flatten(r->h, (uintptr_t)page);
    if (v < 0) return err_tuple(env, v);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, v == 1 ? "true" : "false"));
}

static ERL_NIF_TERM editor_unmark_for_flatten(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_unmark_page_for_flatten(r->h, (uintptr_t)page, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_is_marked_for_redaction(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    int32_t v = document_editor_is_page_marked_for_redaction(r->h, (uintptr_t)page);
    if (v < 0) return err_tuple(env, v);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, v == 1 ? "true" : "false"));
}

static ERL_NIF_TERM editor_unmark_for_redaction(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    unsigned long page;
    if (!enif_get_ulong(env, a[1], &page)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_unmark_page_for_redaction(r->h, (uintptr_t)page, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_delete_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page_index;
    if (!enif_get_int(env, a[1], &page_index) || page_index < 0) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_delete_page(r->h, page_index, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_move_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int from, to;
    if (!enif_get_int(env, a[1], &from) || !enif_get_int(env, a[2], &to))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_move_page(r->h, from, to, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_get_page_rotation(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page_index;
    if (!enif_get_int(env, a[1], &page_index) || page_index < 0) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t deg = document_editor_get_page_rotation(r->h, page_index, &code);
    if (deg < 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, deg));
}

static ERL_NIF_TERM editor_set_page_rotation(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page_index, degrees;
    if (!enif_get_int(env, a[1], &page_index) || page_index < 0 || !enif_get_int(env, a[2], &degrees))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_set_page_rotation(r->h, page_index, degrees, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_erase_region(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page_index;
    double x, y, w, h;
    if (!enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_erase_region(r->h, page_index, (float)x, (float)y, (float)w, (float)h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_flatten_annotations(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page_index;
    if (!enif_get_int(env, a[1], &page_index) || page_index < 0) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_flatten_annotations(r->h, page_index, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_flatten_all_annotations(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    int rc = document_editor_flatten_all_annotations(r->h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_crop_margins(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    double left, right, top, bottom;
    if (!enif_get_double(env, a[1], &left) || !enif_get_double(env, a[2], &right) ||
        !enif_get_double(env, a[3], &top) || !enif_get_double(env, a[4], &bottom))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_crop_margins(r->h, (float)left, (float)right, (float)top, (float)bottom, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_merge_from(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *source = term_to_cstr(env, a[1]);
    if (!source) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_merge_from(r->h, source, &code);
    enif_free(source);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_save_encrypted(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *path = term_to_cstr(env, a[1]);
    char *user_pw = term_to_cstr(env, a[2]);
    char *owner_pw = term_to_cstr(env, a[3]);
    if (!path || !user_pw || !owner_pw) {
        enif_free(path); enif_free(user_pw); enif_free(owner_pw);
        return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = document_editor_save_encrypted(r->h, path, user_pw, owner_pw, &code);
    enif_free(path); enif_free(user_pw); enif_free(owner_pw);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_set_form_field_value(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    char *name = term_to_cstr(env, a[1]);
    char *value = term_to_cstr(env, a[2]);
    if (!name || !value) { enif_free(name); enif_free(value); return enif_make_badarg(env); }
    int32_t code = 0;
    int rc = document_editor_set_form_field_value(r->h, name, value, &code);
    enif_free(name); enif_free(value);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_flatten_forms(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    int rc = document_editor_flatten_forms(r->h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_flatten_forms_on_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page_index;
    if (!enif_get_int(env, a[1], &page_index) || page_index < 0) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = document_editor_flatten_forms_on_page(r->h, page_index, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM editor_flatten_warnings_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t n = document_editor_flatten_warnings_count(r->h);
    if (n < 0) return err_tuple(env, n);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, n));
}

static ERL_NIF_TERM editor_flatten_warning(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = document_editor_flatten_warning(r->h, index, &code); return ok_string(env, text_, code); }
}

/* Explicit, idempotent close: free the native handle now and null it so the GC
 * destructor is a no-op and later use raises (badarg). */
static ERL_NIF_TERM editor_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    EditRes *r;
    if (!enif_get_resource(env, a[0], EDIT_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { document_editor_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── PDF creation builder ──────────────────────────────────────────────────────
 * Three owned handle types, each freed by its GC dtor or eagerly by its
 * *_close/1: a DocumentBuilder (DBLD_RES), a PageBuilder (PBLD_RES) started off a
 * document builder, and an EmbeddedFont (FONT_RES). int32 C returns are status
 * codes (0 = ok; non-zero or a set error_code → {:error, code}); byte returns
 * (build/encrypted bytes) use a uintptr out-len and free_bytes. C string-array
 * args (const char* const*) and float/int32 array args are marshalled from
 * Elixir lists. A successful register_embedded_font CONSUMES the font handle —
 * the wrapper is nulled so neither the dtor nor a later close double-frees it.
 * pdf_page_builder_done likewise consumes the page handle (null on success).
 * All are dirty CPU-bound (building lays out + serialises a PDF). */

/* Read the document-builder resource into r and NULL-guard its handle. */
#define GET_DBLD                                                                  \
    DBldRes *r;                                                                   \
    if (!enif_get_resource(env, a[0], DBLD_RES, (void **)&r))                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

/* Read the page-builder resource into r and NULL-guard its handle. */
#define GET_PBLD                                                                  \
    PBldRes *r;                                                                   \
    if (!enif_get_resource(env, a[0], PBLD_RES, (void **)&r))                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

/* Marshal an Elixir list of binaries into a heap array of owned C strings.
 * On success *out points to count cstrings (caller frees each + the array via
 * free_cstr_array); returns 1. Returns 0 (badarg) on any failure. */
static int list_to_cstr_array(ErlNifEnv *env, ERL_NIF_TERM list_term,
                              char ***out, unsigned *out_count) {
    unsigned count = 0;
    if (!enif_get_list_length(env, list_term, &count)) return 0;
    char **arr = NULL;
    if (count > 0) {
        arr = enif_alloc(count * sizeof(char *));
        if (!arr) return 0;
        ERL_NIF_TERM list = list_term, head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            char *s = term_to_cstr(env, head);
            if (!s) {
                for (unsigned k = 0; k < i; k++) enif_free(arr[k]);
                enif_free(arr);
                return 0;
            }
            arr[i++] = s;
        }
    }
    *out = arr;
    *out_count = count;
    return 1;
}

static void free_cstr_array(char **arr, unsigned count) {
    if (!arr) return;
    for (unsigned i = 0; i < count; i++) enif_free(arr[i]);
    enif_free(arr);
}

/* Marshal an Elixir list of numbers into a heap array of floats. Returns 1 on
 * success (*out is NULL when count==0), 0 (badarg) otherwise. Caller frees. */
static int list_to_float_array(ErlNifEnv *env, ERL_NIF_TERM list_term,
                               float **out, unsigned *out_count) {
    unsigned count = 0;
    if (!enif_get_list_length(env, list_term, &count)) return 0;
    float *arr = NULL;
    if (count > 0) {
        arr = enif_alloc(count * sizeof(float));
        if (!arr) return 0;
        ERL_NIF_TERM list = list_term, head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            double v;
            if (!enif_get_double(env, head, &v)) {
                int iv;
                if (!enif_get_int(env, head, &iv)) { enif_free(arr); return 0; }
                v = (double)iv;
            }
            arr[i++] = (float)v;
        }
    }
    *out = arr;
    *out_count = count;
    return 1;
}

/* Marshal an Elixir list of integers into a heap array of int32. */
static int list_to_i32_array(ErlNifEnv *env, ERL_NIF_TERM list_term,
                             int32_t **out, unsigned *out_count) {
    unsigned count = 0;
    if (!enif_get_list_length(env, list_term, &count)) return 0;
    int32_t *arr = NULL;
    if (count > 0) {
        arr = enif_alloc(count * sizeof(int32_t));
        if (!arr) return 0;
        ERL_NIF_TERM list = list_term, head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            int iv;
            if (!enif_get_int(env, head, &iv)) { enif_free(arr); return 0; }
            arr[i++] = (int32_t)iv;
        }
    }
    *out = arr;
    *out_count = count;
    return 1;
}

/* ── EmbeddedFont ─────────────────────────────────────────────────────────── */
static ERL_NIF_TERM make_font(ErlNifEnv *env, EmbeddedFont *h) {
    FontRes *r = alloc_res(FONT_RES, sizeof(FontRes));
    r->h = h;
    ERL_NIF_TERM term = enif_make_resource(env, r);
    enif_release_resource(r);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM font_from_file(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *path = term_to_cstr(env, a[0]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    EmbeddedFont *h = pdf_embedded_font_from_file(path, &code);
    enif_free(path);
    return h ? make_font(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM font_from_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    /* a[1] is the optional name binary; an empty binary means "use PS name". */
    char *name = term_to_cstr(env, a[1]);
    if (!name && !enif_is_atom(env, a[1])) return enif_make_badarg(env);
    int32_t code = 0;
    const char *name_arg = (name && name[0]) ? name : NULL;
    EmbeddedFont *h = pdf_embedded_font_from_bytes(bin.data, bin.size, name_arg, &code);
    enif_free(name);
    return h ? make_font(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM font_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    FontRes *r;
    if (!enif_get_resource(env, a[0], FONT_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_embedded_font_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── DocumentBuilder ──────────────────────────────────────────────────────── */
static ERL_NIF_TERM make_doc_builder(ErlNifEnv *env, FfiDocumentBuilder *h) {
    DBldRes *r = alloc_res(DBLD_RES, sizeof(DBldRes));
    r->h = h;
    ERL_NIF_TERM term = enif_make_resource(env, r);
    enif_release_resource(r);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM make_page_builder(ErlNifEnv *env, FfiPageBuilder *h, DBldRes *parent) {
    PBldRes *r = alloc_res(PBLD_RES, sizeof(PBldRes));
    r->h = h;
    enif_keep_resource(parent);
    r->parent = parent;
    ERL_NIF_TERM term = enif_make_resource(env, r);
    enif_release_resource(r);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

static ERL_NIF_TERM dbld_create(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    int32_t code = 0;
    FfiDocumentBuilder *h = pdf_document_builder_create(&code);
    return h ? make_doc_builder(env, h) : err_tuple(env, code);
}

/* DocumentBuilder string-setter family (title/author/subject/keywords/creator/
 * on_open/language). Each takes one string arg and returns :ok / {:error}. */
#define DBLD_STR_NIF(name, cfn)                                                  \
    static ERL_NIF_TERM name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {\
        (void)argc;                                                            \
        GET_DBLD                                                               \
        char *s = term_to_cstr(env, a[1]);                                    \
        if (!s) return enif_make_badarg(env);                                 \
        int32_t code = 0;                                                      \
        int rc = cfn(r->h, s, &code);                                          \
        enif_free(s);                                                          \
        return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);    \
    }
DBLD_STR_NIF(dbld_set_title, pdf_document_builder_set_title)
DBLD_STR_NIF(dbld_set_author, pdf_document_builder_set_author)
DBLD_STR_NIF(dbld_set_subject, pdf_document_builder_set_subject)
DBLD_STR_NIF(dbld_set_keywords, pdf_document_builder_set_keywords)
DBLD_STR_NIF(dbld_set_creator, pdf_document_builder_set_creator)
DBLD_STR_NIF(dbld_on_open, pdf_document_builder_on_open)
DBLD_STR_NIF(dbld_language, pdf_document_builder_language)

static ERL_NIF_TERM dbld_tagged_pdf_ua1(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    int32_t code = 0;
    int rc = pdf_document_builder_tagged_pdf_ua1(r->h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_role_map(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    char *custom = term_to_cstr(env, a[1]);
    char *standard = term_to_cstr(env, a[2]);
    if (!custom || !standard) { enif_free(custom); enif_free(standard); return enif_make_badarg(env); }
    int32_t code = 0;
    int rc = pdf_document_builder_role_map(r->h, custom, standard, &code);
    enif_free(custom); enif_free(standard);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_named_destination(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    int page_index = 0;
    if (!enif_get_int(env, a[2], &page_index) || page_index < 0) return enif_make_badarg(env);
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_document_builder_named_destination(r->h, name, (uintptr_t)page_index, &code);
    enif_free(name);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_register_embedded_font(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    FontRes *fr;
    if (!enif_get_resource(env, a[2], FONT_RES, (void **)&fr) || !fr->h) {
        enif_free(name);
        return enif_make_badarg(env);
    }
    /* The builder takes the font: no other call may use it meanwhile. */
    if (!guard_claim_sole(&fr->guard)) {
        enif_free(name);
        return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_document_builder_register_embedded_font(r->h, name, fr->h, &code);
    enif_free(name);
    /* On success the builder consumed the font: null the wrapper so neither the
     * GC dtor nor a later font_close double-frees it. On error the claim above
     * closes it when this call ends. */
    if (rc == 0) { fr->h = NULL; return enif_make_atom(env, "ok"); }
    return err_tuple(env, code);
}

static ERL_NIF_TERM dbld_a4_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    int32_t code = 0;
    FfiPageBuilder *h = pdf_document_builder_a4_page(r->h, &code);
    return h ? make_page_builder(env, h, r) : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_letter_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    int32_t code = 0;
    FfiPageBuilder *h = pdf_document_builder_letter_page(r->h, &code);
    return h ? make_page_builder(env, h, r) : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    double width, height;
    if (!enif_get_double(env, a[1], &width) || !enif_get_double(env, a[2], &height))
        return enif_make_badarg(env);
    int32_t code = 0;
    FfiPageBuilder *h = pdf_document_builder_page(r->h, (float)width, (float)height, &code);
    return h ? make_page_builder(env, h, r) : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_build(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_document_builder_build(r->h, &len, &code);
    return ok_bytes(env, p, (size_t)len, code);
}

static ERL_NIF_TERM dbld_save(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    char *path = term_to_cstr(env, a[1]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_document_builder_save(r->h, path, &code);
    enif_free(path);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_save_encrypted(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    char *path = term_to_cstr(env, a[1]);
    char *user_pw = term_to_cstr(env, a[2]);
    char *owner_pw = term_to_cstr(env, a[3]);
    if (!path || !user_pw || !owner_pw) {
        enif_free(path); enif_free(user_pw); enif_free(owner_pw);
        return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_document_builder_save_encrypted(r->h, path, user_pw, owner_pw, &code);
    enif_free(path); enif_free(user_pw); enif_free(owner_pw);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM dbld_to_bytes_encrypted(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DBLD
    char *user_pw = term_to_cstr(env, a[1]);
    char *owner_pw = term_to_cstr(env, a[2]);
    if (!user_pw || !owner_pw) { enif_free(user_pw); enif_free(owner_pw); return enif_make_badarg(env); }
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_document_builder_to_bytes_encrypted(r->h, user_pw, owner_pw, &len, &code);
    enif_free(user_pw); enif_free(owner_pw);
    return ok_bytes(env, p, (size_t)len, code);
}

static ERL_NIF_TERM dbld_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DBldRes *r;
    if (!enif_get_resource(env, a[0], DBLD_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_document_builder_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── PageBuilder ──────────────────────────────────────────────────────────── */

/* PageBuilder no-arg op family (horizontal_rule/watermark_confidential/
 * watermark_draft/newline/new_page_same_size/streaming_table_flush/
 * streaming_table_finish). Each returns :ok / {:error}. */
#define PBLD_NOARG_NIF(name, cfn)                                               \
    static ERL_NIF_TERM name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {\
        (void)argc;                                                            \
        GET_PBLD                                                               \
        int32_t code = 0;                                                      \
        int rc = cfn(r->h, &code);                                             \
        return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);    \
    }
PBLD_NOARG_NIF(pbld_horizontal_rule, pdf_page_builder_horizontal_rule)
PBLD_NOARG_NIF(pbld_watermark_confidential, pdf_page_builder_watermark_confidential)
PBLD_NOARG_NIF(pbld_watermark_draft, pdf_page_builder_watermark_draft)
PBLD_NOARG_NIF(pbld_newline, pdf_page_builder_newline)
PBLD_NOARG_NIF(pbld_new_page_same_size, pdf_page_builder_new_page_same_size)
PBLD_NOARG_NIF(pbld_streaming_table_flush, pdf_page_builder_streaming_table_flush)
PBLD_NOARG_NIF(pbld_streaming_table_finish, pdf_page_builder_streaming_table_finish)

/* PageBuilder single-string op family (text/paragraph/link_url/link_named/
 * link_javascript/on_open/on_close/field ops/sticky_note/watermark/stamp/
 * inline/inline_bold/inline_italic). */
#define PBLD_STR_NIF(name, cfn)                                                 \
    static ERL_NIF_TERM name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {\
        (void)argc;                                                            \
        GET_PBLD                                                               \
        char *s = term_to_cstr(env, a[1]);                                    \
        if (!s) return enif_make_badarg(env);                                 \
        int32_t code = 0;                                                      \
        int rc = cfn(r->h, s, &code);                                          \
        enif_free(s);                                                          \
        return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);    \
    }
PBLD_STR_NIF(pbld_text, pdf_page_builder_text)
PBLD_STR_NIF(pbld_paragraph, pdf_page_builder_paragraph)
PBLD_STR_NIF(pbld_link_url, pdf_page_builder_link_url)
PBLD_STR_NIF(pbld_link_named, pdf_page_builder_link_named)
PBLD_STR_NIF(pbld_link_javascript, pdf_page_builder_link_javascript)
PBLD_STR_NIF(pbld_on_open, pdf_page_builder_on_open)
PBLD_STR_NIF(pbld_on_close, pdf_page_builder_on_close)
PBLD_STR_NIF(pbld_field_keystroke, pdf_page_builder_field_keystroke)
PBLD_STR_NIF(pbld_field_format, pdf_page_builder_field_format)
PBLD_STR_NIF(pbld_field_validate, pdf_page_builder_field_validate)
PBLD_STR_NIF(pbld_field_calculate, pdf_page_builder_field_calculate)
PBLD_STR_NIF(pbld_sticky_note, pdf_page_builder_sticky_note)
PBLD_STR_NIF(pbld_watermark, pdf_page_builder_watermark)
PBLD_STR_NIF(pbld_stamp, pdf_page_builder_stamp)
PBLD_STR_NIF(pbld_inline, pdf_page_builder_inline)
PBLD_STR_NIF(pbld_inline_bold, pdf_page_builder_inline_bold)
PBLD_STR_NIF(pbld_inline_italic, pdf_page_builder_inline_italic)

/* PageBuilder RGB-decoration family (highlight/underline/strikeout/squiggly):
 * (r, g, b) floats. */
#define PBLD_RGB_NIF(name, cfn)                                                 \
    static ERL_NIF_TERM name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {\
        (void)argc;                                                            \
        GET_PBLD                                                               \
        double rr, gg, bb;                                                     \
        if (!enif_get_double(env, a[1], &rr) || !enif_get_double(env, a[2], &gg) || \
            !enif_get_double(env, a[3], &bb))                                  \
            return enif_make_badarg(env);                                      \
        int32_t code = 0;                                                      \
        int rc = cfn(r->h, (float)rr, (float)gg, (float)bb, &code);           \
        return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);    \
    }
PBLD_RGB_NIF(pbld_highlight, pdf_page_builder_highlight)
PBLD_RGB_NIF(pbld_underline, pdf_page_builder_underline)
PBLD_RGB_NIF(pbld_strikeout, pdf_page_builder_strikeout)
PBLD_RGB_NIF(pbld_squiggly, pdf_page_builder_squiggly)

static ERL_NIF_TERM pbld_font(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    double size;
    if (!enif_get_double(env, a[2], &size)) { enif_free(name); return enif_make_badarg(env); }
    int32_t code = 0;
    int rc = pdf_page_builder_font(r->h, name, (float)size, &code);
    enif_free(name);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_at(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_at(r->h, (float)x, (float)y, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_heading(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    int level;
    if (!enif_get_int(env, a[1], &level)) return enif_make_badarg(env);
    char *text = term_to_cstr(env, a[2]);
    if (!text) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_heading(r->h, (uint8_t)level, text, &code);
    enif_free(text);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_space(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double points;
    if (!enif_get_double(env, a[1], &points)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_space(r->h, (float)points, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_link_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    unsigned long page_index;
    if (!enif_get_ulong(env, a[1], &page_index)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_link_page(r->h, (uintptr_t)page_index, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_sticky_note_at(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y))
        return enif_make_badarg(env);
    char *text = term_to_cstr(env, a[3]);
    if (!text) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_sticky_note_at(r->h, (float)x, (float)y, text, &code);
    enif_free(text);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_freetext(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y, w, h;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y) ||
        !enif_get_double(env, a[3], &w) || !enif_get_double(env, a[4], &h))
        return enif_make_badarg(env);
    char *text = term_to_cstr(env, a[5]);
    if (!text) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_freetext(r->h, (float)x, (float)y, (float)w, (float)h, text, &code);
    enif_free(text);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_inline_color(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double rr, gg, bb;
    if (!enif_get_double(env, a[1], &rr) || !enif_get_double(env, a[2], &gg) ||
        !enif_get_double(env, a[3], &bb))
        return enif_make_badarg(env);
    char *text = term_to_cstr(env, a[4]);
    if (!text) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_inline_color(r->h, (float)rr, (float)gg, (float)bb, text, &code);
    enif_free(text);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_columns(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    unsigned long column_count;
    double gap;
    if (!enif_get_ulong(env, a[1], &column_count) || !enif_get_double(env, a[2], &gap))
        return enif_make_badarg(env);
    char *text = term_to_cstr(env, a[3]);
    if (!text) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_columns(r->h, (uint32_t)column_count, (float)gap, text, &code);
    enif_free(text);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_footnote(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *ref_mark = term_to_cstr(env, a[1]);
    char *note_text = term_to_cstr(env, a[2]);
    if (!ref_mark || !note_text) { enif_free(ref_mark); enif_free(note_text); return enif_make_badarg(env); }
    int32_t code = 0;
    int rc = pdf_page_builder_footnote(r->h, ref_mark, note_text, &code);
    enif_free(ref_mark); enif_free(note_text);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_text_field(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    double x, y, w, h;
    if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h)) {
        enif_free(name); return enif_make_badarg(env);
    }
    char *def = term_to_cstr(env, a[6]);
    if (!def && !enif_is_atom(env, a[6])) { enif_free(name); return enif_make_badarg(env); }
    const char *def_arg = (def && def[0]) ? def : NULL;
    int32_t code = 0;
    int rc = pdf_page_builder_text_field(r->h, name, (float)x, (float)y, (float)w, (float)h, def_arg, &code);
    enif_free(name); enif_free(def);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_checkbox(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    double x, y, w, h;
    int checked;
    if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h) ||
        !enif_get_int(env, a[6], &checked)) {
        enif_free(name); return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_page_builder_checkbox(r->h, name, (float)x, (float)y, (float)w, (float)h, checked, &code);
    enif_free(name);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_combo_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    double x, y, w, h;
    if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h)) {
        enif_free(name); return enif_make_badarg(env);
    }
    char **options = NULL;
    unsigned n_options = 0;
    if (!list_to_cstr_array(env, a[6], &options, &n_options)) { enif_free(name); return enif_make_badarg(env); }
    char *selected = term_to_cstr(env, a[7]);
    if (!selected && !enif_is_atom(env, a[7])) {
        enif_free(name); free_cstr_array(options, n_options);
        return enif_make_badarg(env);
    }
    const char *sel_arg = (selected && selected[0]) ? selected : NULL;
    int32_t code = 0;
    int rc = pdf_page_builder_combo_box(r->h, name, (float)x, (float)y, (float)w, (float)h,
                                        (const char *const *)options, (uintptr_t)n_options, sel_arg, &code);
    enif_free(name); enif_free(selected);
    free_cstr_array(options, n_options);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_radio_group(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    char **values = NULL;
    float *xs = NULL, *ys = NULL, *ws = NULL, *hs = NULL;
    unsigned n_values = 0, n_xs = 0, n_ys = 0, n_ws = 0, n_hs = 0;
    char *selected = NULL;
    if (!list_to_cstr_array(env, a[2], &values, &n_values)) { enif_free(name); return enif_make_badarg(env); }
    if (!list_to_float_array(env, a[3], &xs, &n_xs) ||
        !list_to_float_array(env, a[4], &ys, &n_ys) ||
        !list_to_float_array(env, a[5], &ws, &n_ws) ||
        !list_to_float_array(env, a[6], &hs, &n_hs)) {
        enif_free(name); free_cstr_array(values, n_values);
        enif_free(xs); enif_free(ys); enif_free(ws); enif_free(hs);
        return enif_make_badarg(env);
    }
    selected = term_to_cstr(env, a[7]);
    if (!selected && !enif_is_atom(env, a[7])) {
        enif_free(name); free_cstr_array(values, n_values);
        enif_free(xs); enif_free(ys); enif_free(ws); enif_free(hs);
        return enif_make_badarg(env);
    }
    const char *sel_arg = (selected && selected[0]) ? selected : NULL;
    int32_t code = 0;
    int rc = pdf_page_builder_radio_group(r->h, name, (const char *const *)values,
                                          xs, ys, ws, hs, (uintptr_t)n_values, sel_arg, &code);
    enif_free(name); enif_free(selected);
    free_cstr_array(values, n_values);
    enif_free(xs); enif_free(ys); enif_free(ws); enif_free(hs);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_push_button(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    double x, y, w, h;
    if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h)) {
        enif_free(name); return enif_make_badarg(env);
    }
    char *caption = term_to_cstr(env, a[6]);
    if (!caption) { enif_free(name); return enif_make_badarg(env); }
    int32_t code = 0;
    int rc = pdf_page_builder_push_button(r->h, name, (float)x, (float)y, (float)w, (float)h, caption, &code);
    enif_free(name); enif_free(caption);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_signature_field(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *name = term_to_cstr(env, a[1]);
    if (!name) return enif_make_badarg(env);
    double x, y, w, h;
    if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h)) {
        enif_free(name); return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_page_builder_signature_field(r->h, name, (float)x, (float)y, (float)w, (float)h, &code);
    enif_free(name);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_barcode_1d(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    int barcode_type;
    if (!enif_get_int(env, a[1], &barcode_type)) return enif_make_badarg(env);
    char *data = term_to_cstr(env, a[2]);
    if (!data) return enif_make_badarg(env);
    double x, y, w, h;
    if (!enif_get_double(env, a[3], &x) || !enif_get_double(env, a[4], &y) ||
        !enif_get_double(env, a[5], &w) || !enif_get_double(env, a[6], &h)) {
        enif_free(data); return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_page_builder_barcode_1d(r->h, barcode_type, data, (float)x, (float)y, (float)w, (float)h, &code);
    enif_free(data);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_barcode_qr(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char *data = term_to_cstr(env, a[1]);
    if (!data) return enif_make_badarg(env);
    double x, y, size;
    if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &size)) {
        enif_free(data); return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_page_builder_barcode_qr(r->h, data, (float)x, (float)y, (float)size, &code);
    enif_free(data);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

/* PageBuilder image op family (image / image_artifact): bytes + (x,y,w,h). */
#define PBLD_IMAGE_NIF(name, cfn)                                              \
    static ERL_NIF_TERM name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {\
        (void)argc;                                                            \
        GET_PBLD                                                               \
        ErlNifBinary bin;                                                      \
        if (!enif_inspect_binary(env, a[1], &bin)) return enif_make_badarg(env); \
        double x, y, w, h;                                                     \
        if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) || \
            !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h)) \
            return enif_make_badarg(env);                                      \
        int32_t code = 0;                                                      \
        int rc = cfn(r->h, bin.data, bin.size, (float)x, (float)y, (float)w, (float)h, &code); \
        return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);    \
    }
PBLD_IMAGE_NIF(pbld_image, pdf_page_builder_image)
PBLD_IMAGE_NIF(pbld_image_artifact, pdf_page_builder_image_artifact)

static ERL_NIF_TERM pbld_image_with_alt(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[1], &bin)) return enif_make_badarg(env);
    double x, y, w, h;
    if (!enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h))
        return enif_make_badarg(env);
    char *alt = term_to_cstr(env, a[6]);
    if (!alt) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_image_with_alt(r->h, bin.data, bin.size,
                                             (float)x, (float)y, (float)w, (float)h, alt, &code);
    enif_free(alt);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y, w, h;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y) ||
        !enif_get_double(env, a[3], &w) || !enif_get_double(env, a[4], &h))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_rect(r->h, (float)x, (float)y, (float)w, (float)h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_filled_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y, w, h, rr, gg, bb;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y) ||
        !enif_get_double(env, a[3], &w) || !enif_get_double(env, a[4], &h) ||
        !enif_get_double(env, a[5], &rr) || !enif_get_double(env, a[6], &gg) ||
        !enif_get_double(env, a[7], &bb))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_filled_rect(r->h, (float)x, (float)y, (float)w, (float)h,
                                          (float)rr, (float)gg, (float)bb, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_line(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x1, y1, x2, y2;
    if (!enif_get_double(env, a[1], &x1) || !enif_get_double(env, a[2], &y1) ||
        !enif_get_double(env, a[3], &x2) || !enif_get_double(env, a[4], &y2))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_line(r->h, (float)x1, (float)y1, (float)x2, (float)y2, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_stroke_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y, w, h, width, rr, gg, bb;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y) ||
        !enif_get_double(env, a[3], &w) || !enif_get_double(env, a[4], &h) ||
        !enif_get_double(env, a[5], &width) || !enif_get_double(env, a[6], &rr) ||
        !enif_get_double(env, a[7], &gg) || !enif_get_double(env, a[8], &bb))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_stroke_rect(r->h, (float)x, (float)y, (float)w, (float)h,
                                          (float)width, (float)rr, (float)gg, (float)bb, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_stroke_line(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x1, y1, x2, y2, width, rr, gg, bb;
    if (!enif_get_double(env, a[1], &x1) || !enif_get_double(env, a[2], &y1) ||
        !enif_get_double(env, a[3], &x2) || !enif_get_double(env, a[4], &y2) ||
        !enif_get_double(env, a[5], &width) || !enif_get_double(env, a[6], &rr) ||
        !enif_get_double(env, a[7], &gg) || !enif_get_double(env, a[8], &bb))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_stroke_line(r->h, (float)x1, (float)y1, (float)x2, (float)y2,
                                          (float)width, (float)rr, (float)gg, (float)bb, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_stroke_rect_dashed(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y, w, h, width, rr, gg, bb, phase;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y) ||
        !enif_get_double(env, a[3], &w) || !enif_get_double(env, a[4], &h) ||
        !enif_get_double(env, a[5], &width) || !enif_get_double(env, a[6], &rr) ||
        !enif_get_double(env, a[7], &gg) || !enif_get_double(env, a[8], &bb) ||
        !enif_get_double(env, a[10], &phase))
        return enif_make_badarg(env);
    float *dash = NULL;
    unsigned n_dash = 0;
    if (!list_to_float_array(env, a[9], &dash, &n_dash)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_stroke_rect_dashed(r->h, (float)x, (float)y, (float)w, (float)h,
                                                 (float)width, (float)rr, (float)gg, (float)bb,
                                                 dash, (uintptr_t)n_dash, (float)phase, &code);
    if (dash) enif_free(dash);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_stroke_line_dashed(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x1, y1, x2, y2, width, rr, gg, bb, phase;
    if (!enif_get_double(env, a[1], &x1) || !enif_get_double(env, a[2], &y1) ||
        !enif_get_double(env, a[3], &x2) || !enif_get_double(env, a[4], &y2) ||
        !enif_get_double(env, a[5], &width) || !enif_get_double(env, a[6], &rr) ||
        !enif_get_double(env, a[7], &gg) || !enif_get_double(env, a[8], &bb) ||
        !enif_get_double(env, a[10], &phase))
        return enif_make_badarg(env);
    float *dash = NULL;
    unsigned n_dash = 0;
    if (!list_to_float_array(env, a[9], &dash, &n_dash)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_stroke_line_dashed(r->h, (float)x1, (float)y1, (float)x2, (float)y2,
                                                 (float)width, (float)rr, (float)gg, (float)bb,
                                                 dash, (uintptr_t)n_dash, (float)phase, &code);
    if (dash) enif_free(dash);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_text_in_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    double x, y, w, h;
    int align;
    if (!enif_get_double(env, a[1], &x) || !enif_get_double(env, a[2], &y) ||
        !enif_get_double(env, a[3], &w) || !enif_get_double(env, a[4], &h))
        return enif_make_badarg(env);
    char *text = term_to_cstr(env, a[5]);
    if (!text) return enif_make_badarg(env);
    if (!enif_get_int(env, a[6], &align)) { enif_free(text); return enif_make_badarg(env); }
    int32_t code = 0;
    int rc = pdf_page_builder_text_in_rect(r->h, (float)x, (float)y, (float)w, (float)h, text, align, &code);
    enif_free(text);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_table(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    unsigned long n_columns, n_rows;
    int has_header;
    if (!enif_get_ulong(env, a[1], &n_columns) || !enif_get_ulong(env, a[4], &n_rows) ||
        !enif_get_int(env, a[6], &has_header))
        return enif_make_badarg(env);
    float *widths = NULL;
    int32_t *aligns = NULL;
    char **cells = NULL;
    unsigned n_widths = 0, n_aligns = 0, n_cells = 0;
    if (!list_to_float_array(env, a[2], &widths, &n_widths)) return enif_make_badarg(env);
    if (!list_to_i32_array(env, a[3], &aligns, &n_aligns)) { enif_free(widths); return enif_make_badarg(env); }
    if (!list_to_cstr_array(env, a[5], &cells, &n_cells)) {
        enif_free(widths); enif_free(aligns); return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_page_builder_table(r->h, (uintptr_t)n_columns, widths, aligns, (uintptr_t)n_rows,
                                    (const char *const *)cells, has_header, &code);
    enif_free(widths); enif_free(aligns);
    free_cstr_array(cells, n_cells);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_streaming_table_begin(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    unsigned long n_columns;
    int repeat_header;
    if (!enif_get_ulong(env, a[1], &n_columns) || !enif_get_int(env, a[5], &repeat_header))
        return enif_make_badarg(env);
    char **headers = NULL;
    float *widths = NULL;
    int32_t *aligns = NULL;
    unsigned n_headers = 0, n_widths = 0, n_aligns = 0;
    if (!list_to_cstr_array(env, a[2], &headers, &n_headers)) return enif_make_badarg(env);
    if (!list_to_float_array(env, a[3], &widths, &n_widths)) { free_cstr_array(headers, n_headers); return enif_make_badarg(env); }
    if (!list_to_i32_array(env, a[4], &aligns, &n_aligns)) {
        free_cstr_array(headers, n_headers); enif_free(widths); return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_page_builder_streaming_table_begin(r->h, (uintptr_t)n_columns,
                                                    (const char *const *)headers, widths, aligns,
                                                    repeat_header, &code);
    free_cstr_array(headers, n_headers); enif_free(widths); enif_free(aligns);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_streaming_table_begin_v2(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    unsigned long n_columns, sample_rows, max_rowspan;
    int repeat_header, mode;
    double min_w, max_w;
    if (!enif_get_ulong(env, a[1], &n_columns) || !enif_get_int(env, a[5], &repeat_header) ||
        !enif_get_int(env, a[6], &mode) || !enif_get_ulong(env, a[7], &sample_rows) ||
        !enif_get_double(env, a[8], &min_w) || !enif_get_double(env, a[9], &max_w) ||
        !enif_get_ulong(env, a[10], &max_rowspan))
        return enif_make_badarg(env);
    char **headers = NULL;
    float *widths = NULL;
    int32_t *aligns = NULL;
    unsigned n_headers = 0, n_widths = 0, n_aligns = 0;
    if (!list_to_cstr_array(env, a[2], &headers, &n_headers)) return enif_make_badarg(env);
    if (!list_to_float_array(env, a[3], &widths, &n_widths)) { free_cstr_array(headers, n_headers); return enif_make_badarg(env); }
    if (!list_to_i32_array(env, a[4], &aligns, &n_aligns)) {
        free_cstr_array(headers, n_headers); enif_free(widths); return enif_make_badarg(env);
    }
    int32_t code = 0;
    int rc = pdf_page_builder_streaming_table_begin_v2(r->h, (uintptr_t)n_columns,
                                                       (const char *const *)headers, widths, aligns,
                                                       repeat_header, mode, (uintptr_t)sample_rows,
                                                       (float)min_w, (float)max_w,
                                                       (uintptr_t)max_rowspan, &code);
    free_cstr_array(headers, n_headers); enif_free(widths); enif_free(aligns);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_streaming_table_set_batch_size(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    unsigned long batch_size;
    if (!enif_get_ulong(env, a[1], &batch_size)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_streaming_table_set_batch_size(r->h, (uintptr_t)batch_size, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_streaming_table_pending_row_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    uintptr_t n = pdf_page_builder_streaming_table_pending_row_count(r->h);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_uint64(env, (ErlNifUInt64)n));
}

static ERL_NIF_TERM pbld_streaming_table_batch_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    uintptr_t n = pdf_page_builder_streaming_table_batch_count(r->h);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_uint64(env, (ErlNifUInt64)n));
}

static ERL_NIF_TERM pbld_streaming_table_push_row(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char **cells = NULL;
    unsigned n_cells = 0;
    if (!list_to_cstr_array(env, a[1], &cells, &n_cells)) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_page_builder_streaming_table_push_row(r->h, (uintptr_t)n_cells,
                                                       (const char *const *)cells, &code);
    free_cstr_array(cells, n_cells);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM pbld_streaming_table_push_row_v2(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    char **cells = NULL;
    unsigned n_cells = 0;
    if (!list_to_cstr_array(env, a[1], &cells, &n_cells)) return enif_make_badarg(env);
    /* a[2] is a list of rowspans (ints) or an empty list for "all rowspan=1". */
    unsigned n_spans = 0;
    if (!enif_get_list_length(env, a[2], &n_spans)) { free_cstr_array(cells, n_cells); return enif_make_badarg(env); }
    uintptr_t *spans = NULL;
    if (n_spans > 0) {
        spans = enif_alloc(n_spans * sizeof(uintptr_t));
        if (!spans) { free_cstr_array(cells, n_cells); return enif_make_badarg(env); }
        ERL_NIF_TERM list = a[2], head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            unsigned long v;
            if (!enif_get_ulong(env, head, &v)) {
                enif_free(spans); free_cstr_array(cells, n_cells); return enif_make_badarg(env);
            }
            spans[i++] = (uintptr_t)v;
        }
    }
    int32_t code = 0;
    int rc = pdf_page_builder_streaming_table_push_row_v2(r->h, (uintptr_t)n_cells,
                                                          (const char *const *)cells, spans, &code);
    if (spans) enif_free(spans);
    free_cstr_array(cells, n_cells);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

/* Commit the page's buffered ops to its parent builder. CONSUMES the handle:
 * on success the wrapper is nulled so the dtor / close are no-ops. */
static ERL_NIF_TERM pbld_done(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_PBLD
    /* The commit takes the page and writes into its document builder: no other
     * call may use the page meanwhile, and the builder is pinned so a close on
     * another scheduler cannot free it under the commit. */
    if (!guard_claim_sole(&r->guard)) return enif_make_badarg(env);
    DBldRes *parent = r->parent;
    if (!parent || guard_pin(&parent->guard) != 1) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = parent->h ? pdf_page_builder_done(r->h, &code) : -1;
    if (rc == 0) r->h = NULL;
    if (atomic_fetch_sub(&parent->guard.state, GUARD_CALL) == (GUARD_CALL | GUARD_CLOSING))
        dbld_dtor(env, parent);
    if (rc == 0) return enif_make_atom(env, "ok");
    return parent->h ? err_tuple(env, code) : enif_make_badarg(env);
}

static ERL_NIF_TERM pbld_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PBldRes *r;
    if (!enif_get_resource(env, a[0], PBLD_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_page_builder_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── phase 6: digital signatures / PKI / timestamps / TSA / validation ────────
 * Certificate / SignatureInfo / Timestamp / TsaClient / Dss / PDF-{A,UA,X}
 * result handles are opaque, each wrapped in its own resource type and freed by
 * its dtor (or eagerly by *_close/1). A loaded handle is returned as
 * {:ok, ref}; a NULL native handle becomes {:error, code}. String returns are
 * taken via free_string (ok_string), byte returns via free_bytes (ok_bytes);
 * const byte returns (timestamp token / message imprint) are COPIED and NOT
 * freed. Crypto/network ops are dirty CPU-bound. */

/* Wrap an owned opaque handle into {:ok, ref} on RES, or {:error, code} when
 * NULL. */
#define MAKE_HANDLE(RES, RESTYPE, FIELD)                                         \
    do {                                                                        \
        RESTYPE *rr = alloc_res(RES, sizeof(RESTYPE));                \
        rr->h = (FIELD);                                                        \
        ERL_NIF_TERM tt = enif_make_resource(env, rr);                         \
        enif_release_resource(rr);                                             \
        return enif_make_tuple2(env, enif_make_atom(env, "ok"), tt);           \
    } while (0)

/* Read an owned const-byte buffer (len via out param) into {:ok, binary}
 * WITHOUT freeing it (the buffer is owned by the parent handle). */
static ERL_NIF_TERM copy_const_bytes(ErlNifEnv *env, const uint8_t *p, uintptr_t n, int32_t code) {
    if (!p) return err_tuple(env, code);
    ERL_NIF_TERM bin;
    unsigned char *buf = enif_make_new_binary(env, (size_t)n, &bin);
    if (n) memcpy(buf, p, (size_t)n);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), bin);
}

/* ── Certificate ──────────────────────────────────────────────────────────── */
static ERL_NIF_TERM cert_load_from_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    char *pw = term_to_cstr(env, a[1]);
    if (!pw) return enif_make_badarg(env);
    /* The C interface takes a 32-bit length: a longer input is refused. */
    if (bin.size > INT32_MAX) { enif_free(pw); return err_tuple(env, 1); }
    int32_t code = 0;
    void *h = pdf_certificate_load_from_bytes(bin.data, (int32_t)bin.size, pw, &code);
    enif_free(pw);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(CERT_RES, CertRes, h);
}

static ERL_NIF_TERM cert_load_from_pem(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *cert = term_to_cstr(env, a[0]);
    char *key = term_to_cstr(env, a[1]);
    if (!cert || !key) { enif_free(cert); enif_free(key); return enif_make_badarg(env); }
    int32_t code = 0;
    void *h = pdf_certificate_load_from_pem(cert, key, &code);
    enif_free(cert); enif_free(key);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(CERT_RES, CertRes, h);
}

#define GET_CERT                                                                 \
    CertRes *r;                                                                  \
    if (!enif_get_resource(env, a[0], CERT_RES, (void **)&r))                    \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM cert_get_subject(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_CERT
    int32_t code = 0;
    { char *text_ = pdf_certificate_get_subject(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM cert_get_issuer(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_CERT
    int32_t code = 0;
    { char *text_ = pdf_certificate_get_issuer(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM cert_get_serial(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_CERT
    int32_t code = 0;
    { char *text_ = pdf_certificate_get_serial(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM cert_get_validity(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_CERT
    int64_t nb = 0, na = 0;
    int32_t code = 0;
    pdf_certificate_get_validity(r->h, &nb, &na, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_tuple2(env, enif_make_int64(env, nb),
                                             enif_make_int64(env, na)));
}
static ERL_NIF_TERM cert_is_valid(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_CERT
    int32_t code = 0;
    int32_t v = pdf_certificate_is_valid(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM cert_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    CertRes *r;
    if (!enif_get_resource(env, a[0], CERT_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_certificate_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── Signing ──────────────────────────────────────────────────────────────── */
static ERL_NIF_TERM sign_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary pdf;
    CertRes *c;
    if (!enif_inspect_binary(env, a[0], &pdf)) return enif_make_badarg(env);
    if (!enif_get_resource(env, a[1], CERT_RES, (void **)&c)) return enif_make_badarg(env);
    if (!c->h) return enif_make_badarg(env);
    char *reason = term_to_cstr(env, a[2]);
    char *location = term_to_cstr(env, a[3]);
    if (!reason || !location) { enif_free(reason); enif_free(location); return enif_make_badarg(env); }
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_sign_bytes(pdf.data, pdf.size, c->h, reason, location, &out_len, &code);
    enif_free(reason); enif_free(location);
    return ok_bytes(env, p, (size_t)out_len, code);
}

/* Sign into the document's existing, empty signature field named a[2]. An
 * empty reason or location is omitted (NULL), not written as an empty string. */
static ERL_NIF_TERM sign_bytes_into_field(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary pdf;
    CertRes *c;
    if (!enif_inspect_binary(env, a[0], &pdf)) return enif_make_badarg(env);
    if (!enif_get_resource(env, a[1], CERT_RES, (void **)&c)) return enif_make_badarg(env);
    if (!c->h) return enif_make_badarg(env);
    char *field = term_to_cstr(env, a[2]);
    char *reason = term_to_cstr(env, a[3]);
    char *location = term_to_cstr(env, a[4]);
    if (!field || !reason || !location) {
        enif_free(field); enif_free(reason); enif_free(location);
        return enif_make_badarg(env);
    }
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_sign_bytes_into_field(pdf.data, pdf.size, c->h, field,
                                           reason[0] ? reason : NULL,
                                           location[0] ? location : NULL, &out_len, &code);
    enif_free(field); enif_free(reason); enif_free(location);
    return ok_bytes(env, p, (size_t)out_len, code);
}

/* Marshal an Elixir list-of-binaries into a parallel
 * (const uint8_t* const*, const uintptr_t*) pair. Returns the count and fills
 * the ptrs and lens out-arrays (caller frees both via enif_free); on a non-binary element the
 * partially-built arrays are freed and -1 is returned. The binary terms keep
 * the data alive for the duration of the call. */
static int marshal_byte_arrays(ErlNifEnv *env, ERL_NIF_TERM list,
                               const uint8_t ***ptrs, uintptr_t **lens) {
    unsigned count = 0;
    if (!enif_get_list_length(env, list, &count)) return -1;
    const uint8_t **pp = NULL;
    uintptr_t *ll = NULL;
    if (count > 0) {
        pp = enif_alloc(count * sizeof(uint8_t *));
        ll = enif_alloc(count * sizeof(uintptr_t));
        if (!pp || !ll) { enif_free(pp); enif_free(ll); return -1; }
        ERL_NIF_TERM cur = list, head;
        unsigned i = 0;
        while (enif_get_list_cell(env, cur, &head, &cur)) {
            ErlNifBinary b;
            if (!enif_inspect_binary(env, head, &b)) { enif_free(pp); enif_free(ll); return -1; }
            pp[i] = b.data;
            ll[i] = b.size;
            i++;
        }
    }
    *ptrs = pp;
    *lens = ll;
    return (int)count;
}

static ERL_NIF_TERM sign_bytes_pades(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    /* args: pdf, cert, level, tsa_url, reason, location, certs, crls, ocsps */
    ErlNifBinary pdf;
    CertRes *c;
    int level;
    if (!enif_inspect_binary(env, a[0], &pdf)) return enif_make_badarg(env);
    if (!enif_get_resource(env, a[1], CERT_RES, (void **)&c)) return enif_make_badarg(env);
    if (!c->h) return enif_make_badarg(env);
    if (!enif_get_int(env, a[2], &level)) return enif_make_badarg(env);
    char *tsa = term_to_cstr(env, a[3]);
    char *reason = term_to_cstr(env, a[4]);
    char *location = term_to_cstr(env, a[5]);
    if (!tsa || !reason || !location) {
        enif_free(tsa); enif_free(reason); enif_free(location);
        return enif_make_badarg(env);
    }
    const uint8_t **certs = NULL, **crls = NULL, **ocsps = NULL;
    uintptr_t *cl = NULL, *rl = NULL, *ol = NULL;
    int nc = marshal_byte_arrays(env, a[6], &certs, &cl);
    int nr = marshal_byte_arrays(env, a[7], &crls, &rl);
    int no = marshal_byte_arrays(env, a[8], &ocsps, &ol);
    if (nc < 0 || nr < 0 || no < 0) {
        enif_free(tsa); enif_free(reason); enif_free(location);
        enif_free(certs); enif_free(cl); enif_free(crls); enif_free(rl);
        enif_free(ocsps); enif_free(ol);
        return enif_make_badarg(env);
    }
    /* An empty tsa_url string means "none" (NULL) for B-B. */
    const char *tsa_arg = (tsa[0] == '\0') ? NULL : tsa;
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_sign_bytes_pades(pdf.data, pdf.size, c->h, level, tsa_arg,
                                      reason, location,
                                      certs, cl, (uintptr_t)nc,
                                      crls, rl, (uintptr_t)nr,
                                      ocsps, ol, (uintptr_t)no,
                                      &out_len, &code);
    enif_free(tsa); enif_free(reason); enif_free(location);
    enif_free(certs); enif_free(cl); enif_free(crls); enif_free(rl);
    enif_free(ocsps); enif_free(ol);
    return ok_bytes(env, p, (size_t)out_len, code);
}

static ERL_NIF_TERM sign_bytes_pades_opts(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    /* args: pdf, cert, level, tsa_url, reason, location, certs, crls, ocsps —
     * same as sign_bytes_pades, but assembled into a PadesSignOptionsC. */
    ErlNifBinary pdf;
    CertRes *c;
    int level;
    if (!enif_inspect_binary(env, a[0], &pdf)) return enif_make_badarg(env);
    if (!enif_get_resource(env, a[1], CERT_RES, (void **)&c)) return enif_make_badarg(env);
    if (!c->h) return enif_make_badarg(env);
    if (!enif_get_int(env, a[2], &level)) return enif_make_badarg(env);
    char *tsa = term_to_cstr(env, a[3]);
    char *reason = term_to_cstr(env, a[4]);
    char *location = term_to_cstr(env, a[5]);
    if (!tsa || !reason || !location) {
        enif_free(tsa); enif_free(reason); enif_free(location);
        return enif_make_badarg(env);
    }
    const uint8_t **certs = NULL, **crls = NULL, **ocsps = NULL;
    uintptr_t *cl = NULL, *rl = NULL, *ol = NULL;
    int nc = marshal_byte_arrays(env, a[6], &certs, &cl);
    int nr = marshal_byte_arrays(env, a[7], &crls, &rl);
    int no = marshal_byte_arrays(env, a[8], &ocsps, &ol);
    if (nc < 0 || nr < 0 || no < 0) {
        enif_free(tsa); enif_free(reason); enif_free(location);
        enif_free(certs); enif_free(cl); enif_free(crls); enif_free(rl);
        enif_free(ocsps); enif_free(ol);
        return enif_make_badarg(env);
    }
    PadesSignOptionsC options;
    memset(&options, 0, sizeof(options));
    options.certificate_handle = c->h;
    options.certs = certs;
    options.cert_lens = cl;
    options.n_certs = (uintptr_t)nc;
    options.crls = crls;
    options.crl_lens = rl;
    options.n_crls = (uintptr_t)nr;
    options.ocsps = ocsps;
    options.ocsp_lens = ol;
    options.n_ocsps = (uintptr_t)no;
    options.tsa_url = (tsa[0] == '\0') ? NULL : tsa;
    options.reason = reason;
    options.location = location;
    options.level = level;
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_sign_bytes_pades_opts(pdf.data, pdf.size, &options, &out_len, &code);
    enif_free(tsa); enif_free(reason); enif_free(location);
    enif_free(certs); enif_free(cl); enif_free(crls); enif_free(rl);
    enif_free(ocsps); enif_free(ol);
    return ok_bytes(env, p, (size_t)out_len, code);
}

/* ── SignatureInfo ────────────────────────────────────────────────────────── */
#define GET_SIG                                                                  \
    SigRes *r;                                                                   \
    if (!enif_get_resource(env, a[0], SIG_RES, (void **)&r))                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM sig_get_signer_name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    { char *text_ = pdf_signature_get_signer_name(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM sig_get_signing_reason(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    { char *text_ = pdf_signature_get_signing_reason(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM sig_get_signing_location(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    { char *text_ = pdf_signature_get_signing_location(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM sig_get_signing_time(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    int64_t t = pdf_signature_get_signing_time(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int64(env, t));
}
static ERL_NIF_TERM sig_get_certificate(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    void *h = pdf_signature_get_certificate(r->h, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(CERT_RES, CertRes, h);
}
static ERL_NIF_TERM sig_get_pades_level(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    int32_t lvl = pdf_signature_get_pades_level(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, lvl));
}
static ERL_NIF_TERM sig_has_timestamp(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    bool b = pdf_signature_has_timestamp(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, b ? "true" : "false"));
}
static ERL_NIF_TERM sig_get_timestamp(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    void *h = pdf_signature_get_timestamp(r->h, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(TS_RES, TsRes, h);
}
static ERL_NIF_TERM sig_add_timestamp(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    TsRes *ts;
    if (!enif_get_resource(env, a[1], TS_RES, (void **)&ts)) return enif_make_badarg(env);
    if (!ts->h) return enif_make_badarg(env);
    int32_t code = 0;
    bool b = pdf_signature_add_timestamp(r->h, ts->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, b ? "true" : "false"));
}
static ERL_NIF_TERM sig_verify(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    int32_t code = 0;
    int32_t v = pdf_signature_verify(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM sig_verify_detached(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_SIG
    ErlNifBinary pdf;
    if (!enif_inspect_binary(env, a[1], &pdf)) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t v = pdf_signature_verify_detached(r->h, pdf.data, pdf.size, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM sig_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    SigRes *r;
    if (!enif_get_resource(env, a[0], SIG_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_signature_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── Timestamp ────────────────────────────────────────────────────────────── */
static ERL_NIF_TERM ts_parse(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    void *h = pdf_timestamp_parse(bin.data, bin.size, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(TS_RES, TsRes, h);
}

#define GET_TS                                                                   \
    TsRes *r;                                                                    \
    if (!enif_get_resource(env, a[0], TS_RES, (void **)&r))                      \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM ts_get_token(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    uintptr_t n = 0;
    int32_t code = 0;
    const uint8_t *p = pdf_timestamp_get_token(r->h, &n, &code);
    return copy_const_bytes(env, p, n, code);
}
static ERL_NIF_TERM ts_get_message_imprint(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    uintptr_t n = 0;
    int32_t code = 0;
    const uint8_t *p = pdf_timestamp_get_message_imprint(r->h, &n, &code);
    return copy_const_bytes(env, p, n, code);
}
static ERL_NIF_TERM ts_get_time(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    int32_t code = 0;
    int64_t t = pdf_timestamp_get_time(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int64(env, t));
}
static ERL_NIF_TERM ts_get_serial(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    int32_t code = 0;
    { char *text_ = pdf_timestamp_get_serial(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM ts_get_tsa_name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    int32_t code = 0;
    { char *text_ = pdf_timestamp_get_tsa_name(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM ts_get_policy_oid(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    int32_t code = 0;
    { char *text_ = pdf_timestamp_get_policy_oid(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM ts_get_hash_algorithm(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    int32_t code = 0;
    int32_t v = pdf_timestamp_get_hash_algorithm(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM ts_verify(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TS
    int32_t code = 0;
    bool b = pdf_timestamp_verify(r->h, &code);
    /* A verdict the library cannot reach (a bare TSTInfo, a token whose signed
       content is not a TSTInfo, an algorithm it cannot judge) is an error, not
       a token that failed its check. */
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, b ? "true" : "false"));
}
static ERL_NIF_TERM ts_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    TsRes *r;
    if (!enif_get_resource(env, a[0], TS_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_timestamp_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── TSA client ───────────────────────────────────────────────────────────── */
static ERL_NIF_TERM tsa_create(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *url = term_to_cstr(env, a[0]);
    char *user = term_to_cstr(env, a[1]);
    char *pw = term_to_cstr(env, a[2]);
    int timeout, hash_algo;
    if (!url || !user || !pw ||
        !enif_get_int(env, a[3], &timeout) ||
        !enif_get_int(env, a[4], &hash_algo)) {
        enif_free(url); enif_free(user); enif_free(pw);
        return enif_make_badarg(env);
    }
    bool use_nonce = enif_is_identical(a[5], enif_make_atom(env, "true"));
    bool cert_req = enif_is_identical(a[6], enif_make_atom(env, "true"));
    /* Empty username/password mean "none" (NULL). */
    const char *user_arg = (user[0] == '\0') ? NULL : user;
    const char *pw_arg = (pw[0] == '\0') ? NULL : pw;
    int32_t code = 0;
    void *h = pdf_tsa_client_create(url, user_arg, pw_arg, timeout, hash_algo,
                                    use_nonce, cert_req, &code);
    enif_free(url); enif_free(user); enif_free(pw);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(TSA_RES, TsaRes, h);
}

#define GET_TSA                                                                  \
    TsaRes *r;                                                                   \
    if (!enif_get_resource(env, a[0], TSA_RES, (void **)&r))                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM tsa_request_timestamp(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TSA
    ErlNifBinary data;
    if (!enif_inspect_binary(env, a[1], &data)) return enif_make_badarg(env);
    int32_t code = 0;
    void *h = pdf_tsa_request_timestamp(r->h, data.data, data.size, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(TS_RES, TsRes, h);
}
static ERL_NIF_TERM tsa_request_timestamp_hash(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_TSA
    ErlNifBinary hash;
    int hash_algo;
    if (!enif_inspect_binary(env, a[1], &hash) || !enif_get_int(env, a[2], &hash_algo))
        return enif_make_badarg(env);
    int32_t code = 0;
    void *h = pdf_tsa_request_timestamp_hash(r->h, hash.data, hash.size, hash_algo, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(TS_RES, TsRes, h);
}
static ERL_NIF_TERM tsa_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    TsaRes *r;
    if (!enif_get_resource(env, a[0], TSA_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_tsa_client_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── DSS ──────────────────────────────────────────────────────────────────── */
#define GET_DSS                                                                  \
    DssRes *r;                                                                    \
    if (!enif_get_resource(env, a[0], DSS_RES, (void **)&r))                      \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM dss_cert_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DSS
    return enif_make_int(env, pdf_dss_cert_count(r->h));
}
static ERL_NIF_TERM dss_crl_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DSS
    return enif_make_int(env, pdf_dss_crl_count(r->h));
}
static ERL_NIF_TERM dss_ocsp_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DSS
    return enif_make_int(env, pdf_dss_ocsp_count(r->h));
}
static ERL_NIF_TERM dss_vri_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DSS
    return enif_make_int(env, pdf_dss_vri_count(r->h));
}
static ERL_NIF_TERM dss_get_cert(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DSS
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    uintptr_t n = 0;
    int32_t code = 0;
    uint8_t *p = pdf_dss_get_cert(r->h, index, &n, &code);
    return ok_bytes(env, p, (size_t)n, code);
}
static ERL_NIF_TERM dss_get_crl(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DSS
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    uintptr_t n = 0;
    int32_t code = 0;
    uint8_t *p = pdf_dss_get_crl(r->h, index, &n, &code);
    return ok_bytes(env, p, (size_t)n, code);
}
static ERL_NIF_TERM dss_get_ocsp(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DSS
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    uintptr_t n = 0;
    int32_t code = 0;
    uint8_t *p = pdf_dss_get_ocsp(r->h, index, &n, &code);
    return ok_bytes(env, p, (size_t)n, code);
}
static ERL_NIF_TERM dss_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DssRes *r;
    if (!enif_get_resource(env, a[0], DSS_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_dss_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── Validation: PDF/A, PDF/UA, PDF/X ─────────────────────────────────────── */
static ERL_NIF_TERM validate_pdf_a(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *d;
    int level;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&d) ||
        !enif_get_int(env, a[1], &level))
        return enif_make_badarg(env);
    if (!d->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiPdfAResults *h = pdf_validate_pdf_a_level(d->h, level, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(PDFA_RES, PdfARes, h);
}
static ERL_NIF_TERM validate_pdf_ua(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *d;
    int level;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&d) ||
        !enif_get_int(env, a[1], &level))
        return enif_make_badarg(env);
    if (!d->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiUaResults *h = pdf_validate_pdf_ua(d->h, level, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(PDFUA_RES, PdfUaRes, h);
}
static ERL_NIF_TERM validate_pdf_x(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *d;
    int level;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&d) ||
        !enif_get_int(env, a[1], &level))
        return enif_make_badarg(env);
    if (!d->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiPdfXResults *h = pdf_validate_pdf_x_level(d->h, level, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(PDFX_RES, PdfXRes, h);
}

#define GET_PDFA                                                                 \
    PdfARes *r;                                                                   \
    if (!enif_get_resource(env, a[0], PDFA_RES, (void **)&r))                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);
#define GET_PDFUA                                                                \
    PdfUaRes *r;                                                                  \
    if (!enif_get_resource(env, a[0], PDFUA_RES, (void **)&r))                    \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);
#define GET_PDFX                                                                 \
    PdfXRes *r;                                                                   \
    if (!enif_get_resource(env, a[0], PDFX_RES, (void **)&r))                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM pdf_a_is_compliant(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFA
    int32_t code = 0;
    bool b = pdf_pdf_a_is_compliant(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, b ? "true" : "false"));
}
static ERL_NIF_TERM pdf_a_error_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFA
    return enif_make_int(env, pdf_pdf_a_error_count(r->h));
}
static ERL_NIF_TERM pdf_a_warning_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFA
    return enif_make_int(env, pdf_pdf_a_warning_count(r->h));
}
static ERL_NIF_TERM pdf_a_get_error(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFA
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_pdf_a_get_error(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM pdf_a_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PdfARes *r;
    if (!enif_get_resource(env, a[0], PDFA_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_pdf_a_results_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM pdf_ua_is_accessible(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFUA
    int32_t code = 0;
    bool b = pdf_pdf_ua_is_accessible(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, b ? "true" : "false"));
}
static ERL_NIF_TERM pdf_ua_error_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFUA
    return enif_make_int(env, pdf_pdf_ua_error_count(r->h));
}
static ERL_NIF_TERM pdf_ua_warning_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFUA
    return enif_make_int(env, pdf_pdf_ua_warning_count(r->h));
}
static ERL_NIF_TERM pdf_ua_get_error(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFUA
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_pdf_ua_get_error(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM pdf_ua_get_warning(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFUA
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_pdf_ua_get_warning(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM pdf_ua_get_stats(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFUA
    int32_t s = 0, im = 0, t = 0, f = 0, an = 0, pg = 0, code = 0;
    bool ok = pdf_pdf_ua_get_stats(r->h, &s, &im, &t, &f, &an, &pg, &code);
    if (!ok) return err_tuple(env, code);
    ERL_NIF_TERM stats = enif_make_tuple6(env, enif_make_int(env, s),
                                          enif_make_int(env, im), enif_make_int(env, t),
                                          enif_make_int(env, f), enif_make_int(env, an),
                                          enif_make_int(env, pg));
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), stats);
}
static ERL_NIF_TERM pdf_ua_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PdfUaRes *r;
    if (!enif_get_resource(env, a[0], PDFUA_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_pdf_ua_results_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM pdf_x_is_compliant(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFX
    int32_t code = 0;
    bool b = pdf_pdf_x_is_compliant(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, b ? "true" : "false"));
}
static ERL_NIF_TERM pdf_x_error_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFX
    return enif_make_int(env, pdf_pdf_x_error_count(r->h));
}
static ERL_NIF_TERM pdf_x_get_error(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFX
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_pdf_x_get_error(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM pdf_x_warning_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFX
    return enif_make_int(env, pdf_pdf_x_warning_count(r->h));
}
static ERL_NIF_TERM pdf_x_get_warning(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFX
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_pdf_x_get_warning(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM pdf_x_unchecked_rule_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFX
    return enif_make_int(env, pdf_pdf_x_unchecked_rule_count(r->h));
}
static ERL_NIF_TERM pdf_x_get_unchecked_rule(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_PDFX
    int index;
    if (!enif_get_int(env, a[1], &index)) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_pdf_x_get_unchecked_rule(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM pdf_x_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PdfXRes *r;
    if (!enif_get_resource(env, a[0], PDFX_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_pdf_x_results_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── log level ────────────────────────────────────────────────────────────── */
static ERL_NIF_TERM oxide_set_log_level(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    int level;
    if (!enif_get_int(env, a[0], &level)) return enif_make_badarg(env);
    pdf_oxide_set_log_level(level);
    return enif_make_atom(env, "ok");
}
static ERL_NIF_TERM oxide_get_log_level(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return enif_make_int(env, pdf_oxide_get_log_level());
}

/* ── phase 7 — barcodes / OCR / render variants / redaction / constructors /
 * page getters / timestamp ────────────────────────────────────────────────────
 * Barcodes are FfiBarcodeImage handles (BARCODE_RES, freed via pdf_barcode_free);
 * the OCR engine and ad-hoc renderer are opaque void handles (OCR_RES/
 * RENDERER_RES). Render variants reuse make_rendered_image / IMG_RES from
 * phase 3. Redaction methods act on an existing editor (GET_EDIT). The
 * from_image and from_html_css constructors return Pdf handles (PDF_RES); page
 * getters read a Document (DOC_RES). All allocation-heavy NIFs are dirty
 * CPU-bound. */

/* Wrap an owned Pdf handle into {:ok, ref} (PDF_RES, GC-freed via pdf_dtor). */
static ERL_NIF_TERM make_pdf(ErlNifEnv *env, Pdf *h) {
    PdfRes *r = alloc_res(PDF_RES, sizeof(PdfRes));
    r->h = h;
    ERL_NIF_TERM term = enif_make_resource(env, r);
    enif_release_resource(r);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), term);
}

/* Read the barcode resource into r and NULL-guard its handle. */
#define GET_BARCODE                                                              \
    BarcodeRes *r;                                                               \
    if (!enif_get_resource(env, a[0], BARCODE_RES, (void **)&r))                 \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM barcode_generate_qr(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *data = term_to_cstr(env, a[0]);
    int ec, size_px;
    if (!data || !enif_get_int(env, a[1], &ec) || !enif_get_int(env, a[2], &size_px)) {
        enif_free(data);
        return enif_make_badarg(env);
    }
    int32_t code = 0;
    FfiBarcodeImage *h = pdf_generate_qr_code(data, ec, size_px, &code);
    enif_free(data);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(BARCODE_RES, BarcodeRes, h);
}

static ERL_NIF_TERM barcode_generate(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *data = term_to_cstr(env, a[0]);
    int format, size_px;
    if (!data || !enif_get_int(env, a[1], &format) || !enif_get_int(env, a[2], &size_px)) {
        enif_free(data);
        return enif_make_badarg(env);
    }
    int32_t code = 0;
    FfiBarcodeImage *h = pdf_generate_barcode(data, format, size_px, &code);
    enif_free(data);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(BARCODE_RES, BarcodeRes, h);
}

static ERL_NIF_TERM barcode_get_data(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_BARCODE
    int32_t code = 0;
    { char *text_ = pdf_barcode_get_data(r->h, &code); return ok_string(env, text_, code); }
}

static ERL_NIF_TERM barcode_get_format(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_BARCODE
    int32_t code = 0;
    int32_t v = pdf_barcode_get_format(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}

static ERL_NIF_TERM barcode_get_confidence(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_BARCODE
    int32_t code = 0;
    float v = pdf_barcode_get_confidence(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_double(env, v));
}

static ERL_NIF_TERM barcode_get_image_png(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    BarcodeRes *r;
    int size_px;
    if (!enif_get_resource(env, a[0], BARCODE_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &size_px))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t out_len = 0, code = 0;
    uint8_t *p = pdf_barcode_get_image_png(r->h, size_px, &out_len, &code);
    size_t n = (p && out_len > 0) ? (size_t)out_len : 0;
    return ok_bytes(env, p, n, code);
}

static ERL_NIF_TERM barcode_get_svg(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    BarcodeRes *r;
    int size_px;
    if (!enif_get_resource(env, a[0], BARCODE_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &size_px))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_barcode_get_svg(r->h, size_px, &code); return ok_string(env, text_, code); }
}

static ERL_NIF_TERM barcode_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    BarcodeRes *r;
    if (!enif_get_resource(env, a[0], BARCODE_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_barcode_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM editor_add_barcode_to_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    BarcodeRes *b;
    int page;
    double x, y, w, h;
    if (!enif_get_int(env, a[1], &page) || page < 0 ||
        !enif_get_resource(env, a[2], BARCODE_RES, (void **)&b) ||
        !enif_get_double(env, a[3], &x) || !enif_get_double(env, a[4], &y) ||
        !enif_get_double(env, a[5], &w) || !enif_get_double(env, a[6], &h))
        return enif_make_badarg(env);
    if (!b->h) return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_add_barcode_to_page(r->h, page, b->h, (float)x, (float)y,
                                     (float)w, (float)h, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

/* ── OCR ──────────────────────────────────────────────────────────────────── */
static ERL_NIF_TERM ocr_engine_create(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *det = term_to_cstr(env, a[0]);
    char *rec = term_to_cstr(env, a[1]);
    char *dict = term_to_cstr(env, a[2]);
    if (!det || !rec || !dict) {
        enif_free(det); enif_free(rec); enif_free(dict);
        return enif_make_badarg(env);
    }
    int32_t code = 0;
    void *h = pdf_ocr_engine_create(det, rec, dict, &code);
    enif_free(det); enif_free(rec); enif_free(dict);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(OCR_RES, OcrRes, h);
}

static ERL_NIF_TERM ocr_engine_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    OcrRes *r;
    if (!enif_get_resource(env, a[0], OCR_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_ocr_engine_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM ocr_page_needs_ocr(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    bool b = pdf_ocr_page_needs_ocr(r->h, page, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, b ? "true" : "false"));
}

/* engine arg may be the atom :nil (use native extraction only) or an OCR_RES. */
static ERL_NIF_TERM ocr_extract_text(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    const void *engine = NULL;
    if (!enif_is_identical(a[2], enif_make_atom(env, "nil"))) {
        OcrRes *e;
        if (!enif_get_resource(env, a[2], OCR_RES, (void **)&e)) return enif_make_badarg(env);
        if (!e->h) return enif_make_badarg(env);
        engine = e->h;
    }
    int32_t code = 0;
    { char *text_ = pdf_ocr_extract_text(r->h, page, engine, &code); return ok_string(env, text_, code); }
}

/* ── render variants ──────────────────────────────────────────────────────── */
static ERL_NIF_TERM doc_render_page_with_options(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, dpi, format, transparent, render_annots, jpeg_quality;
    double bg_r, bg_g, bg_b, bg_a;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_int(env, a[2], &dpi) ||
        !enif_get_int(env, a[3], &format) ||
        !enif_get_double(env, a[4], &bg_r) || !enif_get_double(env, a[5], &bg_g) ||
        !enif_get_double(env, a[6], &bg_b) || !enif_get_double(env, a[7], &bg_a) ||
        !enif_get_int(env, a[8], &transparent) ||
        !enif_get_int(env, a[9], &render_annots) ||
        !enif_get_int(env, a[10], &jpeg_quality))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiRenderedImage *h = pdf_render_page_with_options(
        r->h, page_index, dpi, format, (float)bg_r, (float)bg_g, (float)bg_b,
        (float)bg_a, transparent, render_annots, jpeg_quality, &code);
    if (!h) return err_tuple(env, code);
    return make_rendered_image(env, h);
}

static ERL_NIF_TERM doc_render_page_with_options_ex(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, dpi, format, transparent, render_annots, jpeg_quality;
    double bg_r, bg_g, bg_b, bg_a;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_int(env, a[2], &dpi) ||
        !enif_get_int(env, a[3], &format) ||
        !enif_get_double(env, a[4], &bg_r) || !enif_get_double(env, a[5], &bg_g) ||
        !enif_get_double(env, a[6], &bg_b) || !enif_get_double(env, a[7], &bg_a) ||
        !enif_get_int(env, a[8], &transparent) ||
        !enif_get_int(env, a[9], &render_annots) ||
        !enif_get_int(env, a[10], &jpeg_quality))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    /* Marshal a[11] (list of strings) into a NULL-terminated-string array. */
    unsigned count = 0;
    if (!enif_get_list_length(env, a[11], &count)) return enif_make_badarg(env);
    char **layers = NULL;
    if (count > 0) {
        layers = enif_alloc(count * sizeof(char *));
        if (!layers) return enif_make_badarg(env);
        ERL_NIF_TERM list = a[11], head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            char *s = term_to_cstr(env, head);
            if (!s) {
                for (unsigned k = 0; k < i; k++) enif_free(layers[k]);
                enif_free(layers);
                return enif_make_badarg(env);
            }
            layers[i++] = s;
        }
    }
    int32_t code = 0;
    FfiRenderedImage *h = pdf_render_page_with_options_ex(
        r->h, page_index, dpi, format, (float)bg_r, (float)bg_g, (float)bg_b,
        (float)bg_a, transparent, render_annots, jpeg_quality,
        (const char *const *)layers, (uintptr_t)count, &code);
    if (layers) {
        for (unsigned k = 0; k < count; k++) enif_free(layers[k]);
        enif_free(layers);
    }
    if (!h) return err_tuple(env, code);
    return make_rendered_image(env, h);
}

static ERL_NIF_TERM doc_render_page_region(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, format;
    double cx, cy, cw, ch;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_double(env, a[2], &cx) || !enif_get_double(env, a[3], &cy) ||
        !enif_get_double(env, a[4], &cw) || !enif_get_double(env, a[5], &ch) ||
        !enif_get_int(env, a[6], &format))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiRenderedImage *h = pdf_render_page_region(r->h, page_index, (float)cx, (float)cy,
                                                 (float)cw, (float)ch, format, &code);
    if (!h) return err_tuple(env, code);
    return make_rendered_image(env, h);
}

static ERL_NIF_TERM doc_render_page_fit(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, w, h, format;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_int(env, a[2], &w) || !enif_get_int(env, a[3], &h) ||
        !enif_get_int(env, a[4], &format))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    FfiRenderedImage *img = pdf_render_page_fit(r->h, page_index, w, h, format, &code);
    if (!img) return err_tuple(env, code);
    return make_rendered_image(env, img);
}

static ERL_NIF_TERM doc_render_page_raw(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_index, dpi;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_index) || page_index < 0 ||
        !enif_get_int(env, a[2], &dpi))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t out_w = 0, out_h = 0, code = 0;
    FfiRenderedImage *h = pdf_render_page_raw(r->h, page_index, dpi, &out_w, &out_h, &code);
    if (!h) return err_tuple(env, code);
    return make_rendered_image(env, h);
}

/* ── ad-hoc renderer ──────────────────────────────────────────────────────── */
static ERL_NIF_TERM renderer_create(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    int dpi, format, quality;
    if (!enif_get_int(env, a[0], &dpi) || !enif_get_int(env, a[1], &format) ||
        !enif_get_int(env, a[2], &quality))
        return enif_make_badarg(env);
    bool anti_alias = enif_is_identical(a[3], enif_make_atom(env, "true"));
    int32_t code = 0;
    void *h = pdf_create_renderer(dpi, format, quality, anti_alias, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(RENDERER_RES, RendererRes, h);
}

static ERL_NIF_TERM renderer_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    RendererRes *r;
    if (!enif_get_resource(env, a[0], RENDERER_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_renderer_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

static ERL_NIF_TERM doc_estimate_render_time(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    int32_t v = pdf_estimate_render_time(r->h, page, &code);
    if (v < 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}

/* ── redaction (on a DocumentEditor) ──────────────────────────────────────── */
static ERL_NIF_TERM redaction_add(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page;
    double x1, y1, x2, y2, rr, gg, bb;
    if (!enif_get_int(env, a[1], &page) || page < 0 ||
        !enif_get_double(env, a[2], &x1) || !enif_get_double(env, a[3], &y1) ||
        !enif_get_double(env, a[4], &x2) || !enif_get_double(env, a[5], &y2) ||
        !enif_get_double(env, a[6], &rr) || !enif_get_double(env, a[7], &gg) ||
        !enif_get_double(env, a[8], &bb))
        return enif_make_badarg(env);
    int32_t code = 0;
    int rc = pdf_redaction_add(r->h, (uintptr_t)page, x1, y1, x2, y2, rr, gg, bb, &code);
    return rc == 0 ? enif_make_atom(env, "ok") : err_tuple(env, code);
}

static ERL_NIF_TERM redaction_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int page;
    if (!enif_get_int(env, a[1], &page) || page < 0) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t n = pdf_redaction_count(r->h, (uintptr_t)page, &code);
    if (n < 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, n));
}

static ERL_NIF_TERM redaction_apply(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    bool scrub = enif_is_identical(a[1], enif_make_atom(env, "true"));
    double rr, gg, bb;
    if (!enif_get_double(env, a[2], &rr) || !enif_get_double(env, a[3], &gg) ||
        !enif_get_double(env, a[4], &bb))
        return enif_make_badarg(env);
    int32_t code = 0;
    int32_t n = pdf_redaction_apply(r->h, scrub, rr, gg, bb, &code);
    if (n < 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, n));
}

static ERL_NIF_TERM redaction_scrub_metadata(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_EDIT
    int32_t code = 0;
    int32_t n = pdf_redaction_scrub_metadata(r->h, &code);
    if (n < 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, n));
}

/* ── constructors ─────────────────────────────────────────────────────────── */
static ERL_NIF_TERM pdf_from_image_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *path = term_to_cstr(env, a[0]);
    if (!path) return enif_make_badarg(env);
    int32_t code = 0;
    Pdf *h = pdf_from_image(path, &code);
    enif_free(path);
    return h ? make_pdf(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM pdf_from_image_bytes_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    /* The C interface takes a 32-bit length: a longer input is refused. */
    if (bin.size > INT32_MAX) return err_tuple(env, 1);
    int32_t code = 0;
    Pdf *h = pdf_from_image_bytes(bin.data, (int32_t)bin.size, &code);
    return h ? make_pdf(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM pdf_from_html_css_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *html = term_to_cstr(env, a[0]);
    char *css = term_to_cstr(env, a[1]);
    ErlNifBinary font;
    if (!html || !css || !enif_inspect_binary(env, a[2], &font)) {
        enif_free(html); enif_free(css);
        return enif_make_badarg(env);
    }
    const uint8_t *fb = font.size ? font.data : NULL;
    int32_t code = 0;
    Pdf *h = pdf_from_html_css(html, css, fb, (uintptr_t)font.size, &code);
    enif_free(html); enif_free(css);
    return h ? make_pdf(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM pdf_from_html_css_with_fonts_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *html = term_to_cstr(env, a[0]);
    char *css = term_to_cstr(env, a[1]);
    if (!html || !css) { enif_free(html); enif_free(css); return enif_make_badarg(env); }
    /* Parallel lists: a[2] families (strings), a[3] font binaries. */
    unsigned fcount = 0, bcount = 0;
    if (!enif_get_list_length(env, a[2], &fcount) ||
        !enif_get_list_length(env, a[3], &bcount) || fcount != bcount) {
        enif_free(html); enif_free(css);
        return enif_make_badarg(env);
    }
    char **families = NULL;
    uint8_t **font_bytes = NULL;
    uintptr_t *font_lens = NULL;
    if (fcount > 0) {
        families = enif_alloc(fcount * sizeof(char *));
        font_bytes = enif_alloc(fcount * sizeof(uint8_t *));
        font_lens = enif_alloc(fcount * sizeof(uintptr_t));
        if (!families || !font_bytes || !font_lens) {
            enif_free(families); enif_free(font_bytes); enif_free(font_lens);
            enif_free(html); enif_free(css);
            return enif_make_badarg(env);
        }
        ERL_NIF_TERM flist = a[2], blist = a[3], fhead, bhead;
        unsigned i = 0;
        while (enif_get_list_cell(env, flist, &fhead, &flist) &&
               enif_get_list_cell(env, blist, &bhead, &blist)) {
            char *fam = term_to_cstr(env, fhead);
            ErlNifBinary fb;
            if (!fam || !enif_inspect_binary(env, bhead, &fb)) {
                enif_free(fam);
                for (unsigned k = 0; k < i; k++) { enif_free(families[k]); enif_free(font_bytes[k]); }
                enif_free(families); enif_free(font_bytes); enif_free(font_lens);
                enif_free(html); enif_free(css);
                return enif_make_badarg(env);
            }
            /* Copy the font bytes into a stable buffer the FFI can read. */
            uint8_t *copy = enif_alloc(fb.size ? fb.size : 1);
            if (fb.size) memcpy(copy, fb.data, fb.size);
            families[i] = fam;
            font_bytes[i] = copy;
            font_lens[i] = (uintptr_t)fb.size;
            i++;
        }
    }
    int32_t code = 0;
    Pdf *h = pdf_from_html_css_with_fonts(html, css, (const char *const *)families,
                                          (const uint8_t *const *)font_bytes,
                                          font_lens, (uintptr_t)fcount, &code);
    if (fcount > 0) {
        for (unsigned k = 0; k < fcount; k++) { enif_free(families[k]); enif_free(font_bytes[k]); }
        enif_free(families); enif_free(font_bytes); enif_free(font_lens);
    }
    enif_free(html); enif_free(css);
    return h ? make_pdf(env, h) : err_tuple(env, code);
}

static ERL_NIF_TERM pdf_merge_nif(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    unsigned count = 0;
    if (!enif_get_list_length(env, a[0], &count)) return enif_make_badarg(env);
    char **paths = NULL;
    if (count > 0) {
        paths = enif_alloc(count * sizeof(char *));
        if (!paths) return enif_make_badarg(env);
        ERL_NIF_TERM list = a[0], head;
        unsigned i = 0;
        while (enif_get_list_cell(env, list, &head, &list)) {
            char *s = term_to_cstr(env, head);
            if (!s) {
                for (unsigned k = 0; k < i; k++) enif_free(paths[k]);
                enif_free(paths);
                return enif_make_badarg(env);
            }
            paths[i++] = s;
        }
    }
    int32_t data_len = 0, code = 0;
    uint8_t *p = pdf_merge((const char *const *)paths, (int32_t)count, &data_len, &code);
    if (paths) {
        for (unsigned k = 0; k < count; k++) enif_free(paths[k]);
        enif_free(paths);
    }
    size_t n = (p && data_len > 0) ? (size_t)data_len : 0;
    return ok_bytes(env, p, n, code);
}

/* ── page getters (on a Document) ─────────────────────────────────────────── */
static ERL_NIF_TERM page_get_width(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    float v = pdf_page_get_width(r->h, page, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_double(env, v));
}

/* Page boundary boxes (ISO 32000-1 §14.11.2), each clipped to the media box,
   as {:ok, {x, y, w, h}}. */
static ERL_NIF_TERM ok_box(ErlNifEnv *env, float x, float y, float w, float h) {
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_tuple4(env, enif_make_double(env, x), enif_make_double(env, y),
                                             enif_make_double(env, w), enif_make_double(env, h)));
}
static ERL_NIF_TERM page_get_media_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    float x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    pdf_page_get_media_box(r->h, page, &x, &y, &w, &h, &code);
    if (code != 0) return err_tuple(env, code);
    return ok_box(env, x, y, w, h);
}
static ERL_NIF_TERM page_get_crop_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    float x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    pdf_page_get_crop_box(r->h, page, &x, &y, &w, &h, &code);
    if (code != 0) return err_tuple(env, code);
    return ok_box(env, x, y, w, h);
}
static ERL_NIF_TERM page_get_art_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    float x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    pdf_page_get_art_box(r->h, page, &x, &y, &w, &h, &code);
    if (code != 0) return err_tuple(env, code);
    return ok_box(env, x, y, w, h);
}
static ERL_NIF_TERM page_get_bleed_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    float x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    pdf_page_get_bleed_box(r->h, page, &x, &y, &w, &h, &code);
    if (code != 0) return err_tuple(env, code);
    return ok_box(env, x, y, w, h);
}
static ERL_NIF_TERM page_get_trim_box(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    float x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    pdf_page_get_trim_box(r->h, page, &x, &y, &w, &h, &code);
    if (code != 0) return err_tuple(env, code);
    return ok_box(env, x, y, w, h);
}

static ERL_NIF_TERM page_get_height(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    float v = pdf_page_get_height(r->h, page, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_double(env, v));
}

static ERL_NIF_TERM page_get_rotation(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    int32_t v = pdf_page_get_rotation(r->h, page, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}

/* Return an opaque element-list handle (ELEMS_RES, freed via *_close or GC). */
static ERL_NIF_TERM page_get_elements(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    GET_DOC_PAGE
    int32_t code = 0;
    FfiElementList *h = pdf_page_get_elements(r->h, page, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(ELEMS_RES, ElemsRes, h);
}

static ERL_NIF_TERM elements_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t n = pdf_oxide_element_count(r->h);
    if (n < 0) n = 0;
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, n));
}

static ERL_NIF_TERM elements_close(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r)) return enif_make_badarg(env);
    if (guard_request_close(&r->guard) && r->h) { pdf_oxide_elements_free(r->h); r->h = NULL; }
    return enif_make_atom(env, "ok");
}

/* ── timestamp ────────────────────────────────────────────────────────────── */
static ERL_NIF_TERM add_timestamp(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary pdf;
    int sig_index;
    if (!enif_inspect_binary(env, a[0], &pdf) || !enif_get_int(env, a[1], &sig_index))
        return enif_make_badarg(env);
    char *tsa_url = term_to_cstr(env, a[2]);
    if (!tsa_url) return enif_make_badarg(env);
    uint8_t *out_data = NULL;
    uintptr_t out_len = 0;
    int32_t code = 0;
    bool ok = pdf_add_timestamp(pdf.data, (uintptr_t)pdf.size, sig_index, tsa_url,
                                &out_data, &out_len, &code);
    enif_free(tsa_url);
    if (!ok) { if (out_data) free_bytes(out_data); return err_tuple(env, code); }
    return ok_bytes(env, out_data, (size_t)out_len, code);
}

/* ── phase 8: final coverage — office I/O, in-rect/auto extraction, header/
 * footer/artifact erase, forms, doc structure/metadata, doc-level signatures,
 * annotation/element/JSON accessors, crypto/FIPS, models/config, PDF/A. The
 * list-shaped accessors (form fields, fonts/annotations/elements/search JSON,
 * per-annotation extras) re-extract the owning native list, read from it, then
 * free it via its matching *_free — matching the inline list-then-free pattern
 * the phase-1/2 extractors already use, so no new long-lived resource type is
 * needed. */

/* A document-only handle fetch (no page arg). */
#define GET_DOC                                                                  \
    DocRes *r;                                                                   \
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r))                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

/* GET_DOC plus a 0-based page int in a[1] (own name to avoid GET_DOC_PAGE's
 * `page` var when both are not needed). */
#define GET_DOC_AND_PAGE                                                         \
    DocRes *r;                                                                   \
    int page_idx;                                                                \
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||                   \
        !enif_get_int(env, a[1], &page_idx))                                     \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

/* ── office: open from docx/pptx/xlsx bytes ───────────────────────────────── */
static ERL_NIF_TERM doc_open_from_docx_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    PdfDocument *h = pdf_document_open_from_docx_bytes(bin.data, bin.size, &code);
    return h ? make_doc(env, h) : err_tuple(env, code);
}
static ERL_NIF_TERM doc_open_from_pptx_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    PdfDocument *h = pdf_document_open_from_pptx_bytes(bin.data, bin.size, &code);
    return h ? make_doc(env, h) : err_tuple(env, code);
}
static ERL_NIF_TERM doc_open_from_xlsx_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifBinary bin;
    if (!enif_inspect_binary(env, a[0], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    PdfDocument *h = pdf_document_open_from_xlsx_bytes(bin.data, bin.size, &code);
    return h ? make_doc(env, h) : err_tuple(env, code);
}

/* ── office: export to docx/pptx/xlsx bytes ───────────────────────────────── */
static ERL_NIF_TERM doc_to_docx(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_document_to_docx(r->h, &out_len, &code);
    return ok_bytes(env, p, (size_t)out_len, code);
}
static ERL_NIF_TERM doc_to_pptx(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_document_to_pptx(r->h, &out_len, &code);
    return ok_bytes(env, p, (size_t)out_len, code);
}
static ERL_NIF_TERM doc_to_xlsx(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_document_to_xlsx(r->h, &out_len, &code);
    return ok_bytes(env, p, (size_t)out_len, code);
}

/* ── in-rect extractors ───────────────────────────────────────────────────── */
#define GET_DOC_RECT                                                             \
    DocRes *r;                                                                   \
    int page_idx;                                                                \
    double x, y, w, h;                                                           \
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||                   \
        !enif_get_int(env, a[1], &page_idx) ||                                   \
        !enif_get_double(env, a[2], &x) || !enif_get_double(env, a[3], &y) ||    \
        !enif_get_double(env, a[4], &w) || !enif_get_double(env, a[5], &h))      \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);

static ERL_NIF_TERM doc_extract_text_in_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_RECT
    int32_t code = 0;
    char *text_ = pdf_document_extract_text_in_rect(r->h, page_idx,
                          (float)x, (float)y, (float)w, (float)h, &code);
    return ok_string(env, text_, code);
}
static ERL_NIF_TERM doc_extract_words_in_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_RECT
    int32_t code = 0;
    FfiWordList *list = pdf_document_extract_words_in_rect(r->h, page_idx,
                            (float)x, (float)y, (float)w, (float)h, &code);
    if (!list) return err_tuple(env, code);
    return words_term(env, list);
}
static ERL_NIF_TERM doc_extract_lines_in_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_RECT
    int32_t code = 0;
    FfiTextLineList *list = pdf_document_extract_lines_in_rect(r->h, page_idx,
                                (float)x, (float)y, (float)w, (float)h, &code);
    if (!list) return err_tuple(env, code);
    return lines_term(env, list);
}
static ERL_NIF_TERM doc_extract_tables_in_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_RECT
    int32_t code = 0;
    FfiTableList *list = pdf_document_extract_tables_in_rect(r->h, page_idx,
                             (float)x, (float)y, (float)w, (float)h, &code);
    if (!list) return err_tuple(env, code);
    return tables_term(env, list);
}
static ERL_NIF_TERM doc_extract_images_in_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_RECT
    int32_t code = 0;
    FfiImageList *list = pdf_document_extract_images_in_rect(r->h, page_idx,
                             (float)x, (float)y, (float)w, (float)h, &code);
    if (!list) return err_tuple(env, code);
    int32_t n = pdf_oxide_image_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0;
        ERL_NIF_TERM placement[3];
        int32_t pcode = image_placement(env, list, i, placement);
        if (pcode != 0) {
            pdf_oxide_image_list_free(list);
            return err_tuple(env, pcode);
        }
        int32_t iw = pdf_oxide_image_get_width(list, i, &c);
        int32_t ih = pdf_oxide_image_get_height(list, i, &c);
        int32_t bpc = pdf_oxide_image_get_bits_per_component(list, i, &c);
        ERL_NIF_TERM format = take_string(env, pdf_oxide_image_get_format(list, i, &c));
        ERL_NIF_TERM colorspace = take_string(env, pdf_oxide_image_get_colorspace(list, i, &c));
        size_t dlen = 0;
        int32_t dc = 0;
        const uint8_t *p = pdf_oxide_image_get_data_borrowed(list, i, &dlen, &dc);
        ERL_NIF_TERM data;
        int32_t derr = borrowed_bytes(env, p, dlen, dc, &data);
        if (derr != 0) {
            pdf_oxide_image_list_free(list);
            return err_tuple(env, derr);
        }
        ERL_NIF_TERM item = enif_make_tuple9(env, enif_make_int(env, iw),
                                             enif_make_int(env, ih),
                                             enif_make_int(env, bpc),
                                             format, colorspace, data,
                                             placement[0], placement[1], placement[2]);
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_image_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}

/* ── auto extraction / classification ─────────────────────────────────────── */
static ERL_NIF_TERM doc_extract_text_auto(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    int32_t code = 0;
    { char *text_ = pdf_document_extract_text_auto(r->h, page_idx, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_extract_all_text(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_extract_all_text(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_extract_page_auto(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    char *opts = term_to_cstr(env, a[2]);
    if (!opts) return enif_make_badarg(env);
    int32_t code = 0;
    char *s = pdf_document_extract_page_auto(r->h, page_idx,
                                             opts[0] == '\0' ? NULL : opts, &code);
    enif_free(opts);
    { char *text_ = s; return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_classify_page(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    int32_t code = 0;
    { char *text_ = pdf_document_classify_page(r->h, page_idx, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_classify_document(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_classify_document(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_structured_warnings(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_structured_warnings(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_take_structured_warnings(ErlNifEnv *env, int argc,
                                                 const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_take_structured_warnings(r->h, &code); return ok_string(env, text_, code); }
}

/* ── header / footer / artifact erase + remove ────────────────────────────── */
static ERL_NIF_TERM doc_erase_header(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    int32_t code = 0;
    int32_t v = pdf_document_erase_header(r->h, page_idx, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_erase_footer(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    int32_t code = 0;
    int32_t v = pdf_document_erase_footer(r->h, page_idx, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_erase_artifacts(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    int32_t code = 0;
    int32_t v = pdf_document_erase_artifacts(r->h, page_idx, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_remove_headers(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    double threshold;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_double(env, a[1], &threshold))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t v = pdf_document_remove_headers(r->h, (float)threshold, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_remove_footers(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    double threshold;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_double(env, a[1], &threshold))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t v = pdf_document_remove_footers(r->h, (float)threshold, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_remove_artifacts(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    double threshold;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_double(env, a[1], &threshold))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t v = pdf_document_remove_artifacts(r->h, (float)threshold, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}

/* ── forms ────────────────────────────────────────────────────────────────── */
/* Re-extract the form-field list, marshal every field into a list of tuples,
 * then free the list. An empty document yields an empty list (not an error). */
static ERL_NIF_TERM doc_get_form_fields(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    FfiFormFieldList *list = pdf_document_get_form_fields(r->h, &code);
    if (!list) return err_tuple(env, code);
    int32_t n = pdf_oxide_form_field_count(list);
    if (n < 0) n = 0;
    ERL_NIF_TERM items = enif_make_list(env, 0);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t c = 0;
        ERL_NIF_TERM name = take_string(env, pdf_oxide_form_field_get_name(list, i, &c));
        ERL_NIF_TERM value = take_string(env, pdf_oxide_form_field_get_value(list, i, &c));
        ERL_NIF_TERM type = take_string(env, pdf_oxide_form_field_get_type(list, i, &c));
        bool ro = pdf_oxide_form_field_is_readonly(list, i, &c);
        bool req = pdf_oxide_form_field_is_required(list, i, &c);
        ERL_NIF_TERM item = enif_make_tuple5(env, name, value, type,
                                             enif_make_atom(env, ro ? "true" : "false"),
                                             enif_make_atom(env, req ? "true" : "false"));
        items = enif_make_list_cell(env, item, items);
    }
    pdf_oxide_form_field_list_free(list);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), items);
}
static ERL_NIF_TERM doc_export_form_data_to_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int format_type;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &format_type))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_document_export_form_data_to_bytes(r->h, format_type, &out_len, &code);
    return ok_bytes(env, p, (size_t)out_len, code);
}
static ERL_NIF_TERM editor_import_fdf_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    EditRes *r;
    ErlNifBinary bin;
    if (!enif_get_resource(env, a[0], EDIT_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    if (!enif_inspect_binary(env, a[1], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t v = pdf_editor_import_fdf_bytes(r->h, bin.data, bin.size, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM editor_import_xfdf_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    EditRes *r;
    ErlNifBinary bin;
    if (!enif_get_resource(env, a[0], EDIT_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    if (!enif_inspect_binary(env, a[1], &bin)) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t v = pdf_editor_import_xfdf_bytes(r->h, bin.data, bin.size, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
/* ── document structure / metadata ────────────────────────────────────────── */
static ERL_NIF_TERM doc_get_outline(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_get_outline(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_get_page_labels(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_get_page_labels(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_get_xmp_metadata(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_get_xmp_metadata(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_get_info_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    { char *text_ = pdf_document_get_info_json(r->h, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM doc_get_viewer_settings(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    return ok_string(env, pdf_document_get_viewer_settings(r->h, &code), code);
}
static ERL_NIF_TERM doc_get_open_action(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    return ok_string(env, pdf_document_get_open_action(r->h, &code), code);
}
static ERL_NIF_TERM doc_get_source_bytes(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    uintptr_t out_len = 0;
    int32_t code = 0;
    uint8_t *p = pdf_document_get_source_bytes(r->h, &out_len, &code);
    return ok_bytes(env, p, (size_t)out_len, code);
}
static ERL_NIF_TERM doc_has_xfa(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    bool b = pdf_document_has_xfa(r->h);
    return enif_make_atom(env, b ? "true" : "false");
}
static ERL_NIF_TERM doc_get_page_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    PdfRes *r;
    if (!enif_get_resource(env, a[0], PDF_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    int32_t v = pdf_get_page_count(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_plan_split_by_bookmarks(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    char *opts = term_to_cstr(env, a[1]);
    if (!opts) return enif_make_badarg(env);
    int32_t code = 0;
    char *s = pdf_document_plan_split_by_bookmarks(r->h, opts[0] == '\0' ? NULL : opts, &code);
    enif_free(opts);
    { char *text_ = s; return ok_string(env, text_, code); }
}

/* ── document-level signatures ────────────────────────────────────────────── */
static ERL_NIF_TERM doc_sign(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    CertRes *c;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    if (!enif_get_resource(env, a[1], CERT_RES, (void **)&c)) return enif_make_badarg(env);
    if (!c->h) return enif_make_badarg(env);
    char *reason = term_to_cstr(env, a[2]);
    char *location = term_to_cstr(env, a[3]);
    if (!reason || !location) { enif_free(reason); enif_free(location); return enif_make_badarg(env); }
    /* Signing replaces the document: no other call may use it meanwhile. */
    if (!guard_claim_exclusive(&r->guard)) {
        enif_free(reason); enif_free(location);
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_atom(env, "busy"));
    }
    int32_t code = 0;
    int32_t v = pdf_document_sign(r->h, c->h,
                                  reason[0] == '\0' ? NULL : reason,
                                  location[0] == '\0' ? NULL : location, &code);
    guard_release_exclusive(&r->guard);
    enif_free(reason); enif_free(location);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_get_signature_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    int32_t v = pdf_document_get_signature_count(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_get_signature(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int index;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    void *h = pdf_document_get_signature(r->h, index, &code);
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(SIG_RES, SigRes, (FfiSignatureInfo *)h);
}
static ERL_NIF_TERM doc_verify_all_signatures(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    int32_t v = pdf_document_verify_all_signatures(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM doc_has_timestamp(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    int32_t v = pdf_document_has_timestamp(r->h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_atom(env, v != 0 ? "true" : "false"));
}
static ERL_NIF_TERM doc_get_dss(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    int32_t code = 0;
    void *h = pdf_document_get_dss(r->h, &code);
    /* No security store is {:ok, nil}, not an error. */
    if (!h && code == 0) return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_atom(env, "nil"));
    if (!h) return err_tuple(env, code);
    MAKE_HANDLE(DSS_RES, DssRes, h);
}

/* ── annotation extras ────────────────────────────────────────────────────── */
/* Re-extract the page's annotation list, read the per-index accessor, then free
 * it. index out of range / wrong subtype surfaces as {:error, code}. */
#define ANNOT_ACCESSOR_PROLOGUE                                                  \
    DocRes *r;                                                                   \
    int page_idx, index;                                                         \
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||                   \
        !enif_get_int(env, a[1], &page_idx) ||                                   \
        !enif_get_int(env, a[2], &index))                                        \
        return enif_make_badarg(env);                                            \
    if (!r->h) return enif_make_badarg(env);                                     \
    int32_t lcode = 0;                                                           \
    FfiAnnotationList *list = pdf_document_get_page_annotations(r->h, page_idx, &lcode); \
    if (!list) return err_tuple(env, lcode);

static ERL_NIF_TERM annot_get_color(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    uint32_t v = pdf_oxide_annotation_get_color(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_uint(env, v));
}
static ERL_NIF_TERM annot_get_creation_date(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    int64_t v = pdf_oxide_annotation_get_creation_date(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int64(env, v));
}
static ERL_NIF_TERM annot_get_modification_date(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    int64_t v = pdf_oxide_annotation_get_modification_date(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int64(env, v));
}
static ERL_NIF_TERM annot_is_hidden(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    bool v = pdf_oxide_annotation_is_hidden(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_atom(env, v ? "true" : "false"));
}
static ERL_NIF_TERM annot_is_marked_deleted(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    bool v = pdf_oxide_annotation_is_marked_deleted(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_atom(env, v ? "true" : "false"));
}
static ERL_NIF_TERM annot_is_printable(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    bool v = pdf_oxide_annotation_is_printable(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_atom(env, v ? "true" : "false"));
}
static ERL_NIF_TERM annot_is_read_only(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    bool v = pdf_oxide_annotation_is_read_only(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_atom(env, v ? "true" : "false"));
}
static ERL_NIF_TERM annot_link_get_uri(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    char *s = pdf_oxide_link_annotation_get_uri(list, index, &code);
    ERL_NIF_TERM res = ok_string(env, s, code);
    pdf_oxide_annotation_list_free(list);
    return res;
}
static ERL_NIF_TERM annot_text_get_icon_name(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    char *s = pdf_oxide_text_annotation_get_icon_name(list, index, &code);
    ERL_NIF_TERM res = ok_string(env, s, code);
    pdf_oxide_annotation_list_free(list);
    return res;
}
static ERL_NIF_TERM annot_highlight_quad_points_count(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; ANNOT_ACCESSOR_PROLOGUE
    int32_t code = 0;
    int32_t v = pdf_oxide_highlight_annotation_get_quad_points_count(list, index, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_int(env, v));
}
static ERL_NIF_TERM annot_highlight_quad_point(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_idx, index, quad_index;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_idx) ||
        !enif_get_int(env, a[2], &index) ||
        !enif_get_int(env, a[3], &quad_index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t lcode = 0;
    FfiAnnotationList *list = pdf_document_get_page_annotations(r->h, page_idx, &lcode);
    if (!list) return err_tuple(env, lcode);
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0, x3 = 0, y3 = 0, x4 = 0, y4 = 0;
    int32_t code = 0;
    pdf_oxide_highlight_annotation_get_quad_point(list, index, quad_index,
                                                  &x1, &y1, &x2, &y2, &x3, &y3, &x4, &y4, &code);
    pdf_oxide_annotation_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_tuple(env, 8,
                                            enif_make_double(env, x1), enif_make_double(env, y1),
                                            enif_make_double(env, x2), enif_make_double(env, y2),
                                            enif_make_double(env, x3), enif_make_double(env, y3),
                                            enif_make_double(env, x4), enif_make_double(env, y4)));
}
static ERL_NIF_TERM annotations_to_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    int32_t lcode = 0;
    FfiAnnotationList *list = pdf_document_get_page_annotations(r->h, page_idx, &lcode);
    if (!list) return err_tuple(env, lcode);
    int32_t code = 0;
    char *s = pdf_oxide_annotations_to_json(list, &code);
    ERL_NIF_TERM res = ok_string(env, s, code);
    pdf_oxide_annotation_list_free(list);
    return res;
}

/* ── element / font / search JSON accessors ───────────────────────────────── */
static ERL_NIF_TERM element_get_type(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    int index;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_oxide_element_get_type(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM element_get_text(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    int index;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_oxide_element_get_text(r->h, index, &code); return ok_string(env, text_, code); }
}
static ERL_NIF_TERM element_get_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    int index;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    float x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    pdf_oxide_element_get_rect(r->h, index, &x, &y, &w, &h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_tuple4(env, enif_make_double(env, x), enif_make_double(env, y),
                                             enif_make_double(env, w), enif_make_double(env, h)));
}
/* How the element's text was mapped to Unicode (ISO 32000-1 §9.10.2); {:ok, nil}
   when the span's font could not be resolved. */
static ERL_NIF_TERM element_get_provenance(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    int index;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    char *prov = pdf_oxide_element_get_provenance(r->h, index, &code);
    return ok_string(env, prov, code);
}
/* Page-space extents: element_get_rect with any text-matrix rotation resolved
   into an axis-aligned page-space hull. Same rect for upright runs. */
static ERL_NIF_TERM element_get_page_rect(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    int index;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    float x = 0, y = 0, w = 0, h = 0;
    int32_t code = 0;
    pdf_oxide_element_get_page_rect(r->h, index, &x, &y, &w, &h, &code);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"),
                            enif_make_tuple4(env, enif_make_double(env, x), enif_make_double(env, y),
                                             enif_make_double(env, w), enif_make_double(env, h)));
}
static ERL_NIF_TERM elements_to_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ElemsRes *r;
    if (!enif_get_resource(env, a[0], ELEMS_RES, (void **)&r)) return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t code = 0;
    { char *text_ = pdf_oxide_elements_to_json(r->h, &code); return ok_string(env, text_, code); }
}
/* Font size + fonts JSON re-extract the page's font list, read, then free. */
static ERL_NIF_TERM font_get_size(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int page_idx, index;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &page_idx) ||
        !enif_get_int(env, a[2], &index))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    int32_t lcode = 0;
    FfiFontList *list = pdf_document_get_embedded_fonts(r->h, page_idx, &lcode);
    if (!list) return err_tuple(env, lcode);
    int32_t code = 0;
    float v = pdf_oxide_font_get_size(list, index, &code);
    pdf_oxide_font_list_free(list);
    if (code != 0) return err_tuple(env, code);
    return enif_make_tuple2(env, enif_make_atom(env, "ok"), enif_make_double(env, v));
}
static ERL_NIF_TERM fonts_to_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC_AND_PAGE
    int32_t lcode = 0;
    FfiFontList *list = pdf_document_get_embedded_fonts(r->h, page_idx, &lcode);
    if (!list) return err_tuple(env, lcode);
    int32_t code = 0;
    char *s = pdf_oxide_fonts_to_json(list, &code);
    ERL_NIF_TERM res = ok_string(env, s, code);
    pdf_oxide_font_list_free(list);
    return res;
}
static ERL_NIF_TERM search_results_to_json(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; GET_DOC
    char *term = term_to_cstr(env, a[1]);
    if (!term) return enif_make_badarg(env);
    int cs;
    if (!enif_get_int(env, a[2], &cs)) { enif_free(term); return enif_make_badarg(env); }
    int32_t lcode = 0;
    FfiSearchResults *list = pdf_document_search_all(r->h, term, cs != 0, &lcode);
    enif_free(term);
    if (!list) return err_tuple(env, lcode);
    int32_t code = 0;
    char *s = pdf_oxide_search_results_to_json(list, &code);
    ERL_NIF_TERM res = ok_string(env, s, code);
    pdf_oxide_search_result_free(list);
    return res;
}

/* ── crypto / FIPS ────────────────────────────────────────────────────────── */
static ERL_NIF_TERM crypto_active_provider(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return ok_string(env, pdf_oxide_crypto_active_provider(), -1);
}
static ERL_NIF_TERM crypto_cbom(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return ok_string(env, pdf_oxide_crypto_cbom(), -1);
}
static ERL_NIF_TERM crypto_inventory(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return ok_string(env, pdf_oxide_crypto_inventory(), -1);
}
static ERL_NIF_TERM crypto_policy(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return ok_string(env, pdf_oxide_crypto_policy(), -1);
}
static ERL_NIF_TERM crypto_fips_available(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return enif_make_int(env, pdf_oxide_crypto_fips_available());
}
static ERL_NIF_TERM crypto_use_fips(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return enif_make_int(env, pdf_oxide_crypto_use_fips());
}
static ERL_NIF_TERM crypto_set_policy(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *spec = term_to_cstr(env, a[0]);
    if (!spec) return enif_make_badarg(env);
    int32_t v = pdf_oxide_crypto_set_policy(spec);
    enif_free(spec);
    return enif_make_int(env, v);
}

/* ── models / config ──────────────────────────────────────────────────────── */
static ERL_NIF_TERM model_manifest(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return ok_string(env, pdf_oxide_model_manifest(), -1);
}
static ERL_NIF_TERM prefetch_available(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc; (void)a;
    return enif_make_int(env, pdf_oxide_prefetch_available());
}
static ERL_NIF_TERM prefetch_models(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    char *langs = term_to_cstr(env, a[0]);
    if (!langs) return enif_make_badarg(env);
    int32_t code = 0;
    char *s = pdf_oxide_prefetch_models(langs[0] == '\0' ? NULL : langs, &code);
    enif_free(langs);
    { char *text_ = s; return ok_string(env, text_, code); }
}
static ERL_NIF_TERM set_max_ops_per_stream(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    ErlNifSInt64 limit;
    if (!enif_get_int64(env, a[0], &limit)) return enif_make_badarg(env);
    return enif_make_int64(env, pdf_oxide_set_max_ops_per_stream((int64_t)limit));
}
static ERL_NIF_TERM set_preserve_unmapped_glyphs(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    int preserve;
    if (!enif_get_int(env, a[0], &preserve)) return enif_make_badarg(env);
    return enif_make_int(env, pdf_oxide_set_preserve_unmapped_glyphs(preserve));
}

/* ── PDF/A conversion (on a Document) ─────────────────────────────────────── */
static ERL_NIF_TERM doc_convert_to_pdf_a(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) {
    (void)argc;
    DocRes *r;
    int level;
    if (!enif_get_resource(env, a[0], DOC_RES, (void **)&r) ||
        !enif_get_int(env, a[1], &level))
        return enif_make_badarg(env);
    if (!r->h) return enif_make_badarg(env);
    /* The conversion replaces the document: no other call may use it meanwhile. */
    if (!guard_claim_exclusive(&r->guard))
        return enif_make_tuple2(env, enif_make_atom(env, "error"), enif_make_atom(env, "busy"));
    int32_t code = 0;
    bool ok = pdf_convert_to_pdf_a(r->h, level, &code);
    guard_release_exclusive(&r->guard);
    if (!ok) return err_tuple(env, code);
    return enif_make_atom(env, "ok");
}

/* ── handle guard ────────────────────────────────────────────────────────────
 * A NIF that uses a handle "pins" it for the duration of the call; a close
 * marks the handle closing and frees it at once when no call has it pinned,
 * otherwise the last pinned call to finish frees it. A handle being closed is
 * refused like a closed one (badarg). The resource types share a layout: the
 * native handle, then its guard. */
typedef struct { void *h; HandleGuard guard; } AnyRes;

typedef struct {
    ErlNifResourceType **type;
    void (*dtor)(ErlNifEnv *, void *);
} ResKind;

static const ResKind RES_KINDS[] = {
    {&DOC_RES, doc_dtor},
    {&PDF_RES, pdf_dtor},
    {&IMG_RES, img_dtor},
    {&EDIT_RES, edit_dtor},
    {&DBLD_RES, dbld_dtor},
    {&PBLD_RES, pbld_dtor},
    {&FONT_RES, font_dtor},
    {&CERT_RES, cert_dtor},
    {&SIG_RES, sig_dtor},
    {&TS_RES, ts_dtor},
    {&TSA_RES, tsa_dtor},
    {&DSS_RES, dss_dtor},
    {&PDFA_RES, pdfa_dtor},
    {&PDFUA_RES, pdfua_dtor},
    {&PDFX_RES, pdfx_dtor},
    {&BARCODE_RES, barcode_dtor},
    {&OCR_RES, ocr_dtor},
    {&RENDERER_RES, renderer_dtor},
    {&ELEMS_RES, elems_dtor},
};
#define RES_KIND_COUNT (sizeof(RES_KINDS) / sizeof(RES_KINDS[0]))

/* Count one call fewer using `obj`; the last one out after a close frees it. */
static void guard_unpin(ErlNifEnv *env, AnyRes *obj, const ResKind *kind) {
    unsigned int prev = atomic_fetch_sub(&obj->guard.state, GUARD_CALL);
    if (prev == (GUARD_CALL | GUARD_CLOSING)) kind->dtor(env, obj);
}

#define MAX_PINNED 16

/* Run `fn` with every handle among its arguments pinned. */
static ERL_NIF_TERM guarded_call(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[],
                                 ERL_NIF_TERM (*fn)(ErlNifEnv *, int, const ERL_NIF_TERM[])) {
    AnyRes *pinned[MAX_PINNED];
    const ResKind *kinds[MAX_PINNED];
    int n = 0;
    for (int i = 0; i < argc; i++) {
        for (size_t k = 0; k < RES_KIND_COUNT; k++) {
            void *obj;
            if (!enif_get_resource(env, a[i], *RES_KINDS[k].type, &obj)) continue;
            int pin = n == MAX_PINNED ? 0 : guard_pin(&((AnyRes *)obj)->guard);
            if (pin != 1) {
                for (int j = 0; j < n; j++) guard_unpin(env, pinned[j], kinds[j]);
                if (pin < 0)
                    return enif_make_tuple2(env, enif_make_atom(env, "error"),
                                            enif_make_atom(env, "busy"));
                return enif_make_badarg(env);
            }
            pinned[n] = (AnyRes *)obj;
            kinds[n] = &RES_KINDS[k];
            n++;
            break;
        }
    }
    ERL_NIF_TERM out = fn(env, argc, a);
    for (int j = 0; j < n; j++) guard_unpin(env, pinned[j], kinds[j]);
    return out;
}

#define GUARDED(fn)                                                             \
    static ERL_NIF_TERM fn##_guarded(ErlNifEnv *env, int argc, const ERL_NIF_TERM a[]) { \
        return guarded_call(env, argc, a, fn);                                  \
    }
GUARDED(from_markdown)
GUARDED(from_html)
GUARDED(from_text)
GUARDED(pdf_save_nif)
GUARDED(pdf_save_bytes_nif)
GUARDED(doc_open)
GUARDED(doc_open_bytes)
GUARDED(doc_open_pw)
GUARDED(doc_page_count)
GUARDED(doc_version)
GUARDED(doc_is_encrypted)
GUARDED(doc_has_tree)
GUARDED(doc_extract_text)
GUARDED(doc_to_plain_text)
GUARDED(doc_to_markdown)
GUARDED(doc_to_html)
GUARDED(doc_to_markdown_all)
GUARDED(doc_to_html_all)
GUARDED(doc_to_plain_text_all)
GUARDED(doc_authenticate)
GUARDED(doc_struct_json)
GUARDED(doc_page_inks_json)
GUARDED(doc_layers_json)
GUARDED(library_version)
GUARDED(doc_extract_chars)
GUARDED(doc_extract_chars_with_options)
GUARDED(doc_spans_json)
GUARDED(doc_read_json)
GUARDED(doc_convert_with_options)
GUARDED(doc_extract_words)
GUARDED(doc_extract_text_lines)
GUARDED(doc_extract_tables)
GUARDED(doc_embedded_fonts)
GUARDED(doc_embedded_images)
GUARDED(doc_page_image_handles)
GUARDED(doc_page_annotations)
GUARDED(doc_extract_paths)
GUARDED(doc_search_page)
GUARDED(doc_search_all)
GUARDED(doc_prepare_search)
GUARDED(doc_clear_search_index)
GUARDED(doc_render_page)
GUARDED(doc_render_page_zoom)
GUARDED(doc_render_page_thumbnail)
GUARDED(img_save)
GUARDED(editor_open)
GUARDED(editor_open_bytes)
GUARDED(editor_is_modified)
GUARDED(editor_source_path)
GUARDED(editor_version)
GUARDED(editor_page_count)
GUARDED(editor_get_producer)
GUARDED(editor_set_producer)
GUARDED(editor_get_creation_date)
GUARDED(editor_set_creation_date)
GUARDED(editor_save)
GUARDED(editor_save_to_bytes)
GUARDED(editor_save_to_bytes_with_options)
GUARDED(editor_extract_pages_to_bytes)
GUARDED(editor_convert_to_pdf_a)
GUARDED(editor_save_encrypted_to_bytes)
GUARDED(editor_merge_from_bytes)
GUARDED(editor_embed_file)
GUARDED(editor_apply_page_redactions)
GUARDED(editor_apply_all_redactions)
GUARDED(editor_rotate_all_pages)
GUARDED(editor_rotate_page_by)
GUARDED(editor_get_media_box)
GUARDED(editor_set_media_box)
GUARDED(editor_get_crop_box)
GUARDED(editor_set_crop_box)
GUARDED(editor_erase_regions)
GUARDED(editor_clear_erase_regions)
GUARDED(editor_is_marked_for_flatten)
GUARDED(editor_unmark_for_flatten)
GUARDED(editor_is_marked_for_redaction)
GUARDED(editor_unmark_for_redaction)
GUARDED(editor_delete_page)
GUARDED(editor_move_page)
GUARDED(editor_get_page_rotation)
GUARDED(editor_set_page_rotation)
GUARDED(editor_erase_region)
GUARDED(editor_flatten_annotations)
GUARDED(editor_flatten_all_annotations)
GUARDED(editor_crop_margins)
GUARDED(editor_merge_from)
GUARDED(editor_save_encrypted)
GUARDED(editor_set_form_field_value)
GUARDED(editor_flatten_forms)
GUARDED(editor_flatten_forms_on_page)
GUARDED(editor_flatten_warnings_count)
GUARDED(editor_flatten_warning)
GUARDED(font_from_file)
GUARDED(font_from_bytes)
GUARDED(dbld_create)
GUARDED(dbld_set_title)
GUARDED(dbld_set_author)
GUARDED(dbld_set_subject)
GUARDED(dbld_set_keywords)
GUARDED(dbld_set_creator)
GUARDED(dbld_on_open)
GUARDED(dbld_language)
GUARDED(dbld_tagged_pdf_ua1)
GUARDED(dbld_role_map)
GUARDED(dbld_named_destination)
GUARDED(dbld_register_embedded_font)
GUARDED(dbld_a4_page)
GUARDED(dbld_letter_page)
GUARDED(dbld_page)
GUARDED(dbld_build)
GUARDED(dbld_save)
GUARDED(dbld_save_encrypted)
GUARDED(dbld_to_bytes_encrypted)
GUARDED(pbld_font)
GUARDED(pbld_at)
GUARDED(pbld_text)
GUARDED(pbld_heading)
GUARDED(pbld_paragraph)
GUARDED(pbld_space)
GUARDED(pbld_horizontal_rule)
GUARDED(pbld_link_url)
GUARDED(pbld_link_page)
GUARDED(pbld_link_named)
GUARDED(pbld_link_javascript)
GUARDED(pbld_on_open)
GUARDED(pbld_on_close)
GUARDED(pbld_field_keystroke)
GUARDED(pbld_field_format)
GUARDED(pbld_field_validate)
GUARDED(pbld_field_calculate)
GUARDED(pbld_highlight)
GUARDED(pbld_underline)
GUARDED(pbld_strikeout)
GUARDED(pbld_squiggly)
GUARDED(pbld_sticky_note)
GUARDED(pbld_sticky_note_at)
GUARDED(pbld_watermark)
GUARDED(pbld_watermark_confidential)
GUARDED(pbld_watermark_draft)
GUARDED(pbld_stamp)
GUARDED(pbld_freetext)
GUARDED(pbld_text_field)
GUARDED(pbld_checkbox)
GUARDED(pbld_combo_box)
GUARDED(pbld_radio_group)
GUARDED(pbld_push_button)
GUARDED(pbld_signature_field)
GUARDED(pbld_footnote)
GUARDED(pbld_columns)
GUARDED(pbld_inline)
GUARDED(pbld_inline_bold)
GUARDED(pbld_inline_italic)
GUARDED(pbld_inline_color)
GUARDED(pbld_newline)
GUARDED(pbld_barcode_1d)
GUARDED(pbld_barcode_qr)
GUARDED(pbld_image)
GUARDED(pbld_image_with_alt)
GUARDED(pbld_image_artifact)
GUARDED(pbld_rect)
GUARDED(pbld_filled_rect)
GUARDED(pbld_line)
GUARDED(pbld_stroke_rect)
GUARDED(pbld_stroke_line)
GUARDED(pbld_stroke_rect_dashed)
GUARDED(pbld_stroke_line_dashed)
GUARDED(pbld_text_in_rect)
GUARDED(pbld_new_page_same_size)
GUARDED(pbld_table)
GUARDED(pbld_streaming_table_begin)
GUARDED(pbld_streaming_table_begin_v2)
GUARDED(pbld_streaming_table_set_batch_size)
GUARDED(pbld_streaming_table_pending_row_count)
GUARDED(pbld_streaming_table_batch_count)
GUARDED(pbld_streaming_table_push_row)
GUARDED(pbld_streaming_table_push_row_v2)
GUARDED(pbld_streaming_table_flush)
GUARDED(pbld_streaming_table_finish)
GUARDED(pbld_done)
GUARDED(cert_load_from_bytes)
GUARDED(cert_load_from_pem)
GUARDED(cert_get_subject)
GUARDED(cert_get_issuer)
GUARDED(cert_get_serial)
GUARDED(cert_get_validity)
GUARDED(cert_is_valid)
GUARDED(sign_bytes)
GUARDED(sign_bytes_into_field)
GUARDED(sign_bytes_pades)
GUARDED(sign_bytes_pades_opts)
GUARDED(sig_get_signer_name)
GUARDED(sig_get_signing_reason)
GUARDED(sig_get_signing_location)
GUARDED(sig_get_signing_time)
GUARDED(sig_get_certificate)
GUARDED(sig_get_pades_level)
GUARDED(sig_has_timestamp)
GUARDED(sig_get_timestamp)
GUARDED(sig_add_timestamp)
GUARDED(sig_verify)
GUARDED(sig_verify_detached)
GUARDED(ts_parse)
GUARDED(ts_get_token)
GUARDED(ts_get_message_imprint)
GUARDED(ts_get_time)
GUARDED(ts_get_serial)
GUARDED(ts_get_tsa_name)
GUARDED(ts_get_policy_oid)
GUARDED(ts_get_hash_algorithm)
GUARDED(ts_verify)
GUARDED(tsa_create)
GUARDED(tsa_request_timestamp)
GUARDED(tsa_request_timestamp_hash)
GUARDED(dss_cert_count)
GUARDED(dss_crl_count)
GUARDED(dss_ocsp_count)
GUARDED(dss_vri_count)
GUARDED(dss_get_cert)
GUARDED(dss_get_crl)
GUARDED(dss_get_ocsp)
GUARDED(validate_pdf_a)
GUARDED(validate_pdf_ua)
GUARDED(validate_pdf_x)
GUARDED(pdf_a_is_compliant)
GUARDED(pdf_a_error_count)
GUARDED(pdf_a_warning_count)
GUARDED(pdf_a_get_error)
GUARDED(pdf_ua_is_accessible)
GUARDED(pdf_ua_error_count)
GUARDED(pdf_ua_warning_count)
GUARDED(pdf_ua_get_error)
GUARDED(pdf_ua_get_warning)
GUARDED(pdf_ua_get_stats)
GUARDED(pdf_x_is_compliant)
GUARDED(pdf_x_error_count)
GUARDED(pdf_x_get_error)
GUARDED(pdf_x_warning_count)
GUARDED(pdf_x_get_warning)
GUARDED(pdf_x_unchecked_rule_count)
GUARDED(pdf_x_get_unchecked_rule)
GUARDED(oxide_set_log_level)
GUARDED(oxide_get_log_level)
GUARDED(barcode_generate_qr)
GUARDED(barcode_generate)
GUARDED(barcode_get_data)
GUARDED(barcode_get_format)
GUARDED(barcode_get_confidence)
GUARDED(barcode_get_image_png)
GUARDED(barcode_get_svg)
GUARDED(editor_add_barcode_to_page)
GUARDED(ocr_engine_create)
GUARDED(ocr_page_needs_ocr)
GUARDED(ocr_extract_text)
GUARDED(doc_render_page_with_options)
GUARDED(doc_render_page_with_options_ex)
GUARDED(doc_render_page_region)
GUARDED(doc_render_page_fit)
GUARDED(doc_render_page_raw)
GUARDED(renderer_create)
GUARDED(doc_estimate_render_time)
GUARDED(redaction_add)
GUARDED(redaction_count)
GUARDED(redaction_apply)
GUARDED(redaction_scrub_metadata)
GUARDED(pdf_from_image_nif)
GUARDED(pdf_from_image_bytes_nif)
GUARDED(pdf_from_html_css_nif)
GUARDED(pdf_from_html_css_with_fonts_nif)
GUARDED(pdf_merge_nif)
GUARDED(page_get_width)
GUARDED(page_get_height)
GUARDED(page_get_rotation)
GUARDED(page_get_media_box)
GUARDED(page_get_crop_box)
GUARDED(page_get_art_box)
GUARDED(page_get_bleed_box)
GUARDED(page_get_trim_box)
GUARDED(page_get_elements)
GUARDED(elements_count)
GUARDED(add_timestamp)
GUARDED(doc_open_from_docx_bytes)
GUARDED(doc_open_from_pptx_bytes)
GUARDED(doc_open_from_xlsx_bytes)
GUARDED(doc_to_docx)
GUARDED(doc_to_pptx)
GUARDED(doc_to_xlsx)
GUARDED(doc_extract_text_in_rect)
GUARDED(doc_extract_words_in_rect)
GUARDED(doc_extract_lines_in_rect)
GUARDED(doc_extract_tables_in_rect)
GUARDED(doc_extract_images_in_rect)
GUARDED(doc_extract_text_auto)
GUARDED(doc_extract_all_text)
GUARDED(doc_extract_page_auto)
GUARDED(doc_classify_page)
GUARDED(doc_classify_document)
GUARDED(doc_structured_warnings)
GUARDED(doc_take_structured_warnings)
GUARDED(doc_erase_header)
GUARDED(doc_erase_footer)
GUARDED(doc_erase_artifacts)
GUARDED(doc_remove_headers)
GUARDED(doc_remove_footers)
GUARDED(doc_remove_artifacts)
GUARDED(doc_get_form_fields)
GUARDED(doc_export_form_data_to_bytes)
GUARDED(editor_import_fdf_bytes)
GUARDED(editor_import_xfdf_bytes)
GUARDED(doc_get_outline)
GUARDED(doc_get_page_labels)
GUARDED(doc_get_xmp_metadata)
GUARDED(doc_get_info_json)
GUARDED(doc_get_viewer_settings)
GUARDED(doc_get_open_action)
GUARDED(doc_get_source_bytes)
GUARDED(doc_has_xfa)
GUARDED(doc_get_page_count)
GUARDED(doc_plan_split_by_bookmarks)
GUARDED(doc_sign)
GUARDED(doc_get_signature_count)
GUARDED(doc_get_signature)
GUARDED(doc_verify_all_signatures)
GUARDED(doc_has_timestamp)
GUARDED(doc_get_dss)
GUARDED(annot_get_color)
GUARDED(annot_get_creation_date)
GUARDED(annot_get_modification_date)
GUARDED(annot_is_hidden)
GUARDED(annot_is_marked_deleted)
GUARDED(annot_is_printable)
GUARDED(annot_is_read_only)
GUARDED(annot_link_get_uri)
GUARDED(annot_text_get_icon_name)
GUARDED(annot_highlight_quad_points_count)
GUARDED(annot_highlight_quad_point)
GUARDED(annotations_to_json)
GUARDED(element_get_type)
GUARDED(element_get_text)
GUARDED(element_get_rect)
GUARDED(element_get_page_rect)
GUARDED(element_get_provenance)
GUARDED(elements_to_json)
GUARDED(font_get_size)
GUARDED(fonts_to_json)
GUARDED(search_results_to_json)
GUARDED(crypto_active_provider)
GUARDED(crypto_cbom)
GUARDED(crypto_inventory)
GUARDED(crypto_policy)
GUARDED(crypto_fips_available)
GUARDED(crypto_use_fips)
GUARDED(crypto_set_policy)
GUARDED(model_manifest)
GUARDED(prefetch_available)
GUARDED(prefetch_models)
GUARDED(set_max_ops_per_stream)
GUARDED(set_preserve_unmapped_glyphs)
GUARDED(doc_convert_to_pdf_a)

#define DIRTY ERL_NIF_DIRTY_JOB_CPU_BOUND
/* Network I/O (a timestamp request, a model download, a PAdES signature that
 * requests a timestamp) can block for a whole timeout; it must not occupy a
 * CPU-bound dirty scheduler. */
#define DIRTY_IO ERL_NIF_DIRTY_JOB_IO_BOUND
static ErlNifFunc funcs[] = {
    {"from_markdown", 1, from_markdown_guarded, DIRTY},
    {"from_html", 1, from_html_guarded, DIRTY},
    {"from_text", 1, from_text_guarded, DIRTY},
    {"pdf_save", 2, pdf_save_nif_guarded, DIRTY},
    {"pdf_save_to_bytes", 1, pdf_save_bytes_nif_guarded, DIRTY},
    {"doc_open", 1, doc_open_guarded, DIRTY},
    {"doc_open_bytes", 1, doc_open_bytes_guarded, DIRTY},
    {"doc_open_pw", 2, doc_open_pw_guarded, DIRTY},
    {"doc_page_count", 1, doc_page_count_guarded, 0},
    {"doc_version", 1, doc_version_guarded, 0},
    {"doc_is_encrypted", 1, doc_is_encrypted_guarded, 0},
    {"doc_has_structure_tree", 1, doc_has_tree_guarded, 0},
    {"doc_extract_text", 2, doc_extract_text_guarded, DIRTY},
    {"doc_to_plain_text", 2, doc_to_plain_text_guarded, DIRTY},
    {"doc_to_markdown", 2, doc_to_markdown_guarded, DIRTY},
    {"doc_to_html", 2, doc_to_html_guarded, DIRTY},
    {"doc_to_markdown_all", 1, doc_to_markdown_all_guarded, DIRTY},
    {"doc_to_html_all", 1, doc_to_html_all_guarded, DIRTY},
    {"doc_to_plain_text_all", 1, doc_to_plain_text_all_guarded, DIRTY},
    {"doc_authenticate", 2, doc_authenticate_guarded, DIRTY},
    {"doc_extract_structured_json", 2, doc_struct_json_guarded, DIRTY},
    {"doc_page_inks_json", 2, doc_page_inks_json_guarded, DIRTY},
    {"doc_layers_json", 1, doc_layers_json_guarded, DIRTY},
    {"library_version", 0, library_version_guarded, 0},
    {"doc_extract_chars", 2, doc_extract_chars_guarded, DIRTY},
    {"doc_extract_chars_with_options", 4, doc_extract_chars_with_options_guarded, DIRTY},
    {"doc_spans_json", 3, doc_spans_json_guarded, DIRTY},
    {"doc_read_json", 4, doc_read_json_guarded, DIRTY},
    {"doc_convert_with_options", 5, doc_convert_with_options_guarded, DIRTY},
    {"doc_extract_words", 2, doc_extract_words_guarded, DIRTY},
    {"doc_extract_text_lines", 2, doc_extract_text_lines_guarded, DIRTY},
    {"doc_extract_tables", 2, doc_extract_tables_guarded, DIRTY},
    {"doc_embedded_fonts", 2, doc_embedded_fonts_guarded, DIRTY},
    {"doc_embedded_images", 2, doc_embedded_images_guarded, DIRTY},
    {"doc_page_image_handles", 2, doc_page_image_handles_guarded, DIRTY},
    {"doc_page_annotations", 2, doc_page_annotations_guarded, DIRTY},
    {"doc_extract_paths", 2, doc_extract_paths_guarded, DIRTY},
    {"doc_search_page", 4, doc_search_page_guarded, DIRTY},
    {"doc_search_all", 3, doc_search_all_guarded, DIRTY},
    {"doc_prepare_search", 1, doc_prepare_search_guarded, DIRTY},
    {"doc_clear_search_index", 1, doc_clear_search_index_guarded, DIRTY},
    {"doc_render_page", 3, doc_render_page_guarded, DIRTY},
    {"doc_render_page_zoom", 4, doc_render_page_zoom_guarded, DIRTY},
    {"doc_render_page_thumbnail", 4, doc_render_page_thumbnail_guarded, DIRTY},
    {"img_save", 2, img_save_guarded, DIRTY},
    {"doc_close", 1, doc_close, 0},
    {"pdf_close", 1, pdf_close_nif, 0},
    {"editor_open", 1, editor_open_guarded, DIRTY},
    {"editor_open_bytes", 1, editor_open_bytes_guarded, DIRTY},
    {"editor_is_modified", 1, editor_is_modified_guarded, 0},
    {"editor_source_path", 1, editor_source_path_guarded, 0},
    {"editor_version", 1, editor_version_guarded, 0},
    {"editor_page_count", 1, editor_page_count_guarded, 0},
    {"editor_get_producer", 1, editor_get_producer_guarded, 0},
    {"editor_set_producer", 2, editor_set_producer_guarded, 0},
    {"editor_get_creation_date", 1, editor_get_creation_date_guarded, 0},
    {"editor_set_creation_date", 2, editor_set_creation_date_guarded, 0},
    {"editor_save", 2, editor_save_guarded, DIRTY},
    {"editor_save_to_bytes", 1, editor_save_to_bytes_guarded, DIRTY},
    {"editor_save_to_bytes_with_options", 4, editor_save_to_bytes_with_options_guarded, DIRTY},
    {"editor_extract_pages_to_bytes", 2, editor_extract_pages_to_bytes_guarded, DIRTY},
    {"editor_convert_to_pdf_a", 2, editor_convert_to_pdf_a_guarded, DIRTY},
    {"editor_save_encrypted_to_bytes", 3, editor_save_encrypted_to_bytes_guarded, DIRTY},
    {"editor_merge_from_bytes", 2, editor_merge_from_bytes_guarded, DIRTY},
    {"editor_embed_file", 3, editor_embed_file_guarded, DIRTY},
    {"editor_apply_page_redactions", 2, editor_apply_page_redactions_guarded, DIRTY},
    {"editor_apply_all_redactions", 1, editor_apply_all_redactions_guarded, DIRTY},
    {"editor_rotate_all_pages", 2, editor_rotate_all_pages_guarded, DIRTY},
    {"editor_rotate_page_by", 3, editor_rotate_page_by_guarded, DIRTY},
    {"editor_get_media_box", 2, editor_get_media_box_guarded, 0},
    {"editor_set_media_box", 6, editor_set_media_box_guarded, 0},
    {"editor_get_crop_box", 2, editor_get_crop_box_guarded, 0},
    {"editor_set_crop_box", 6, editor_set_crop_box_guarded, 0},
    {"editor_erase_regions", 3, editor_erase_regions_guarded, DIRTY},
    {"editor_clear_erase_regions", 2, editor_clear_erase_regions_guarded, 0},
    {"editor_is_marked_for_flatten", 2, editor_is_marked_for_flatten_guarded, 0},
    {"editor_unmark_for_flatten", 2, editor_unmark_for_flatten_guarded, 0},
    {"editor_is_marked_for_redaction", 2, editor_is_marked_for_redaction_guarded, 0},
    {"editor_unmark_for_redaction", 2, editor_unmark_for_redaction_guarded, 0},
    {"editor_delete_page", 2, editor_delete_page_guarded, DIRTY},
    {"editor_move_page", 3, editor_move_page_guarded, DIRTY},
    {"editor_get_page_rotation", 2, editor_get_page_rotation_guarded, 0},
    {"editor_set_page_rotation", 3, editor_set_page_rotation_guarded, DIRTY},
    {"editor_erase_region", 6, editor_erase_region_guarded, DIRTY},
    {"editor_flatten_annotations", 2, editor_flatten_annotations_guarded, DIRTY},
    {"editor_flatten_all_annotations", 1, editor_flatten_all_annotations_guarded, DIRTY},
    {"editor_crop_margins", 5, editor_crop_margins_guarded, DIRTY},
    {"editor_merge_from", 2, editor_merge_from_guarded, DIRTY},
    {"editor_save_encrypted", 4, editor_save_encrypted_guarded, DIRTY},
    {"editor_set_form_field_value", 3, editor_set_form_field_value_guarded, DIRTY},
    {"editor_flatten_forms", 1, editor_flatten_forms_guarded, DIRTY},
    {"editor_flatten_forms_on_page", 2, editor_flatten_forms_on_page_guarded, DIRTY},
    {"editor_flatten_warnings_count", 1, editor_flatten_warnings_count_guarded, 0},
    {"editor_flatten_warning", 2, editor_flatten_warning_guarded, 0},
    {"editor_close", 1, editor_close, 0},
    /* PDF creation builder — embedded font */
    {"font_from_file", 1, font_from_file_guarded, DIRTY},
    {"font_from_bytes", 2, font_from_bytes_guarded, DIRTY},
    {"font_close", 1, font_close, 0},
    /* PDF creation builder — document builder */
    {"dbld_create", 0, dbld_create_guarded, 0},
    {"dbld_set_title", 2, dbld_set_title_guarded, 0},
    {"dbld_set_author", 2, dbld_set_author_guarded, 0},
    {"dbld_set_subject", 2, dbld_set_subject_guarded, 0},
    {"dbld_set_keywords", 2, dbld_set_keywords_guarded, 0},
    {"dbld_set_creator", 2, dbld_set_creator_guarded, 0},
    {"dbld_on_open", 2, dbld_on_open_guarded, 0},
    {"dbld_language", 2, dbld_language_guarded, 0},
    {"dbld_tagged_pdf_ua1", 1, dbld_tagged_pdf_ua1_guarded, 0},
    {"dbld_role_map", 3, dbld_role_map_guarded, 0},
    {"dbld_named_destination", 3, dbld_named_destination_guarded, 0},
    {"dbld_register_embedded_font", 3, dbld_register_embedded_font_guarded, DIRTY},
    {"dbld_a4_page", 1, dbld_a4_page_guarded, 0},
    {"dbld_letter_page", 1, dbld_letter_page_guarded, 0},
    {"dbld_page", 3, dbld_page_guarded, 0},
    {"dbld_build", 1, dbld_build_guarded, DIRTY},
    {"dbld_save", 2, dbld_save_guarded, DIRTY},
    {"dbld_save_encrypted", 4, dbld_save_encrypted_guarded, DIRTY},
    {"dbld_to_bytes_encrypted", 3, dbld_to_bytes_encrypted_guarded, DIRTY},
    {"dbld_close", 1, dbld_close, 0},
    /* PDF creation builder — page builder */
    {"pbld_font", 3, pbld_font_guarded, 0},
    {"pbld_at", 3, pbld_at_guarded, 0},
    {"pbld_text", 2, pbld_text_guarded, 0},
    {"pbld_heading", 3, pbld_heading_guarded, 0},
    {"pbld_paragraph", 2, pbld_paragraph_guarded, 0},
    {"pbld_space", 2, pbld_space_guarded, 0},
    {"pbld_horizontal_rule", 1, pbld_horizontal_rule_guarded, 0},
    {"pbld_link_url", 2, pbld_link_url_guarded, 0},
    {"pbld_link_page", 2, pbld_link_page_guarded, 0},
    {"pbld_link_named", 2, pbld_link_named_guarded, 0},
    {"pbld_link_javascript", 2, pbld_link_javascript_guarded, 0},
    {"pbld_on_open", 2, pbld_on_open_guarded, 0},
    {"pbld_on_close", 2, pbld_on_close_guarded, 0},
    {"pbld_field_keystroke", 2, pbld_field_keystroke_guarded, 0},
    {"pbld_field_format", 2, pbld_field_format_guarded, 0},
    {"pbld_field_validate", 2, pbld_field_validate_guarded, 0},
    {"pbld_field_calculate", 2, pbld_field_calculate_guarded, 0},
    {"pbld_highlight", 4, pbld_highlight_guarded, 0},
    {"pbld_underline", 4, pbld_underline_guarded, 0},
    {"pbld_strikeout", 4, pbld_strikeout_guarded, 0},
    {"pbld_squiggly", 4, pbld_squiggly_guarded, 0},
    {"pbld_sticky_note", 2, pbld_sticky_note_guarded, 0},
    {"pbld_sticky_note_at", 4, pbld_sticky_note_at_guarded, 0},
    {"pbld_watermark", 2, pbld_watermark_guarded, 0},
    {"pbld_watermark_confidential", 1, pbld_watermark_confidential_guarded, 0},
    {"pbld_watermark_draft", 1, pbld_watermark_draft_guarded, 0},
    {"pbld_stamp", 2, pbld_stamp_guarded, 0},
    {"pbld_freetext", 6, pbld_freetext_guarded, 0},
    {"pbld_text_field", 7, pbld_text_field_guarded, 0},
    {"pbld_checkbox", 7, pbld_checkbox_guarded, 0},
    {"pbld_combo_box", 8, pbld_combo_box_guarded, 0},
    {"pbld_radio_group", 8, pbld_radio_group_guarded, 0},
    {"pbld_push_button", 7, pbld_push_button_guarded, 0},
    {"pbld_signature_field", 6, pbld_signature_field_guarded, 0},
    {"pbld_footnote", 3, pbld_footnote_guarded, 0},
    {"pbld_columns", 4, pbld_columns_guarded, 0},
    {"pbld_inline", 2, pbld_inline_guarded, 0},
    {"pbld_inline_bold", 2, pbld_inline_bold_guarded, 0},
    {"pbld_inline_italic", 2, pbld_inline_italic_guarded, 0},
    {"pbld_inline_color", 5, pbld_inline_color_guarded, 0},
    {"pbld_newline", 1, pbld_newline_guarded, 0},
    {"pbld_barcode_1d", 7, pbld_barcode_1d_guarded, 0},
    {"pbld_barcode_qr", 5, pbld_barcode_qr_guarded, 0},
    {"pbld_image", 6, pbld_image_guarded, DIRTY},
    {"pbld_image_with_alt", 7, pbld_image_with_alt_guarded, DIRTY},
    {"pbld_image_artifact", 6, pbld_image_artifact_guarded, DIRTY},
    {"pbld_rect", 5, pbld_rect_guarded, 0},
    {"pbld_filled_rect", 8, pbld_filled_rect_guarded, 0},
    {"pbld_line", 5, pbld_line_guarded, 0},
    {"pbld_stroke_rect", 9, pbld_stroke_rect_guarded, 0},
    {"pbld_stroke_line", 9, pbld_stroke_line_guarded, 0},
    {"pbld_stroke_rect_dashed", 11, pbld_stroke_rect_dashed_guarded, 0},
    {"pbld_stroke_line_dashed", 11, pbld_stroke_line_dashed_guarded, 0},
    {"pbld_text_in_rect", 7, pbld_text_in_rect_guarded, 0},
    {"pbld_new_page_same_size", 1, pbld_new_page_same_size_guarded, 0},
    {"pbld_table", 7, pbld_table_guarded, DIRTY},
    {"pbld_streaming_table_begin", 6, pbld_streaming_table_begin_guarded, 0},
    {"pbld_streaming_table_begin_v2", 11, pbld_streaming_table_begin_v2_guarded, 0},
    {"pbld_streaming_table_set_batch_size", 2, pbld_streaming_table_set_batch_size_guarded, 0},
    {"pbld_streaming_table_pending_row_count", 1, pbld_streaming_table_pending_row_count_guarded, 0},
    {"pbld_streaming_table_batch_count", 1, pbld_streaming_table_batch_count_guarded, 0},
    {"pbld_streaming_table_push_row", 2, pbld_streaming_table_push_row_guarded, 0},
    {"pbld_streaming_table_push_row_v2", 3, pbld_streaming_table_push_row_v2_guarded, 0},
    {"pbld_streaming_table_flush", 1, pbld_streaming_table_flush_guarded, 0},
    {"pbld_streaming_table_finish", 1, pbld_streaming_table_finish_guarded, 0},
    {"pbld_done", 1, pbld_done_guarded, DIRTY},
    {"pbld_close", 1, pbld_close, 0},
    /* phase 6 — certificate */
    {"cert_load_from_bytes", 2, cert_load_from_bytes_guarded, DIRTY},
    {"cert_load_from_pem", 2, cert_load_from_pem_guarded, DIRTY},
    {"cert_get_subject", 1, cert_get_subject_guarded, 0},
    {"cert_get_issuer", 1, cert_get_issuer_guarded, 0},
    {"cert_get_serial", 1, cert_get_serial_guarded, 0},
    {"cert_get_validity", 1, cert_get_validity_guarded, 0},
    {"cert_is_valid", 1, cert_is_valid_guarded, 0},
    {"cert_close", 1, cert_close, 0},
    /* phase 6 — signing */
    {"sign_bytes", 4, sign_bytes_guarded, DIRTY},
    {"sign_bytes_into_field", 5, sign_bytes_into_field_guarded, DIRTY},
    {"sign_bytes_pades", 9, sign_bytes_pades_guarded, DIRTY_IO},
    {"sign_bytes_pades_opts", 9, sign_bytes_pades_opts_guarded, DIRTY_IO},
    /* phase 6 — signature info */
    {"sig_get_signer_name", 1, sig_get_signer_name_guarded, 0},
    {"sig_get_signing_reason", 1, sig_get_signing_reason_guarded, 0},
    {"sig_get_signing_location", 1, sig_get_signing_location_guarded, 0},
    {"sig_get_signing_time", 1, sig_get_signing_time_guarded, 0},
    {"sig_get_certificate", 1, sig_get_certificate_guarded, 0},
    {"sig_get_pades_level", 1, sig_get_pades_level_guarded, 0},
    {"sig_has_timestamp", 1, sig_has_timestamp_guarded, 0},
    {"sig_get_timestamp", 1, sig_get_timestamp_guarded, 0},
    {"sig_add_timestamp", 2, sig_add_timestamp_guarded, 0},
    {"sig_verify", 1, sig_verify_guarded, DIRTY},
    {"sig_verify_detached", 2, sig_verify_detached_guarded, DIRTY},
    {"sig_close", 1, sig_close, 0},
    /* phase 6 — timestamp */
    {"ts_parse", 1, ts_parse_guarded, DIRTY},
    {"ts_get_token", 1, ts_get_token_guarded, 0},
    {"ts_get_message_imprint", 1, ts_get_message_imprint_guarded, 0},
    {"ts_get_time", 1, ts_get_time_guarded, 0},
    {"ts_get_serial", 1, ts_get_serial_guarded, 0},
    {"ts_get_tsa_name", 1, ts_get_tsa_name_guarded, 0},
    {"ts_get_policy_oid", 1, ts_get_policy_oid_guarded, 0},
    {"ts_get_hash_algorithm", 1, ts_get_hash_algorithm_guarded, 0},
    {"ts_verify", 1, ts_verify_guarded, DIRTY},
    {"ts_close", 1, ts_close, 0},
    /* phase 6 — TSA client */
    {"tsa_create", 7, tsa_create_guarded, DIRTY},
    {"tsa_request_timestamp", 2, tsa_request_timestamp_guarded, DIRTY_IO},
    {"tsa_request_timestamp_hash", 3, tsa_request_timestamp_hash_guarded, DIRTY_IO},
    {"tsa_close", 1, tsa_close, 0},
    /* phase 6 — DSS */
    {"dss_cert_count", 1, dss_cert_count_guarded, 0},
    {"dss_crl_count", 1, dss_crl_count_guarded, 0},
    {"dss_ocsp_count", 1, dss_ocsp_count_guarded, 0},
    {"dss_vri_count", 1, dss_vri_count_guarded, 0},
    {"dss_get_cert", 2, dss_get_cert_guarded, 0},
    {"dss_get_crl", 2, dss_get_crl_guarded, 0},
    {"dss_get_ocsp", 2, dss_get_ocsp_guarded, 0},
    {"dss_close", 1, dss_close, 0},
    /* phase 6 — validation */
    {"validate_pdf_a", 2, validate_pdf_a_guarded, DIRTY},
    {"validate_pdf_ua", 2, validate_pdf_ua_guarded, DIRTY},
    {"validate_pdf_x", 2, validate_pdf_x_guarded, DIRTY},
    {"pdf_a_is_compliant", 1, pdf_a_is_compliant_guarded, 0},
    {"pdf_a_error_count", 1, pdf_a_error_count_guarded, 0},
    {"pdf_a_warning_count", 1, pdf_a_warning_count_guarded, 0},
    {"pdf_a_get_error", 2, pdf_a_get_error_guarded, 0},
    {"pdf_a_close", 1, pdf_a_close, 0},
    {"pdf_ua_is_accessible", 1, pdf_ua_is_accessible_guarded, 0},
    {"pdf_ua_error_count", 1, pdf_ua_error_count_guarded, 0},
    {"pdf_ua_warning_count", 1, pdf_ua_warning_count_guarded, 0},
    {"pdf_ua_get_error", 2, pdf_ua_get_error_guarded, 0},
    {"pdf_ua_get_warning", 2, pdf_ua_get_warning_guarded, 0},
    {"pdf_ua_get_stats", 1, pdf_ua_get_stats_guarded, 0},
    {"pdf_ua_close", 1, pdf_ua_close, 0},
    {"pdf_x_is_compliant", 1, pdf_x_is_compliant_guarded, 0},
    {"pdf_x_error_count", 1, pdf_x_error_count_guarded, 0},
    {"pdf_x_get_error", 2, pdf_x_get_error_guarded, 0},
    {"pdf_x_warning_count", 1, pdf_x_warning_count_guarded, 0},
    {"pdf_x_get_warning", 2, pdf_x_get_warning_guarded, 0},
    {"pdf_x_unchecked_rule_count", 1, pdf_x_unchecked_rule_count_guarded, 0},
    {"pdf_x_get_unchecked_rule", 2, pdf_x_get_unchecked_rule_guarded, 0},
    {"pdf_x_close", 1, pdf_x_close, 0},
    /* phase 6 — log level */
    {"oxide_set_log_level", 1, oxide_set_log_level_guarded, 0},
    {"oxide_get_log_level", 0, oxide_get_log_level_guarded, 0},
    /* phase 7 — barcodes / QR */
    {"barcode_generate_qr", 3, barcode_generate_qr_guarded, DIRTY},
    {"barcode_generate", 3, barcode_generate_guarded, DIRTY},
    {"barcode_get_data", 1, barcode_get_data_guarded, 0},
    {"barcode_get_format", 1, barcode_get_format_guarded, 0},
    {"barcode_get_confidence", 1, barcode_get_confidence_guarded, 0},
    {"barcode_get_image_png", 2, barcode_get_image_png_guarded, DIRTY},
    {"barcode_get_svg", 2, barcode_get_svg_guarded, DIRTY},
    {"barcode_close", 1, barcode_close, 0},
    {"editor_add_barcode_to_page", 7, editor_add_barcode_to_page_guarded, DIRTY},
    /* phase 7 — OCR */
    {"ocr_engine_create", 3, ocr_engine_create_guarded, DIRTY},
    {"ocr_engine_close", 1, ocr_engine_close, 0},
    {"ocr_page_needs_ocr", 2, ocr_page_needs_ocr_guarded, DIRTY},
    {"ocr_extract_text", 3, ocr_extract_text_guarded, DIRTY},
    /* phase 7 — render variants */
    {"doc_render_page_with_options", 11, doc_render_page_with_options_guarded, DIRTY},
    {"doc_render_page_with_options_ex", 12, doc_render_page_with_options_ex_guarded, DIRTY},
    {"doc_render_page_region", 7, doc_render_page_region_guarded, DIRTY},
    {"doc_render_page_fit", 5, doc_render_page_fit_guarded, DIRTY},
    {"doc_render_page_raw", 3, doc_render_page_raw_guarded, DIRTY},
    {"renderer_create", 4, renderer_create_guarded, 0},
    {"renderer_close", 1, renderer_close, 0},
    {"doc_estimate_render_time", 2, doc_estimate_render_time_guarded, DIRTY},
    /* phase 7 — redaction */
    {"redaction_add", 9, redaction_add_guarded, DIRTY},
    {"redaction_count", 2, redaction_count_guarded, 0},
    {"redaction_apply", 5, redaction_apply_guarded, DIRTY},
    {"redaction_scrub_metadata", 1, redaction_scrub_metadata_guarded, DIRTY},
    /* phase 7 — constructors */
    {"pdf_from_image", 1, pdf_from_image_nif_guarded, DIRTY},
    {"pdf_from_image_bytes", 1, pdf_from_image_bytes_nif_guarded, DIRTY},
    {"pdf_from_html_css", 3, pdf_from_html_css_nif_guarded, DIRTY},
    {"pdf_from_html_css_with_fonts", 4, pdf_from_html_css_with_fonts_nif_guarded, DIRTY},
    {"pdf_merge", 1, pdf_merge_nif_guarded, DIRTY},
    /* phase 7 — page getters */
    {"page_get_width", 2, page_get_width_guarded, 0},
    {"page_get_height", 2, page_get_height_guarded, 0},
    {"page_get_rotation", 2, page_get_rotation_guarded, 0},
    {"page_get_media_box", 2, page_get_media_box_guarded, 0},
    {"page_get_crop_box", 2, page_get_crop_box_guarded, 0},
    {"page_get_art_box", 2, page_get_art_box_guarded, 0},
    {"page_get_bleed_box", 2, page_get_bleed_box_guarded, 0},
    {"page_get_trim_box", 2, page_get_trim_box_guarded, 0},
    {"page_get_elements", 2, page_get_elements_guarded, DIRTY},
    {"elements_count", 1, elements_count_guarded, 0},
    {"elements_close", 1, elements_close, 0},
    /* phase 7 — timestamp */
    {"add_timestamp", 3, add_timestamp_guarded, DIRTY},
    /* phase 8 — office I/O */
    {"doc_open_from_docx_bytes", 1, doc_open_from_docx_bytes_guarded, DIRTY},
    {"doc_open_from_pptx_bytes", 1, doc_open_from_pptx_bytes_guarded, DIRTY},
    {"doc_open_from_xlsx_bytes", 1, doc_open_from_xlsx_bytes_guarded, DIRTY},
    {"doc_to_docx", 1, doc_to_docx_guarded, DIRTY},
    {"doc_to_pptx", 1, doc_to_pptx_guarded, DIRTY},
    {"doc_to_xlsx", 1, doc_to_xlsx_guarded, DIRTY},
    /* phase 8 — in-rect extractors */
    {"doc_extract_text_in_rect", 6, doc_extract_text_in_rect_guarded, DIRTY},
    {"doc_extract_words_in_rect", 6, doc_extract_words_in_rect_guarded, DIRTY},
    {"doc_extract_lines_in_rect", 6, doc_extract_lines_in_rect_guarded, DIRTY},
    {"doc_extract_tables_in_rect", 6, doc_extract_tables_in_rect_guarded, DIRTY},
    {"doc_extract_images_in_rect", 6, doc_extract_images_in_rect_guarded, DIRTY},
    /* phase 8 — auto extraction / classification */
    {"doc_extract_text_auto", 2, doc_extract_text_auto_guarded, DIRTY},
    {"doc_extract_all_text", 1, doc_extract_all_text_guarded, DIRTY},
    {"doc_extract_page_auto", 3, doc_extract_page_auto_guarded, DIRTY},
    {"doc_classify_page", 2, doc_classify_page_guarded, DIRTY},
    {"doc_classify_document", 1, doc_classify_document_guarded, DIRTY},
    {"doc_structured_warnings", 1, doc_structured_warnings_guarded, DIRTY},
    {"doc_take_structured_warnings", 1, doc_take_structured_warnings_guarded, DIRTY},
    /* phase 8 — header / footer / artifact */
    {"doc_erase_header", 2, doc_erase_header_guarded, DIRTY},
    {"doc_erase_footer", 2, doc_erase_footer_guarded, DIRTY},
    {"doc_erase_artifacts", 2, doc_erase_artifacts_guarded, DIRTY},
    {"doc_remove_headers", 2, doc_remove_headers_guarded, DIRTY},
    {"doc_remove_footers", 2, doc_remove_footers_guarded, DIRTY},
    {"doc_remove_artifacts", 2, doc_remove_artifacts_guarded, DIRTY},
    /* phase 8 — forms */
    {"doc_get_form_fields", 1, doc_get_form_fields_guarded, DIRTY},
    {"doc_export_form_data_to_bytes", 2, doc_export_form_data_to_bytes_guarded, DIRTY},
    {"editor_import_fdf_bytes", 2, editor_import_fdf_bytes_guarded, DIRTY},
    {"editor_import_xfdf_bytes", 2, editor_import_xfdf_bytes_guarded, DIRTY},
    /* phase 8 — document structure / metadata */
    {"doc_get_outline", 1, doc_get_outline_guarded, DIRTY},
    {"doc_get_page_labels", 1, doc_get_page_labels_guarded, DIRTY},
    {"doc_get_xmp_metadata", 1, doc_get_xmp_metadata_guarded, DIRTY},
    {"doc_get_info_json", 1, doc_get_info_json_guarded, DIRTY},
    {"doc_get_viewer_settings", 1, doc_get_viewer_settings_guarded, DIRTY},
    {"doc_get_open_action", 1, doc_get_open_action_guarded, DIRTY},
    {"doc_get_source_bytes", 1, doc_get_source_bytes_guarded, DIRTY},
    {"doc_has_xfa", 1, doc_has_xfa_guarded, 0},
    {"doc_get_page_count", 1, doc_get_page_count_guarded, 0},
    {"doc_plan_split_by_bookmarks", 2, doc_plan_split_by_bookmarks_guarded, DIRTY},
    /* phase 8 — document-level signatures */
    {"doc_sign", 4, doc_sign_guarded, DIRTY},
    {"doc_get_signature_count", 1, doc_get_signature_count_guarded, 0},
    {"doc_get_signature", 2, doc_get_signature_guarded, 0},
    {"doc_verify_all_signatures", 1, doc_verify_all_signatures_guarded, DIRTY},
    {"doc_has_timestamp", 1, doc_has_timestamp_guarded, 0},
    {"doc_get_dss", 1, doc_get_dss_guarded, 0},
    /* phase 8 — annotation extras */
    {"annot_get_color", 3, annot_get_color_guarded, DIRTY},
    {"annot_get_creation_date", 3, annot_get_creation_date_guarded, DIRTY},
    {"annot_get_modification_date", 3, annot_get_modification_date_guarded, DIRTY},
    {"annot_is_hidden", 3, annot_is_hidden_guarded, DIRTY},
    {"annot_is_marked_deleted", 3, annot_is_marked_deleted_guarded, DIRTY},
    {"annot_is_printable", 3, annot_is_printable_guarded, DIRTY},
    {"annot_is_read_only", 3, annot_is_read_only_guarded, DIRTY},
    {"annot_link_get_uri", 3, annot_link_get_uri_guarded, DIRTY},
    {"annot_text_get_icon_name", 3, annot_text_get_icon_name_guarded, DIRTY},
    {"annot_highlight_quad_points_count", 3, annot_highlight_quad_points_count_guarded, DIRTY},
    {"annot_highlight_quad_point", 4, annot_highlight_quad_point_guarded, DIRTY},
    {"annotations_to_json", 2, annotations_to_json_guarded, DIRTY},
    /* phase 8 — element / font / search JSON accessors */
    {"element_get_type", 2, element_get_type_guarded, 0},
    {"element_get_text", 2, element_get_text_guarded, 0},
    {"element_get_rect", 2, element_get_rect_guarded, 0},
    {"element_get_page_rect", 2, element_get_page_rect_guarded, 0},
    {"element_get_provenance", 2, element_get_provenance_guarded, 0},
    {"elements_to_json", 1, elements_to_json_guarded, DIRTY},
    {"font_get_size", 3, font_get_size_guarded, DIRTY},
    {"fonts_to_json", 2, fonts_to_json_guarded, DIRTY},
    {"search_results_to_json", 3, search_results_to_json_guarded, DIRTY},
    /* phase 8 — crypto / FIPS */
    {"crypto_active_provider", 0, crypto_active_provider_guarded, 0},
    {"crypto_cbom", 0, crypto_cbom_guarded, 0},
    {"crypto_inventory", 0, crypto_inventory_guarded, 0},
    {"crypto_policy", 0, crypto_policy_guarded, 0},
    {"crypto_fips_available", 0, crypto_fips_available_guarded, 0},
    {"crypto_use_fips", 0, crypto_use_fips_guarded, 0},
    {"crypto_set_policy", 1, crypto_set_policy_guarded, 0},
    /* phase 8 — models / config */
    {"model_manifest", 0, model_manifest_guarded, 0},
    {"prefetch_available", 0, prefetch_available_guarded, 0},
    {"prefetch_models", 1, prefetch_models_guarded, DIRTY_IO},
    {"set_max_ops_per_stream", 1, set_max_ops_per_stream_guarded, 0},
    {"set_preserve_unmapped_glyphs", 1, set_preserve_unmapped_glyphs_guarded, 0},
    /* phase 8 — PDF/A conversion */
    {"doc_convert_to_pdf_a", 2, doc_convert_to_pdf_a_guarded, DIRTY},
};

ERL_NIF_INIT(Elixir.PdfOxide.Native, funcs, load, NULL, NULL, NULL)
