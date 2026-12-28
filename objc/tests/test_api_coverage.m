// One check per public method — mirrors the api_coverage convention used by
// every pdf_oxide binding. Plain clang-built executable (no XCTest harness):
// returns non-zero on any failure. Self-contained: builds its own PDF.
#import "POXPdfOxide.h"
#import <Foundation/Foundation.h>
#include <execinfo.h>
#include <math.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Print a symbolicated backtrace if a coverage call crashes, so CI shows which
// API faulted instead of a bare exit 139. `g_phase` is updated as the test
// advances, giving a human-readable marker even when symbols are inlined.
static const char* g_phase = "startup";
static void crash_handler(int sig) {
    fprintf(stderr, "\n*** caught signal %d during phase: %s ***\n", sig, g_phase);
    void* frames[64];
    int n = backtrace(frames, 64);
    backtrace_symbols_fd(frames, n, STDERR_FILENO);
    _exit(139);
}

// The shared document's worker counters, for the bounded-width check.
@interface POXSharedDocument (POXTesting)
- (NSInteger)POX_peakWorkers;
- (NSInteger)POX_submittedCalls;
@end

static int g_failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

static NSData* samplePdf(void) {
    NSError* err = nil;
    POXPdf* p = [POXPdf
        fromMarkdown:@"# Coverage Doc\n\nAlpha bravo charlie. Some **bold** text.\n"
               error:&err];
    return [p toBytesWithError:&err];
}

// YES when `block` raises NSInternalInconsistencyException.
static BOOL raisesInconsistency(void (^block)(void)) {
    @try {
        block();
    } @catch (NSException* ex) {
        return [ex.name isEqualToString:NSInternalInconsistencyException];
    }
    return NO;
}

// A one-page PDF whose only signature field holds `contentsHex` as /Contents.
static NSData* syntheticSignedPdf(NSString* contentsHex) {
    NSArray<NSString*>* objects = @[
        @"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] /SigFlags 3 >> >>",
        @"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        @"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R] >>",
        (@"<< /Type /Annot /Subtype /Widget /FT /Sig /T (Sig1) /Rect [0 0 0 0] "
         @"/P 3 0 R /V 5 0 R >>"),
        [NSString stringWithFormat:@"<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter "
                                   @"/adbe.pkcs7.detached /ByteRange [0 10 20 10] "
                                   @"/Contents <%@> >>",
                                   contentsHex],
    ];
    NSMutableString* out = [NSMutableString stringWithString:@"%PDF-1.7\n"];
    NSMutableArray<NSNumber*>* offsets = [NSMutableArray array];
    for (NSUInteger i = 0; i < objects.count; ++i) {
        [offsets addObject:@(out.length)];
        [out appendFormat:@"%lu 0 obj\n%@\nendobj\n", (unsigned long)(i + 1),
                          objects[i]];
    }
    NSUInteger xref = out.length;
    [out appendFormat:@"xref\n0 %lu\n0000000000 65535 f \n",
                      (unsigned long)(objects.count + 1)];
    for (NSNumber* o in offsets)
        [out appendFormat:@"%010lu 00000 n \n", (unsigned long)o.unsignedLongValue];
    [out
        appendFormat:@"trailer\n<< /Size %lu /Root 1 0 R >>\nstartxref\n%lu\n%%%%EOF\n",
                     (unsigned long)(objects.count + 1), (unsigned long)xref];
    return [out dataUsingEncoding:NSASCIIStringEncoding];
}

int main(void) {
    @autoreleasepool {
        signal(SIGSEGV, crash_handler);
        signal(SIGABRT, crash_handler);
        signal(SIGBUS, crash_handler);
        NSError* err = nil;

        // ── Pdf builder ──────────────────────────────────────────────────────
        g_phase = "Pdf builder";
        CHECK([[[POXPdf fromMarkdown:@"# md\n\nbody\n"
                               error:&err] toBytesWithError:&err] length] > 100);
        CHECK([[[POXPdf fromHtml:@"<h1>h</h1><p>b</p>"
                           error:&err] toBytesWithError:&err] length] > 100);
        CHECK([[[POXPdf fromText:@"plain text body"
                           error:&err] toBytesWithError:&err] length] > 100);
        {
            NSString* path = [NSTemporaryDirectory()
                stringByAppendingPathComponent:@"pdfoxide_objc.pdf"];
            POXPdf* p = [POXPdf fromMarkdown:@"# f\n\nx\n" error:&err];
            CHECK([p saveToPath:path error:&err]); // save
            CHECK([[NSFileManager defaultManager] fileExistsAtPath:path]);
            [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
        }

        // ── strings with a NUL inside ────────────────────────────────────────
        // The core reads a string up to its first NUL: one with a NUL inside is
        // refused with the invalid-argument code, not cut there.
        g_phase = "strings with a NUL inside";
        {
            NSString* cut = [NSString stringWithFormat:@"cut%Chere", (unichar)0];
            err = nil;
            CHECK([POXPdf fromText:cut error:&err] == nil && err.code == 1);
            NSData* bytes = [[POXPdf fromText:@"text" error:nil] toBytesWithError:nil];
            POXDocumentEditor* editor = [POXDocumentEditor openFromBytes:bytes
                                                                   error:nil];
            err = nil;
            CHECK([editor saveEncryptedToBytesWithUserPassword:cut
                                                 ownerPassword:@"owner"
                                                         error:&err] == nil &&
                  err.code == 1);
            err = nil;
            CHECK([editor saveEncryptedToBytesWithUserPassword:@"user"
                                                 ownerPassword:cut
                                                         error:&err] == nil &&
                  err.code == 1);
            NSString* path = [NSTemporaryDirectory()
                stringByAppendingPathComponent:@"pdfoxide_objc_nul.pdf"];
            NSString* longer =
                [NSString stringWithFormat:@"%@%C.txt", path, (unichar)0];
            err = nil;
            CHECK(![[POXPdf fromText:@"text" error:nil] saveToPath:longer error:&err] &&
                  err.code == 1);
            CHECK(![[NSFileManager defaultManager] fileExistsAtPath:path]);
            NSMutableData* withNul = [bytes mutableCopy];
            [withNul appendBytes:"\n%\0\n" length:4];
            CHECK([POXDocument openFromBytes:withNul error:&err] != nil);
        }

        // ── Document open paths ──────────────────────────────────────────────
        g_phase = "Document open paths";
        POXDocument* doc = [POXDocument openFromBytes:samplePdf()
                                                error:&err]; // openFromBytes
        CHECK(doc != nil);
        CHECK([doc pageCountError:&err] >= 1); // pageCount
        {
            NSString* path = [NSTemporaryDirectory()
                stringByAppendingPathComponent:@"pdfoxide_objc_open.pdf"];
            [[POXPdf fromMarkdown:@"# f\n\nx\n" error:&err] saveToPath:path error:&err];
            POXDocument* d2 = [POXDocument openPath:path error:&err]; // openPath
            CHECK([d2 pageCountError:&err] >= 1);
            [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
        }

        // ── A failure names its operation and carries the core's reason ──────
        g_phase = "Failure reason";
        {
            NSError* failure = nil;
            NSData* notPdf =
                [@"not a pdf at all" dataUsingEncoding:NSASCIIStringEncoding];
            CHECK([POXDocument openFromBytes:notPdf error:&failure] == nil);
            CHECK([failure.domain isEqualToString:POXErrorDomain]);
            CHECK([failure.userInfo[POXErrorOperationKey]
                isEqualToString:@"openFromBytes"]);
            CHECK([failure.userInfo[NSLocalizedFailureReasonErrorKey] length] > 0);
        }

        // ── Document inspection + extraction ─────────────────────────────────
        g_phase = "Document inspection + extraction";
        POXVersion ver = [doc version]; // version
        CHECK(ver.major >= 1);
        CHECK([doc isEncrypted] == NO); // isEncrypted
        (void)[doc hasStructureTree];   // hasStructureTree
        CHECK([[doc extractText:0 error:&err] containsString:@"Alpha"]); // extractText
        CHECK([[doc toPlainText:0 error:&err] length] > 0);              // toPlainText
        CHECK([[doc toMarkdown:0 error:&err] length] > 0);               // toMarkdown
        CHECK([[doc toHtml:0 error:&err] containsString:@"<"]);          // toHtml
        CHECK([[doc toMarkdownAllWithError:&err] length] > 0);      // toMarkdownAll
        CHECK([[doc toHtmlAllWithError:&err] containsString:@"<"]); // toHtmlAll
        CHECK([[doc toPlainTextAllWithError:&err] length] > 0);     // toPlainTextAll
        CHECK([[doc extractStructuredJson:0
                                    error:&err] length] > 0); // extractStructuredJson

        // ── Phase-1 element extraction ───────────────────────────────────────
        g_phase = "Phase-1 element extraction";
        {
            NSArray<POXWord*>* words = [doc extractWords:0 error:&err]; // extractWords
            CHECK(words != nil && words.count > 0);
            if (words.count > 0) {
                POXWord* w0 = words[0];
                CHECK(w0.text.length > 0);
                CHECK(w0.bbox.width >= 0 && w0.bbox.height >= 0);
                CHECK(w0.bold == YES || w0.bold == NO);
                CHECK(w0.sequence >= 0); // content-stream emission order
                CHECK(w0.rotationDegrees == 0.0f || w0.rotationDegrees == 90.0f ||
                      w0.rotationDegrees == 180.0f ||
                      w0.rotationDegrees ==
                          -90.0f); // quadrant-snapped glyph-run rotation
            }
            NSArray<POXChar*>* chars = [doc extractChars:0 error:&err]; // extractChars
            CHECK(chars != nil && chars.count > 0);
            CHECK(chars[0].synthetic == NO || chars[0].synthetic == YES); // synthetic
            NSArray<POXTextLine*>* lines =
                [doc extractTextLines:0 error:&err]; // extractTextLines
            CHECK(lines != nil && lines.count > 0);
            NSError* te = nil;
            NSArray<POXTable*>* tables =
                [doc extractTables:0 error:&te]; // extractTables (may be empty)
            CHECK(tables != nil && te == nil);
        }

        // ── Phase-2 extraction ───────────────────────────────────────────────
        g_phase = "Phase-2 extraction";
        {
            NSError* fe = nil;
            NSArray<POXFont*>* fonts =
                [doc embeddedFonts:0 error:&fe]; // embeddedFonts (may be empty)
            CHECK(fonts != nil && fe == nil);
            NSError* ie = nil;
            NSArray<POXImage*>* images =
                [doc embeddedImages:0 error:&ie]; // embeddedImages (may be empty)
            CHECK(images != nil && ie == nil);
            {
                // embeddedImages report bbox, rotation and matrix — on a
                // project-generated fixture whose page draws one image.
                NSError* pe2 = nil;
                POXDocument* imgDoc = [POXDocument
                    openPath:@"../tests/fixtures/ocr/auto_image_text_en.pdf"
                       error:&pe2];
                CHECK(imgDoc != nil && pe2 == nil);
                NSArray<POXImage*>* placed = [imgDoc embeddedImages:0 error:&pe2];
                CHECK(placed.count > 0 && pe2 == nil);
                for (POXImage* img in placed) {
                    if (img.bbox != nil) {
                        CHECK(strcmp(img.bbox.objCType, @encode(POXBbox)) == 0);
                        POXBbox b = {0, 0, 0, 0};
                        [img.bbox getValue:&b];
                        (void)b;
                    }
                    NSInteger rotation = img.rotation; // rotation (integer degrees)
                    (void)rotation;
                    CHECK(img.matrix.count == 6);
                    for (NSNumber* v in img.matrix)
                        CHECK([v isKindOfClass:[NSNumber class]]);
                }
            }
            {
                // pageImageHandles list the painted images without decoding
                // them, on the shared image-placement fixture.
                NSError* he = nil;
                POXDocument* placedDoc =
                    [POXDocument openPath:@"../tests/fixtures/image_placements.pdf"
                                    error:&he];
                CHECK(placedDoc != nil && he == nil);
                NSArray<POXImageHandle*>* handles = [placedDoc pageImageHandles:0
                                                                          error:&he];
                CHECK(handles.count == 3 && he == nil);
                POXImageHandle* first = handles.firstObject;
                CHECK(first.width == 16 && first.height == 16 &&
                      first.bitsPerComponent == 8);
                CHECK([first.colorspace isEqualToString:@"DeviceGray"]);
                CHECK(first.bbox.x == 50 && first.bbox.y == 60 &&
                      first.bbox.width == 200 && first.bbox.height == 100);
                CHECK(first.matrix.count == 6 && [first.matrix[0] floatValue] == 200);
                CHECK(handles[1].rotation == 90 && !first.isInline &&
                      handles[2].isInline);
                CHECK([placedDoc pageImageHandles:9 error:&he] == nil && he != nil);
            }
            NSError* ane = nil;
            NSArray<POXAnnotation*>* annots =
                [doc pageAnnotations:0 error:&ane]; // pageAnnotations (may be empty)
            CHECK(annots != nil && ane == nil);
            NSError* pe = nil;
            NSArray<POXPath*>* paths =
                [doc extractPaths:0 error:&pe]; // extractPaths (may be empty)
            CHECK(paths != nil && pe == nil);
            for (POXPath* p in paths) {
                // renderedBbox: stroke-inflated extents contain the geometric bbox
                CHECK(p.renderedBbox.width >= p.bbox.width);
                CHECK(p.renderedBbox.height >= p.bbox.height);
            }

            NSArray<POXSearchResult*>* hits = [doc search:0
                                                     term:@"Alpha"
                                            caseSensitive:NO
                                                    error:&err]; // search
            CHECK(hits != nil && hits.count > 0);
            if (hits.count > 0) {
                CHECK([hits[0].text containsString:@"Alpha"]);
                CHECK(hits[0].page >= 0);
            }
            NSArray<POXSearchResult*>* allHits = [doc searchAll:@"Alpha"
                                                  caseSensitive:NO
                                                          error:&err]; // searchAll
            CHECK(allHits != nil && allHits.count > 0);
            if (allHits.count > 0) {
                CHECK([allHits[0].text containsString:@"Alpha"]);
                CHECK(allHits[0].page >= 0);
                // One box per run the match touches, inside the union box.
                CHECK(allHits[0].spanBoxes.count > 0);
                for (NSValue* v in allHits[0].spanBoxes) {
                    POXBbox sb;
                    [v getValue:&sb];
                    CHECK(sb.width > 0);
                    CHECK(sb.x >= allHits[0].bbox.x - 0.01f);
                }
                CHECK(allHits[0].bboxFromGlyphs == YES ||
                      allHits[0].bboxFromGlyphs == NO);
            }

            NSError* pse = nil;
            CHECK([doc prepareSearch:&pse]); // prepareSearch
            NSArray<POXSearchResult*>* preparedHits = [doc searchAll:@"Alpha"
                                                       caseSensitive:NO
                                                               error:&err];
            CHECK(preparedHits != nil && preparedHits.count > 0);

            NSError* cse = nil;
            CHECK([doc clearSearchIndex:&cse]); // clearSearchIndex
            NSArray<POXSearchResult*>* clearedHits = [doc searchAll:@"Alpha"
                                                      caseSensitive:NO
                                                              error:&err];
            CHECK(clearedHits != nil && clearedHits.count > 0);
        }

        // ── authenticate (wrong password on unencrypted doc returns a bool) ──
        g_phase = "authenticate (wrong password on unencrypted doc returns a bool)";
        {
            NSError* ae = nil;
            BOOL authed = [doc authenticate:@"any-password" error:&ae]; // authenticate
            CHECK(authed == YES || authed == NO);
        }

        // ── Page model ───────────────────────────────────────────────────────
        g_phase = "Page model";
        {
            POXPage* page = [doc pageAtIndex:0];               // pageAtIndex
            CHECK([[page text:&err] containsString:@"Alpha"]); // Page text
            CHECK([[page markdown:&err] length] > 0);          // Page markdown
            CHECK([[page html:&err] length] > 0);              // Page html
            CHECK([[page plainText:&err] length] > 0);         // Page plainText
        }

        // ── Phase-3 page rendering ───────────────────────────────────────────
        g_phase = "Phase-3 page rendering";
        {
            NSError* re = nil;
            POXRenderedImage* img = [doc renderPage:0
                                             format:0
                                              error:&re]; // renderPage (PNG)
            CHECK(img != nil && re == nil);
            if (img != nil) {
                CHECK(img.width > 0);       // RenderedImage width
                CHECK(img.height > 0);      // RenderedImage height
                CHECK(img.data.length > 0); // RenderedImage data
                NSString* path = [NSTemporaryDirectory()
                    stringByAppendingPathComponent:@"pdfoxide_objc_render.png"];
                CHECK([img saveToPath:path error:&re]); // RenderedImage saveToPath
                CHECK([[NSFileManager defaultManager] fileExistsAtPath:path]);
                [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
                [img close];
            }
            NSError* ze = nil;
            POXRenderedImage* zoomed = [doc renderPageZoom:0
                                                      zoom:2.0f
                                                    format:0
                                                     error:&ze]; // renderPageZoom
            CHECK(zoomed != nil && ze == nil);
            NSError* the = nil;
            POXRenderedImage* thumb =
                [doc renderPageThumbnail:0
                                    size:64
                                  format:0
                                   error:&the]; // renderPageThumbnail
            CHECK(thumb != nil && the == nil);
        }

        // ── DocumentEditor ───────────────────────────────────────────────────
        g_phase = "DocumentEditor";
        {
            NSError* ee = nil;
            POXDocumentEditor* ed =
                [POXDocumentEditor openFromBytes:samplePdf()
                                           error:&ee]; // openFromBytes
            CHECK(ed != nil && ee == nil);
            CHECK([ed pageCountError:&ee] >= 1); // pageCount
            POXVersion ev = [ed version];        // version
            CHECK(ev.major >= 1);
            BOOL mod = [ed isModified]; // isModified (bool)
            CHECK(mod == YES || mod == NO);
            CHECK([ed rotateAllPages:90 error:&ee]); // rotateAllPages
            CHECK([ed pageRotation:0 error:&ee] == 90 ||
                  [ed pageRotation:0 error:&ee] >= 0);            // getPageRotation
            CHECK([ed setProducer:@"x" error:&ee]);               // setProducer
            CHECK([[ed producerError:&ee] isEqualToString:@"x"]); // getProducer
            NSData* edBytes = [ed saveToBytesWithError:&ee];      // saveToBytes
            CHECK(edBytes != nil && edBytes.length > 0);
            [ed close]; // close
            [ed close]; // idempotent
            // A scalar getter on a closed editor raises instead of answering NO.
            CHECK(raisesInconsistency(^{
              (void)[ed isModified];
            }));
            NSError* closedErr = nil;
            CHECK([ed producerError:&closedErr] == nil && closedErr != nil);
        }

        // ── PDF creation builder API ─────────────────────────────────────────
        g_phase = "page done after its builder closed";
        {
            // A page whose builder is gone cannot be committed: done reports the
            // failure, frees the page, and the page is closed afterwards.
            NSError* be = nil;
            POXDocumentBuilder* db = [POXDocumentBuilder createWithError:&be];
            POXPageBuilder* pg = [db pageWithWidth:200 height:200 error:&be];
            CHECK(pg != nil);
            [db close];
            be = nil;
            CHECK(![pg done:&be] && be != nil);
            NSError* after = nil;
            CHECK(![pg paragraph:@"late" error:&after] && after != nil);
            CHECK(raisesInconsistency(^{
              (void)[pg streamingTablePendingRowCount];
            }));
            NSError* built = nil;
            CHECK([db buildWithError:&built] == nil && built != nil && built.code != 0);
        }

        g_phase = "PDF creation builder API";
        {
            NSError* be = nil;
            POXDocumentBuilder* db = [POXDocumentBuilder createWithError:&be]; // create
            CHECK(db != nil && be == nil);
            CHECK([db setTitle:@"Builder Doc" error:&be]); // setTitle
            POXPageBuilder* pg = [db pageWithWidth:595
                                            height:842
                                             error:&be]; // page(595,842)
            CHECK(pg != nil && be == nil);
            CHECK([pg font:@"Helvetica" size:12 error:&be]); // font
            CHECK([pg heading:1 text:@"Title" error:&be]);   // heading
            CHECK([pg paragraph:@"Hello world from the builder."
                          error:&be]);               // paragraph
            CHECK([pg done:&be]);                    // done (consumes page)
            [pg close];                              // idempotent no-op
            NSData* built = [db buildWithError:&be]; // build
            CHECK(built != nil && built.length > 0);
            if (built != nil && built.length > 0) {
                NSError* oe = nil;
                POXDocument* rd = [POXDocument openFromBytes:built error:&oe];
                CHECK(rd != nil && oe == nil);
                CHECK([rd pageCountError:&oe] >= 1);
                NSString* txt = [rd extractText:0 error:&oe];
                CHECK([txt containsString:@"Hello"] || [txt containsString:@"Title"]);
                [rd close];
            }
            [db close]; // close
            [db close]; // idempotent
        }

        g_phase = "named destination";
        {
            // A named link needs its destination registered; the build fails
            // without it and writes the /Dests name tree with it.
            for (int registered = 0; registered < 2; ++registered) {
                NSError* be = nil;
                POXDocumentBuilder* db = [POXDocumentBuilder createWithError:&be];
                POXPageBuilder* pg = [db a4PageWithError:&be];
                CHECK([pg font:@"Helvetica" size:12 error:&be]);
                CHECK([pg at:72 y:720 error:&be]);
                CHECK([pg text:@"Go to the start" error:&be]);
                CHECK([pg linkNamed:@"start" error:&be]);
                CHECK([pg done:&be]);
                if (registered)
                    CHECK([db namedDestination:@"start"
                                          page:0
                                         error:&be]); // namedDestination
                NSError* buildErr = nil;
                NSData* built = [db buildWithError:&buildErr];
                if (registered) {
                    CHECK(built != nil && buildErr == nil);
                    NSString* raw =
                        [[NSString alloc] initWithData:built
                                              encoding:NSISOLatin1StringEncoding];
                    CHECK([raw containsString:@"/Dests"]);
                } else {
                    CHECK(built == nil && buildErr != nil);
                }
                [db close];
            }
        }

        // ── Phase-6: conformance validation (fully testable on the sample) ───
        g_phase = "Phase-6: conformance validation (fully testable on the sample)";
        {
            NSError* ve = nil;
            POXPdfAResults* a = [doc validatePdfA:0 error:&ve]; // validatePdfA
            CHECK(a != nil && ve == nil);
            if (a != nil) {
                NSError* ce = nil;
                BOOL compliant = [a isCompliantError:&ce]; // PdfA isCompliant (bool)
                CHECK(compliant == YES || compliant == NO);
                CHECK([a errorCount] >= 0);            // PdfA errorCount
                CHECK([a warningCount] >= 0);          // PdfA warningCount
                NSArray<NSString*>* errs = [a errors]; // PdfA errors
                CHECK(errs != nil);
                CHECK((int32_t)errs.count == [a errorCount]);
                [a close]; // PdfA close
                [a close]; // idempotent
            }

            NSError* ue = nil;
            POXUaResults* ua = [doc validatePdfUa:1 error:&ue]; // validatePdfUa
            CHECK(ua != nil && ue == nil);
            if (ua != nil) {
                NSError* ace = nil;
                BOOL acc = [ua isAccessibleError:&ace]; // Ua isAccessible (bool)
                CHECK(acc == YES || acc == NO);
                CHECK([ua errorCount] >= 0);                // Ua errorCount
                CHECK([ua warningCount] >= 0);              // Ua warningCount
                NSArray<NSString*>* uerrs = [ua errors];    // Ua errors
                NSArray<NSString*>* uwarns = [ua warnings]; // Ua warnings
                CHECK(uerrs != nil && uwarns != nil);
                POXUaStats st = {0, 0, 0, 0, 0, 0};
                NSError* se = nil;
                BOOL gotStats = [ua stats:&st error:&se]; // Ua stats
                CHECK(gotStats == YES || gotStats == NO);
                if (gotStats) {
                    CHECK(st.pages >= 0);
                    CHECK(st.structElements >= 0);
                }
                [ua close]; // Ua close
                [ua close]; // idempotent
            }

            NSError* xe = nil;
            POXPdfXResults* x = [doc validatePdfX:0 error:&xe]; // validatePdfX
            CHECK(x != nil && xe == nil);
            if (x != nil) {
                NSError* xce = nil;
                BOOL xc = [x isCompliantError:&xce]; // PdfX isCompliant (bool)
                CHECK(xc == YES || xc == NO);
                CHECK([x errorCount] >= 0);             // PdfX errorCount
                NSArray<NSString*>* xerrs = [x errors]; // PdfX errors
                CHECK(xerrs != nil);
                // PdfX warnings and the rules it did not check
                CHECK([x warnings] != nil);
                CHECK([x uncheckedRules].count > 0);

                [x close]; // PdfX close
                [x close]; // idempotent
            }
        }

        // ── Phase-6: log level round-trip ────────────────────────────────────
        g_phase = "Phase-6: log level round-trip";
        {
            [POXSigning setLogLevel:3];        // setLogLevel
            CHECK([POXSigning logLevel] == 3); // logLevel round-trip
            [POXSigning setLogLevel:1];
            CHECK([POXSigning logLevel] == 1);
        }

        // ── Phase-6: signing / PKI / timestamp / TSA / DSS exercise ──────────
        g_phase = "Phase-6: signing / PKI / timestamp / TSA / DSS exercise";
        // No real PKCS#12 cert or network is required: every wrapper is invoked
        // with minimal/empty inputs and must either return a value or surface the
        // POXErrorDomain error type. The goal is symbol coverage, not success.
        {
            NSData* empty = [NSData data];

            // Certificate loaders (expected to fail on empty/bogus input).
            NSError* ce1 = nil;
            POXCertificate* cert = [POXCertificate loadFromBytes:empty
                                                        password:@""
                                                           error:&ce1]; // loadFromBytes
            CHECK(cert == nil ? (ce1 != nil) : YES);
            NSError* ce2 = nil;
            POXCertificate* certPem =
                [POXCertificate loadFromPemCert:@"not-a-pem"
                                         keyPem:@"not-a-key"
                                          error:&ce2]; // loadFromPemCert
            CHECK(certPem == nil ? (ce2 != nil) : YES);
            // Accessors only when a handle exists (otherwise still "exercised"
            // via the loader call above).
            if (cert != nil) {
                NSError* ae = nil;
                (void)[cert subjectError:&ae]; // subject
                (void)[cert issuerError:&ae];  // issuer
                (void)[cert serialError:&ae];  // serial
                int64_t nb = 0, na = 0;
                (void)[cert validityNotBefore:&nb notAfter:&na error:&ae]; // validity
                (void)[cert isValidError:&ae];                             // isValid
                [cert close];                                              // close
            }

            // Top-level signing — fail gracefully without a real cert.
            // The bogus loaders above always yield nil certs, so these calls
            // deliberately pass a nil `certificate:` (a `nonnull` param) to
            // verify the wrapper fails gracefully rather than crashing
            // (`[nil POX_handle]` → 0 → the core returns an error). That is an
            // intentional nonnull-contract violation, so exclude the block from
            // the static analyzer (`scan-build --status-bugs`) while keeping it
            // in the real build + test run.
#ifndef __clang_analyzer__
            NSError* se1 = nil;
            NSData* signed1 = [POXSigning signBytes:samplePdf()
                                        certificate:(cert ?: certPem)reason:@"test"
                                           location:@"here"
                                              error:&se1]; // signBytes
            CHECK(signed1 == nil ? (se1 != nil) : signed1.length > 0);

            NSError* se2 = nil;
            NSData* signed2 = [POXSigning signBytesPades:samplePdf()
                                             certificate:(cert ?: certPem)level:0
                                                  tsaUrl:nil
                                                  reason:@"r"
                                                location:@"l"
                                                   certs:@[]
                                                    crls:@[]
                                                   ocsps:@[]
                                                   error:&se2]; // signBytesPades
            CHECK(signed2 == nil ? (se2 != nil) : signed2.length > 0);

            POXPadesSignOptions* opts = [[POXPadesSignOptions alloc] init];
            opts.certificate = (cert ?: certPem);
            opts.level = 0;
            opts.reason = @"r";
            opts.location = @"l";
            opts.certs = @[ empty ];
            opts.crls = @[];
            opts.ocsps = @[];
            NSError* se3 = nil;
            NSData* signed3 =
                [POXSigning signBytesPadesOpts:samplePdf()
                                       options:opts
                                         error:&se3]; // signBytesPadesOpts
            CHECK(signed3 == nil ? (se3 != nil) : signed3.length > 0);
#endif // __clang_analyzer__

            // Signing into a document's existing, empty signature field by
            // name round-trips; a field the document lacks is an error.
            {
                NSString* here = [@__FILE__ stringByDeletingLastPathComponent];
                NSString* fixtures =
                    [here stringByAppendingPathComponent:@"../../tests/fixtures"];
                NSData* prepared = [NSData
                    dataWithContentsOfFile:[fixtures stringByAppendingPathComponent:
                                                         @"empty_signature_field.pdf"]];
                NSData* p12 = [NSData
                    dataWithContentsOfFile:
                        [fixtures stringByAppendingPathComponent:@"test_signing.p12"]];
                CHECK(prepared != nil && p12 != nil);
                NSError* le = nil;
                POXCertificate* signer = p12 == nil
                                             ? nil
                                             : [POXCertificate loadFromBytes:p12
                                                                    password:@"testpass"
                                                                       error:&le];
                CHECK(signer != nil);
                if (signer != nil && prepared != nil) {
                    NSError* fe = nil;
                    NSData* intoField =
                        [POXSigning signBytesIntoField:prepared
                                           certificate:signer
                                             fieldName:@"Approval"
                                                reason:@"Approved"
                                              location:nil
                                                 error:&fe]; // signBytesIntoField
                    CHECK(intoField != nil);
                    if (intoField != nil) {
                        NSError* oe = nil;
                        POXDocument* signedDoc = [POXDocument openFromBytes:intoField
                                                                      error:&oe];
                        CHECK([signedDoc signatureCountWithError:&oe] == 1);
                    }
                    NSError* me = nil;
                    CHECK([POXSigning signBytesIntoField:prepared
                                             certificate:signer
                                               fieldName:@"Missing"
                                                  reason:nil
                                                location:nil
                                                   error:&me] == nil);
                    CHECK([me.domain isEqualToString:POXErrorDomain]);
                    [signer close];
                }
            }

            // A wrong password is refused with code 1, never a locked document.
            {
                NSString* here = [@__FILE__ stringByDeletingLastPathComponent];
                NSString* locked =
                    [here stringByAppendingPathComponent:
                              @"../../tests/fixtures/password_locked.pdf"];
                NSError* pe = nil;
                CHECK([POXDocument openWithPassword:locked
                                           password:@"wrong"
                                              error:&pe] == nil);
                CHECK(pe.code == 1);
                NSError* oe = nil;
                POXDocument* opened = [POXDocument openWithPassword:locked
                                                           password:@"user-secret"
                                                              error:&oe];
                CHECK(opened != nil);
            }

            // Timestamp parse (bogus DER → error).
            NSError* tse = nil;
            POXTimestamp* ts = [POXTimestamp parse:empty error:&tse]; // parse
            CHECK(ts == nil ? (tse != nil) : YES);
            if (ts != nil) {
                NSError* e = nil;
                (void)[ts tokenError:&e];          // token
                (void)[ts messageImprintError:&e]; // messageImprint
                (void)[ts timeError:&e];           // time
                (void)[ts serialError:&e];         // serial
                (void)[ts tsaNameError:&e];        // tsaName
                (void)[ts policyOidError:&e];      // policyOid
                (void)[ts hashAlgorithmError:&e];  // hashAlgorithm
                (void)[ts verifyError:&e];         // verify
                [ts close];                        // close
            }

            // TSA client — created without a network call; requests will error.
            NSError* tce = nil;
            POXTsaClient* tsa = [POXTsaClient createWithUrl:@"http://tsa.invalid/tsr"
                                                   username:nil
                                                   password:nil
                                                    timeout:1
                                                   hashAlgo:0
                                                   useNonce:YES
                                                    certReq:YES
                                                      error:&tce]; // createWithUrl
            CHECK(tsa == nil ? (tce != nil) : YES);
            if (tsa != nil) {
                NSError* re = nil;
                POXTimestamp* rt = [tsa requestTimestamp:empty
                                                   error:&re]; // requestTimestamp
                CHECK(rt == nil ? (re != nil) : YES);
                NSError* rhe = nil;
                POXTimestamp* rth =
                    [tsa requestTimestampHash:empty
                                     hashAlgo:0
                                        error:&rhe]; // requestTimestampHash
                CHECK(rth == nil ? (rhe != nil) : YES);
                [tsa close]; // close
            }

            // SignatureInfo wrappers are exercised through a signature read from
            // a document if one exists; the sample is unsigned, so this branch
            // simply confirms the accessor surface compiles + links. We invoke
            // the read indirectly by ensuring the types are usable.
            (void)^(POXSignatureInfo* sig, POXDss* dss) {
              NSError* e = nil;
              (void)[sig signerNameError:&e];
              (void)[sig signingReasonError:&e];
              (void)[sig signingLocationError:&e];
              (void)[sig signingTimeError:&e];
              (void)[sig certificateError:&e];
              (void)[sig padesLevelError:&e];
              (void)[sig hasTimestampError:&e];
              (void)[sig timestampError:&e];
              (void)[sig addTimestamp:ts error:&e];
              (void)[sig verifyError:&e];
              (void)[sig verifyDetached:empty error:&e];
              [sig close];
              (void)[dss certCount];
              (void)[dss crlCount];
              (void)[dss ocspCount];
              (void)[dss vriCount];
              (void)[dss certAtIndex:0 error:&e];
              (void)[dss crlAtIndex:0 error:&e];
              (void)[dss ocspAtIndex:0 error:&e];
              [dss close];
            };
        }

        // ── Phase-7: barcodes ────────────────────────────────────────────────
        g_phase = "Phase-7: barcodes";
        {
            NSError* qe = nil;
            POXBarcode* qr = [POXBarcode generateQrCode:@"https://oxide.fyi"
                                        errorCorrection:0
                                                 sizePx:128
                                                  error:&qe]; // generateQrCode
            CHECK(qr != nil && qe == nil);
            if (qr != nil) {
                NSError* e = nil;
                CHECK([[qr dataError:&e] length] > 0); // barcode data
                CHECK([qr formatError:&e] >= 0);       // barcode format
                (void)[qr confidenceError:&e];         // barcode confidence
                NSData* png = [qr imagePngWithSizePx:128 error:&e]; // barcode image png
                CHECK(png != nil && png.length > 0);
                NSString* svg = [qr svgWithSizePx:128 error:&e]; // barcode svg
                CHECK(svg.length > 0);
                [qr close];
                [qr close]; // idempotent
            }
            NSError* be = nil;
            POXBarcode* bc = [POXBarcode generateBarcode:@"123456789012"
                                                  format:0
                                                  sizePx:128
                                                   error:&be]; // generateBarcode
            // Some formats validate input; accept either a handle or an error.
            CHECK(bc == nil ? (be != nil) : YES);
            if (bc != nil) {
                NSError* e = nil;
                (void)[bc dataError:&e];
                (void)[bc formatError:&e];
                [bc close];
            }
        }

        // ── Phase-7: render variants ─────────────────────────────────────────
        g_phase = "Phase-7: render variants";
        {
            NSError* e = nil;
            POXRenderedImage* opt =
                [doc renderPageWithOptions:0
                                       dpi:72
                                    format:0
                                       bgR:1.0f
                                       bgG:1.0f
                                       bgB:1.0f
                                       bgA:1.0f
                     transparentBackground:0
                         renderAnnotations:1
                               jpegQuality:90
                                     error:&e]; // renderPageWithOptions
            CHECK(opt != nil && e == nil);
            if (opt != nil) {
                CHECK(opt.width > 0 && opt.height > 0 && opt.data.length > 0);
                [opt close];
            }
            NSError* exe = nil;
            POXRenderedImage* ex =
                [doc renderPageWithOptionsEx:0
                                         dpi:72
                                      format:0
                                         bgR:1.0f
                                         bgG:1.0f
                                         bgB:1.0f
                                         bgA:1.0f
                       transparentBackground:0
                           renderAnnotations:1
                                 jpegQuality:90
                              excludedLayers:@[ @"DraftLayer" ]
                                       error:&exe]; // renderPageWithOptionsEx
            CHECK(ex != nil && exe == nil);
            if (ex != nil) {
                CHECK(ex.width > 0 && ex.height > 0);
                [ex close];
            }
            NSError* rge = nil;
            POXRenderedImage* region = [doc renderPageRegion:0
                                                       cropX:0
                                                       cropY:0
                                                   cropWidth:100
                                                  cropHeight:100
                                                      format:0
                                                       error:&rge]; // renderPageRegion
            CHECK(region != nil && rge == nil);
            if (region != nil) {
                CHECK(region.width > 0 && region.height > 0);
                [region close];
            }
            NSError* fe = nil;
            POXRenderedImage* fit = [doc renderPageFit:0
                                                     w:200
                                                     h:200
                                                format:0
                                                 error:&fe]; // renderPageFit
            CHECK(fit != nil && fe == nil);
            if (fit != nil) {
                CHECK(fit.width > 0 && fit.height > 0 && fit.width <= 200 &&
                      fit.height <= 200);
                [fit close];
            }
            NSError* re = nil;
            int32_t rw = 0, rh = 0;
            POXRenderedImage* raw = [doc renderPageRaw:0
                                                   dpi:72
                                              outWidth:&rw
                                             outHeight:&rh
                                                 error:&re]; // renderPageRaw
            CHECK(raw != nil && re == nil);
            if (raw != nil) {
                CHECK(rw > 0 && rh > 0 && raw.data.length > 0);
                [raw close];
            }
            NSError* ete = nil;
            int32_t est = [doc estimateRenderTime:0 error:&ete]; // estimateRenderTime
            CHECK(est >= 0 || ete != nil);
        }

        // ── Phase-7: page getters ────────────────────────────────────────────
        g_phase = "Phase-7: page getters";
        {
            NSError* e = nil;
            CHECK([doc pageWidth:0 error:&e] > 0);     // pageWidth
            CHECK([doc pageHeight:0 error:&e] > 0);    // pageHeight
            CHECK([doc pageRotation:0 error:&e] >= 0); // pageRotation
            POXBbox media = [doc mediaBox:0 error:&e]; // mediaBox
            CHECK(e == nil && media.width > 0 && media.height > 0);
            POXBbox others[4] = {[doc cropBox:0 error:&e], [doc artBox:0 error:&e],
                                 [doc bleedBox:0 error:&e], [doc trimBox:0 error:&e]};
            CHECK(e == nil);
            for (int i = 0; i < 4; ++i)
                CHECK(others[i].x == media.x && others[i].y == media.y &&
                      others[i].width == media.width &&
                      others[i].height == media.height);
            NSError* be = nil;
            (void)[doc mediaBox:99 error:&be];
            CHECK(be != nil);
            NSError* ele = nil;
            POXElementList* els = [doc pageElements:0 error:&ele]; // pageElements
            CHECK(els != nil && ele == nil);
            if (els != nil) {
                int32_t n = [els count]; // element count
                CHECK(n >= 0);
                if (n > 0) {
                    NSError* ie = nil;
                    (void)[els typeAtIndex:0 error:&ie];       // element type
                    (void)[els textAtIndex:0 error:&ie];       // element text
                    POXBbox r = [els rectAtIndex:0 error:&ie]; // element rect
                    CHECK(r.width >= 0 && r.height >= 0);
                    POXBbox pr = [els pageRectAtIndex:0 error:&ie]; // element page rect
                    // The sample is upright, so the two rects are identical.
                    CHECK(pr.x == r.x && pr.y == r.y && pr.width == r.width &&
                          pr.height == r.height);
                }
                NSError* je = nil;
                NSString* json = [els toJsonWithError:&je]; // elements to json
                CHECK(json == nil ? (je != nil) : json.length > 0);
                [els close];
                [els close]; // idempotent
            }
        }

        // ── Phase-7: redaction (on an editor) ────────────────────────────────
        g_phase = "Phase-7: redaction (on an editor)";
        {
            NSError* ee = nil;
            POXDocumentEditor* red = [POXDocumentEditor openFromBytes:samplePdf()
                                                                error:&ee];
            CHECK(red != nil && ee == nil);
            if (red != nil) {
                NSError* e = nil;
                CHECK([red redactionAddPage:0
                                         x1:50
                                         y1:50
                                         x2:150
                                         y2:80
                                          r:0
                                          g:0
                                          b:0
                                      error:&e]);            // redactionAdd
                CHECK([red redactionCount:0 error:&e] >= 1); // redactionCount
                int32_t glyphs = [red redactionApplyScrubMetadata:NO
                                                                r:0
                                                                g:0
                                                                b:0
                                                            error:&e]; // redactionApply
                CHECK(glyphs >= 0 || e != nil);
                NSError* se = nil;
                int32_t scrubbed =
                    [red redactionScrubMetadataWithError:&se]; // redactionScrubMetadata
                CHECK(scrubbed >= 0 || se != nil);
                // addBarcode on the editor (Phase-7 barcode placement).
                NSError* qe = nil;
                POXBarcode* qr = [POXBarcode generateQrCode:@"x"
                                            errorCorrection:0
                                                     sizePx:64
                                                      error:&qe];
                if (qr != nil) {
                    NSError* abe = nil;
                    BOOL added = [red addBarcode:qr
                                            page:0
                                               x:10
                                               y:10
                                           width:40
                                          height:40
                                           error:&abe]; // addBarcodeToPage
                    CHECK(added == YES || abe != nil);
                    [qr close];
                }
                [red close];
            }
        }

        // ── Phase-7: from_image_bytes / from_html_css / merge ────────────────
        g_phase = "Phase-7: from_image_bytes / from_html_css / merge";
        {
            // from_image_bytes on bogus data must raise the binding error.
            NSError* ibe = nil;
            POXPdf* badImg = [POXPdf fromImageBytes:[NSData data]
                                              error:&ibe]; // fromImageBytes
            CHECK(badImg == nil ? (ibe != nil) : YES);

            // from_html_css is testable on the sample input.
            NSError* he = nil;
            POXPdf* htmlPdf = [POXPdf fromHtml:@"<h1>HC</h1><p>body</p>"
                                           css:@"h1{color:#000}"
                                     fontBytes:nil
                                         error:&he]; // fromHtmlCss
            CHECK(htmlPdf == nil ? (he != nil)
                                 : [[htmlPdf toBytesWithError:&he] length] > 0);

            NSError* hfe = nil;
            POXPdf* htmlFonts = [POXPdf fromHtml:@"<p>cascade</p>"
                                             css:@""
                                        families:@[]
                                           fonts:@[]
                                           error:&hfe]; // fromHtmlCssWithFonts
            CHECK(htmlFonts == nil ? (hfe != nil)
                                   : [[htmlFonts toBytesWithError:&hfe] length] > 0);

            // merge: write two temp PDFs, merge them.
            NSString* p1 = [NSTemporaryDirectory()
                stringByAppendingPathComponent:@"pdfoxide_objc_m1.pdf"];
            NSString* p2 = [NSTemporaryDirectory()
                stringByAppendingPathComponent:@"pdfoxide_objc_m2.pdf"];
            [[POXPdf fromMarkdown:@"# one\n\nx\n" error:&err] saveToPath:p1 error:&err];
            [[POXPdf fromMarkdown:@"# two\n\ny\n" error:&err] saveToPath:p2 error:&err];
            NSError* me = nil;
            NSData* merged = [POXTools merge:@[ p1, p2 ] error:&me]; // merge
            CHECK(merged == nil ? (me != nil) : merged.length > 0);
            if (merged != nil && merged.length > 0) {
                NSError* oe = nil;
                POXDocument* md = [POXDocument openFromBytes:merged error:&oe];
                CHECK(md != nil && [md pageCountError:&oe] >= 2);
                [md close];
            }
            [[NSFileManager defaultManager] removeItemAtPath:p1 error:nil];
            [[NSFileManager defaultManager] removeItemAtPath:p2 error:nil];

            // from_image: bogus path must raise.
            NSError* fie = nil;
            POXPdf* badPath = [POXPdf fromImage:@"/nonexistent/none.png"
                                          error:&fie]; // fromImage
            CHECK(badPath == nil && fie != nil);
        }

        // ── Phase-7: OCR (needs model files) — invoke + assert raises/returns ─
        g_phase = "Phase-7: OCR (needs model files) — invoke + assert raises/returns";
        {
            // Engine create with bogus model paths: must raise the binding error.
            NSError* oce = nil;
            POXOcrEngine* engine =
                [POXOcrEngine createWithDetModelPath:@"/nonexistent/det"
                                        recModelPath:@"/nonexistent/rec"
                                            dictPath:@"/nonexistent/dict"
                                               error:&oce]; // ocrEngineCreate
            CHECK(engine == nil ? (oce != nil) : YES);
            if (engine != nil) {
                [engine close];
                [engine close]; // idempotent
            }
            // needs-OCR / extract with a nil engine fall back to native text.
            NSError* ne = nil;
            BOOL needs = [doc pageNeedsOcr:0 error:&ne]; // pageNeedsOcr
            CHECK(needs == YES || needs == NO || ne != nil);
            NSError* oe = nil;
            NSString* ocrText = [doc ocrExtractText:0
                                             engine:nil
                                              error:&oe]; // ocrExtractText
            CHECK(ocrText != nil ? (ocrText.length >= 0) : (oe != nil));
        }

        // ── Final phase: in-rect extractors ─────────────────────────────────
        g_phase = "Final phase: in-rect extractors";
        {
            NSError* re = nil;
            NSString* rt = [doc extractTextInRect:0
                                                x:0
                                                y:0
                                            width:1000
                                           height:1000
                                            error:&re]; // extractTextInRect
            CHECK(rt != nil ? (rt.length >= 0) : (re != nil));
            re = nil;
            NSArray<POXWord*>* rw = [doc extractWordsInRect:0
                                                          x:0
                                                          y:0
                                                      width:1000
                                                     height:1000
                                                      error:&re]; // extractWordsInRect
            CHECK(rw != nil ? (rw.count >= 0) : (re != nil));
            re = nil;
            NSArray<POXTextLine*>* rl =
                [doc extractLinesInRect:0
                                      x:0
                                      y:0
                                  width:1000
                                 height:1000
                                  error:&re]; // extractLinesInRect
            CHECK(rl != nil ? (rl.count >= 0) : (re != nil));
            re = nil;
            NSArray<POXTable*>* rtb =
                [doc extractTablesInRect:0
                                       x:0
                                       y:0
                                   width:1000
                                  height:1000
                                   error:&re]; // extractTablesInRect
            CHECK(rtb != nil ? (rtb.count >= 0) : (re != nil));
            re = nil;
            NSArray<POXImage*>* ri =
                [doc extractImagesInRect:0
                                       x:0
                                       y:0
                                   width:1000
                                  height:1000
                                   error:&re]; // extractImagesInRect
            CHECK(ri != nil ? (ri.count >= 0) : (re != nil));
        }

        // ── Final phase: auto extraction / classification ───────────────────
        g_phase = "Final phase: auto extraction / classification";
        {
            NSError* ae = nil;
            NSString* ta = [doc extractTextAuto:0 error:&ae]; // extractTextAuto
            CHECK(ta != nil ? (ta.length >= 0) : (ae != nil));
            ae = nil;
            NSString* at = [doc extractAllTextWithError:&ae]; // extractAllText
            CHECK(at != nil ? (at.length >= 0) : (ae != nil));
            ae = nil;
            NSString* pa = [doc extractPageAuto:0
                                    optionsJson:nil
                                          error:&ae]; // extractPageAuto
            CHECK(pa != nil ? (pa.length >= 0) : (ae != nil));
            ae = nil;
            NSString* cp = [doc classifyPage:0 error:&ae]; // classifyPage
            CHECK(cp != nil ? (cp.length >= 0) : (ae != nil));
            ae = nil;
            NSString* cd = [doc classifyDocumentWithError:&ae]; // classifyDocument
            CHECK(cd != nil ? (cd.length >= 0) : (ae != nil));
            ae = nil;
            NSString* wj =
                [doc structuredWarningsJsonWithError:&ae]; // structuredWarningsJson
            CHECK(wj != nil ? (wj.length >= 0) : (ae != nil));
            ae = nil;
            NSString* twj = [doc
                takeStructuredWarningsJsonWithError:&ae]; // takeStructuredWarningsJson
            CHECK(twj != nil ? (twj.length >= 0) : (ae != nil));
            ae = nil;
            NSArray<POXWarning*>* ws =
                [doc structuredWarningsWithError:&ae]; // structuredWarnings
            CHECK(ws != nil ? (ws.count >= 0) : (ae != nil));
            ae = nil;
            NSArray<POXWarning*>* tws =
                [doc takeStructuredWarningsWithError:&ae]; // takeStructuredWarnings
            CHECK(tws != nil ? (tws.count >= 0) : (ae != nil));
        }

        // ── Final phase: header / footer / artifact removal ─────────────────
        g_phase = "Final phase: header / footer / artifact removal";
        {
            NSError* he = nil;
            CHECK([doc eraseHeader:0 error:&he] >= -1 || he != nil); // eraseHeader
            he = nil;
            CHECK([doc eraseFooter:0 error:&he] >= -1 || he != nil); // eraseFooter
            he = nil;
            CHECK([doc eraseArtifacts:0 error:&he] >= -1 ||
                  he != nil); // eraseArtifacts
            he = nil;
            CHECK([doc removeHeaders:0.1f error:&he] >= -1 ||
                  he != nil); // removeHeaders
            he = nil;
            CHECK([doc removeFooters:0.1f error:&he] >= -1 ||
                  he != nil); // removeFooters
            he = nil;
            CHECK([doc removeArtifacts:0.1f error:&he] >= -1 ||
                  he != nil); // removeArtifacts
        }

        // ── Final phase: AcroForm fields & form data ─────────────────────────
        g_phase = "Final phase: AcroForm fields & form data";
        {
            NSError* fe = nil;
            NSArray<POXFormField*>* ff = [doc formFieldsWithError:&fe]; // formFields
            CHECK(ff != nil ? (ff.count >= 0) : (fe != nil));           // empty list ok
            for (POXFormField* f in ff) {
                CHECK(f.name != nil && f.type != nil && f.value != nil);
                CHECK(f.readonly == YES || f.readonly == NO);
                CHECK(f.required == YES || f.required == NO);
            }
            fe = nil;
            NSData* fd = [doc exportFormDataToBytes:0
                                              error:&fe]; // exportFormDataToBytes
            CHECK(fd != nil ? (fd.length >= 0) : (fe != nil));
        }

        // ── Final phase: document structure / metadata ───────────────────────
        g_phase = "Final phase: document structure / metadata";
        {
            NSError* se = nil;
            NSString* ol = [doc outlineWithError:&se]; // outline
            CHECK(ol != nil ? (ol.length >= 0) : (se != nil));
            se = nil;
            NSString* pl = [doc pageLabelsWithError:&se]; // pageLabels
            CHECK(pl != nil ? (pl.length >= 0) : (se != nil));
            se = nil;
            NSString* xmp = [doc xmpMetadataWithError:&se]; // xmpMetadata
            CHECK(xmp != nil ? (xmp.length >= 0) : (se != nil));
            se = nil;
            POXDocumentInfo* info = [doc documentInfoWithError:&se]; // documentInfo
            CHECK(info != nil);
            NSArray* infoFields = @[
                info.title ?: [NSNull null], info.author ?: [NSNull null],
                info.subject ?: [NSNull null], info.keywords ?: [NSNull null],
                info.creator ?: [NSNull null], info.producer ?: [NSNull null],
                info.creationDate ?: [NSNull null],
                info.modificationDate ?: [NSNull null]
            ];
            CHECK(infoFields.count == 8);
            se = nil;
            NSDictionary* viewer = [doc viewerSettingsWithError:&se]; // viewerSettings
            CHECK(viewer != nil);
            CHECK([viewer[@"page_mode"] isEqual:@"UseNone"]);
            CHECK([viewer[@"preferences"] isKindOfClass:[NSDictionary class]]);
            se = nil;
            NSDictionary* openAction = [doc openActionWithError:&se]; // openAction
            CHECK(openAction == nil && se == nil); // a sample with no /OpenAction
            se = nil;
            NSData* sb = [doc sourceBytesWithError:&se]; // sourceBytes
            CHECK(sb != nil ? (sb.length >= 0) : (se != nil));
            CHECK([doc hasXfa] == YES || [doc hasXfa] == NO); // hasXfa
            se = nil;
            NSString* sp = [doc planSplitByBookmarks:nil
                                               error:&se]; // planSplitByBookmarks
            CHECK(sp != nil ? (sp.length >= 0) : (se != nil));
        }

        // ── Final phase: fonts / search / annotations as JSON ────────────────
        g_phase = "Final phase: fonts / search / annotations as JSON";
        {
            NSError* je = nil;
            NSString* fj = [doc embeddedFontsJson:0 error:&je]; // fontsToJson
            CHECK(fj != nil ? (fj.length >= 0) : (je != nil));
            je = nil;
            NSString* sj = [doc searchJson:0
                                      term:@"Alpha"
                             caseSensitive:NO
                                     error:&je]; // searchResultsToJson
            CHECK(sj != nil ? (sj.length >= 0) : (je != nil));
            je = nil;
            NSString* aj = [doc annotationsJson:0 error:&je]; // annotationsToJson
            CHECK(aj != nil ? (aj.length >= 0) : (je != nil));
            // font_get_size surfaces via the POXFont.size property
            NSError* fe = nil;
            NSArray<POXFont*>* fonts = [doc embeddedFonts:0 error:&fe];
            for (POXFont* f in fonts)
                CHECK(f.size >= 0); // font_get_size
        }

        // ── Final phase: annotation extras (via constructed PDF — list ok) ───
        g_phase = "Final phase: annotation extras (via constructed PDF — list ok)";
        {
            NSError* ae = nil;
            NSArray<POXAnnotation*>* anns = [doc pageAnnotations:0
                                                           error:&ae]; // (may be empty)
            CHECK(anns != nil || ae != nil);
            for (POXAnnotation* a in anns) {
                CHECK(a.color >= 0);                      // get_color
                CHECK(a.creationDate >= 0);               // get_creation_date
                CHECK(a.modificationDate >= 0);           // get_modification_date
                CHECK(a.hidden == YES || a.hidden == NO); // is_hidden
                CHECK(a.markedDeleted == YES ||
                      a.markedDeleted == NO);                   // is_marked_deleted
                CHECK(a.printable == YES || a.printable == NO); // is_printable
                CHECK(a.readOnly == YES || a.readOnly == NO);   // is_read_only
                (void)a.linkUri;                                // link uri
                (void)a.iconName;                               // text icon name
                CHECK(a.quadPoints != nil);                     // highlight quad points
            }
        }

        // ── Final phase: PDF/A conversion (may error on this sample) ─────────
        g_phase = "Final phase: PDF/A conversion (may error on this sample)";
        {
            NSError* ce = nil;
            BOOL ok = [doc convertToPdfA:0 error:&ce]; // convertToPdfA
            CHECK(ok == YES || ce != nil);
        }

        // ── Final phase: document signatures (need a cert) ───────────────────
        g_phase = "Final phase: document signatures (need a cert)";
        {
            NSError* sigErr = nil;
            int32_t sc = [doc signatureCountWithError:&sigErr]; // signatureCount
            CHECK(sc >= 0 || sigErr != nil);
            sigErr = nil;
            POXSignatureInfo* si = [doc signatureAtIndex:0 error:&sigErr]; // signature
            CHECK(si != nil ? YES : (sigErr != nil));
            if (si)
                [si close];
            sigErr = nil;
            int32_t va = [doc verifyAllSignaturesWithError:&sigErr]; // verifyAll
            CHECK(va >= -1 || sigErr != nil);
            sigErr = nil;
            int32_t ht = [doc hasTimestampWithError:&sigErr]; // hasTimestamp
            CHECK(ht >= -1 || sigErr != nil);
            sigErr = nil;
            POXDss* dss = [doc dssWithError:&sigErr]; // dss
            // A document without a DSS gives nil with no error.
            CHECK(dss != nil || sigErr == nil);
            if (dss)
                [dss close];
            // sign requires a real certificate handle: invoke + assert raises.
            NSError* certErr = nil;
            POXCertificate* cert = [POXCertificate loadFromPemCert:@"not-a-pem"
                                                            keyPem:@"not-a-key"
                                                             error:&certErr];
            if (cert) {
                NSError* signErr = nil;
                BOOL signed_ = [doc sign:cert
                                  reason:@"test"
                                location:@"here"
                                   error:&signErr]; // sign
                CHECK(signed_ == YES || signErr != nil);
                [cert close];
            } else {
                CHECK(certErr != nil);
            }
        }

        // ── Final phase: office export (may error on this sample) ────────────
        g_phase = "Final phase: office export (may error on this sample)";
        {
            NSError* oe = nil;
            NSData* docx = [doc toDocxWithError:&oe]; // toDocx
            CHECK(docx != nil ? (docx.length >= 0) : (oe != nil));
            oe = nil;
            NSData* pptx = [doc toPptxWithError:&oe]; // toPptx
            CHECK(pptx != nil ? (pptx.length >= 0) : (oe != nil));
            oe = nil;
            NSData* xlsx = [doc toXlsxWithError:&oe]; // toXlsx
            CHECK(xlsx != nil ? (xlsx.length >= 0) : (oe != nil));
        }

        // ── Final phase: office open from bytes (need real office files) ─────
        g_phase = "Final phase: office open from bytes (need real office files)";
        {
            NSData* junk = [@"PK\x03\x04 not a real office file"
                dataUsingEncoding:NSUTF8StringEncoding];
            NSError* oe = nil;
            POXDocument* d = [POXDocument openFromDocxBytes:junk
                                                      error:&oe]; // openFromDocxBytes
            CHECK(d == nil ? (oe != nil) : ([d pageCountError:&oe] >= 0));
            if (d)
                [d close];
            oe = nil;
            d = [POXDocument openFromPptxBytes:junk error:&oe]; // openFromPptxBytes
            CHECK(d == nil ? (oe != nil) : ([d pageCountError:&oe] >= 0));
            if (d)
                [d close];
            oe = nil;
            d = [POXDocument openFromXlsxBytes:junk error:&oe]; // openFromXlsxBytes
            CHECK(d == nil ? (oe != nil) : ([d pageCountError:&oe] >= 0));
            if (d)
                [d close];
        }

        // ── Final phase: editor FDF/XFDF import (may error on junk) ──────────
        g_phase = "Final phase: editor FDF/XFDF import (may error on junk)";
        {
            NSString* path = [NSTemporaryDirectory()
                stringByAppendingPathComponent:@"pdfoxide_objc_editor.pdf"];
            [[POXPdf fromMarkdown:@"# f\n\nx\n" error:&err] saveToPath:path error:&err];
            NSError* ee = nil;
            POXDocumentEditor* ed = [POXDocumentEditor openEditor:path error:&ee];
            if (ed) {
                // Form data the form has no field for is accepted (a name it lacks is
                // skipped); bytes that are not form data are an error.
                NSData* fdfData =
                    [@"%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [ << /T (unknown) /V (x) "
                     @">> ] >> >>\nendobj\n" dataUsingEncoding:NSUTF8StringEncoding];
                NSData* xfdfData =
                    [@"<xfdf xmlns=\"http://ns.adobe.com/xfdf/\"><fields><field "
                     @"name=\"unknown\"><value>x</value></field></fields></xfdf>"
                        dataUsingEncoding:NSUTF8StringEncoding];
                NSData* junk = [@"junk" dataUsingEncoding:NSUTF8StringEncoding];
                NSError* ie = nil;
                CHECK([ed importFdfBytes:fdfData error:&ie] == YES); // importFdfBytes
                ie = nil;
                CHECK([ed importXfdfBytes:xfdfData
                                    error:&ie] == YES); // importXfdfBytes
                ie = nil;
                CHECK([ed importFdfBytes:junk error:&ie] == NO);
                CHECK(ie != nil);
                ie = nil;
                CHECK([ed importXfdfBytes:junk error:&ie] == NO);
                CHECK(ie != nil);
                [ed close];
            } else {
                // The import checks above need an editor: an editor that does not open
                // fails the test.
                CHECK(ed != nil);
            }
            [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
        }

        // ── Final phase: Pdf page count alias ────────────────────────────────
        g_phase = "Final phase: Pdf page count alias";
        {
            POXPdf* p = [POXPdf fromMarkdown:@"# p\n\nbody\n" error:&err];
            NSError* pe = nil;
            CHECK([p pageCountError:&pe] >= 1 || pe != nil); // pdf_get_page_count
        }

        // ── Final phase: crypto / FIPS / models / config / renderer ──────────
        g_phase = "Final phase: crypto / FIPS / models / config / renderer";
        {
            NSError* ce = nil;
            NSString* prov = [POXCrypto activeProviderWithError:&ce]; // activeProvider
            CHECK(prov != nil ? (prov.length >= 0) : (ce != nil));
            ce = nil;
            NSString* cbom = [POXCrypto cbomWithError:&ce]; // cbom
            CHECK(cbom != nil ? (cbom.length >= 0) : (ce != nil));
            ce = nil;
            NSString* inv = [POXCrypto inventoryWithError:&ce]; // inventory
            CHECK(inv != nil ? (inv.length >= 0) : (ce != nil));
            ce = nil;
            NSString* pol = [POXCrypto policyWithError:&ce]; // policy
            CHECK(pol != nil ? (pol.length >= 0) : (ce != nil));
            int32_t fips = [POXCrypto fipsAvailable];      // fipsAvailable
            CHECK(fips == 0 || fips == 1);                 // -1 is the error
            CHECK([POXCrypto useFips] >= -1);              // useFips
            CHECK([POXCrypto setPolicy:@"default"] >= -1); // setPolicy

            ce = nil;
            NSString* man = [POXModels manifestWithError:&ce]; // modelManifest
            CHECK(man != nil ? (man.length >= 0) : (ce != nil));
            CHECK([POXModels prefetchAvailable] >= -1); // prefetchAvailable
            ce = nil;
            NSString* pf = [POXModels prefetchModels:@"en" error:&ce]; // prefetchModels
            CHECK(pf != nil ? (pf.length >= 0) : (ce != nil));

            // setMaxOpsPerStream returns the PRIOR value: the second call
            // reports the limit the first one set.
            int64_t prev = [POXConfig setMaxOpsPerStream:1000000]; // setMaxOpsPerStream
            int64_t was = [POXConfig setMaxOpsPerStream:prev];     // restore
            CHECK(was == 1000000);
            // setPreserveUnmappedGlyphs likewise returns the prior value.
            int32_t pg =
                [POXConfig setPreserveUnmappedGlyphs:0]; // setPreserveUnmappedGlyphs
            int32_t pgWas = [POXConfig setPreserveUnmappedGlyphs:pg]; // restore
            CHECK(pgWas == 0);

            ce = nil;
            POXRenderer* rend = [POXRenderer createWithDpi:150
                                                    format:0
                                                   quality:90
                                                 antiAlias:YES
                                                     error:&ce]; // createRenderer
            CHECK(rend != nil ? YES : (ce != nil));
            if (rend) {
                [rend close];
                [rend close]; // idempotent
            }
        }

        // ── Phase-7: add_timestamp (needs TSA) — invoke + assert raises ──────
        g_phase = "Phase-7: add_timestamp (needs TSA) — invoke + assert raises";
        {
            NSError* te = nil;
            NSData* stamped = [POXTools addTimestamp:samplePdf()
                                            sigIndex:0
                                              tsaUrl:@"http://tsa.invalid/tsr"
                                               error:&te]; // addTimestamp
            CHECK(stamped == nil ? (te != nil) : stamped.length > 0);
        }

        // ── close (idempotent) ───────────────────────────────────────────────
        g_phase = "close (idempotent)";
        [doc close];
        [doc close]; // idempotent — safe to call twice

        // ── Use after close ──────────────────────────────────────────────────
        g_phase = "use after close";
        {
            // Scalar getters raise instead of answering {0, 0} or NO.
            CHECK(raisesInconsistency(^{
              (void)[doc version];
            }));
            CHECK(raisesInconsistency(^{
              (void)[doc isEncrypted];
            }));
            CHECK(raisesInconsistency(^{
              (void)[doc hasStructureTree];
            }));
            // A call with an error channel reports the closed handle there.
            NSError* closedErr = nil;
            CHECK([doc extractText:0 error:&closedErr] == nil && closedErr != nil &&
                  [closedErr.localizedDescription containsString:@"after close"]);
            closedErr = nil;
            CHECK([doc pageCountError:&closedErr] == -1 && closedErr != nil);
        }

        // ── Signature verdicts ───────────────────────────────────────────────
        g_phase = "signature verdicts";
        {
            // No signature: -1 with no error.
            POXDocument* plain = [POXDocument openFromBytes:samplePdf() error:&err];
            NSError* ve = nil;
            CHECK([plain verifyAllSignaturesWithError:&ve] == -1 && ve == nil);
            [plain close];
            // A signature whose CMS does not parse: -1 with the error set.
            POXDocument* sd = [POXDocument openFromBytes:syntheticSignedPdf(@"3082")
                                                   error:&err];
            POXSignatureInfo* si = [sd signatureAtIndex:0 error:&err];
            ve = nil;
            CHECK(si != nil && [si verifyError:&ve] == -1 && ve != nil && ve.code != 0);
            [si close];
            [sd close];
        }

        // ── Characters without the font's /ToUnicode ─────────────────────────
        g_phase = "characters read without /ToUnicode";
        {
            NSString* here = [NSString stringWithUTF8String:__FILE__];
            NSString* root = [[[here stringByDeletingLastPathComponent]
                stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
            NSString* name = @"tests/fixtures/to_unicode_one_letter_off.pdf";
            NSString* path = [root stringByAppendingPathComponent:name];
            if (![[NSFileManager defaultManager] fileExistsAtPath:path])
                path = [@"../" stringByAppendingString:name];
            NSError* oe = nil;
            POXDocument* off = [POXDocument openPath:path error:&oe];
            for (NSNumber* use in @[ @YES, @NO ]) {
                NSMutableString* text = [NSMutableString string];
                for (POXChar* c in [off extractChars:0
                                        readingOrder:POXReadingOrderTopToBottom
                                        useToUnicode:use.boolValue
                                               error:&oe])
                    [text appendFormat:@"%c", (char)c.character];
                CHECK([text isEqualToString:(use.boolValue ? @"tbu" : @"sat")]);
            }
            [off close];
        }

        // ── Document and page reads, options, text order ─────────────────────
        g_phase = "reads, conversion options and text order";
        {
            NSString* here = [NSString stringWithUTF8String:__FILE__];
            NSString* root = [[[here stringByDeletingLastPathComponent]
                stringByDeletingLastPathComponent] stringByDeletingLastPathComponent];
            NSString* fixture = [root
                stringByAppendingPathComponent:@"tests/fixtures/read_surface.pdf"];
            // Built from objc/ with a relative source path, __FILE__ has no root.
            if (![[NSFileManager defaultManager] fileExistsAtPath:fixture])
                fixture = @"../tests/fixtures/read_surface.pdf";
            NSError* re = nil;
            POXDocument* rd = [POXDocument openPath:fixture error:&re];
            CHECK(rd != nil);
            NSDictionary* meta = [rd effectiveMetadataWithError:&re];
            CHECK([meta[@"title"] isEqual:@"Read surface"]);
            CHECK([[rd fileIdentifierWithError:&re] isKindOfClass:[NSArray class]]);
            re = nil;
            CHECK([rd optionalContentWithError:&re] == nil && re == nil);
            for (id v in @[
                     [rd documentAdditionalActionsWithError:&re],
                     [rd signatureFieldConstraintsWithError:&re],
                     [rd pdfExtensionsWithError:&re], [rd collectionItemsWithError:&re],
                     [rd alternatePresentationsWithError:&re],
                     [rd relatedFilesWithError:&re],
                     [rd documentJavascriptWithError:&re],
                     [rd associatedFiles:-1 error:&re], [rd pieceInfo:-1 error:&re],
                     [rd pageFontDescriptors:0 error:&re],
                     [rd pageViewports:0 error:&re],
                     [rd pageAdditionalActions:0 error:&re], [rd threeD:0 error:&re],
                     [rd richMedia:0 error:&re], [rd associatedFiles:0 error:&re],
                     [rd pieceInfo:0 error:&re]
                 ])
                CHECK([v isKindOfClass:[NSArray class]]);
            re = nil;
            CHECK([rd webCaptureWithError:&re] == nil && re == nil);
            CHECK([rd pageXmpMetadata:0 error:&re] == nil && re == nil);
            CHECK([rd pageThumbnail:0 error:&re] == nil && re == nil);
            CHECK([rd separationInfo:0 error:&re] == nil && re == nil);
            CHECK([rd pageBoxColorInfo:0 error:&re] == nil && re == nil);
            CHECK([[rd pageTransition:0 error:&re] isKindOfClass:[NSDictionary class]]);
            CHECK([[rd pageLastModified:0
                                  error:&re] isKindOfClass:[NSDictionary class]]);
            CHECK([[rd pageUserUnit:0 error:&re] doubleValue] == 2.0);
            CHECK([[rd pageDisplayDuration:0 error:&re] doubleValue] == 5.0);
            CHECK([[rd pageTabOrder:0 error:&re] isEqual:@"Structure"]);
            CHECK([[rd nameTree:@"Dests" error:&re][0][@"name"] isEqual:@"Intro"]);
            CHECK([rd structureElementById:@"no-such-id" error:&re] == nil &&
                  re == nil);
            CHECK([rd nameTree:@"NoSuchTree" error:&re] == nil && re != nil);

            NSDictionary* off = @{@"include_artifacts" : @NO};
            re = nil;
            CHECK([[rd toPlainText:0 options:@{}
                             error:&re] containsString:@"Running header"]);
            for (NSString* out in @[
                     [rd toMarkdown:0 options:off error:&re],
                     [rd toHtml:0 options:off error:&re],
                     [rd toPlainText:0 options:off error:&re],
                     [rd toMarkdownAllWithOptions:off error:&re],
                     [rd toHtmlAllWithOptions:off error:&re],
                     [rd toPlainTextAllWithOptions:off error:&re]
                 ]) {
                CHECK(![out containsString:@"Running header"] &&
                      [out containsString:@"Ledger"]);
            }
            re = nil;
            CHECK([rd toHtml:0 options:@{
                      @"include_artefacts" : @NO
                  }
                        error:&re] == nil &&
                  re != nil);

            re = nil;
            POXElementList* spans = [rd pageElements:0
                                        readingOrder:POXReadingOrderContentStream
                                               error:&re];
            NSMutableArray* drawn = [NSMutableArray array];
            int64_t last = -1;
            for (int32_t i = 0; i < [spans count]; ++i) {
                NSString* text = [spans textAtIndex:i error:&re];
                if ([@[ @"tail", @"Title", @"Bo", @"dy" ] containsObject:text])
                    [drawn addObject:text];
                int64_t s = [spans sequenceAtIndex:i error:&re];
                CHECK(s > last);
                last = s;
            }
            CHECK([drawn isEqualToArray:(@[ @"tail", @"Title", @"Bo", @"dy" ])]);
            NSArray<POXChar*>* ordered = [rd extractChars:0
                                             readingOrder:POXReadingOrderContentStream
                                                    error:&re];
            for (NSUInteger i = 1; i < ordered.count; ++i)
                CHECK(ordered[i - 1].sequence <= ordered[i].sequence);
            re = nil;
            CHECK([rd extractChars:0
                      readingOrder:POXReadingOrderColumnAware
                             error:&re] == nil &&
                  re != nil);
            BOOL found = NO;
            for (POXChar* c in [rd extractChars:0 error:&re]) {
                if (c.character != 'L')
                    continue;
                found = YES;
                CHECK(fabs(c.fontAscent.doubleValue - 0.8) < 1e-4);
                CHECK(fabs(c.fontDescent.doubleValue + 0.2) < 1e-4);
                CHECK(c.renderedAdvance > 0 && c.matrix.count == 6);
                CHECK(c.color.count == 3);
                for (NSNumber* v in c.color)
                    CHECK(v.doubleValue >= 0 && v.doubleValue <= 1);
                CHECK(c.strokeColor == nil || c.strokeColor.count == 3);
                CHECK(c.renderMode <= 7);
                CHECK(c.isVisible == (c.renderMode != 3 && c.renderMode != 7));
            }
            CHECK(found);
        }

        // ── Shared document: calls on its own queue, close waits, cancellation ──
        g_phase = "shared document";
        {
            NSData* bytes = samplePdf();
            NSError* se = nil;
            POXDocument* plain = [POXDocument openFromBytes:bytes error:&se];
            POXSharedDocument* shared = [POXSharedDocument openFromBytes:bytes
                                                                   error:&se];
            CHECK(shared != nil && se == nil);
            dispatch_queue_t callbacks =
                dispatch_queue_create("pox.test.callbacks", DISPATCH_QUEUE_SERIAL);
            dispatch_time_t (^deadline)(void) = ^dispatch_time_t(void) {
              return dispatch_time(DISPATCH_TIME_NOW, 60 * (int64_t)NSEC_PER_SEC);
            };

            // A synchronous read and an exclusive call, from any thread.
            NSNumber* count = [shared
                 read:^id _Nullable(POXDocument* d, NSError** e) {
                   NSInteger n = [d pageCountError:e];
                   return n < 0 ? nil : @(n);
                 }
                error:&se];
            CHECK(count.integerValue == [plain pageCountError:NULL]);
            NSNumber* exclusiveCount = [shared
                exclusive:^id _Nullable(POXDocument* d, NSError** e) {
                  NSInteger n = [d pageCountError:e];
                  return n < 0 ? nil : @(n);
                }
                    error:&se];
            CHECK(exclusiveCount.integerValue == count.integerValue);

            // The body runs on the document's queue, the completion on the given one.
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            __block BOOL onDocumentQueue = NO;
            __block BOOL onCallbackQueue = NO;
            [shared
                read:^id _Nullable(POXDocument* d, NSError** e) {
                  (void)d;
                  (void)e;
                  onDocumentQueue =
                      strcmp(dispatch_queue_get_label(DISPATCH_CURRENT_QUEUE_LABEL),
                             POXSharedDocumentQueueLabel.UTF8String) == 0;
                  return @1;
                }
                completionQueue:callbacks
                completion:^(id _Nullable result, NSError* _Nullable e) {
                  (void)e;
                  onCallbackQueue =
                      result != nil &&
                      strcmp(dispatch_queue_get_label(DISPATCH_CURRENT_QUEUE_LABEL),
                             "pox.test.callbacks") == 0;
                  dispatch_semaphore_signal(sem);
                }];
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(onDocumentQueue);
            CHECK(onCallbackQueue);

            // The async forms return what the synchronous calls return.
            __block NSString* asyncText = nil;
            __block NSString* asyncMarkdown = nil;
            __block NSString* asyncHtml = nil;
            __block NSString* asyncPlain = nil;
            __block NSData* asyncPng = nil;
            __block NSError* asyncRenderError = nil;
            NSProgress* progress =
                [shared extractText:0
                    completionQueue:callbacks
                         completion:^(NSString* _Nullable t, NSError* _Nullable e) {
                           (void)e;
                           asyncText = t;
                           dispatch_semaphore_signal(sem);
                         }];
            CHECK(progress != nil);
            [shared toMarkdownAllWithCompletionQueue:callbacks
                                          completion:^(NSString* _Nullable t,
                                                       NSError* _Nullable e) {
                                            (void)e;
                                            asyncMarkdown = t;
                                            dispatch_semaphore_signal(sem);
                                          }];
            [shared toHtmlAllWithCompletionQueue:callbacks
                                      completion:^(NSString* _Nullable t,
                                                   NSError* _Nullable e) {
                                        (void)e;
                                        asyncHtml = t;
                                        dispatch_semaphore_signal(sem);
                                      }];
            [shared toPlainTextAllWithCompletionQueue:callbacks
                                           completion:^(NSString* _Nullable t,
                                                        NSError* _Nullable e) {
                                             (void)e;
                                             asyncPlain = t;
                                             dispatch_semaphore_signal(sem);
                                           }];
            [shared renderPage:0
                         format:0
                completionQueue:callbacks
                     completion:^(NSData* _Nullable png, NSError* _Nullable e) {
                       asyncPng = png;
                       asyncRenderError = e;
                       dispatch_semaphore_signal(sem);
                     }];
            for (int i = 0; i < 5; ++i)
                CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK([asyncText isEqualToString:[plain extractText:0 error:NULL]]);
            CHECK([asyncMarkdown isEqualToString:[plain toMarkdownAllWithError:NULL]]);
            CHECK([asyncHtml isEqualToString:[plain toHtmlAllWithError:NULL]]);
            CHECK([asyncPlain isEqualToString:[plain toPlainTextAllWithError:NULL]]);
            CHECK(
                (asyncPng.length > 8 && ((const uint8_t*)asyncPng.bytes)[0] == 0x89) ||
                asyncRenderError != nil);

            // A call cancelled while it waits behind an exclusive call never starts.
            dispatch_semaphore_t holding = dispatch_semaphore_create(0);
            dispatch_semaphore_t release = dispatch_semaphore_create(0);
            [shared
                exclusive:^id _Nullable(POXDocument* d, NSError** e) {
                  (void)d;
                  (void)e;
                  dispatch_semaphore_signal(holding);
                  dispatch_semaphore_wait(release, DISPATCH_TIME_FOREVER);
                  return @1;
                }
                completionQueue:callbacks
                completion:^(id _Nullable r, NSError* _Nullable e) {
                  (void)r;
                  (void)e;
                  dispatch_semaphore_signal(sem);
                }];
            CHECK(dispatch_semaphore_wait(holding, deadline()) == 0);
            __block NSError* cancelledError = nil;
            __block NSString* cancelledText = nil;
            NSProgress* waiting =
                [shared extractText:0
                    completionQueue:callbacks
                         completion:^(NSString* _Nullable t, NSError* _Nullable e) {
                           cancelledText = t;
                           cancelledError = e;
                           dispatch_semaphore_signal(sem);
                         }];
            [waiting cancel];
            dispatch_semaphore_signal(release);
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(cancelledText == nil);
            CHECK([cancelledError.domain isEqualToString:NSCocoaErrorDomain] &&
                  cancelledError.code == NSUserCancelledError);
            CHECK([cancelledError.userInfo[POXErrorOperationKey]
                isEqualToString:@"extractText"]);

            // Page by page: cancelling after the first page stops before the next.
            NSMutableString* md = [NSMutableString stringWithString:@"# Pages\n\n"];
            for (int i = 0; i < 200; ++i)
                [md appendFormat:@"Paragraph %d alpha beta gamma.\n\n", i];
            POXPdf* longPdf = [POXPdf fromMarkdown:md error:&se];
            POXSharedDocument* many =
                [POXSharedDocument openFromBytes:[longPdf toBytesWithError:&se]
                                           error:&se];
            CHECK([[many
                       read:^id _Nullable(POXDocument* d, NSError** e) {
                         return @([d pageCountError:e]);
                       }
                      error:&se] integerValue] >= 3);
            __block NSInteger pagesSeen = 0;
            __block NSError* pagesError = nil;
            __block NSProgress* pagesProgress = nil;
            // Hold the document until the progress is stored, so the first page
            // cannot finish before the handler can cancel it.
            dispatch_semaphore_t pagesHeld = dispatch_semaphore_create(0);
            dispatch_semaphore_t pagesGo = dispatch_semaphore_create(0);
            [many
                exclusive:^id _Nullable(POXDocument* d, NSError** e) {
                  (void)d;
                  (void)e;
                  dispatch_semaphore_signal(pagesHeld);
                  dispatch_semaphore_wait(pagesGo, DISPATCH_TIME_FOREVER);
                  return @1;
                }
                completionQueue:callbacks
                completion:^(id _Nullable r, NSError* _Nullable e) {
                  (void)r;
                  (void)e;
                  dispatch_semaphore_signal(sem);
                }];
            CHECK(dispatch_semaphore_wait(pagesHeld, deadline()) == 0);
            pagesProgress = [many extractTextPagesWithCompletionQueue:callbacks
                onPage:^(NSInteger page, NSString* text) {
                  (void)page;
                  (void)text;
                  pagesSeen += 1;
                  [pagesProgress cancel];
                }
                completion:^(NSArray<NSString*>* _Nullable pages,
                             NSError* _Nullable e) {
                  CHECK(pages == nil);
                  pagesError = e;
                  dispatch_semaphore_signal(sem);
                }];
            dispatch_semaphore_signal(pagesGo);
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(pagesSeen == 1);
            CHECK(pagesError.code == NSUserCancelledError);
            __block NSArray<NSString*>* allPages = nil;
            [many extractTextPagesWithCompletionQueue:callbacks
                                               onPage:nil
                                           completion:^(
                                               NSArray<NSString*>* _Nullable pages,
                                               NSError* _Nullable e) {
                                             (void)e;
                                             allPages = pages;
                                             dispatch_semaphore_signal(sem);
                                           }];
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK((NSInteger)allPages.count ==
                  [[many
                       read:^id _Nullable(POXDocument* d, NSError** e) {
                         return @([d pageCountError:e]);
                       }
                      error:&se] integerValue]);

            // Dropping the last reference during a call does not free the handle under
            // it.
            __block NSString* orphanText = nil;
            @autoreleasepool {
                POXSharedDocument* orphan = [POXSharedDocument openFromBytes:bytes
                                                                       error:&se];
                [orphan toMarkdownAllWithCompletionQueue:callbacks
                                              completion:^(NSString* _Nullable t,
                                                           NSError* _Nullable e) {
                                                (void)e;
                                                orphanText = t;
                                                dispatch_semaphore_signal(sem);
                                              }];
                orphan = nil;
            }
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(orphanText.length > 0);

            // close waits for running calls; later calls fail with code 1 and their op.
            [shared close];
            [shared close];
            NSError* closedError = nil;
            CHECK([shared
                       read:^id _Nullable(POXDocument* d, NSError** e) {
                         return [d extractText:0 error:e];
                       }
                      error:&closedError] == nil);
            CHECK(closedError.code == POXErrorInvalidArgument);
            __block NSError* asyncClosed = nil;
            [shared extractText:0
                completionQueue:callbacks
                     completion:^(NSString* _Nullable t, NSError* _Nullable e) {
                       (void)t;
                       asyncClosed = e;
                       dispatch_semaphore_signal(sem);
                     }];
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(asyncClosed.code == POXErrorInvalidArgument);
            CHECK([asyncClosed.userInfo[POXErrorOperationKey]
                isEqualToString:@"extractText"]);
            [many closeWithCompletionQueue:callbacks
                                completion:^{
                                  dispatch_semaphore_signal(sem);
                                }];
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);

            // The error code is typed: a missing file is an I/O error.
            NSError* ioError = nil;
            CHECK([POXSharedDocument openPath:@"/nonexistent/nope.pdf"
                                        error:&ioError] == nil);
            CHECK([ioError.domain isEqualToString:POXErrorDomain]);
            CHECK((POXErrorCode)ioError.code == POXErrorIo);
            CHECK([ioError.userInfo[POXErrorOperationKey] isEqualToString:@"open"]);
        }

        // ── Shared document: re-entry, nil results, bounded width, close mid-stream ──
        g_phase = "shared document re-entry and width";
        {
            NSError* se = nil;
            NSData* bytes = samplePdf();
            POXSharedDocument* shared = [POXSharedDocument openFromBytes:bytes
                                                                   error:&se];
            CHECK(shared != nil);
            dispatch_queue_t callbacks =
                dispatch_queue_create("pox.test.reentry", DISPATCH_QUEUE_SERIAL);
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            dispatch_time_t (^deadline)(void) = ^dispatch_time_t(void) {
              return dispatch_time(DISPATCH_TIME_NOW, 60 * (int64_t)NSEC_PER_SEC);
            };

            // A call from inside one of the document's own calls fails loudly instead
            // of deadlocking or releasing the outer call's lock.
            __block NSError* nestedRead = nil;
            __block NSError* nestedExclusive = nil;
            __block BOOL closeRaised = NO;
            id outer = [shared
                 read:^id _Nullable(POXDocument* d, NSError** e) {
                   (void)d;
                   (void)e;
                   NSError* inner = nil;
                   id r = [shared
                       exclusive:^id _Nullable(POXDocument* d2, NSError** e2) {
                         (void)d2;
                         (void)e2;
                         return @1;
                       }
                           error:&inner];
                   nestedExclusive = r == nil ? inner : nil;
                   inner = nil;
                   r = [shared
                        read:^id _Nullable(POXDocument* d2, NSError** e2) {
                          (void)d2;
                          (void)e2;
                          return @1;
                        }
                       error:&inner];
                   nestedRead = r == nil ? inner : nil;
                   closeRaised = raisesInconsistency(^{
                     [shared close];
                   });
                   return @1;
                 }
                error:&se];
            CHECK(outer != nil);
            CHECK(nestedExclusive.code == POXErrorInvalidArgument);
            CHECK([nestedExclusive.userInfo[POXErrorOperationKey]
                isEqualToString:@"exclusive"]);
            CHECK(nestedRead.code == POXErrorInvalidArgument);
            CHECK(closeRaised);
            __block NSError* nestedInExclusive = nil;
            [shared
                exclusive:^id _Nullable(POXDocument* d, NSError** e) {
                  (void)d;
                  (void)e;
                  NSError* inner = nil;
                  if ([shared
                          exclusive:^id _Nullable(POXDocument* d2, NSError** e2) {
                            (void)d2;
                            (void)e2;
                            return @1;
                          }
                              error:&inner] == nil)
                      nestedInExclusive = inner;
                  return @1;
                }
                    error:&se];
            CHECK(nestedInExclusive.code == POXErrorInvalidArgument);
            // The document still works after the refused re-entry.
            CHECK([shared
                       read:^id _Nullable(POXDocument* d, NSError** e) {
                         return [d extractText:0 error:e];
                       }
                      error:&se] != nil);

            // A call that returns nil without an error reports an error, never (nil,
            // nil).
            NSError* nilError = nil;
            CHECK([shared
                       read:^id _Nullable(POXDocument* d, NSError** e) {
                         (void)d;
                         (void)e;
                         return nil;
                       }
                      error:&nilError] == nil);
            CHECK(nilError.code == POXErrorInternal);
            __block NSError* asyncNilError = nil;
            __block id asyncNilResult = @1;
            [shared
                read:^id _Nullable(POXDocument* d, NSError** e) {
                  (void)d;
                  (void)e;
                  return nil;
                }
                completionQueue:callbacks
                completion:^(id _Nullable r, NSError* _Nullable e) {
                  asyncNilResult = r;
                  asyncNilError = e;
                  dispatch_semaphore_signal(sem);
                }];
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(asyncNilResult == nil && asyncNilError.code == POXErrorInternal);

            // Calls waiting behind an exclusive call do not each hold a thread.
            dispatch_semaphore_t held = dispatch_semaphore_create(0);
            dispatch_semaphore_t go = dispatch_semaphore_create(0);
            NSInteger before = [shared POX_submittedCalls];
            [shared
                exclusive:^id _Nullable(POXDocument* d, NSError** e) {
                  (void)d;
                  (void)e;
                  dispatch_semaphore_signal(held);
                  dispatch_semaphore_wait(go, DISPATCH_TIME_FOREVER);
                  return @1;
                }
                completionQueue:callbacks
                completion:^(id _Nullable r, NSError* _Nullable e) {
                  (void)r;
                  (void)e;
                  dispatch_semaphore_signal(sem);
                }];
            CHECK(dispatch_semaphore_wait(held, deadline()) == 0);
            __block NSInteger readsDone = 0;
            for (int i = 0; i < 200; ++i)
                [shared extractText:0
                    completionQueue:callbacks
                         completion:^(NSString* _Nullable t, NSError* _Nullable e) {
                           (void)e;
                           if (t)
                               readsDone += 1;
                           dispatch_semaphore_signal(sem);
                         }];
            CHECK([shared POX_submittedCalls] == before + 201);
            CHECK([shared POX_peakWorkers] <= [POXSharedDocument maxWorkers]);
            dispatch_semaphore_signal(go);
            for (int i = 0; i < 201; ++i)
                CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(readsDone == 200);
            CHECK([shared POX_peakWorkers] <= [POXSharedDocument maxWorkers]);

            // Closing between two pages ends the page stream with the closed-handle
            // code.
            NSMutableString* md = [NSMutableString stringWithString:@"# Pages\n\n"];
            for (int i = 0; i < 200; ++i)
                [md appendFormat:@"Paragraph %d alpha beta gamma.\n\n", i];
            POXPdf* longPdf = [POXPdf fromMarkdown:md error:&se];
            POXSharedDocument* many =
                [POXSharedDocument openFromBytes:[longPdf toBytesWithError:&se]
                                           error:&se];
            __block NSInteger pagesSeen = 0;
            __block NSError* streamError = nil;
            [many extractTextPagesWithCompletionQueue:callbacks
                onPage:^(NSInteger page, NSString* text) {
                  (void)page;
                  (void)text;
                  pagesSeen += 1;
                  [many close];
                }
                completion:^(NSArray<NSString*>* _Nullable pages,
                             NSError* _Nullable e) {
                  CHECK(pages == nil);
                  streamError = e;
                  dispatch_semaphore_signal(sem);
                }];
            CHECK(dispatch_semaphore_wait(sem, deadline()) == 0);
            CHECK(pagesSeen == 1);
            CHECK(streamError.code == POXErrorInvalidArgument);
            CHECK([streamError.userInfo[POXErrorOperationKey]
                isEqualToString:@"extractText"]);
            [shared close];
        }

        // ── Error path ───────────────────────────────────────────────────────
        g_phase = "Error path";
        NSError* e2 = nil;
        POXDocument* bad = [POXDocument openPath:@"/nonexistent/nope.pdf" error:&e2];
        CHECK(bad == nil && e2 != nil);

        if (g_failures == 0) {
            printf("ok: all Objective-C api-coverage checks passed\n");
            return 0;
        }
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
}
