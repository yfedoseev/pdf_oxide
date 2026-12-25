# pdf_oxide for Objective-C

Idiomatic Objective-C bindings over the pdf_oxide C ABI (the cbindgen header is
directly C-callable from ObjC). `NSObject` wrappers (`POXDocument`, `POXPdf`)
own the C handles and free them in `-dealloc` (ARC); returned C strings/buffers
are copied into `NSString`/`NSData` and freed via `free_string`; non-success
C-ABI error codes surface as `NSError` (`POXErrorDomain`).

Part of [pdf_oxide](https://github.com/yfedoseev/pdf_oxide#readme), a PDF toolkit with one Rust core and bindings for 20 languages. Supported platforms, features and the licence are described there.

## Install

CocoaPods [Trunk goes read-only on 2026-12-02](https://blog.cocoapods.org/CocoaPods-Specs-Repo/),
so this pod is **not** distributed through the central Trunk index. It is a
binary pod published as a GitHub release asset — reference its podspec directly
from your `Podfile` (no Trunk account required, works indefinitely):

```ruby
# Podfile
pod 'PdfOxide', :podspec =>
  'https://github.com/yfedoseev/pdf_oxide/releases/download/v0.3.82/PdfOxide.podspec'
```

The pod vendors a prebuilt `PdfOxide.xcframework` (the Rust native static lib),
so consumers do not build Rust. See `PUBLISHING.md` for how the release assembles
and uploads the asset.

## Quick start

<!-- quickstart: objc/examples/basic_extraction.m -->
```objc
// basic_extraction — build a PDF from Markdown, then extract it back.
// Run in CI as a smoke example (no external fixture).
#import "POXPdfOxide.h"
#import <Foundation/Foundation.h>

int main(void) {
    @autoreleasepool {
        NSError* err = nil;
        POXPdf* pdf = [POXPdf fromMarkdown:@"# Hello pdf_oxide\n\nThis is an "
                                           @"**Objective-C** binding smoke example.\n"
                                     error:&err];
        if (!pdf) {
            fprintf(stderr, "error: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        POXDocument* doc = [POXDocument openFromBytes:[pdf toBytesWithError:&err]
                                                error:&err];
        if (!doc) {
            fprintf(stderr, "error: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        printf("pages:   %ld\n", (long)[doc pageCountError:&err]);
        POXVersion ver = [doc version];
        printf("version: %d.%d\n", ver.major, ver.minor);
        printf("--- text (page 0) ---\n%s\n",
               [doc extractText:0 error:&err].UTF8String);
        printf("--- markdown (all) ---\n%s\n",
               [doc toMarkdownAllWithError:&err].UTF8String);
        return 0;
    }
}
```

## API map

Names and shapes follow [`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md), with Objective-C (`POX` prefix) casing; `objc/include/POXPdfOxide.h` lists every call.

## Errors

A failure is an `NSError` in `POXErrorDomain`: `code` is a `POXErrorCode`
(`POXErrorInvalidArgument`, `POXErrorIo`, `POXErrorParse`, ...: the C ABI's
taxonomy), `userInfo[POXErrorOperationKey]` names the operation that failed,
and `NSLocalizedFailureReasonErrorKey` holds the library's reason when it gave
one.

## Concurrency and async

`POXDocument`, `POXPdf`, `POXDocumentEditor` and the builders are synchronous:
every method blocks the calling thread until the native call returns. Never
call long methods (`toMarkdownAllWithError:`, rendering, OCR, validation) on
the main queue. The rules are the native ones (see
[`docs/BINDING_API_CONTRACT.md`](../docs/BINDING_API_CONTRACT.md#async-and-concurrency)).

**Sharing a document across queues: `POXSharedDocument`.**

```objc
POXSharedDocument *shared = [POXSharedDocument openPath:path error:&err];
NSProgress *p = [shared toMarkdownAllWithCompletionQueue:dispatch_get_main_queue()
                                              completion:^(NSString *md, NSError *e) {
    // on the main queue
}];
[shared extractTextPagesWithCompletionQueue:dispatch_get_main_queue()
                                     onPage:nil
                                 completion:^(NSArray<NSString *> *pages, NSError *e) {}];
NSNumber *count = [shared read:^id(POXDocument *d, NSError **e) {
    return @([d pageCountError:e]);
} error:&err];
[shared closeWithCompletionQueue:dispatch_get_main_queue() completion:nil];
```

- **Where calls run.** The completion-handler methods run their blocking
  native call on the document's own concurrent dispatch queue (QoS utility)
  and call the handler on the queue you pass; they never block the caller. At
  most `+[POXSharedDocument maxWorkers]` (the active processors) of a
  document's calls hold a thread at once; the rest wait in order without one.
  `read:error:` and `exclusive:error:` run on the calling thread.
- **Never call the shared document from inside its own block.** The lock is
  not re-entrant: a nested `read:error:`/`exclusive:error:` fails with
  `POXErrorInvalidArgument`, a nested `close` raises
  `NSInternalInconsistencyException`, and an asynchronous call made there is
  queued, so do not wait for it inside the block.
- **Sharing is enforced.** A reader-writer lock lets reads overlap; `close`
  and `exclusive:` (validation, PDF/A conversion, OCR, signing, form-data
  export, source bytes) wait for every running call. Every call, synchronous
  or not, holds the document for its length, so releasing the last reference
  mid-call cannot free the handle under it. After `close`, calls fail with `POXErrorInvalidArgument`.
- **Cancellation.** The native library cannot stop a running call. Cancelling
  the returned `NSProgress` before the native call starts skips it (the handler
  gets `NSCocoaErrorDomain`/`NSUserCancelledError`); a started call runs to
  completion. `extractTextPages...` checks before every page.

**Using `POXDocument` directly** (no locks):

- **One `POXDocument`, many queues: reads only.** Read methods (page count,
  text, markdown, HTML, structured JSON, search, render, images, metadata) may
  run concurrently on one document. Objects a page needs for the first time are
  loaded one thread at a time per document, so the first pass scales less than
  later ones.
- **Exclusive calls.** Validation (PDF/A, PDF/UA, PDF/X), PDF/A conversion,
  OCR, signing, form-data export and source bytes take the document mutably in
  the C ABI: nothing else may run on that document meanwhile. `-close` is
  exclusive too: calling it, or dropping the last strong reference, while
  another queue is inside a call on the document frees the handle under that
  call. Under ARC a method's receiver is not retained for the call: keep a
  strong reference in every block that uses the document and close it only
  after they finish (a dispatch group, or a serial queue per document).
- **`POXDocumentEditor`, `POXPdf`, `POXDocumentBuilder`: one queue at a time.**
  Every native call on them mutates the handle; confine each to a serial queue.
- **One document per queue** is always safe (handles never interact) and avoids
  the shared load lock, at the cost of parsing the file once per queue.

## Examples

<!-- examples:begin -->
- [`objc/examples/basic_extraction.m`](../objc/examples/basic_extraction.m) — create, open, extract-text, convert
- [`objc/examples/html_extraction.m`](../objc/examples/html_extraction.m) — convert
- [`objc/examples/words_geometry.m`](../objc/examples/words_geometry.m) — extract-words
- [`objc/examples/tables_extraction.m`](../objc/examples/tables_extraction.m) — structured
<!-- examples:end -->

## Platform notes

### Build & test (macOS)

The binding links the **default-feature cdylib** (not the Python wheel):

```bash
# 1. build the native library (shipped binding feature set)
cargo build --release --lib --features ocr-ort,rendering,signatures,barcodes,tsa-client,system-fonts

# 2. build + run (clang, ARC)
cd objc
make build PDF_OXIDE_LIB_DIR="$PWD/../target/release"
DYLD_LIBRARY_PATH="$PWD/../target/release" ./test_api_coverage
DYLD_LIBRARY_PATH="$PWD/../target/release" ./basic_extraction
```

### Layout

```
objc/
  include/POXPdfOxide.h    public interface (POXDocument, POXPdf)
  src/POXPdfOxide.m        implementation over the C ABI
  examples/basic_extraction.m  runnable example (asserted in CI)
  tests/test_api_coverage.m    one check per method (exit-code test)
  Makefile
```

### Verification (CI — same set as every binding)

`.github/workflows/bindings.yml` (the `objc-*` jobs) on macOS: build cdylib → `make build` (clang/ARC) →
run `test_api_coverage` (api-coverage) → run example with an output assertion.
