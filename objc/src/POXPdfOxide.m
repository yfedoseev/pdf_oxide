// pdf_oxide — Objective-C binding implementation (over the C ABI).
#import "POXPdfOxide.h"
#import <pdf_oxide_c/pdf_oxide.h>
#include <pthread.h>

NSString* const POXErrorDomain = @"fyi.oxide.pdf";

NSString* const POXErrorOperationKey = @"POXErrorOperation";

// The reason the core gave for the last failure on this thread, or nil when it
// gave none. Read right after the failing call: the next call replaces it.
static NSString* _Nullable POXNativeReason(void) {
    char* reason = pdf_oxide_last_error_message();
    if (reason == NULL)
        return nil;
    NSString* text = [NSString stringWithUTF8String:reason];
    free_string(reason);
    return text;
}

// The error for a failed C-ABI call: its code, the operation, and the core's
// reason in NSLocalizedFailureReasonErrorKey (also appended to the
// description) when it gave one.
static NSError* POXMakeError(int32_t code, NSString* op) {
    NSString* reason = POXNativeReason();
    NSString* description =
        reason ? [NSString stringWithFormat:@"pdf_oxide: %@ failed (error code %d): %@",
                                            op, code, reason]
               : [NSString stringWithFormat:@"pdf_oxide: %@ failed (error code %d)", op,
                                            code];
    NSMutableDictionary* info = [NSMutableDictionary dictionaryWithDictionary:@{
        NSLocalizedDescriptionKey : description,
        POXErrorOperationKey : op ?: @"",
    }];
    if (reason)
        info[NSLocalizedFailureReasonErrorKey] = reason;
    return [NSError errorWithDomain:POXErrorDomain code:code userInfo:info];
}

// The error for a call on a wrapper whose native handle is closed. It carries
// the C ABI's invalid-argument code (1), the code a NULL handle gets there.
static NSError* POXClosedError(NSString* op) {
    return [NSError
        errorWithDomain:POXErrorDomain
                   code:1
               userInfo:@{
                   NSLocalizedDescriptionKey : [NSString
                       stringWithFormat:@"pdf_oxide: %@ called after close", op],
                   POXErrorOperationKey : op ?: @""
               }];
}

// Guard for a call with an error channel: NO (and `error` set) when the
// handle is closed, so the call never passes NULL to the C ABI.
static BOOL POXCheckOpen(const void* handle, NSString* op, NSError** error) {
    if (handle)
        return YES;
    if (error)
        *error = POXClosedError(op);
    return NO;
}

// Whether the core would read `s` only up to a NUL inside it. (`UTF8String`
// passes the NUL on; a nil string is another guard's concern.)
static BOOL POXHasNUL(NSString* _Nullable s) {
    const char* utf8 = s.UTF8String;
    return utf8 != NULL &&
           strlen(utf8) != [s lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
}

// Guard for a string argument: NO (and `error` set, with the C ABI's
// invalid-argument code) when it has a NUL inside, which would cut it there.
static BOOL POXCheckString(NSString* _Nullable s, NSString* op, NSError** error) {
    if (!POXHasNUL(s))
        return YES;
    if (error)
        *error = [NSError
            errorWithDomain:POXErrorDomain
                       code:1
                   userInfo:@{
                       NSLocalizedDescriptionKey : [NSString
                           stringWithFormat:
                               @"pdf_oxide: %@ given a string with a NUL inside", op],
                       POXErrorOperationKey : op ?: @""
                   }];
    return NO;
}

static BOOL POXCheckStrings(NSArray<NSString*>* _Nullable strings, NSString* op,
                            NSError** error) {
    for (NSString* s in strings) {
        if (!POXCheckString(s, op, error))
            return NO;
    }
    return YES;
}

// Guard for a call with no error channel (a scalar getter): a closed handle
// raises, so the getter never answers {0, 0}, 0 or NO for a closed wrapper.
static void POXRequireOpen(const void* handle, NSString* op) {
    if (!handle)
        [NSException raise:NSInternalInconsistencyException
                    format:@"pdf_oxide: %@ called after close", op];
}

// Copy an owned byte buffer into NSData and free it via free_bytes (defined
// later); forward-declared so document-level byte returns can use it.
static NSData* _Nullable POXTakeBytes(uint8_t* p, NSUInteger len, int32_t code,
                                      NSString* op, NSError** error);

// Copy a C string return into NSString and free it via free_string.
static NSString* _Nullable POXTakeString(char* s, int32_t code, NSString* op,
                                         NSError** error) {
    if (s == NULL) {
        if (error)
            *error = POXMakeError(code, op);
        return nil;
    }
    NSString* out = [NSString stringWithUTF8String:s];
    free_string(s);
    return out;
}

// Private initializer used by -[POXDocument pageAtIndex:].
@interface POXPage ()
- (instancetype)initWithDocument:(POXDocument*)document index:(NSInteger)index;
@end

// Phase-6 private handle-taking initializers (used before the @implementation).
// `POX_handle` exposes the raw native pointer to sibling Phase-6 types in this
// translation unit (signing helpers, addTimestamp).
@interface POXCertificate ()
- (instancetype)initWithHandle:(void*)handle;
- (void*)POX_handle;
@end
@interface POXTimestamp ()
- (instancetype)initWithHandle:(void*)handle;
- (void*)POX_handle;
@end
@interface POXSignatureInfo ()
- (instancetype)initWithHandle:(FfiSignatureInfo*)handle;
@end
@interface POXDss ()
- (instancetype)initWithHandle:(void*)handle;
@end
@interface POXPdfAResults ()
- (instancetype)initWithHandle:(FfiPdfAResults*)handle;
@end
@interface POXUaResults ()
- (instancetype)initWithHandle:(FfiUaResults*)handle;
@end
@interface POXPdfXResults ()
- (instancetype)initWithHandle:(FfiPdfXResults*)handle;
@end

// Phase-7 private handle-taking initializers / handle accessors.
@interface POXBarcode ()
- (instancetype)initWithHandle:(FfiBarcodeImage*)handle;
- (const FfiBarcodeImage*)POX_handle;
@end
@interface POXElementList ()
- (instancetype)initWithHandle:(FfiElementList*)handle;
@end

// ── Phase-1 element model types ──────────────────────────────────────────────

@interface POXChar ()
@property(nonatomic, readwrite) float ascent;
@property(nonatomic, readwrite) float descent;
@property(nonatomic, readwrite) float renderedAdvance;
@property(nonatomic, readwrite, copy, nullable) NSArray<NSNumber*>* matrix;
@property(nonatomic, readwrite) uint64_t sequence;
@property(nonatomic, readwrite, nullable) NSNumber* fontAscent;
@property(nonatomic, readwrite, nullable) NSNumber* fontDescent;
@property(nonatomic, readwrite, copy) NSArray<NSNumber*>* color;
@property(nonatomic, readwrite, copy, nullable) NSArray<NSNumber*>* strokeColor;
@property(nonatomic, readwrite) uint8_t renderMode;
- (instancetype)initWithCharacter:(uint32_t)character
                             bbox:(POXBbox)bbox
                         fontName:(NSString*)fontName
                         fontSize:(float)fontSize
                        synthetic:(BOOL)synthetic;
@end

@interface POXWord ()
- (instancetype)initWithText:(NSString*)text
                        bbox:(POXBbox)bbox
                    fontName:(NSString*)fontName
                    fontSize:(float)fontSize
                        bold:(BOOL)bold
                    sequence:(int64_t)sequence
             rotationDegrees:(float)rotation;
@end

@interface POXTextLine ()
- (instancetype)initWithText:(NSString*)text
                        bbox:(POXBbox)bbox
                   wordCount:(NSInteger)wordCount;
@end

@interface POXTable ()
- (instancetype)initWithRowCount:(NSInteger)rowCount
                        colCount:(NSInteger)colCount
                       hasHeader:(BOOL)hasHeader
                           cells:(NSArray<NSArray<NSString*>*>*)cells;
@end

// ── Phase-2 element model types ──────────────────────────────────────────────

@interface POXFont ()
- (instancetype)initWithName:(NSString*)name
                        type:(NSString*)type
                    encoding:(NSString*)encoding
                    embedded:(BOOL)embedded
                      subset:(BOOL)subset;
@property(nonatomic, readwrite) float size;
@end

@interface POXImage ()
- (instancetype)initWithWidth:(NSInteger)width
                       height:(NSInteger)height
             bitsPerComponent:(NSInteger)bitsPerComponent
                       format:(NSString*)format
                   colorspace:(NSString*)colorspace
                         data:(NSData*)data
                         bbox:(nullable NSValue*)bbox
                     rotation:(NSInteger)rotation
                       matrix:(NSArray<NSNumber*>*)matrix;
@end

// Read image `i`'s placement from `list`. The bbox is nil when the C call
// reports no placement with a zero error code; a nonzero code sets `error`
// and returns NO.
static BOOL POXReadImagePlacement(const FfiImageList* list, int32_t i, NSString* op,
                                  NSValue* _Nullable* _Nonnull bbox,
                                  NSInteger* rotation,
                                  NSArray<NSNumber*>* _Nullable* _Nonnull matrix,
                                  NSError** error) {
    int32_t c = 0;
    POXBbox b = {0, 0, 0, 0};
    BOOL hasBbox =
        pdf_oxide_image_get_bbox(list, i, &b.x, &b.y, &b.width, &b.height, &c);
    if (c != 0) {
        if (error)
            *error = POXMakeError(c, op);
        return NO;
    }
    *bbox = hasBbox ? [NSValue valueWithBytes:&b objCType:@encode(POXBbox)] : nil;
    int32_t rot = pdf_oxide_image_get_rotation(list, i, &c);
    if (c != 0) {
        if (error)
            *error = POXMakeError(c, op);
        return NO;
    }
    *rotation = rot;
    float m[6] = {0, 0, 0, 0, 0, 0};
    pdf_oxide_image_get_matrix(list, i, m, &c);
    if (c != 0) {
        if (error)
            *error = POXMakeError(c, op);
        return NO;
    }
    *matrix = @[ @(m[0]), @(m[1]), @(m[2]), @(m[3]), @(m[4]), @(m[5]) ];
    return YES;
}

@interface POXImageHandle ()
- (instancetype)initWithWidth:(NSInteger)width
                       height:(NSInteger)height
             bitsPerComponent:(NSInteger)bitsPerComponent
                   colorspace:(NSString*)colorspace
                         bbox:(POXBbox)bbox
                     rotation:(NSInteger)rotation
                       matrix:(NSArray<NSNumber*>*)matrix
                     isInline:(BOOL)isInline;
@end

@interface POXAnnotation ()
- (instancetype)initWithType:(NSString*)type
                     subtype:(NSString*)subtype
                     content:(NSString*)content
                      author:(NSString*)author
                        rect:(POXBbox)rect
                 borderWidth:(float)borderWidth;
@property(nonatomic, readwrite) uint32_t color;
@property(nonatomic, readwrite) int64_t creationDate;
@property(nonatomic, readwrite) int64_t modificationDate;
@property(nonatomic, readwrite) BOOL hidden;
@property(nonatomic, readwrite) BOOL markedDeleted;
@property(nonatomic, readwrite) BOOL printable;
@property(nonatomic, readwrite) BOOL readOnly;
@property(nonatomic, readwrite, copy, nullable) NSString* linkUri;
@property(nonatomic, readwrite, copy, nullable) NSString* iconName;
@property(nonatomic, readwrite, copy) NSArray<NSArray<NSNumber*>*>* quadPoints;
@end

@interface POXFormField ()
- (instancetype)initWithName:(NSString*)name
                       value:(NSString*)value
                        type:(NSString*)type
                    readonly:(BOOL)readonly
                    required:(BOOL)required;
@end

@interface POXDocumentInfo ()
- (instancetype)initWithDictionary:(NSDictionary*)dict;
@end

@interface POXPath ()
- (instancetype)initWithBbox:(POXBbox)bbox
                renderedBbox:(POXBbox)renderedBbox
                 strokeWidth:(float)strokeWidth
                   hasStroke:(BOOL)hasStroke
                     hasFill:(BOOL)hasFill
              operationCount:(NSInteger)operationCount;
@end

@interface POXSearchResult ()
- (instancetype)initWithText:(NSString*)text
                        page:(NSInteger)page
                        bbox:(POXBbox)bbox
                   spanBoxes:(NSArray<NSValue*>*)spanBoxes
              bboxFromGlyphs:(BOOL)bboxFromGlyphs;
@end

@interface POXRenderedImage ()
// Takes ownership of a non-null FfiRenderedImage handle; reads width/height/data
// eagerly. The handle is retained for -saveToPath: and freed on -close/-dealloc.
// A failed read frees the handle and returns nil with `error` set.
- (nullable instancetype)initWithHandle:(FfiRenderedImage*)handle
                                     op:(NSString*)op
                                  error:(NSError**)error;
@end

@implementation POXChar
- (instancetype)initWithCharacter:(uint32_t)character
                             bbox:(POXBbox)bbox
                         fontName:(NSString*)fontName
                         fontSize:(float)fontSize
                        synthetic:(BOOL)synthetic {
    if ((self = [super init])) {
        _character = character;
        _bbox = bbox;
        _fontName = [fontName copy];
        _fontSize = fontSize;
        _synthetic = synthetic;
        _color = @[ @0.0f, @0.0f, @0.0f ];
    }
    return self;
}
- (BOOL)isVisible {
    return _renderMode != 3 && _renderMode != 7;
}
@end

NSString* const POXWarningCategorySpecViolation = @"spec_violation";
NSString* const POXWarningCategoryToUnicodeMissing = @"to_unicode_missing";
NSString* const POXWarningCategoryXrefRecovery = @"xref_recovery";
NSString* const POXWarningCategoryOperatorCapExceeded = @"operator_cap_exceeded";
NSString* const POXWarningCategoryType3Font = @"type3_font";
NSString* const POXWarningCategoryEofPremature = @"eof_premature";
NSString* const POXWarningCategoryEncryption = @"encryption";
NSString* const POXWarningCategoryFont = @"font";

@implementation POXWarning
- (instancetype)initWithCategory:(NSString*)category
                            page:(NSNumber*)page
                         message:(NSString*)message
                     specSection:(NSString*)specSection {
    if ((self = [super init])) {
        _category = [category copy];
        _page = page;
        _message = [message copy];
        _specSection = [specSection copy];
    }
    return self;
}

- (BOOL)isDocumentScoped {
    return _page == nil;
}

- (NSString*)description {
    return _page == nil ? [NSString stringWithFormat:@"[%@] %@", _category, _message]
                        : [NSString stringWithFormat:@"[%@] p%@: %@", _category, _page,
                                                     _message];
}

// JSON is the right WIRE format across the ABI — it is the frozen contract, and
// fields can be added without touching a C signature. It is the wrong API
// format, so the parse happens here rather than in every application.
//
// NSJSONSerialization ships with Foundation, so this adds no dependency.
+ (NSArray<POXWarning*>*)parseList:(NSString*)json error:(NSError**)error {
    // Every "nothing to report" shape is an empty array and not an error: a
    // clean document is the common case, and a caller who learns to ignore the
    // error here stops noticing the real ones.
    if (json == nil || json.length == 0 || [json isEqualToString:@"[]"] ||
        [json isEqualToString:@"null"]) {
        return @[];
    }
    NSData* data = [json dataUsingEncoding:NSUTF8StringEncoding];
    NSError* jsonError = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:data
                                                options:0
                                                  error:&jsonError];
    if (parsed == nil) {
        if (error)
            *error = jsonError;
        return nil;
    }
    if (![parsed isKindOfClass:[NSArray class]]) {
        if (error) {
            *error =
                [NSError errorWithDomain:@"fyi.oxide.pdf"
                                    code:-1
                                userInfo:@{
                                    NSLocalizedDescriptionKey :
                                        @"structured warnings: expected a JSON array"
                                }];
        }
        return nil;
    }
    NSMutableArray<POXWarning*>* out =
        [NSMutableArray arrayWithCapacity:[(NSArray*)parsed count]];
    for (id entry in (NSArray*)parsed) {
        if (![entry isKindOfClass:[NSDictionary class]]) {
            continue;
        }
        NSDictionary* e = entry;
        id category = e[@"category"];
        id page = e[@"page"];
        id message = e[@"message"];
        id specSection = e[@"spec_section"];
        [out addObject:[[POXWarning alloc]
                           initWithCategory:[category isKindOfClass:[NSString class]]
                                                ? category
                                                : @""
                                       page:[page isKindOfClass:[NSNumber class]] ? page
                                                                                  : nil
                                    message:[message isKindOfClass:[NSString class]]
                                                ? message
                                                : @""
                                specSection:[specSection isKindOfClass:[NSString class]]
                                                ? specSection
                                                : nil]];
    }
    return out;
}
@end

@implementation POXWord
- (instancetype)initWithText:(NSString*)text
                        bbox:(POXBbox)bbox
                    fontName:(NSString*)fontName
                    fontSize:(float)fontSize
                        bold:(BOOL)bold
                    sequence:(int64_t)sequence
             rotationDegrees:(float)rotation {
    if ((self = [super init])) {
        _text = [text copy];
        _bbox = bbox;
        _fontName = [fontName copy];
        _fontSize = fontSize;
        _bold = bold;
        _sequence = sequence;
        _rotationDegrees = rotation;
    }
    return self;
}
@end

@implementation POXTextLine
- (instancetype)initWithText:(NSString*)text
                        bbox:(POXBbox)bbox
                   wordCount:(NSInteger)wordCount {
    if ((self = [super init])) {
        _text = [text copy];
        _bbox = bbox;
        _wordCount = wordCount;
    }
    return self;
}
@end

@implementation POXTable {
    NSArray<NSArray<NSString*>*>* _cells;
}
- (instancetype)initWithRowCount:(NSInteger)rowCount
                        colCount:(NSInteger)colCount
                       hasHeader:(BOOL)hasHeader
                           cells:(NSArray<NSArray<NSString*>*>*)cells {
    if ((self = [super init])) {
        _rowCount = rowCount;
        _colCount = colCount;
        _hasHeader = hasHeader;
        _cells = [cells copy];
    }
    return self;
}
- (NSString*)cellTextAtRow:(NSInteger)row col:(NSInteger)col {
    if (row < 0 || row >= (NSInteger)_cells.count)
        return nil;
    NSArray<NSString*>* r = _cells[row];
    if (col < 0 || col >= (NSInteger)r.count)
        return nil;
    return r[col];
}
@end

@implementation POXFont
- (instancetype)initWithName:(NSString*)name
                        type:(NSString*)type
                    encoding:(NSString*)encoding
                    embedded:(BOOL)embedded
                      subset:(BOOL)subset {
    if ((self = [super init])) {
        _name = [name copy];
        _type = [type copy];
        _encoding = [encoding copy];
        _embedded = embedded;
        _subset = subset;
    }
    return self;
}
@end

@implementation POXImageHandle
- (instancetype)initWithWidth:(NSInteger)width
                       height:(NSInteger)height
             bitsPerComponent:(NSInteger)bitsPerComponent
                   colorspace:(NSString*)colorspace
                         bbox:(POXBbox)bbox
                     rotation:(NSInteger)rotation
                       matrix:(NSArray<NSNumber*>*)matrix
                     isInline:(BOOL)isInline {
    if ((self = [super init])) {
        _width = width;
        _height = height;
        _bitsPerComponent = bitsPerComponent;
        _colorspace = [colorspace copy];
        _bbox = bbox;
        _rotation = rotation;
        _matrix = [matrix copy];
        _isInline = isInline;
    }
    return self;
}
@end

@implementation POXImage
- (instancetype)initWithWidth:(NSInteger)width
                       height:(NSInteger)height
             bitsPerComponent:(NSInteger)bitsPerComponent
                       format:(NSString*)format
                   colorspace:(NSString*)colorspace
                         data:(NSData*)data
                         bbox:(nullable NSValue*)bbox
                     rotation:(NSInteger)rotation
                       matrix:(NSArray<NSNumber*>*)matrix {
    if ((self = [super init])) {
        _width = width;
        _height = height;
        _bitsPerComponent = bitsPerComponent;
        _format = [format copy];
        _colorspace = [colorspace copy];
        _data = [data copy];
        _bbox = bbox;
        _rotation = rotation;
        _matrix = [matrix copy];
    }
    return self;
}
@end

@implementation POXAnnotation
- (instancetype)initWithType:(NSString*)type
                     subtype:(NSString*)subtype
                     content:(NSString*)content
                      author:(NSString*)author
                        rect:(POXBbox)rect
                 borderWidth:(float)borderWidth {
    if ((self = [super init])) {
        _type = [type copy];
        _subtype = [subtype copy];
        _content = [content copy];
        _author = [author copy];
        _rect = rect;
        _borderWidth = borderWidth;
        _quadPoints = @[];
    }
    return self;
}
@end

// A JSON string value, or nil for JSON null / an absent key.
static NSString* _Nullable POXJsonString(id value) {
    return [value isKindOfClass:[NSString class]] ? [value copy] : nil;
}

@implementation POXDocumentInfo
- (instancetype)initWithDictionary:(NSDictionary*)dict {
    if ((self = [super init])) {
        _title = POXJsonString(dict[@"title"]);
        _author = POXJsonString(dict[@"author"]);
        _subject = POXJsonString(dict[@"subject"]);
        _keywords = POXJsonString(dict[@"keywords"]);
        _creator = POXJsonString(dict[@"creator"]);
        _producer = POXJsonString(dict[@"producer"]);
        _creationDate = POXJsonString(dict[@"creation_date"]);
        _modificationDate = POXJsonString(dict[@"mod_date"]);
    }
    return self;
}
@end

@implementation POXFormField
- (instancetype)initWithName:(NSString*)name
                       value:(NSString*)value
                        type:(NSString*)type
                    readonly:(BOOL)readonly
                    required:(BOOL)required {
    if ((self = [super init])) {
        _name = [name copy];
        _value = [value copy];
        _type = [type copy];
        _readonly = readonly;
        _required = required;
    }
    return self;
}
@end

@implementation POXPath
- (instancetype)initWithBbox:(POXBbox)bbox
                renderedBbox:(POXBbox)renderedBbox
                 strokeWidth:(float)strokeWidth
                   hasStroke:(BOOL)hasStroke
                     hasFill:(BOOL)hasFill
              operationCount:(NSInteger)operationCount {
    if ((self = [super init])) {
        _bbox = bbox;
        _renderedBbox = renderedBbox;
        _strokeWidth = strokeWidth;
        _hasStroke = hasStroke;
        _hasFill = hasFill;
        _operationCount = operationCount;
    }
    return self;
}
@end

@implementation POXSearchResult
- (instancetype)initWithText:(NSString*)text
                        page:(NSInteger)page
                        bbox:(POXBbox)bbox
                   spanBoxes:(NSArray<NSValue*>*)spanBoxes
              bboxFromGlyphs:(BOOL)bboxFromGlyphs {
    if ((self = [super init])) {
        _text = [text copy];
        _page = page;
        _bbox = bbox;
        _spanBoxes = [spanBoxes copy];
        _bboxFromGlyphs = bboxFromGlyphs;
    }
    return self;
}
@end

@implementation POXRenderedImage {
    FfiRenderedImage* _handle;
}
// Takes ownership of `handle` and reads width, height and data. A failed read
// frees the handle and returns nil with `error` set, rather than an image of
// size 0 or with no bytes. A NULL buffer with a success code is an empty image.
- (instancetype)initWithHandle:(FfiRenderedImage*)handle
                            op:(NSString*)op
                         error:(NSError**)error {
    int32_t c = 0;
    int32_t width = pdf_get_rendered_image_width(handle, &c);
    int32_t height = c == 0 ? pdf_get_rendered_image_height(handle, &c) : 0;
    int32_t dataLen = 0;
    uint8_t* p = c == 0 ? pdf_get_rendered_image_data(handle, &dataLen, &c) : NULL;
    if (c != 0 || dataLen < 0 || (!p && dataLen != 0)) {
        if (p)
            free_bytes(p);
        pdf_rendered_image_free(handle);
        if (error)
            *error = POXMakeError(c, op);
        return nil;
    }
    if ((self = [super init])) {
        _handle = handle;
        _width = width;
        _height = height;
        _data = p ? [NSData dataWithBytes:p length:(NSUInteger)dataLen] : [NSData data];
    } else {
        pdf_rendered_image_free(handle);
    }
    if (p)
        free_bytes(p);
    return self;
}
- (BOOL)saveToPath:(NSString*)path error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"RenderedImage.saveToPath", error))
        return NO;
    if (!POXCheckString(path, @"RenderedImage.saveToPath", error))
        return NO;
    int32_t code = 0;
    if (pdf_save_rendered_image(_handle, path.UTF8String, &code) != 0) {
        if (error)
            *error = POXMakeError(code, @"saveRenderedImage");
        return NO;
    }
    return YES;
}
- (void)close {
    if (_handle) {
        pdf_rendered_image_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_rendered_image_free(_handle);
}
@end

@implementation POXDocument {
    PdfDocument* _handle;
}

+ (instancetype)openPath:(NSString*)path error:(NSError**)error {
    if (!POXCheckString(path, @"open", error))
        return nil;
    int32_t code = 0;
    PdfDocument* h = pdf_document_open(path.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"open");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)openFromBytes:(NSData*)data error:(NSError**)error {
    int32_t code = 0;
    PdfDocument* h = pdf_document_open_from_bytes(data.bytes, data.length, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"openFromBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)openWithPassword:(NSString*)path
                        password:(NSString*)password
                           error:(NSError**)error {
    if (!POXCheckString(path, @"openWithPassword", error) ||
        !POXCheckString(password, @"openWithPassword", error))
        return nil;
    int32_t code = 0;
    PdfDocument* h =
        pdf_document_open_with_password(path.UTF8String, password.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"openWithPassword");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(PdfDocument*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (void)dealloc {
    if (_handle)
        pdf_document_free(_handle);
}

- (NSInteger)pageCountError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageCountError", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_get_page_count(_handle, &code);
    if (n < 0) {
        if (error)
            *error = POXMakeError(code, @"pageCount");
        return -1;
    }
    return n;
}

- (POXVersion)version {
    POXRequireOpen(_handle, @"Document.version");
    POXVersion v = {0, 0};
    pdf_document_get_version(_handle, &v.major, &v.minor);
    return v;
}

- (BOOL)isEncrypted {
    POXRequireOpen(_handle, @"Document.isEncrypted");
    return pdf_document_is_encrypted(_handle);
}
- (BOOL)hasStructureTree {
    POXRequireOpen(_handle, @"Document.hasStructureTree");
    return pdf_document_has_structure_tree(_handle);
}

- (NSString*)extractText:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractText", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_extract_text(_handle, (int32_t)page, &code), code,
                         @"extractText", error);
}
- (NSString*)toPlainText:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toPlainText", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_plain_text(_handle, (int32_t)page, &code),
                         code, @"toPlainText", error);
}
- (NSString*)toMarkdown:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toMarkdown", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_markdown(_handle, (int32_t)page, &code), code,
                         @"toMarkdown", error);
}
- (NSString*)toHtml:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toHtml", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_html(_handle, (int32_t)page, &code), code,
                         @"toHtml", error);
}
- (NSString*)toMarkdownAllWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toMarkdownAllWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_markdown_all(_handle, &code), code,
                         @"toMarkdownAll", error);
}
- (NSString*)toHtmlAllWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toHtmlAllWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_html_all(_handle, &code), code, @"toHtmlAll",
                         error);
}
- (NSString*)toPlainTextAllWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toPlainTextAllWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_plain_text_all(_handle, &code), code,
                         @"toPlainTextAll", error);
}
- (BOOL)authenticate:(NSString*)password error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.authenticate", error))
        return NO;
    if (!POXCheckString(password, @"Document.authenticate", error))
        return NO;
    int32_t code = 0;
    bool ok = pdf_document_authenticate(_handle, password.UTF8String, &code);
    if (!ok && code != 0) {
        if (error)
            *error = POXMakeError(code, @"authenticate");
    }
    return ok ? YES : NO;
}
- (POXPage*)pageAtIndex:(NSInteger)index {
    return [[POXPage alloc] initWithDocument:self index:index];
}
- (NSString*)extractStructuredJson:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractStructuredJson", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(
        pdf_document_extract_structured_to_json(_handle, (int32_t)page, &code), code,
        @"extractStructuredJson", error);
}

// ── Whole-list records ──────────────────────────────────────────────────────
// pdf_oxide_*_list_records answer every word, character, line or table of a
// list in one call: an array of plain structs whose strings are borrowed from
// the list (pointer and length, no NUL) until it is freed.

// A string borrowed from a list; @"" for an absent one (a table cell past the
// end of its row), as the per-field getter's failed read gave.
static NSString* POXBorrowedString(PdfOxideStr s) {
    if (s.ptr == NULL)
        return @"";
    NSString* out = [[NSString alloc] initWithBytes:s.ptr
                                             length:s.len
                                           encoding:NSUTF8StringEncoding];
    return out ?: @"";
}

static NSArray<NSNumber*>* POXFloats(const float* v, int n) {
    NSMutableArray<NSNumber*>* out = [NSMutableArray arrayWithCapacity:n];
    for (int k = 0; k < n; ++k)
        [out addObject:@(v[k])];
    return out;
}

// The characters of a list, read in one call; frees the list. Nil with
// `error` set when the read fails.
static NSArray<POXChar*>* _Nullable POXCharsFromList(FfiCharList* list, NSString* op,
                                                     NSError** error) {
    int32_t n = 0, code = 0;
    const PdfOxideCharRecord* recs = pdf_oxide_char_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_char_list_free(list);
        if (error)
            *error = POXMakeError(code, op);
        return nil;
    }
    NSMutableArray<POXChar*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        const PdfOxideCharRecord* r = &recs[i];
        POXBbox bbox = {r->x, r->y, r->width, r->height};
        POXChar* pc = [[POXChar alloc] initWithCharacter:r->character
                                                    bbox:bbox
                                                fontName:POXBorrowedString(r->font_name)
                                                fontSize:r->font_size
                                               synthetic:(r->synthetic ? YES : NO)];
        pc.ascent = r->ascent;
        pc.descent = r->descent;
        pc.renderedAdvance = r->rendered_advance;
        pc.sequence = r->sequence;
        if (r->has_matrix)
            pc.matrix = POXFloats(r->matrix, 6);
        if (r->has_font_ascent)
            pc.fontAscent = @(r->font_ascent);
        if (r->has_font_descent)
            pc.fontDescent = @(r->font_descent);
        pc.color = POXFloats(r->color, 3);
        if (r->has_stroke_color)
            pc.strokeColor = POXFloats(r->stroke_color, 3);
        pc.renderMode = r->render_mode;
        [out addObject:pc];
    }
    pdf_oxide_char_list_free(list);
    return out;
}

// The words of a list, read in one call; frees the list.
static NSArray<POXWord*>* _Nullable POXWordsFromList(FfiWordList* list, NSString* op,
                                                     NSError** error) {
    int32_t n = 0, code = 0;
    const PdfOxideWordRecord* recs = pdf_oxide_word_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_word_list_free(list);
        if (error)
            *error = POXMakeError(code, op);
        return nil;
    }
    NSMutableArray<POXWord*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        const PdfOxideWordRecord* r = &recs[i];
        POXBbox bbox = {r->x, r->y, r->width, r->height};
        [out addObject:[[POXWord alloc]
                              initWithText:POXBorrowedString(r->text)
                                      bbox:bbox
                                  fontName:POXBorrowedString(r->font_name)
                                  fontSize:r->font_size
                                      bold:(r->is_bold ? YES : NO)sequence:r->sequence
                           rotationDegrees:r->rotation_degrees]];
    }
    pdf_oxide_word_list_free(list);
    return out;
}

// The lines of a list, read in one call; frees the list.
static NSArray<POXTextLine*>* _Nullable POXLinesFromList(FfiTextLineList* list,
                                                         NSString* op,
                                                         NSError** error) {
    int32_t n = 0, code = 0;
    const PdfOxideLineRecord* recs = pdf_oxide_line_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_line_list_free(list);
        if (error)
            *error = POXMakeError(code, op);
        return nil;
    }
    NSMutableArray<POXTextLine*>* out =
        [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        const PdfOxideLineRecord* r = &recs[i];
        POXBbox bbox = {r->x, r->y, r->width, r->height};
        [out addObject:[[POXTextLine alloc] initWithText:POXBorrowedString(r->text)
                                                    bbox:bbox
                                               wordCount:r->word_count]];
    }
    pdf_oxide_line_list_free(list);
    return out;
}

// The tables of a list, cells included, read in one call; frees the list.
static NSArray<POXTable*>* _Nullable POXTablesFromList(FfiTableList* list, NSString* op,
                                                       NSError** error) {
    int32_t n = 0, code = 0;
    const PdfOxideTableRecord* recs = pdf_oxide_table_list_records(list, &n, &code);
    if (code != 0) {
        pdf_oxide_table_list_free(list);
        if (error)
            *error = POXMakeError(code, op);
        return nil;
    }
    NSMutableArray<POXTable*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        const PdfOxideTableRecord* t = &recs[i];
        int32_t rowCount = t->row_count, colCount = t->col_count;
        NSMutableArray<NSArray<NSString*>*>* cells =
            [NSMutableArray arrayWithCapacity:(rowCount < 0 ? 0 : rowCount)];
        for (int32_t r = 0; r < rowCount; ++r) {
            NSMutableArray<NSString*>* row =
                [NSMutableArray arrayWithCapacity:(colCount < 0 ? 0 : colCount)];
            for (int32_t col = 0; col < colCount; ++col)
                [row addObject:POXBorrowedString(t->cells[(size_t)r * colCount + col])];
            [cells addObject:row];
        }
        [out addObject:[[POXTable alloc]
                           initWithRowCount:rowCount
                                   colCount:colCount
                                  hasHeader:(t->has_header ? YES : NO)cells:cells]];
    }
    pdf_oxide_table_list_free(list);
    return out;
}

- (NSArray<POXChar*>*)extractChars:(NSInteger)page error:(NSError**)error {
    return [self extractChars:page readingOrder:POXReadingOrderTopToBottom error:error];
}

- (NSArray<POXChar*>*)extractChars:(NSInteger)page
                      readingOrder:(POXReadingOrder)order
                             error:(NSError**)error {
    return [self extractChars:page readingOrder:order useToUnicode:YES error:error];
}

- (NSArray<POXChar*>*)extractChars:(NSInteger)page
                      readingOrder:(POXReadingOrder)order
                      useToUnicode:(BOOL)useToUnicode
                             error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractChars", error))
        return nil;
    int32_t code = 0;
    FfiCharList* list = pdf_document_extract_chars_with_options(
        _handle, (int32_t)page, order, useToUnicode ? true : false, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractChars");
        return nil;
    }
    return POXCharsFromList(list, @"extractChars", error);
}

- (NSArray<POXWord*>*)extractWords:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractWords", error))
        return nil;
    int32_t code = 0;
    FfiWordList* list = pdf_document_extract_words(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractWords");
        return nil;
    }
    return POXWordsFromList(list, @"extractWords", error);
}

- (NSArray<POXTextLine*>*)extractTextLines:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractTextLines", error))
        return nil;
    int32_t code = 0;
    FfiTextLineList* list =
        pdf_document_extract_text_lines(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractTextLines");
        return nil;
    }
    return POXLinesFromList(list, @"extractTextLines", error);
}

- (NSArray<POXTable*>*)extractTables:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractTables", error))
        return nil;
    int32_t code = 0;
    FfiTableList* list = pdf_document_extract_tables(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractTables");
        return nil;
    }
    return POXTablesFromList(list, @"extractTables", error);
}

- (NSArray<POXFont*>*)embeddedFonts:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.embeddedFonts", error))
        return nil;
    int32_t code = 0;
    FfiFontList* list = pdf_document_get_embedded_fonts(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"embeddedFonts");
        return nil;
    }
    int32_t n = pdf_oxide_font_count(list);
    NSMutableArray<POXFont*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* name =
            POXTakeString(pdf_oxide_font_get_name(list, i, &c), c, @"fontName", NULL);
        NSString* type =
            POXTakeString(pdf_oxide_font_get_type(list, i, &c), c, @"fontType", NULL);
        NSString* encoding = POXTakeString(pdf_oxide_font_get_encoding(list, i, &c), c,
                                           @"fontEncoding", NULL);
        bool embedded = pdf_oxide_font_is_embedded(list, i, &c) != 0;
        bool subset = pdf_oxide_font_is_subset(list, i, &c) != 0;
        float size = pdf_oxide_font_get_size(list, i, &c);
        POXFont* f = [[POXFont alloc]
            initWithName:(name ?: @"")
                    type:(type ?: @"")encoding:(encoding ?: @"")embedded
                        :(embedded ? YES : NO)subset:(subset ? YES : NO)];
        f.size = size;
        [out addObject:f];
    }
    pdf_oxide_font_list_free(list);
    return out;
}

- (NSString*)embeddedFontsJson:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.embeddedFontsJson", error))
        return nil;
    int32_t code = 0;
    FfiFontList* list = pdf_document_get_embedded_fonts(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"embeddedFontsJson");
        return nil;
    }
    NSString* json = POXTakeString(pdf_oxide_fonts_to_json(list, &code), code,
                                   @"fontsToJson", error);
    pdf_oxide_font_list_free(list);
    return json;
}

- (NSArray<POXImageHandle*>*)pageImageHandles:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageImageHandles", error))
        return nil;
    int32_t code = 0;
    FfiImageHandleList* list =
        pdf_document_get_image_handles(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"pageImageHandles");
        return nil;
    }
    int32_t n = pdf_oxide_image_handle_count(list);
    NSMutableArray<POXImageHandle*>* out =
        [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        int32_t width = pdf_oxide_image_handle_get_width(list, i, &c);
        if (c == 0) {
            int32_t height = pdf_oxide_image_handle_get_height(list, i, &c);
            int32_t bpc =
                c == 0 ? pdf_oxide_image_handle_get_bits_per_component(list, i, &c) : 0;
            NSString* colorspace =
                c == 0
                    ? POXTakeString(pdf_oxide_image_handle_get_colorspace(list, i, &c),
                                    c, @"pageImageHandles", NULL)
                    : nil;
            POXBbox b = {0, 0, 0, 0};
            if (c == 0)
                pdf_oxide_image_handle_get_bbox(list, i, &b.x, &b.y, &b.width,
                                                &b.height, &c);
            int32_t rotation =
                c == 0 ? pdf_oxide_image_handle_get_rotation(list, i, &c) : 0;
            float m[6] = {0, 0, 0, 0, 0, 0};
            if (c == 0)
                pdf_oxide_image_handle_get_matrix(list, i, m, &c);
            bool isInline =
                c == 0 ? pdf_oxide_image_handle_is_inline(list, i, &c) : false;
            if (c == 0) {
                [out addObject:[[POXImageHandle alloc]
                                      initWithWidth:width
                                             height:height
                                   bitsPerComponent:bpc
                                         colorspace:(colorspace ?: @"")bbox:b
                                           rotation:rotation
                                             matrix:@[
                                                 @(m[0]), @(m[1]), @(m[2]), @(m[3]),
                                                 @(m[4]), @(m[5])
                                             ]
                                           isInline:isInline]];
                continue;
            }
        }
        pdf_oxide_image_handle_list_free(list);
        if (error)
            *error = POXMakeError(c, @"pageImageHandles");
        return nil;
    }
    pdf_oxide_image_handle_list_free(list);
    return out;
}

- (NSArray<POXImage*>*)embeddedImages:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.embeddedImages", error))
        return nil;
    int32_t code = 0;
    FfiImageList* list =
        pdf_document_get_embedded_images(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"embeddedImages");
        return nil;
    }
    int32_t n = pdf_oxide_image_count(list);
    NSMutableArray<POXImage*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        int32_t width = pdf_oxide_image_get_width(list, i, &c);
        int32_t height = pdf_oxide_image_get_height(list, i, &c);
        int32_t bpc = pdf_oxide_image_get_bits_per_component(list, i, &c);
        NSString* format = POXTakeString(pdf_oxide_image_get_format(list, i, &c), c,
                                         @"imageFormat", NULL);
        NSString* colorspace = POXTakeString(
            pdf_oxide_image_get_colorspace(list, i, &c), c, @"imageColorspace", NULL);
        int32_t dataLen = 0;
        uint8_t* p = pdf_oxide_image_get_data(list, i, &dataLen, &c);
        NSData* data =
            p ? [NSData dataWithBytes:p length:(dataLen < 0 ? 0 : (NSUInteger)dataLen)]
              : [NSData data];
        if (p)
            free_bytes(p);
        NSValue* bbox = nil;
        NSInteger rotation = 0;
        NSArray<NSNumber*>* matrix = nil;
        if (!POXReadImagePlacement(list, i, @"embeddedImages", &bbox, &rotation,
                                   &matrix, error)) {
            pdf_oxide_image_list_free(list);
            return nil;
        }
        [out addObject:[[POXImage alloc] initWithWidth:width
                                                height:height
                                      bitsPerComponent:bpc
                                                format:(format ?: @"")colorspace
                                                      :(colorspace ?: @"")data:data
                                                  bbox:bbox
                                              rotation:rotation
                                                matrix:matrix]];
    }
    pdf_oxide_image_list_free(list);
    return out;
}

- (NSArray<POXAnnotation*>*)pageAnnotations:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageAnnotations", error))
        return nil;
    int32_t code = 0;
    FfiAnnotationList* list =
        pdf_document_get_page_annotations(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"pageAnnotations");
        return nil;
    }
    int32_t n = pdf_oxide_annotation_count(list);
    NSMutableArray<POXAnnotation*>* out =
        [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* type = POXTakeString(pdf_oxide_annotation_get_type(list, i, &c), c,
                                       @"annotationType", NULL);
        NSString* subtype = POXTakeString(pdf_oxide_annotation_get_subtype(list, i, &c),
                                          c, @"annotationSubtype", NULL);
        NSString* content = POXTakeString(pdf_oxide_annotation_get_content(list, i, &c),
                                          c, @"annotationContent", NULL);
        NSString* author = POXTakeString(pdf_oxide_annotation_get_author(list, i, &c),
                                         c, @"annotationAuthor", NULL);
        float x = 0, y = 0, w = 0, h = 0;
        pdf_oxide_annotation_get_rect(list, i, &x, &y, &w, &h, &c);
        float borderWidth = pdf_oxide_annotation_get_border_width(list, i, &c);
        POXBbox rect = {x, y, w, h};
        POXAnnotation* a = [[POXAnnotation alloc]
            initWithType:(type ?: @"")
                 subtype:(subtype ?: @"")content:(content ?: @"")author
                        :(author ?: @"")rect:rect
             borderWidth:borderWidth];
        a.color = pdf_oxide_annotation_get_color(list, i, &c);
        a.creationDate = pdf_oxide_annotation_get_creation_date(list, i, &c);
        a.modificationDate = pdf_oxide_annotation_get_modification_date(list, i, &c);
        a.hidden = pdf_oxide_annotation_is_hidden(list, i, &c) ? YES : NO;
        a.markedDeleted =
            pdf_oxide_annotation_is_marked_deleted(list, i, &c) ? YES : NO;
        a.printable = pdf_oxide_annotation_is_printable(list, i, &c) ? YES : NO;
        a.readOnly = pdf_oxide_annotation_is_read_only(list, i, &c) ? YES : NO;
        a.linkUri = POXTakeString(pdf_oxide_link_annotation_get_uri(list, i, &c), c,
                                  @"linkUri", NULL);
        a.iconName = POXTakeString(pdf_oxide_text_annotation_get_icon_name(list, i, &c),
                                   c, @"iconName", NULL);
        int32_t quadCount =
            pdf_oxide_highlight_annotation_get_quad_points_count(list, i, &c);
        if (quadCount > 0) {
            NSMutableArray<NSArray<NSNumber*>*>* quads =
                [NSMutableArray arrayWithCapacity:(NSUInteger)quadCount];
            for (int32_t q = 0; q < quadCount; ++q) {
                float x1 = 0, y1 = 0, x2 = 0, y2 = 0, x3 = 0, y3 = 0, x4 = 0, y4 = 0;
                pdf_oxide_highlight_annotation_get_quad_point(
                    list, i, q, &x1, &y1, &x2, &y2, &x3, &y3, &x4, &y4, &c);
                [quads addObject:@[
                    @(x1), @(y1), @(x2), @(y2), @(x3), @(y3), @(x4), @(y4)
                ]];
            }
            a.quadPoints = quads;
        }
        [out addObject:a];
    }
    pdf_oxide_annotation_list_free(list);
    return out;
}

- (NSString*)annotationsJson:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.annotationsJson", error))
        return nil;
    int32_t code = 0;
    FfiAnnotationList* list =
        pdf_document_get_page_annotations(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"annotationsJson");
        return nil;
    }
    NSString* json = POXTakeString(pdf_oxide_annotations_to_json(list, &code), code,
                                   @"annotationsToJson", error);
    pdf_oxide_annotation_list_free(list);
    return json;
}

- (NSArray<POXPath*>*)extractPaths:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractPaths", error))
        return nil;
    int32_t code = 0;
    FfiPathList* list = pdf_document_extract_paths(_handle, (int32_t)page, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractPaths");
        return nil;
    }
    int32_t n = pdf_oxide_path_count(list);
    NSMutableArray<POXPath*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        float x = 0, y = 0, w = 0, h = 0;
        pdf_oxide_path_get_bbox(list, i, &x, &y, &w, &h, &c);
        float rx = 0, ry = 0, rw = 0, rh = 0;
        pdf_oxide_path_get_rendered_bbox(list, i, &rx, &ry, &rw, &rh, &c);
        float strokeWidth = pdf_oxide_path_get_stroke_width(list, i, &c);
        bool hasStroke = pdf_oxide_path_has_stroke(list, i, &c);
        bool hasFill = pdf_oxide_path_has_fill(list, i, &c);
        int32_t operationCount = pdf_oxide_path_get_operation_count(list, i, &c);
        POXBbox bbox = {x, y, w, h};
        POXBbox renderedBbox = {rx, ry, rw, rh};
        [out addObject:[[POXPath alloc] initWithBbox:bbox
                                        renderedBbox:renderedBbox
                                         strokeWidth:strokeWidth
                                           hasStroke:(hasStroke ? YES : NO)hasFill
                                                    :(hasFill ? YES : NO)operationCount
                                                    :operationCount]];
    }
    pdf_oxide_path_list_free(list);
    return out;
}

// Marshal a FfiSearchResults handle into an array of POXSearchResult, then free it.
// A failed read of a result's run boxes sets `error` and answers nil.
static NSArray<POXSearchResult*>* _Nullable POXTakeSearchResults(FfiSearchResults* list,
                                                                 NSError** error) {
    int32_t n = pdf_oxide_search_result_count(list);
    NSMutableArray<POXSearchResult*>* out =
        [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* text = POXTakeString(pdf_oxide_search_result_get_text(list, i, &c), c,
                                       @"searchResultText", NULL);
        int32_t resultPage = pdf_oxide_search_result_get_page(list, i, &c);
        float x = 0, y = 0, w = 0, h = 0;
        pdf_oxide_search_result_get_bbox(list, i, &x, &y, &w, &h, &c);
        POXBbox bbox = {x, y, w, h};
        c = 0;
        int32_t nb = pdf_oxide_search_result_get_span_box_count(list, i, &c);
        if (c != 0) {
            pdf_oxide_search_result_free(list);
            if (error)
                *error = POXMakeError(c, @"searchResultSpanBoxCount");
            return nil;
        }
        NSMutableArray<NSValue*>* boxes =
            [NSMutableArray arrayWithCapacity:(nb < 0 ? 0 : nb)];
        for (int32_t b = 0; b < nb; ++b) {
            POXBbox s = {0, 0, 0, 0};
            pdf_oxide_search_result_get_span_box(list, i, b, &s.x, &s.y, &s.width,
                                                 &s.height, &c);
            if (c != 0) {
                pdf_oxide_search_result_free(list);
                if (error)
                    *error = POXMakeError(c, @"searchResultSpanBox");
                return nil;
            }
            [boxes addObject:[NSValue valueWithBytes:&s objCType:@encode(POXBbox)]];
        }
        bool measured = pdf_oxide_search_result_get_bbox_from_glyphs(list, i, &c);
        if (c != 0) {
            pdf_oxide_search_result_free(list);
            if (error)
                *error = POXMakeError(c, @"searchResultBboxFromGlyphs");
            return nil;
        }
        [out addObject:[[POXSearchResult alloc] initWithText:(text ?: @"")
                                                        page:resultPage
                                                        bbox:bbox
                                                   spanBoxes:boxes
                                              bboxFromGlyphs:(measured ? YES : NO)]];
    }
    pdf_oxide_search_result_free(list);
    return out;
}

- (NSArray<POXSearchResult*>*)search:(NSInteger)page
                                term:(NSString*)term
                       caseSensitive:(BOOL)caseSensitive
                               error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.search", error))
        return nil;
    if (!POXCheckString(term, @"Document.search", error))
        return nil;
    int32_t code = 0;
    FfiSearchResults* list = pdf_document_search_page(
        _handle, (int32_t)page, term.UTF8String, caseSensitive ? true : false, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"search");
        return nil;
    }
    return POXTakeSearchResults(list, error);
}

- (NSArray<POXSearchResult*>*)searchAll:(NSString*)term
                          caseSensitive:(BOOL)caseSensitive
                                  error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.searchAll", error))
        return nil;
    if (!POXCheckString(term, @"Document.searchAll", error))
        return nil;
    int32_t code = 0;
    FfiSearchResults* list = pdf_document_search_all(
        _handle, term.UTF8String, caseSensitive ? true : false, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"searchAll");
        return nil;
    }
    return POXTakeSearchResults(list, error);
}

- (BOOL)prepareSearch:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.prepareSearch", error))
        return NO;
    int32_t code = 0;
    pdf_document_prepare_search(_handle, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"prepareSearch");
        return NO;
    }
    return YES;
}

- (BOOL)clearSearchIndex:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.clearSearchIndex", error))
        return NO;
    int32_t code = 0;
    pdf_document_clear_search_index(_handle, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"clearSearchIndex");
        return NO;
    }
    return YES;
}

- (NSString*)searchJson:(NSInteger)page
                   term:(NSString*)term
          caseSensitive:(BOOL)caseSensitive
                  error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.searchJson", error))
        return nil;
    if (!POXCheckString(term, @"Document.searchJson", error))
        return nil;
    int32_t code = 0;
    FfiSearchResults* list = pdf_document_search_page(
        _handle, (int32_t)page, term.UTF8String, caseSensitive ? true : false, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"searchJson");
        return nil;
    }
    NSString* json = POXTakeString(pdf_oxide_search_results_to_json(list, &code), code,
                                   @"searchResultsToJson", error);
    pdf_oxide_search_result_free(list);
    return json;
}

- (POXRenderedImage*)renderPage:(NSInteger)pageIndex
                         format:(int32_t)format
                          error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPage", error))
        return nil;
    int32_t code = 0;
    FfiRenderedImage* img = pdf_render_page(_handle, (int32_t)pageIndex, format, &code);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPage");
        return nil;
    }
    return [[POXRenderedImage alloc] initWithHandle:img op:@"renderPage" error:error];
}

- (POXRenderedImage*)renderPageZoom:(NSInteger)pageIndex
                               zoom:(float)zoom
                             format:(int32_t)format
                              error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPageZoom", error))
        return nil;
    int32_t code = 0;
    FfiRenderedImage* img =
        pdf_render_page_zoom(_handle, (int32_t)pageIndex, zoom, format, &code);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPageZoom");
        return nil;
    }
    return [[POXRenderedImage alloc] initWithHandle:img
                                                 op:@"renderPageZoom"
                                              error:error];
}

- (POXRenderedImage*)renderPageThumbnail:(NSInteger)pageIndex
                                    size:(int32_t)size
                                  format:(int32_t)format
                                   error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPageThumbnail", error))
        return nil;
    int32_t code = 0;
    FfiRenderedImage* img =
        pdf_render_page_thumbnail(_handle, (int32_t)pageIndex, size, format, &code);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPageThumbnail");
        return nil;
    }
    return [[POXRenderedImage alloc] initWithHandle:img
                                                 op:@"renderPageThumbnail"
                                              error:error];
}

- (POXPdfAResults*)validatePdfA:(int32_t)level error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.validatePdfA", error))
        return nil;
    int32_t code = 0;
    FfiPdfAResults* r = pdf_validate_pdf_a_level(_handle, level, &code);
    if (!r) {
        if (error)
            *error = POXMakeError(code, @"validatePdfA");
        return nil;
    }
    return [[POXPdfAResults alloc] initWithHandle:r];
}

- (POXUaResults*)validatePdfUa:(int32_t)level error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.validatePdfUa", error))
        return nil;
    int32_t code = 0;
    FfiUaResults* r = pdf_validate_pdf_ua(_handle, level, &code);
    if (!r) {
        if (error)
            *error = POXMakeError(code, @"validatePdfUa");
        return nil;
    }
    return [[POXUaResults alloc] initWithHandle:r];
}

- (POXPdfXResults*)validatePdfX:(int32_t)level error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.validatePdfX", error))
        return nil;
    int32_t code = 0;
    FfiPdfXResults* r = pdf_validate_pdf_x_level(_handle, level, &code);
    if (!r) {
        if (error)
            *error = POXMakeError(code, @"validatePdfX");
        return nil;
    }
    return [[POXPdfXResults alloc] initWithHandle:r];
}

// ── Phase-7: render variants / page getters / OCR ────────────────────────────

- (POXRenderedImage*)renderPageWithOptions:(NSInteger)pageIndex
                                       dpi:(int32_t)dpi
                                    format:(int32_t)format
                                       bgR:(float)bgR
                                       bgG:(float)bgG
                                       bgB:(float)bgB
                                       bgA:(float)bgA
                     transparentBackground:(int32_t)transparentBackground
                         renderAnnotations:(int32_t)renderAnnotations
                               jpegQuality:(int32_t)jpegQuality
                                     error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPageWithOptions", error))
        return nil;
    int32_t code = 0;
    FfiRenderedImage* img = pdf_render_page_with_options(
        _handle, (int32_t)pageIndex, dpi, format, bgR, bgG, bgB, bgA,
        transparentBackground, renderAnnotations, jpegQuality, &code);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPageWithOptions");
        return nil;
    }
    return [[POXRenderedImage alloc] initWithHandle:img
                                                 op:@"renderPageWithOptions"
                                              error:error];
}

- (POXRenderedImage*)renderPageWithOptionsEx:(NSInteger)pageIndex
                                         dpi:(int32_t)dpi
                                      format:(int32_t)format
                                         bgR:(float)bgR
                                         bgG:(float)bgG
                                         bgB:(float)bgB
                                         bgA:(float)bgA
                       transparentBackground:(int32_t)transparentBackground
                           renderAnnotations:(int32_t)renderAnnotations
                                 jpegQuality:(int32_t)jpegQuality
                              excludedLayers:(NSArray<NSString*>*)excludedLayers
                                       error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPageWithOptionsEx", error))
        return nil;
    if (!POXCheckStrings(excludedLayers, @"Document.renderPageWithOptionsEx", error))
        return nil;
    NSUInteger count = excludedLayers.count;
    const char** layers = count ? (const char**)malloc(sizeof(char*) * count) : NULL;
    for (NSUInteger i = 0; i < count; ++i)
        layers[i] = excludedLayers[i].UTF8String;
    int32_t code = 0;
    FfiRenderedImage* img = pdf_render_page_with_options_ex(
        _handle, (int32_t)pageIndex, dpi, format, bgR, bgG, bgB, bgA,
        transparentBackground, renderAnnotations, jpegQuality, layers, (uintptr_t)count,
        &code);
    if (layers)
        free(layers);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPageWithOptionsEx");
        return nil;
    }
    return [[POXRenderedImage alloc] initWithHandle:img
                                                 op:@"renderPageWithOptionsEx"
                                              error:error];
}

- (POXRenderedImage*)renderPageRegion:(NSInteger)pageIndex
                                cropX:(float)cropX
                                cropY:(float)cropY
                            cropWidth:(float)cropWidth
                           cropHeight:(float)cropHeight
                               format:(int32_t)format
                                error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPageRegion", error))
        return nil;
    int32_t code = 0;
    FfiRenderedImage* img =
        pdf_render_page_region(_handle, (int32_t)pageIndex, cropX, cropY, cropWidth,
                               cropHeight, format, &code);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPageRegion");
        return nil;
    }
    return [[POXRenderedImage alloc] initWithHandle:img
                                                 op:@"renderPageRegion"
                                              error:error];
}

- (POXRenderedImage*)renderPageFit:(NSInteger)pageIndex
                                 w:(int32_t)w
                                 h:(int32_t)h
                            format:(int32_t)format
                             error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPageFit", error))
        return nil;
    int32_t code = 0;
    FfiRenderedImage* img =
        pdf_render_page_fit(_handle, (int32_t)pageIndex, w, h, format, &code);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPageFit");
        return nil;
    }
    return [[POXRenderedImage alloc] initWithHandle:img
                                                 op:@"renderPageFit"
                                              error:error];
}

- (POXRenderedImage*)renderPageRaw:(NSInteger)pageIndex
                               dpi:(int32_t)dpi
                          outWidth:(int32_t*)outWidth
                         outHeight:(int32_t*)outHeight
                             error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.renderPageRaw", error))
        return nil;
    int32_t code = 0;
    int32_t w = 0, h = 0;
    FfiRenderedImage* img =
        pdf_render_page_raw(_handle, (int32_t)pageIndex, dpi, &w, &h, &code);
    if (!img) {
        if (error)
            *error = POXMakeError(code, @"renderPageRaw");
        return nil;
    }
    if (outWidth)
        *outWidth = w;
    if (outHeight)
        *outHeight = h;
    return [[POXRenderedImage alloc] initWithHandle:img
                                                 op:@"renderPageRaw"
                                              error:error];
}

- (int32_t)estimateRenderTime:(NSInteger)pageIndex error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.estimateRenderTime", error))
        return -1;
    int32_t code = 0;
    int32_t t = pdf_estimate_render_time(_handle, (int32_t)pageIndex, &code);
    if (t < 0 && error)
        *error = POXMakeError(code, @"estimateRenderTime");
    return t;
}

- (float)pageWidth:(NSInteger)pageIndex error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageWidth", error))
        return NAN;
    int32_t code = 0;
    float v = pdf_page_get_width(_handle, (int32_t)pageIndex, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"pageWidth");
    return v;
}

- (POXBbox)checkedBox:(POXBbox)box
                 code:(int32_t)code
                   op:(NSString*)op
                error:(NSError**)error {
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, op);
        return (POXBbox){0, 0, 0, 0};
    }
    return box;
}

- (POXBbox)mediaBox:(NSInteger)pageIndex error:(NSError**)error {
    POXBbox box = {0, 0, 0, 0};
    if (!POXCheckOpen(_handle, @"Document.mediaBox", error))
        return box;
    int32_t code = 0;
    pdf_page_get_media_box(_handle, (int32_t)pageIndex, &box.x, &box.y, &box.width,
                           &box.height, &code);
    return [self checkedBox:box code:code op:@"mediaBox" error:error];
}

- (POXBbox)cropBox:(NSInteger)pageIndex error:(NSError**)error {
    POXBbox box = {0, 0, 0, 0};
    if (!POXCheckOpen(_handle, @"Document.cropBox", error))
        return box;
    int32_t code = 0;
    pdf_page_get_crop_box(_handle, (int32_t)pageIndex, &box.x, &box.y, &box.width,
                          &box.height, &code);
    return [self checkedBox:box code:code op:@"cropBox" error:error];
}

- (POXBbox)artBox:(NSInteger)pageIndex error:(NSError**)error {
    POXBbox box = {0, 0, 0, 0};
    if (!POXCheckOpen(_handle, @"Document.artBox", error))
        return box;
    int32_t code = 0;
    pdf_page_get_art_box(_handle, (int32_t)pageIndex, &box.x, &box.y, &box.width,
                         &box.height, &code);
    return [self checkedBox:box code:code op:@"artBox" error:error];
}

- (POXBbox)bleedBox:(NSInteger)pageIndex error:(NSError**)error {
    POXBbox box = {0, 0, 0, 0};
    if (!POXCheckOpen(_handle, @"Document.bleedBox", error))
        return box;
    int32_t code = 0;
    pdf_page_get_bleed_box(_handle, (int32_t)pageIndex, &box.x, &box.y, &box.width,
                           &box.height, &code);
    return [self checkedBox:box code:code op:@"bleedBox" error:error];
}

- (POXBbox)trimBox:(NSInteger)pageIndex error:(NSError**)error {
    POXBbox box = {0, 0, 0, 0};
    if (!POXCheckOpen(_handle, @"Document.trimBox", error))
        return box;
    int32_t code = 0;
    pdf_page_get_trim_box(_handle, (int32_t)pageIndex, &box.x, &box.y, &box.width,
                          &box.height, &code);
    return [self checkedBox:box code:code op:@"trimBox" error:error];
}

- (float)pageHeight:(NSInteger)pageIndex error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageHeight", error))
        return NAN;
    int32_t code = 0;
    float v = pdf_page_get_height(_handle, (int32_t)pageIndex, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"pageHeight");
    return v;
}

- (int32_t)pageRotation:(NSInteger)pageIndex error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageRotation", error))
        return -1;
    int32_t code = 0;
    int32_t r = pdf_page_get_rotation(_handle, (int32_t)pageIndex, &code);
    if (r < 0 && error)
        *error = POXMakeError(code, @"pageRotation");
    return r;
}

- (POXElementList*)pageElements:(NSInteger)pageIndex error:(NSError**)error {
    return [self pageElements:pageIndex
                 readingOrder:POXReadingOrderTopToBottom
                        error:error];
}

- (POXElementList*)pageElements:(NSInteger)pageIndex
                   readingOrder:(POXReadingOrder)order
                          error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageElements", error))
        return nil;
    int32_t code = 0;
    FfiElementList* list = pdf_page_get_elements_with_reading_order(
        _handle, (int32_t)pageIndex, order, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"pageElements");
        return nil;
    }
    return [[POXElementList alloc] initWithHandle:list];
}

- (id)readJson:(NSString*)name
          page:(NSInteger)page
      argument:(NSString*)argument
         error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.readJson", error))
        return nil;
    if (!POXCheckString(name, @"Document.readJson", error) ||
        !POXCheckString(argument, @"Document.readJson", error))
        return nil;
    int32_t code = 0;
    NSString* json =
        POXTakeString(pdf_document_read_json(_handle, name.UTF8String, (int32_t)page,
                                             argument.UTF8String, &code),
                      code, name, error);
    if (json == nil)
        return nil;
    NSError* jsonError = nil;
    id value = [NSJSONSerialization
        JSONObjectWithData:[json dataUsingEncoding:NSUTF8StringEncoding]
                   options:NSJSONReadingFragmentsAllowed
                     error:&jsonError];
    if (value == nil) {
        if (error)
            *error = jsonError;
        return nil;
    }
    return value == [NSNull null] ? nil : value;
}

- (id)effectiveMetadataWithError:(NSError**)error {
    return [self readJson:@"effective_metadata" page:-1 argument:nil error:error];
}

- (id)fileIdentifierWithError:(NSError**)error {
    return [self readJson:@"file_identifier" page:-1 argument:nil error:error];
}

- (id)optionalContentWithError:(NSError**)error {
    return [self readJson:@"optional_content" page:-1 argument:nil error:error];
}

- (id)documentAdditionalActionsWithError:(NSError**)error {
    return [self readJson:@"document_actions" page:-1 argument:nil error:error];
}

- (id)signatureFieldConstraintsWithError:(NSError**)error {
    return [self readJson:@"signature_field_constraints"
                     page:-1
                 argument:nil
                    error:error];
}

- (id)pdfExtensionsWithError:(NSError**)error {
    return [self readJson:@"extensions" page:-1 argument:nil error:error];
}

- (id)collectionItemsWithError:(NSError**)error {
    return [self readJson:@"collection_items" page:-1 argument:nil error:error];
}

- (id)alternatePresentationsWithError:(NSError**)error {
    return [self readJson:@"alternate_presentations" page:-1 argument:nil error:error];
}

- (id)relatedFilesWithError:(NSError**)error {
    return [self readJson:@"related_files" page:-1 argument:nil error:error];
}

- (id)documentJavascriptWithError:(NSError**)error {
    return [self readJson:@"document_javascript" page:-1 argument:nil error:error];
}

- (id)webCaptureWithError:(NSError**)error {
    return [self readJson:@"web_capture" page:-1 argument:nil error:error];
}

- (id)nameTree:(NSString*)tree error:(NSError**)error {
    return [self readJson:@"name_tree" page:-1 argument:tree error:error];
}

- (id)structureElementById:(NSString*)elementId error:(NSError**)error {
    return [self readJson:@"structure_element" page:-1 argument:elementId error:error];
}

- (id)associatedFiles:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"associated_files" page:page argument:nil error:error];
}

- (id)pieceInfo:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"piece_info" page:page argument:nil error:error];
}

- (id)pageXmpMetadata:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"xmp_metadata" page:page argument:nil error:error];
}

- (id)pageThumbnail:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"thumbnail" page:page argument:nil error:error];
}

- (id)pageTransition:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"transition" page:page argument:nil error:error];
}

- (id)pageUserUnit:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"user_unit" page:page argument:nil error:error];
}

- (id)pageTabOrder:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"tab_order" page:page argument:nil error:error];
}

- (id)pageDisplayDuration:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"display_duration" page:page argument:nil error:error];
}

- (id)pageLastModified:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"last_modified" page:page argument:nil error:error];
}

- (id)pageFontDescriptors:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"font_descriptors" page:page argument:nil error:error];
}

- (id)pageViewports:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"viewports" page:page argument:nil error:error];
}

- (id)separationInfo:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"separation_info" page:page argument:nil error:error];
}

- (id)pageBoxColorInfo:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"box_color_info" page:page argument:nil error:error];
}

- (id)pageAdditionalActions:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"page_actions" page:page argument:nil error:error];
}

- (id)threeD:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"three_d" page:page argument:nil error:error];
}

- (id)richMedia:(NSInteger)page error:(NSError**)error {
    return [self readJson:@"rich_media" page:page argument:nil error:error];
}

// The JSON object text of a conversion's options, or nil with *error set.
static NSString* _Nullable POXOptionsJson(NSDictionary* options, NSString* op,
                                          NSError** error) {
    NSError* jsonError = nil;
    NSData* data = [NSJSONSerialization isValidJSONObject:options]
                       ? [NSJSONSerialization dataWithJSONObject:options
                                                         options:0
                                                           error:&jsonError]
                       : nil;
    if (data == nil) {
        if (error)
            *error = jsonError ?: POXMakeError(1, op);
        return nil;
    }
    return [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
}

- (NSString*)toMarkdown:(NSInteger)page
                options:(NSDictionary*)options
                  error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toMarkdown", error))
        return nil;
    NSString* o = POXOptionsJson(options, @"toMarkdown", error);
    if (o == nil)
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_markdown_with_options(_handle, (int32_t)page,
                                                               o.UTF8String, &code),
                         code, @"toMarkdown", error);
}
- (NSString*)toHtml:(NSInteger)page
            options:(NSDictionary*)options
              error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toHtml", error))
        return nil;
    NSString* o = POXOptionsJson(options, @"toHtml", error);
    if (o == nil)
        return nil;
    int32_t code = 0;
    return POXTakeString(
        pdf_document_to_html_with_options(_handle, (int32_t)page, o.UTF8String, &code),
        code, @"toHtml", error);
}
- (NSString*)toPlainText:(NSInteger)page
                 options:(NSDictionary*)options
                   error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toPlainText", error))
        return nil;
    NSString* o = POXOptionsJson(options, @"toPlainText", error);
    if (o == nil)
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_to_plain_text_with_options(_handle, (int32_t)page,
                                                                 o.UTF8String, &code),
                         code, @"toPlainText", error);
}
- (NSString*)toMarkdownAllWithOptions:(NSDictionary*)options error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toMarkdownAll", error))
        return nil;
    NSString* o = POXOptionsJson(options, @"toMarkdownAll", error);
    if (o == nil)
        return nil;
    int32_t code = 0;
    return POXTakeString(
        pdf_document_to_markdown_all_with_options(_handle, o.UTF8String, &code), code,
        @"toMarkdownAll", error);
}
- (NSString*)toHtmlAllWithOptions:(NSDictionary*)options error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toHtmlAll", error))
        return nil;
    NSString* o = POXOptionsJson(options, @"toHtmlAll", error);
    if (o == nil)
        return nil;
    int32_t code = 0;
    return POXTakeString(
        pdf_document_to_html_all_with_options(_handle, o.UTF8String, &code), code,
        @"toHtmlAll", error);
}
- (NSString*)toPlainTextAllWithOptions:(NSDictionary*)options error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toPlainTextAll", error))
        return nil;
    NSString* o = POXOptionsJson(options, @"toPlainTextAll", error);
    if (o == nil)
        return nil;
    int32_t code = 0;
    return POXTakeString(
        pdf_document_to_plain_text_all_with_options(_handle, o.UTF8String, &code), code,
        @"toPlainTextAll", error);
}

- (BOOL)pageNeedsOcr:(NSInteger)pageIndex error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageNeedsOcr", error))
        return NO;
    int32_t code = 0;
    bool needs = pdf_ocr_page_needs_ocr(_handle, (int32_t)pageIndex, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"pageNeedsOcr");
    return needs ? YES : NO;
}

- (NSString*)ocrExtractText:(NSInteger)pageIndex
                     engine:(POXOcrEngine*)engine
                      error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.ocrExtractText", error))
        return nil;
    int32_t code = 0;
    const void* eng = engine ? [engine POX_engineHandle] : NULL;
    return POXTakeString(pdf_ocr_extract_text(_handle, (int32_t)pageIndex, eng, &code),
                         code, @"ocrExtractText", error);
}

// ── Office open/export ───────────────────────────────────────────────────────

+ (instancetype)openFromDocxBytes:(NSData*)data error:(NSError**)error {
    int32_t code = 0;
    PdfDocument* h =
        pdf_document_open_from_docx_bytes(data.bytes, (uintptr_t)data.length, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"openFromDocxBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}
+ (instancetype)openFromPptxBytes:(NSData*)data error:(NSError**)error {
    int32_t code = 0;
    PdfDocument* h =
        pdf_document_open_from_pptx_bytes(data.bytes, (uintptr_t)data.length, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"openFromPptxBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}
+ (instancetype)openFromXlsxBytes:(NSData*)data error:(NSError**)error {
    int32_t code = 0;
    PdfDocument* h =
        pdf_document_open_from_xlsx_bytes(data.bytes, (uintptr_t)data.length, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"openFromXlsxBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (NSData*)toDocxWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toDocxWithError", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_document_to_docx(_handle, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"toDocx", error);
}
- (NSData*)toPptxWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toPptxWithError", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_document_to_pptx(_handle, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"toPptx", error);
}
- (NSData*)toXlsxWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.toXlsxWithError", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_document_to_xlsx(_handle, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"toXlsx", error);
}

// ── In-rect extractors ───────────────────────────────────────────────────────

- (NSString*)extractTextInRect:(NSInteger)page
                             x:(float)x
                             y:(float)y
                         width:(float)width
                        height:(float)height
                         error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractTextInRect", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_extract_text_in_rect(_handle, (int32_t)page, x, y,
                                                           width, height, &code),
                         code, @"extractTextInRect", error);
}

- (NSArray<POXWord*>*)extractWordsInRect:(NSInteger)page
                                       x:(float)x
                                       y:(float)y
                                   width:(float)width
                                  height:(float)height
                                   error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractWordsInRect", error))
        return nil;
    int32_t code = 0;
    FfiWordList* list = pdf_document_extract_words_in_rect(_handle, (int32_t)page, x, y,
                                                           width, height, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractWordsInRect");
        return nil;
    }
    return POXWordsFromList(list, @"extractWordsInRect", error);
}

- (NSArray<POXTextLine*>*)extractLinesInRect:(NSInteger)page
                                           x:(float)x
                                           y:(float)y
                                       width:(float)width
                                      height:(float)height
                                       error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractLinesInRect", error))
        return nil;
    int32_t code = 0;
    FfiTextLineList* list = pdf_document_extract_lines_in_rect(
        _handle, (int32_t)page, x, y, width, height, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractLinesInRect");
        return nil;
    }
    return POXLinesFromList(list, @"extractLinesInRect", error);
}

- (NSArray<POXTable*>*)extractTablesInRect:(NSInteger)page
                                         x:(float)x
                                         y:(float)y
                                     width:(float)width
                                    height:(float)height
                                     error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractTablesInRect", error))
        return nil;
    int32_t code = 0;
    FfiTableList* list = pdf_document_extract_tables_in_rect(_handle, (int32_t)page, x,
                                                             y, width, height, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractTablesInRect");
        return nil;
    }
    return POXTablesFromList(list, @"extractTablesInRect", error);
}

- (NSArray<POXImage*>*)extractImagesInRect:(NSInteger)page
                                         x:(float)x
                                         y:(float)y
                                     width:(float)width
                                    height:(float)height
                                     error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractImagesInRect", error))
        return nil;
    int32_t code = 0;
    FfiImageList* list = pdf_document_extract_images_in_rect(_handle, (int32_t)page, x,
                                                             y, width, height, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"extractImagesInRect");
        return nil;
    }
    int32_t n = pdf_oxide_image_count(list);
    NSMutableArray<POXImage*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        int32_t iw = pdf_oxide_image_get_width(list, i, &c);
        int32_t ih = pdf_oxide_image_get_height(list, i, &c);
        int32_t bpc = pdf_oxide_image_get_bits_per_component(list, i, &c);
        NSString* format = POXTakeString(pdf_oxide_image_get_format(list, i, &c), c,
                                         @"imageFormat", NULL);
        NSString* colorspace = POXTakeString(
            pdf_oxide_image_get_colorspace(list, i, &c), c, @"imageColorspace", NULL);
        int32_t dataLen = 0;
        uint8_t* p = pdf_oxide_image_get_data(list, i, &dataLen, &c);
        NSData* data =
            p ? [NSData dataWithBytes:p length:(dataLen < 0 ? 0 : (NSUInteger)dataLen)]
              : [NSData data];
        if (p)
            free_bytes(p);
        NSValue* bbox = nil;
        NSInteger rotation = 0;
        NSArray<NSNumber*>* matrix = nil;
        if (!POXReadImagePlacement(list, i, @"extractImagesInRect", &bbox, &rotation,
                                   &matrix, error)) {
            pdf_oxide_image_list_free(list);
            return nil;
        }
        [out addObject:[[POXImage alloc] initWithWidth:iw
                                                height:ih
                                      bitsPerComponent:bpc
                                                format:(format ?: @"")colorspace
                                                      :(colorspace ?: @"")data:data
                                                  bbox:bbox
                                              rotation:rotation
                                                matrix:matrix]];
    }
    pdf_oxide_image_list_free(list);
    return out;
}

// ── Auto extraction / classification ─────────────────────────────────────────

- (NSString*)extractTextAuto:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractTextAuto", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_extract_text_auto(_handle, (int32_t)page, &code),
                         code, @"extractTextAuto", error);
}
- (NSString*)extractAllTextWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractAllTextWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_extract_all_text(_handle, &code), code,
                         @"extractAllText", error);
}
- (NSString*)extractPageAuto:(NSInteger)page
                 optionsJson:(NSString*)optionsJson
                       error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.extractPageAuto", error))
        return nil;
    if (!POXCheckString(optionsJson, @"Document.extractPageAuto", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(
        pdf_document_extract_page_auto(
            _handle, (int32_t)page, optionsJson ? optionsJson.UTF8String : NULL, &code),
        code, @"extractPageAuto", error);
}
- (NSString*)classifyPage:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.classifyPage", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_classify_page(_handle, (int32_t)page, &code),
                         code, @"classifyPage", error);
}
- (NSString*)classifyDocumentWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.classifyDocumentWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_classify_document(_handle, &code), code,
                         @"classifyDocument", error);
}
- (NSString*)structuredWarningsJsonWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.structuredWarningsJsonWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_structured_warnings(_handle, &code), code,
                         @"structuredWarningsJson", error);
}
- (NSString*)takeStructuredWarningsJsonWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.takeStructuredWarningsJsonWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_take_structured_warnings(_handle, &code), code,
                         @"takeStructuredWarningsJson", error);
}
- (NSArray<POXWarning*>*)structuredWarningsWithError:(NSError**)error {
    NSString* json = [self structuredWarningsJsonWithError:error];
    if (json == nil)
        return nil;
    return [POXWarning parseList:json error:error];
}
- (NSArray<POXWarning*>*)takeStructuredWarningsWithError:(NSError**)error {
    NSString* json = [self takeStructuredWarningsJsonWithError:error];
    if (json == nil)
        return nil;
    return [POXWarning parseList:json error:error];
}

// ── Header / footer / artifact removal ───────────────────────────────────────

- (int32_t)eraseHeader:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.eraseHeader", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_erase_header(_handle, (int32_t)page, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"eraseHeader");
    return n;
}
- (int32_t)eraseFooter:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.eraseFooter", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_erase_footer(_handle, (int32_t)page, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"eraseFooter");
    return n;
}
- (int32_t)eraseArtifacts:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.eraseArtifacts", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_erase_artifacts(_handle, (int32_t)page, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"eraseArtifacts");
    return n;
}
- (int32_t)removeHeaders:(float)threshold error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.removeHeaders", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_remove_headers(_handle, threshold, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"removeHeaders");
    return n;
}
- (int32_t)removeFooters:(float)threshold error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.removeFooters", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_remove_footers(_handle, threshold, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"removeFooters");
    return n;
}
- (int32_t)removeArtifacts:(float)threshold error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.removeArtifacts", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_remove_artifacts(_handle, threshold, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"removeArtifacts");
    return n;
}

// ── AcroForm fields & form data ──────────────────────────────────────────────

- (NSArray<POXFormField*>*)formFieldsWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.formFieldsWithError", error))
        return nil;
    int32_t code = 0;
    FfiFormFieldList* list = pdf_document_get_form_fields(_handle, &code);
    if (!list) {
        if (error)
            *error = POXMakeError(code, @"formFields");
        return nil;
    }
    int32_t n = pdf_oxide_form_field_count(list);
    NSMutableArray<POXFormField*>* out =
        [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* name = POXTakeString(pdf_oxide_form_field_get_name(list, i, &c), c,
                                       @"formFieldName", NULL);
        NSString* value = POXTakeString(pdf_oxide_form_field_get_value(list, i, &c), c,
                                        @"formFieldValue", NULL);
        NSString* ftype = POXTakeString(pdf_oxide_form_field_get_type(list, i, &c), c,
                                        @"formFieldType", NULL);
        bool ro = pdf_oxide_form_field_is_readonly(list, i, &c);
        bool req = pdf_oxide_form_field_is_required(list, i, &c);
        [out addObject:[[POXFormField alloc]
                           initWithName:(name ?: @"")
                                  value:(value ?: @"")type:(ftype ?: @"")readonly
                                       :(ro ? YES : NO)required:(req ? YES : NO)]];
    }
    pdf_oxide_form_field_list_free(list);
    return out;
}

- (NSData*)exportFormDataToBytes:(int32_t)formatType error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.exportFormDataToBytes", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p =
        pdf_document_export_form_data_to_bytes(_handle, formatType, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"exportFormDataToBytes", error);
}

// ── Document structure / metadata ────────────────────────────────────────────

- (NSString*)outlineWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.outlineWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_get_outline(_handle, &code), code, @"outline",
                         error);
}
- (NSString*)pageLabelsWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.pageLabelsWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_get_page_labels(_handle, &code), code,
                         @"pageLabels", error);
}
- (NSString*)xmpMetadataWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.xmpMetadataWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_document_get_xmp_metadata(_handle, &code), code,
                         @"xmpMetadata", error);
}
- (POXDocumentInfo*)documentInfoWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.documentInfoWithError", error))
        return nil;
    int32_t code = 0;
    NSString* json = POXTakeString(pdf_document_get_info_json(_handle, &code), code,
                                   @"documentInfo", error);
    if (json == nil) {
        return nil;
    }
    NSError* jsonError = nil;
    id parsed = [NSJSONSerialization
        JSONObjectWithData:[json dataUsingEncoding:NSUTF8StringEncoding]
                   options:0
                     error:&jsonError];
    if (![parsed isKindOfClass:[NSDictionary class]]) {
        if (error) {
            *error =
                jsonError
                    ?: [NSError errorWithDomain:POXErrorDomain
                                           code:-1
                                       userInfo:@{
                                           NSLocalizedDescriptionKey :
                                               @"documentInfo: expected a JSON object"
                                       }];
        }
        return nil;
    }
    return [[POXDocumentInfo alloc] initWithDictionary:parsed];
}
// The JSON object a C ABI call returned, or nil (with *error set, unless the
// JSON is the literal null, which means "none").
static NSDictionary* _Nullable POXJsonObject(NSString* _Nullable json, NSString* op,
                                             NSError** error) {
    if (json == nil || [json isEqualToString:@"null"]) {
        return nil;
    }
    NSError* jsonError = nil;
    id parsed = [NSJSONSerialization
        JSONObjectWithData:[json dataUsingEncoding:NSUTF8StringEncoding]
                   options:0
                     error:&jsonError];
    if (![parsed isKindOfClass:[NSDictionary class]]) {
        if (error) {
            *error = jsonError
                         ?: [NSError errorWithDomain:POXErrorDomain
                                                code:-1
                                            userInfo:@{
                                                NSLocalizedDescriptionKey : [op
                                                    stringByAppendingString:
                                                        @": expected a JSON object"]
                                            }];
        }
        return nil;
    }
    return parsed;
}
- (NSDictionary*)viewerSettingsWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.viewerSettingsWithError", error))
        return nil;
    int32_t code = 0;
    NSString* json = POXTakeString(pdf_document_get_viewer_settings(_handle, &code),
                                   code, @"viewerSettings", error);
    return POXJsonObject(json, @"viewerSettings", error);
}
- (NSDictionary*)openActionWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.openActionWithError", error))
        return nil;
    int32_t code = 0;
    NSString* json = POXTakeString(pdf_document_get_open_action(_handle, &code), code,
                                   @"openAction", error);
    return POXJsonObject(json, @"openAction", error);
}
- (NSData*)sourceBytesWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.sourceBytesWithError", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_document_get_source_bytes(_handle, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"sourceBytes", error);
}
- (BOOL)hasXfa {
    POXRequireOpen(_handle, @"Document.hasXfa");
    return pdf_document_has_xfa(_handle) ? YES : NO;
}
- (NSString*)planSplitByBookmarks:(NSString*)optionsJson error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.planSplitByBookmarks", error))
        return nil;
    if (!POXCheckString(optionsJson, @"Document.planSplitByBookmarks", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(
        pdf_document_plan_split_by_bookmarks(
            _handle, optionsJson ? optionsJson.UTF8String : NULL, &code),
        code, @"planSplitByBookmarks", error);
}

// ── PDF/A conversion ─────────────────────────────────────────────────────────

- (BOOL)convertToPdfA:(int32_t)level error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.convertToPdfA", error))
        return NO;
    int32_t code = 0;
    bool ok = pdf_convert_to_pdf_a(_handle, level, &code);
    if (!ok || code != 0) {
        if (error)
            *error = POXMakeError(code, @"convertToPdfA");
        return NO;
    }
    return YES;
}

// ── Signatures (document-level) ──────────────────────────────────────────────

- (BOOL)sign:(POXCertificate*)certificate
      reason:(NSString*)reason
    location:(NSString*)location
       error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.sign", error))
        return NO;
    if (!POXCheckString(reason, @"Document.sign", error) ||
        !POXCheckString(location, @"Document.sign", error))
        return NO;
    int32_t code = 0;
    int32_t rc = pdf_document_sign(_handle, [certificate POX_handle],
                                   reason ? reason.UTF8String : NULL,
                                   location ? location.UTF8String : NULL, &code);
    if (rc != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"sign");
        return NO;
    }
    return YES;
}
- (int32_t)signatureCountWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.signatureCountWithError", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_document_get_signature_count(_handle, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"signatureCount");
    return n;
}
- (POXSignatureInfo*)signatureAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.signatureAtIndex", error))
        return nil;
    int32_t code = 0;
    void* h = pdf_document_get_signature(_handle, index, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"signature");
        return nil;
    }
    return [[POXSignatureInfo alloc] initWithHandle:(FfiSignatureInfo*)h];
}
- (int32_t)verifyAllSignaturesWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.verifyAllSignaturesWithError", error))
        return -1;
    int32_t code = 0;
    int32_t r = pdf_document_verify_all_signatures(_handle, &code);
    // -1 with a success code means there is no signature to verify; -1 with
    // an error code means no verdict could be reached.
    if (code != 0 && error)
        *error = POXMakeError(code, @"verifyAllSignatures");
    return r;
}
- (int32_t)hasTimestampWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.hasTimestampWithError", error))
        return -1;
    int32_t code = 0;
    int32_t r = pdf_document_has_timestamp(_handle, &code);
    if (r < 0 && error)
        *error = POXMakeError(code, @"hasTimestamp");
    return r;
}
- (POXDss*)dssWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Document.dssWithError", error))
        return nil;
    int32_t code = 0;
    void* h = pdf_document_get_dss(_handle, &code);
    if (!h) {
        // NULL with a success code: the document has no DSS, which is no error.
        if (code != 0 && error)
            *error = POXMakeError(code, @"dss");
        return nil;
    }
    return [[POXDss alloc] initWithHandle:h];
}

- (void)close {
    if (_handle) {
        pdf_document_free(_handle);
        _handle = NULL;
    }
}

@end

@implementation POXPdf {
    Pdf* _handle;
}

+ (instancetype)fromMarkdown:(NSString*)markdown error:(NSError**)error {
    if (!POXCheckString(markdown, @"fromMarkdown", error))
        return nil;
    int32_t code = 0;
    Pdf* h = pdf_from_markdown(markdown.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"fromMarkdown");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}
+ (instancetype)fromHtml:(NSString*)html error:(NSError**)error {
    if (!POXCheckString(html, @"fromHtml", error))
        return nil;
    int32_t code = 0;
    Pdf* h = pdf_from_html(html.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"fromHtml");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}
+ (instancetype)fromText:(NSString*)text error:(NSError**)error {
    if (!POXCheckString(text, @"fromText", error))
        return nil;
    int32_t code = 0;
    Pdf* h = pdf_from_text(text.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"fromText");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

// ── Phase-7: image / HTML+CSS constructors ───────────────────────────────────

+ (instancetype)fromImage:(NSString*)path error:(NSError**)error {
    if (!POXCheckString(path, @"fromImage", error))
        return nil;
    int32_t code = 0;
    Pdf* h = pdf_from_image(path.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"fromImage");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)fromImageBytes:(NSData*)data error:(NSError**)error {
    int32_t code = 0;
    // The C interface takes a 32-bit length: a longer input is refused.
    Pdf* h = NULL;
    if (data.length > (NSUInteger)INT32_MAX) {
        code = 1;
    } else {
        h = pdf_from_image_bytes(data.bytes, (int32_t)data.length, &code);
    }
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"fromImageBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)fromHtml:(NSString*)html
                     css:(NSString*)css
               fontBytes:(NSData*)fontBytes
                   error:(NSError**)error {
    if (!POXCheckString(html, @"fromHtmlCss", error) ||
        !POXCheckString(css, @"fromHtmlCss", error))
        return nil;
    int32_t code = 0;
    Pdf* h = pdf_from_html_css(html.UTF8String, css.UTF8String,
                               fontBytes ? fontBytes.bytes : NULL,
                               fontBytes ? (uintptr_t)fontBytes.length : 0, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"fromHtmlCss");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)fromHtml:(NSString*)html
                     css:(NSString*)css
                families:(NSArray<NSString*>*)families
                   fonts:(NSArray<NSData*>*)fonts
                   error:(NSError**)error {
    if (!POXCheckStrings(families, @"fromHtmlCssWithFonts", error) ||
        !POXCheckString(html, @"fromHtmlCssWithFonts", error) ||
        !POXCheckString(css, @"fromHtmlCssWithFonts", error))
        return nil;
    NSUInteger count = families.count;
    const char** fams = count ? (const char**)malloc(sizeof(char*) * count) : NULL;
    const uint8_t** ptrs =
        count ? (const uint8_t**)malloc(sizeof(uint8_t*) * count) : NULL;
    uintptr_t* lens = count ? (uintptr_t*)malloc(sizeof(uintptr_t) * count) : NULL;
    for (NSUInteger i = 0; i < count; ++i) {
        fams[i] = families[i].UTF8String;
        NSData* f = i < fonts.count ? fonts[i] : [NSData data];
        ptrs[i] = (const uint8_t*)f.bytes;
        lens[i] = (uintptr_t)f.length;
    }
    int32_t code = 0;
    Pdf* h = pdf_from_html_css_with_fonts(html.UTF8String, css.UTF8String, fams, ptrs,
                                          lens, (uintptr_t)count, &code);
    if (fams)
        free(fams);
    if (ptrs)
        free(ptrs);
    if (lens)
        free(lens);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"fromHtmlCssWithFonts");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(Pdf*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (void)dealloc {
    if (_handle)
        pdf_free(_handle);
}

- (BOOL)saveToPath:(NSString*)path error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Pdf.saveToPath", error))
        return NO;
    if (!POXCheckString(path, @"Pdf.saveToPath", error))
        return NO;
    int32_t code = 0;
    if (pdf_save(_handle, path.UTF8String, &code) != 0) {
        if (error)
            *error = POXMakeError(code, @"save");
        return NO;
    }
    return YES;
}

- (NSData*)toBytesWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Pdf.toBytesWithError", error))
        return nil;
    int32_t len = 0, code = 0;
    uint8_t* p = pdf_save_to_bytes(_handle, &len, &code);
    if (!p) {
        if (error)
            *error = POXMakeError(code, @"saveToBytes");
        return nil;
    }
    NSData* out = [NSData dataWithBytes:p length:(len < 0 ? 0 : (NSUInteger)len)];
    free_bytes(p);
    return out;
}

- (NSInteger)pageCountError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Pdf.pageCountError", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_get_page_count(_handle, &code);
    if (n < 0) {
        if (error)
            *error = POXMakeError(code, @"pageCount");
        return -1;
    }
    return n;
}

- (void)close {
    if (_handle) {
        pdf_free(_handle);
        _handle = NULL;
    }
}

@end

@implementation POXPage {
    POXDocument* _document; // strong ref keeps the document alive
    NSInteger _index;
}

- (instancetype)initWithDocument:(POXDocument*)document index:(NSInteger)index {
    if ((self = [super init])) {
        _document = document;
        _index = index;
    }
    return self;
}

- (NSString*)text:(NSError**)error {
    return [_document extractText:_index error:error];
}
- (NSString*)markdown:(NSError**)error {
    return [_document toMarkdown:_index error:error];
}
- (NSString*)html:(NSError**)error {
    return [_document toHtml:_index error:error];
}
- (NSString*)plainText:(NSError**)error {
    return [_document toPlainText:_index error:error];
}

@end

// Copy a byte buffer return into NSData and free it via free_bytes. A null
// pointer is treated as a failure (sets `error`).
static NSData* _Nullable POXTakeBytes(uint8_t* p, NSUInteger len, int32_t code,
                                      NSString* op, NSError** error) {
    if (p == NULL) {
        if (error)
            *error = POXMakeError(code, op);
        return nil;
    }
    NSData* out = [NSData dataWithBytes:p length:len];
    free_bytes(p);
    return out;
}

@implementation POXDocumentEditor {
    DocumentEditor* _handle;
}

+ (instancetype)openEditor:(NSString*)path error:(NSError**)error {
    if (!POXCheckString(path, @"openEditor", error))
        return nil;
    int32_t code = 0;
    DocumentEditor* h = document_editor_open(path.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"openEditor");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)openFromBytes:(NSData*)data error:(NSError**)error {
    int32_t code = 0;
    DocumentEditor* h = document_editor_open_from_bytes(data.bytes, data.length, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"openFromBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(DocumentEditor*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (void)dealloc {
    if (_handle)
        document_editor_free(_handle);
}

- (void)close {
    if (_handle) {
        document_editor_free(_handle);
        _handle = NULL;
    }
}

- (NSInteger)pageCountError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.pageCountError", error))
        return -1;
    int32_t code = 0;
    int32_t n = document_editor_get_page_count(_handle, &code);
    if (n < 0) {
        if (error)
            *error = POXMakeError(code, @"pageCount");
        return -1;
    }
    return n;
}

- (POXVersion)version {
    POXRequireOpen(_handle, @"DocumentEditor.version");
    POXVersion v = {0, 0};
    document_editor_get_version(_handle, &v.major, &v.minor);
    return v;
}

- (BOOL)isModified {
    POXRequireOpen(_handle, @"DocumentEditor.isModified");
    return document_editor_is_modified(_handle) ? YES : NO;
}

- (NSString*)sourcePathError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.sourcePathError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(document_editor_get_source_path(_handle, &code), code,
                         @"sourcePath", error);
}

- (NSString*)producerError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.producerError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(document_editor_get_producer(_handle, &code), code,
                         @"producer", error);
}

- (BOOL)setProducer:(NSString*)value error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.setProducer", error))
        return NO;
    if (!POXCheckString(value, @"DocumentEditor.setProducer", error))
        return NO;
    int32_t code = 0;
    if (document_editor_set_producer(_handle, value.UTF8String, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"setProducer");
        return NO;
    }
    return YES;
}

- (NSString*)creationDateError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.creationDateError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(document_editor_get_creation_date(_handle, &code), code,
                         @"creationDate", error);
}

- (BOOL)setCreationDate:(NSString*)date error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.setCreationDate", error))
        return NO;
    if (!POXCheckString(date, @"DocumentEditor.setCreationDate", error))
        return NO;
    int32_t code = 0;
    if (document_editor_set_creation_date(_handle, date.UTF8String, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"setCreationDate");
        return NO;
    }
    return YES;
}

- (BOOL)deletePage:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.deletePage", error))
        return NO;
    int32_t code = 0;
    if (document_editor_delete_page(_handle, (int32_t)page, &code) != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"deletePage");
        return NO;
    }
    return YES;
}

- (BOOL)movePageFrom:(NSInteger)from to:(NSInteger)to error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.movePageFrom", error))
        return NO;
    int32_t code = 0;
    if (document_editor_move_page(_handle, (int32_t)from, (int32_t)to, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"movePage");
        return NO;
    }
    return YES;
}

- (BOOL)rotatePage:(NSInteger)page byDegrees:(NSInteger)degrees error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.rotatePage", error))
        return NO;
    int32_t code = 0;
    if (document_editor_rotate_page_by(_handle, (uintptr_t)page, (int32_t)degrees,
                                       &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"rotatePageBy");
        return NO;
    }
    return YES;
}

- (BOOL)rotateAllPages:(NSInteger)degrees error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.rotateAllPages", error))
        return NO;
    int32_t code = 0;
    if (document_editor_rotate_all_pages(_handle, (int32_t)degrees, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"rotateAllPages");
        return NO;
    }
    return YES;
}

- (BOOL)setPageRotation:(NSInteger)page
                degrees:(NSInteger)degrees
                  error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.setPageRotation", error))
        return NO;
    int32_t code = 0;
    if (document_editor_set_page_rotation(_handle, (int32_t)page, (int32_t)degrees,
                                          &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"setPageRotation");
        return NO;
    }
    return YES;
}

- (NSInteger)pageRotation:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.pageRotation", error))
        return -1;
    int32_t code = 0;
    int32_t r = document_editor_get_page_rotation(_handle, (int32_t)page, &code);
    if (r < 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"getPageRotation");
        return -1;
    }
    return r;
}

- (BOOL)cropMarginsLeft:(float)left
                  right:(float)right
                    top:(float)top
                 bottom:(float)bottom
                  error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.cropMarginsLeft", error))
        return NO;
    int32_t code = 0;
    if (document_editor_crop_margins(_handle, left, right, top, bottom, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"cropMargins");
        return NO;
    }
    return YES;
}

- (POXBbox)pageCropBox:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.pageCropBox", error))
        return ((POXBbox){0});
    POXBbox box = {0, 0, 0, 0};
    int32_t code = 0;
    double x = 0, y = 0, w = 0, h = 0;
    if (document_editor_get_page_crop_box(_handle, (uintptr_t)page, &x, &y, &w, &h,
                                          &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"getPageCropBox");
        return box;
    }
    box.x = (float)x;
    box.y = (float)y;
    box.width = (float)w;
    box.height = (float)h;
    return box;
}

- (BOOL)setPageCropBox:(NSInteger)page box:(POXBbox)box error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.setPageCropBox", error))
        return NO;
    int32_t code = 0;
    if (document_editor_set_page_crop_box(_handle, (uintptr_t)page, box.x, box.y,
                                          box.width, box.height, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"setPageCropBox");
        return NO;
    }
    return YES;
}

- (POXBbox)pageMediaBox:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.pageMediaBox", error))
        return ((POXBbox){0});
    POXBbox box = {0, 0, 0, 0};
    int32_t code = 0;
    double x = 0, y = 0, w = 0, h = 0;
    if (document_editor_get_page_media_box(_handle, (uintptr_t)page, &x, &y, &w, &h,
                                           &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"getPageMediaBox");
        return box;
    }
    box.x = (float)x;
    box.y = (float)y;
    box.width = (float)w;
    box.height = (float)h;
    return box;
}

- (BOOL)setPageMediaBox:(NSInteger)page box:(POXBbox)box error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.setPageMediaBox", error))
        return NO;
    int32_t code = 0;
    if (document_editor_set_page_media_box(_handle, (uintptr_t)page, box.x, box.y,
                                           box.width, box.height, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"setPageMediaBox");
        return NO;
    }
    return YES;
}

- (BOOL)applyAllRedactions:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.applyAllRedactions", error))
        return NO;
    int32_t code = 0;
    if (document_editor_apply_all_redactions(_handle, &code) != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"applyAllRedactions");
        return NO;
    }
    return YES;
}

- (BOOL)applyPageRedactions:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.applyPageRedactions", error))
        return NO;
    int32_t code = 0;
    if (document_editor_apply_page_redactions(_handle, (uintptr_t)page, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"applyPageRedactions");
        return NO;
    }
    return YES;
}

- (BOOL)isPageMarkedForRedaction:(NSInteger)page {
    POXRequireOpen(_handle, @"DocumentEditor.isPageMarkedForRedaction");
    return document_editor_is_page_marked_for_redaction(_handle, (uintptr_t)page) == 1
               ? YES
               : NO;
}

- (BOOL)unmarkPageForRedaction:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.unmarkPageForRedaction", error))
        return NO;
    int32_t code = 0;
    if (document_editor_unmark_page_for_redaction(_handle, (uintptr_t)page, &code) !=
            0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"unmarkPageForRedaction");
        return NO;
    }
    return YES;
}

- (BOOL)eraseRegion:(NSInteger)page
                  x:(float)x
                  y:(float)y
                  w:(float)w
                  h:(float)h
              error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.eraseRegion", error))
        return NO;
    int32_t code = 0;
    if (document_editor_erase_region(_handle, (int32_t)page, x, y, w, h, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"eraseRegion");
        return NO;
    }
    return YES;
}

- (BOOL)eraseRegions:(NSInteger)page
               rects:(NSArray<NSValue*>*)rects
               error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.eraseRegions", error))
        return NO;
    NSUInteger count = rects.count;
    double* flat = count ? (double*)malloc(sizeof(double) * count * 4) : NULL;
    for (NSUInteger i = 0; i < count; ++i) {
        POXBbox b = {0, 0, 0, 0};
        [rects[i] getValue:&b];
        flat[i * 4 + 0] = (double)b.x;
        flat[i * 4 + 1] = (double)b.y;
        flat[i * 4 + 2] = (double)b.width;
        flat[i * 4 + 3] = (double)b.height;
    }
    int32_t code = 0;
    int32_t rc = document_editor_erase_regions(_handle, (uintptr_t)page, flat,
                                               (uintptr_t)count, &code);
    if (flat)
        free(flat);
    if (rc != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"eraseRegions");
        return NO;
    }
    return YES;
}

- (BOOL)clearEraseRegions:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.clearEraseRegions", error))
        return NO;
    int32_t code = 0;
    if (document_editor_clear_erase_regions(_handle, (uintptr_t)page, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"clearEraseRegions");
        return NO;
    }
    return YES;
}

- (BOOL)flattenForms:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.flattenForms", error))
        return NO;
    int32_t code = 0;
    if (document_editor_flatten_forms(_handle, &code) != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"flattenForms");
        return NO;
    }
    return YES;
}

- (BOOL)flattenFormsOnPage:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.flattenFormsOnPage", error))
        return NO;
    int32_t code = 0;
    if (document_editor_flatten_forms_on_page(_handle, (int32_t)page, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"flattenFormsOnPage");
        return NO;
    }
    return YES;
}

- (BOOL)flattenAnnotations:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.flattenAnnotations", error))
        return NO;
    int32_t code = 0;
    if (document_editor_flatten_annotations(_handle, (int32_t)page, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"flattenAnnotations");
        return NO;
    }
    return YES;
}

- (BOOL)flattenAllAnnotations:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.flattenAllAnnotations", error))
        return NO;
    int32_t code = 0;
    if (document_editor_flatten_all_annotations(_handle, &code) != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"flattenAllAnnotations");
        return NO;
    }
    return YES;
}

- (NSInteger)flattenWarningsCount {
    POXRequireOpen(_handle, @"DocumentEditor.flattenWarningsCount");
    return document_editor_flatten_warnings_count(_handle);
}

- (NSString*)flattenWarning:(NSInteger)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.flattenWarning", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(
        document_editor_flatten_warning(_handle, (int32_t)index, &code), code,
        @"flattenWarning", error);
}

- (BOOL)isPageMarkedForFlatten:(NSInteger)page {
    POXRequireOpen(_handle, @"DocumentEditor.isPageMarkedForFlatten");
    return document_editor_is_page_marked_for_flatten(_handle, (uintptr_t)page) == 1
               ? YES
               : NO;
}

- (BOOL)unmarkPageForFlatten:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.unmarkPageForFlatten", error))
        return NO;
    int32_t code = 0;
    if (document_editor_unmark_page_for_flatten(_handle, (uintptr_t)page, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"unmarkPageForFlatten");
        return NO;
    }
    return YES;
}

- (BOOL)setFormField:(NSString*)name value:(NSString*)value error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.setFormField", error))
        return NO;
    if (!POXCheckString(name, @"DocumentEditor.setFormField", error) ||
        !POXCheckString(value, @"DocumentEditor.setFormField", error))
        return NO;
    int32_t code = 0;
    if (document_editor_set_form_field_value(_handle, name.UTF8String, value.UTF8String,
                                             &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"setFormFieldValue");
        return NO;
    }
    return YES;
}

- (BOOL)mergeFrom:(NSString*)sourcePath error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.mergeFrom", error))
        return NO;
    if (!POXCheckString(sourcePath, @"DocumentEditor.mergeFrom", error))
        return NO;
    int32_t code = 0;
    if (document_editor_merge_from(_handle, sourcePath.UTF8String, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"mergeFrom");
        return NO;
    }
    return YES;
}

- (BOOL)mergeFromBytes:(NSData*)data error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.mergeFromBytes", error))
        return NO;
    int32_t code = 0;
    if (document_editor_merge_from_bytes(_handle, data.bytes, data.length, &code) !=
            0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"mergeFromBytes");
        return NO;
    }
    return YES;
}

- (BOOL)convertToPdfA:(NSInteger)level error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.convertToPdfA", error))
        return NO;
    int32_t code = 0;
    if (document_editor_convert_to_pdf_a(_handle, (int32_t)level, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"convertToPdfA");
        return NO;
    }
    return YES;
}

- (BOOL)embedFile:(NSString*)name data:(NSData*)data error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.embedFile", error))
        return NO;
    if (!POXCheckString(name, @"DocumentEditor.embedFile", error))
        return NO;
    int32_t code = 0;
    if (document_editor_embed_file(_handle, name.UTF8String, data.bytes, data.length,
                                   &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"embedFile");
        return NO;
    }
    return YES;
}

- (NSData*)extractPagesToBytes:(NSArray<NSNumber*>*)pages error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.extractPagesToBytes", error))
        return nil;
    NSUInteger count = pages.count;
    int32_t* idx = count ? (int32_t*)malloc(sizeof(int32_t) * count) : NULL;
    for (NSUInteger i = 0; i < count; ++i)
        idx[i] = (int32_t)[pages[i] integerValue];
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = document_editor_extract_pages_to_bytes(_handle, idx, (uintptr_t)count,
                                                        &len, &code);
    if (idx)
        free(idx);
    return POXTakeBytes(p, (NSUInteger)len, code, @"extractPagesToBytes", error);
}

- (BOOL)saveToPath:(NSString*)path error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.saveToPath", error))
        return NO;
    if (!POXCheckString(path, @"DocumentEditor.saveToPath", error))
        return NO;
    int32_t code = 0;
    if (document_editor_save(_handle, path.UTF8String, &code) != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"save");
        return NO;
    }
    return YES;
}

- (NSData*)saveToBytesWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.saveToBytesWithError", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = document_editor_save_to_bytes(_handle, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"saveToBytes", error);
}

- (NSData*)saveToBytesCompress:(BOOL)compress
                garbageCollect:(BOOL)garbageCollect
                     linearize:(BOOL)linearize
                         error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.saveToBytesCompress", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = document_editor_save_to_bytes_with_options(
        _handle, compress ? true : false, garbageCollect ? true : false,
        linearize ? true : false, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"saveToBytesWithOptions", error);
}

- (BOOL)saveEncryptedToPath:(NSString*)path
               userPassword:(NSString*)userPassword
              ownerPassword:(NSString*)ownerPassword
                      error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.saveEncryptedToPath", error))
        return NO;
    if (!POXCheckString(path, @"DocumentEditor.saveEncryptedToPath", error) ||
        !POXCheckString(userPassword, @"DocumentEditor.saveEncryptedToPath", error) ||
        !POXCheckString(ownerPassword, @"DocumentEditor.saveEncryptedToPath", error))
        return NO;
    int32_t code = 0;
    if (document_editor_save_encrypted(_handle, path.UTF8String,
                                       userPassword.UTF8String,
                                       ownerPassword.UTF8String, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"saveEncrypted");
        return NO;
    }
    return YES;
}

- (NSData*)saveEncryptedToBytesWithUserPassword:(NSString*)userPassword
                                  ownerPassword:(NSString*)ownerPassword
                                          error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.saveEncryptedToBytesWithUserPassword",
                      error))
        return nil;
    if (!POXCheckString(userPassword,
                        @"DocumentEditor.saveEncryptedToBytesWithUserPassword",
                        error) ||
        !POXCheckString(ownerPassword,
                        @"DocumentEditor.saveEncryptedToBytesWithUserPassword", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = document_editor_save_encrypted_to_bytes(
        _handle, userPassword.UTF8String, ownerPassword.UTF8String, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"saveEncryptedToBytes", error);
}

// ── Phase-7: geometric redaction + barcode placement ─────────────────────────

- (BOOL)redactionAddPage:(NSInteger)page
                      x1:(double)x1
                      y1:(double)y1
                      x2:(double)x2
                      y2:(double)y2
                       r:(double)r
                       g:(double)g
                       b:(double)b
                   error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.redactionAddPage", error))
        return NO;
    int32_t code = 0;
    if (pdf_redaction_add(_handle, (uintptr_t)page, x1, y1, x2, y2, r, g, b, &code) !=
            0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"redactionAdd");
        return NO;
    }
    return YES;
}

- (int32_t)redactionCount:(NSInteger)page error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.redactionCount", error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_redaction_count(_handle, (uintptr_t)page, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"redactionCount");
    return n;
}

- (int32_t)redactionApplyScrubMetadata:(BOOL)scrubMetadata
                                     r:(double)r
                                     g:(double)g
                                     b:(double)b
                                 error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.redactionApplyScrubMetadata", error))
        return -1;
    int32_t code = 0;
    int32_t n =
        pdf_redaction_apply(_handle, scrubMetadata ? true : false, r, g, b, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"redactionApply");
    return n;
}

- (int32_t)redactionScrubMetadataWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.redactionScrubMetadataWithError",
                      error))
        return -1;
    int32_t code = 0;
    int32_t n = pdf_redaction_scrub_metadata(_handle, &code);
    if (n < 0 && error)
        *error = POXMakeError(code, @"redactionScrubMetadata");
    return n;
}

- (BOOL)addBarcode:(POXBarcode*)barcode
              page:(NSInteger)page
                 x:(float)x
                 y:(float)y
             width:(float)width
            height:(float)height
             error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.addBarcode", error))
        return NO;
    int32_t code = 0;
    if (pdf_add_barcode_to_page(_handle, (int32_t)page, [barcode POX_handle], x, y,
                                width, height, &code) != 0 ||
        code != 0) {
        if (error)
            *error = POXMakeError(code, @"addBarcodeToPage");
        return NO;
    }
    return YES;
}

- (BOOL)importFdfBytes:(NSData*)data error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.importFdfBytes", error))
        return NO;
    int32_t code = 0;
    int32_t rc =
        pdf_editor_import_fdf_bytes(_handle, data.bytes, (uintptr_t)data.length, &code);
    if (rc != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"importFdfBytes");
        return NO;
    }
    return YES;
}

- (BOOL)importXfdfBytes:(NSData*)data error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"DocumentEditor.importXfdfBytes", error))
        return NO;
    int32_t code = 0;
    int32_t rc = pdf_editor_import_xfdf_bytes(_handle, data.bytes,
                                              (uintptr_t)data.length, &code);
    if (rc != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, @"importXfdfBytes");
        return NO;
    }
    return YES;
}

@end

// ── PDF creation builder API ─────────────────────────────────────────────────
//
// POXDocumentBuilder owns an FfiDocumentBuilder; -page:/-letterPage/-a4Page
// produce a POXPageBuilder owning an FfiPageBuilder. POXEmbeddedFont owns an
// EmbeddedFont, whose ownership transfers to the builder on a successful
// register (the wrapper handle is then nulled). All int32 ops are status codes
// (0 == ok); a non-zero return or non-zero error_code surfaces as NSError.

// Private initializers used across builder types.
@interface POXEmbeddedFont ()
- (instancetype)initWithHandle:(EmbeddedFont*)handle;
- (EmbeddedFont*)takeHandle; // releases ownership without freeing
@end

@interface POXPageBuilder ()
- (instancetype)initWithHandle:(FfiPageBuilder*)handle;
@end

@implementation POXEmbeddedFont {
    EmbeddedFont* _handle;
}

+ (instancetype)fromPath:(NSString*)path error:(NSError**)error {
    if (!POXCheckString(path, @"embeddedFontFromFile", error))
        return nil;
    int32_t code = 0;
    EmbeddedFont* h = pdf_embedded_font_from_file(path.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"embeddedFontFromFile");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)fromBytes:(NSData*)data name:(NSString*)name error:(NSError**)error {
    if (!POXCheckString(name, @"embeddedFontFromBytes", error))
        return nil;
    int32_t code = 0;
    EmbeddedFont* h = pdf_embedded_font_from_bytes(
        data.bytes, data.length, name ? name.UTF8String : NULL, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"embeddedFontFromBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(EmbeddedFont*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (EmbeddedFont*)takeHandle {
    EmbeddedFont* h = _handle;
    _handle = NULL;
    return h;
}

- (void)close {
    if (_handle) {
        pdf_embedded_font_free(_handle);
        _handle = NULL;
    }
}

- (void)dealloc {
    if (_handle)
        pdf_embedded_font_free(_handle);
}

@end

@implementation POXPageBuilder {
    FfiPageBuilder* _handle;
}

- (instancetype)initWithHandle:(FfiPageBuilder*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (void)dealloc {
    if (_handle)
        pdf_page_builder_free(_handle);
}

// Guard against use after -done/-close. Returns NO and sets `error` if closed.
- (BOOL)checkOpen:(NSString*)op error:(NSError**)error {
    return POXCheckOpen(_handle, op, error);
}

// Wrap a status-code (0 == ok) FFI op result + error_code into BOOL + NSError.
static BOOL POXPageStatus(int32_t rc, int32_t code, NSString* op, NSError** error) {
    if (rc != 0 || code != 0) {
        if (error)
            *error = POXMakeError(code, op);
        return NO;
    }
    return YES;
}

#define POX_PAGE_GUARD(op)                                                             \
    if (![self checkOpen:(op) error:error])                                            \
    return NO

- (BOOL)font:(NSString*)name size:(float)size error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFont");
    if (!POXCheckString(name, @"pageFont", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_font(_handle, name.UTF8String, size, &code),
                         code, @"pageFont", error);
}

- (BOOL)at:(float)x y:(float)y error:(NSError**)error {
    POX_PAGE_GUARD(@"pageAt");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_at(_handle, x, y, &code), code, @"pageAt",
                         error);
}

- (BOOL)text:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageText");
    if (!POXCheckString(text, @"pageText", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_text(_handle, text.UTF8String, &code), code,
                         @"pageText", error);
}

- (BOOL)heading:(uint8_t)level text:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageHeading");
    if (!POXCheckString(text, @"pageHeading", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_heading(_handle, level, text.UTF8String, &code), code,
        @"pageHeading", error);
}

- (BOOL)paragraph:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageParagraph");
    if (!POXCheckString(text, @"pageParagraph", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_paragraph(_handle, text.UTF8String, &code),
                         code, @"pageParagraph", error);
}

- (BOOL)space:(float)points error:(NSError**)error {
    POX_PAGE_GUARD(@"pageSpace");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_space(_handle, points, &code), code,
                         @"pageSpace", error);
}

- (BOOL)horizontalRule:(NSError**)error {
    POX_PAGE_GUARD(@"pageHorizontalRule");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_horizontal_rule(_handle, &code), code,
                         @"pageHorizontalRule", error);
}

- (BOOL)linkUrl:(NSString*)url error:(NSError**)error {
    POX_PAGE_GUARD(@"pageLinkUrl");
    if (!POXCheckString(url, @"pageLinkUrl", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_link_url(_handle, url.UTF8String, &code),
                         code, @"pageLinkUrl", error);
}

- (BOOL)linkPage:(NSInteger)page error:(NSError**)error {
    POX_PAGE_GUARD(@"pageLinkPage");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_link_page(_handle, (uintptr_t)page, &code),
                         code, @"pageLinkPage", error);
}

- (BOOL)linkNamed:(NSString*)destination error:(NSError**)error {
    POX_PAGE_GUARD(@"pageLinkNamed");
    if (!POXCheckString(destination, @"pageLinkNamed", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_link_named(_handle, destination.UTF8String, &code), code,
        @"pageLinkNamed", error);
}

- (BOOL)linkJavascript:(NSString*)script error:(NSError**)error {
    POX_PAGE_GUARD(@"pageLinkJavascript");
    if (!POXCheckString(script, @"pageLinkJavascript", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_link_javascript(_handle, script.UTF8String, &code), code,
        @"pageLinkJavascript", error);
}

- (BOOL)onOpen:(NSString*)script error:(NSError**)error {
    POX_PAGE_GUARD(@"pageOnOpen");
    if (!POXCheckString(script, @"pageOnOpen", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_on_open(_handle, script.UTF8String, &code),
                         code, @"pageOnOpen", error);
}

- (BOOL)onClose:(NSString*)script error:(NSError**)error {
    POX_PAGE_GUARD(@"pageOnClose");
    if (!POXCheckString(script, @"pageOnClose", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_on_close(_handle, script.UTF8String, &code),
                         code, @"pageOnClose", error);
}

- (BOOL)fieldKeystroke:(NSString*)script error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFieldKeystroke");
    if (!POXCheckString(script, @"pageFieldKeystroke", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_field_keystroke(_handle, script.UTF8String, &code), code,
        @"pageFieldKeystroke", error);
}

- (BOOL)fieldFormat:(NSString*)script error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFieldFormat");
    if (!POXCheckString(script, @"pageFieldFormat", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_field_format(_handle, script.UTF8String, &code), code,
        @"pageFieldFormat", error);
}

- (BOOL)fieldValidate:(NSString*)script error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFieldValidate");
    if (!POXCheckString(script, @"pageFieldValidate", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_field_validate(_handle, script.UTF8String, &code), code,
        @"pageFieldValidate", error);
}

- (BOOL)fieldCalculate:(NSString*)script error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFieldCalculate");
    if (!POXCheckString(script, @"pageFieldCalculate", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_field_calculate(_handle, script.UTF8String, &code), code,
        @"pageFieldCalculate", error);
}

- (BOOL)highlightR:(float)r g:(float)g b:(float)b error:(NSError**)error {
    POX_PAGE_GUARD(@"pageHighlight");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_highlight(_handle, r, g, b, &code), code,
                         @"pageHighlight", error);
}

- (BOOL)underlineR:(float)r g:(float)g b:(float)b error:(NSError**)error {
    POX_PAGE_GUARD(@"pageUnderline");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_underline(_handle, r, g, b, &code), code,
                         @"pageUnderline", error);
}

- (BOOL)strikeoutR:(float)r g:(float)g b:(float)b error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStrikeout");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_strikeout(_handle, r, g, b, &code), code,
                         @"pageStrikeout", error);
}

- (BOOL)squigglyR:(float)r g:(float)g b:(float)b error:(NSError**)error {
    POX_PAGE_GUARD(@"pageSquiggly");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_squiggly(_handle, r, g, b, &code), code,
                         @"pageSquiggly", error);
}

- (BOOL)stickyNote:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStickyNote");
    if (!POXCheckString(text, @"pageStickyNote", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_sticky_note(_handle, text.UTF8String, &code),
                         code, @"pageStickyNote", error);
}

- (BOOL)stickyNoteAt:(float)x y:(float)y text:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStickyNoteAt");
    if (!POXCheckString(text, @"pageStickyNoteAt", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_sticky_note_at(_handle, x, y, text.UTF8String, &code), code,
        @"pageStickyNoteAt", error);
}

- (BOOL)watermark:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageWatermark");
    if (!POXCheckString(text, @"pageWatermark", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_watermark(_handle, text.UTF8String, &code),
                         code, @"pageWatermark", error);
}

- (BOOL)watermarkConfidential:(NSError**)error {
    POX_PAGE_GUARD(@"pageWatermarkConfidential");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_watermark_confidential(_handle, &code), code,
                         @"pageWatermarkConfidential", error);
}

- (BOOL)watermarkDraft:(NSError**)error {
    POX_PAGE_GUARD(@"pageWatermarkDraft");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_watermark_draft(_handle, &code), code,
                         @"pageWatermarkDraft", error);
}

- (BOOL)stamp:(NSString*)typeName error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStamp");
    if (!POXCheckString(typeName, @"pageStamp", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_stamp(_handle, typeName.UTF8String, &code),
                         code, @"pageStamp", error);
}

- (BOOL)freetextAtX:(float)x
                  y:(float)y
                  w:(float)w
                  h:(float)h
               text:(NSString*)text
              error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFreetext");
    if (!POXCheckString(text, @"pageFreetext", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_freetext(_handle, x, y, w, h, text.UTF8String, &code), code,
        @"pageFreetext", error);
}

- (BOOL)textFieldName:(NSString*)name
                    x:(float)x
                    y:(float)y
                    w:(float)w
                    h:(float)h
         defaultValue:(NSString*)defaultValue
                error:(NSError**)error {
    POX_PAGE_GUARD(@"pageTextField");
    if (!POXCheckString(name, @"pageTextField", error) ||
        !POXCheckString(defaultValue, @"pageTextField", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_text_field(
                             _handle, name.UTF8String, x, y, w, h,
                             defaultValue ? defaultValue.UTF8String : NULL, &code),
                         code, @"pageTextField", error);
}

- (BOOL)checkboxName:(NSString*)name
                   x:(float)x
                   y:(float)y
                   w:(float)w
                   h:(float)h
             checked:(BOOL)checked
               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageCheckbox");
    if (!POXCheckString(name, @"pageCheckbox", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_checkbox(_handle, name.UTF8String, x, y, w, h,
                                                   checked ? 1 : 0, &code),
                         code, @"pageCheckbox", error);
}

- (BOOL)comboBoxName:(NSString*)name
                   x:(float)x
                   y:(float)y
                   w:(float)w
                   h:(float)h
             options:(NSArray<NSString*>*)options
            selected:(NSString*)selected
               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageComboBox");
    if (!POXCheckStrings(options, @"pageComboBox", error) ||
        !POXCheckString(name, @"pageComboBox", error) ||
        !POXCheckString(selected, @"pageComboBox", error))
        return NO;
    NSUInteger count = options.count;
    const char** opts = count ? (const char**)malloc(sizeof(char*) * count) : NULL;
    for (NSUInteger i = 0; i < count; ++i)
        opts[i] = options[i].UTF8String;
    int32_t code = 0;
    int32_t rc = pdf_page_builder_combo_box(
        _handle, name.UTF8String, x, y, w, h, opts, (uintptr_t)count,
        selected ? selected.UTF8String : NULL, &code);
    if (opts)
        free(opts);
    return POXPageStatus(rc, code, @"pageComboBox", error);
}

- (BOOL)radioGroupName:(NSString*)name
                values:(NSArray<NSString*>*)values
                    xs:(NSArray<NSNumber*>*)xs
                    ys:(NSArray<NSNumber*>*)ys
                    ws:(NSArray<NSNumber*>*)ws
                    hs:(NSArray<NSNumber*>*)hs
              selected:(NSString*)selected
                 error:(NSError**)error {
    POX_PAGE_GUARD(@"pageRadioGroup");
    if (!POXCheckStrings(values, @"pageRadioGroup", error) ||
        !POXCheckString(name, @"pageRadioGroup", error) ||
        !POXCheckString(selected, @"pageRadioGroup", error))
        return NO;
    NSUInteger count = values.count;
    const char** vals = count ? (const char**)malloc(sizeof(char*) * count) : NULL;
    float* fxs = count ? (float*)malloc(sizeof(float) * count) : NULL;
    float* fys = count ? (float*)malloc(sizeof(float) * count) : NULL;
    float* fws = count ? (float*)malloc(sizeof(float) * count) : NULL;
    float* fhs = count ? (float*)malloc(sizeof(float) * count) : NULL;
    for (NSUInteger i = 0; i < count; ++i) {
        vals[i] = values[i].UTF8String;
        fxs[i] = i < xs.count ? xs[i].floatValue : 0.0f;
        fys[i] = i < ys.count ? ys[i].floatValue : 0.0f;
        fws[i] = i < ws.count ? ws[i].floatValue : 0.0f;
        fhs[i] = i < hs.count ? hs[i].floatValue : 0.0f;
    }
    int32_t code = 0;
    int32_t rc = pdf_page_builder_radio_group(
        _handle, name.UTF8String, vals, fxs, fys, fws, fhs, (uintptr_t)count,
        selected ? selected.UTF8String : NULL, &code);
    if (vals)
        free(vals);
    if (fxs)
        free(fxs);
    if (fys)
        free(fys);
    if (fws)
        free(fws);
    if (fhs)
        free(fhs);
    return POXPageStatus(rc, code, @"pageRadioGroup", error);
}

- (BOOL)pushButtonName:(NSString*)name
                     x:(float)x
                     y:(float)y
                     w:(float)w
                     h:(float)h
               caption:(NSString*)caption
                 error:(NSError**)error {
    POX_PAGE_GUARD(@"pagePushButton");
    if (!POXCheckString(name, @"pagePushButton", error) ||
        !POXCheckString(caption, @"pagePushButton", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_push_button(_handle, name.UTF8String, x, y, w,
                                                      h, caption.UTF8String, &code),
                         code, @"pagePushButton", error);
}

- (BOOL)signatureFieldName:(NSString*)name
                         x:(float)x
                         y:(float)y
                         w:(float)w
                         h:(float)h
                     error:(NSError**)error {
    POX_PAGE_GUARD(@"pageSignatureField");
    if (!POXCheckString(name, @"pageSignatureField", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_signature_field(_handle, name.UTF8String, x, y, w, h, &code),
        code, @"pageSignatureField", error);
}

- (BOOL)footnoteRefMark:(NSString*)refMark
               noteText:(NSString*)noteText
                  error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFootnote");
    if (!POXCheckString(refMark, @"pageFootnote", error) ||
        !POXCheckString(noteText, @"pageFootnote", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_footnote(_handle, refMark.UTF8String,
                                                   noteText.UTF8String, &code),
                         code, @"pageFootnote", error);
}

- (BOOL)columnsCount:(uint32_t)columnCount
               gapPt:(float)gapPt
                text:(NSString*)text
               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageColumns");
    if (!POXCheckString(text, @"pageColumns", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_columns(_handle, columnCount, gapPt, text.UTF8String, &code),
        code, @"pageColumns", error);
}

- (BOOL)inlineText:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageInline");
    if (!POXCheckString(text, @"pageInline", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_inline(_handle, text.UTF8String, &code), code,
                         @"pageInline", error);
}

- (BOOL)inlineBold:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageInlineBold");
    if (!POXCheckString(text, @"pageInlineBold", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_inline_bold(_handle, text.UTF8String, &code),
                         code, @"pageInlineBold", error);
}

- (BOOL)inlineItalic:(NSString*)text error:(NSError**)error {
    POX_PAGE_GUARD(@"pageInlineItalic");
    if (!POXCheckString(text, @"pageInlineItalic", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_inline_italic(_handle, text.UTF8String, &code), code,
        @"pageInlineItalic", error);
}

- (BOOL)inlineColorR:(float)r
                   g:(float)g
                   b:(float)b
                text:(NSString*)text
               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageInlineColor");
    if (!POXCheckString(text, @"pageInlineColor", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_inline_color(_handle, r, g, b, text.UTF8String, &code), code,
        @"pageInlineColor", error);
}

- (BOOL)newline:(NSError**)error {
    POX_PAGE_GUARD(@"pageNewline");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_newline(_handle, &code), code, @"pageNewline",
                         error);
}

- (BOOL)barcode1d:(int32_t)barcodeType
             data:(NSString*)data
                x:(float)x
                y:(float)y
                w:(float)w
                h:(float)h
            error:(NSError**)error {
    POX_PAGE_GUARD(@"pageBarcode1d");
    if (!POXCheckString(data, @"pageBarcode1d", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_barcode_1d(
                             _handle, barcodeType, data.UTF8String, x, y, w, h, &code),
                         code, @"pageBarcode1d", error);
}

- (BOOL)barcodeQrData:(NSString*)data
                    x:(float)x
                    y:(float)y
                 size:(float)size
                error:(NSError**)error {
    POX_PAGE_GUARD(@"pageBarcodeQr");
    if (!POXCheckString(data, @"pageBarcodeQr", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_barcode_qr(_handle, data.UTF8String, x, y, size, &code), code,
        @"pageBarcodeQr", error);
}

- (BOOL)image:(NSData*)bytes
            x:(float)x
            y:(float)y
            w:(float)w
            h:(float)h
        error:(NSError**)error {
    POX_PAGE_GUARD(@"pageImage");
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_image(_handle, bytes.bytes, bytes.length, x, y, w, h, &code),
        code, @"pageImage", error);
}

- (BOOL)imageWithAlt:(NSData*)bytes
                   x:(float)x
                   y:(float)y
                   w:(float)w
                   h:(float)h
             altText:(NSString*)altText
               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageImageWithAlt");
    if (!POXCheckString(altText, @"pageImageWithAlt", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_image_with_alt(_handle, bytes.bytes,
                                                         bytes.length, x, y, w, h,
                                                         altText.UTF8String, &code),
                         code, @"pageImageWithAlt", error);
}

- (BOOL)imageArtifact:(NSData*)bytes
                    x:(float)x
                    y:(float)y
                    w:(float)w
                    h:(float)h
                error:(NSError**)error {
    POX_PAGE_GUARD(@"pageImageArtifact");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_image_artifact(
                             _handle, bytes.bytes, bytes.length, x, y, w, h, &code),
                         code, @"pageImageArtifact", error);
}

- (BOOL)rectX:(float)x y:(float)y w:(float)w h:(float)h error:(NSError**)error {
    POX_PAGE_GUARD(@"pageRect");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_rect(_handle, x, y, w, h, &code), code,
                         @"pageRect", error);
}

- (BOOL)filledRectX:(float)x
                  y:(float)y
                  w:(float)w
                  h:(float)h
                  r:(float)r
                  g:(float)g
                  b:(float)b
              error:(NSError**)error {
    POX_PAGE_GUARD(@"pageFilledRect");
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_filled_rect(_handle, x, y, w, h, r, g, b, &code), code,
        @"pageFilledRect", error);
}

- (BOOL)lineX1:(float)x1 y1:(float)y1 x2:(float)x2 y2:(float)y2 error:(NSError**)error {
    POX_PAGE_GUARD(@"pageLine");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_line(_handle, x1, y1, x2, y2, &code), code,
                         @"pageLine", error);
}

- (BOOL)strokeRectX:(float)x
                  y:(float)y
                  w:(float)w
                  h:(float)h
              width:(float)width
                  r:(float)r
                  g:(float)g
                  b:(float)b
              error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStrokeRect");
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_stroke_rect(_handle, x, y, w, h, width, r, g, b, &code), code,
        @"pageStrokeRect", error);
}

- (BOOL)strokeLineX1:(float)x1
                  y1:(float)y1
                  x2:(float)x2
                  y2:(float)y2
               width:(float)width
                   r:(float)r
                   g:(float)g
                   b:(float)b
               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStrokeLine");
    int32_t code = 0;
    return POXPageStatus(
        pdf_page_builder_stroke_line(_handle, x1, y1, x2, y2, width, r, g, b, &code),
        code, @"pageStrokeLine", error);
}

// Marshal an NSArray<NSNumber*> dash pattern into a heap float array.
static float* POXFloatArray(NSArray<NSNumber*>* nums, NSUInteger* outCount) {
    NSUInteger n = nums.count;
    *outCount = n;
    if (n == 0)
        return NULL;
    float* a = (float*)malloc(sizeof(float) * n);
    for (NSUInteger i = 0; i < n; ++i)
        a[i] = nums[i].floatValue;
    return a;
}

- (BOOL)strokeRectDashedX:(float)x
                        y:(float)y
                        w:(float)w
                        h:(float)h
                    width:(float)width
                        r:(float)r
                        g:(float)g
                        b:(float)b
                dashArray:(NSArray<NSNumber*>*)dashArray
                    phase:(float)phase
                    error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStrokeRectDashed");
    NSUInteger n = 0;
    float* dash = POXFloatArray(dashArray, &n);
    int32_t code = 0;
    int32_t rc = pdf_page_builder_stroke_rect_dashed(
        _handle, x, y, w, h, width, r, g, b, dash, (uintptr_t)n, phase, &code);
    if (dash)
        free(dash);
    return POXPageStatus(rc, code, @"pageStrokeRectDashed", error);
}

- (BOOL)strokeLineDashedX1:(float)x1
                        y1:(float)y1
                        x2:(float)x2
                        y2:(float)y2
                     width:(float)width
                         r:(float)r
                         g:(float)g
                         b:(float)b
                 dashArray:(NSArray<NSNumber*>*)dashArray
                     phase:(float)phase
                     error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStrokeLineDashed");
    NSUInteger n = 0;
    float* dash = POXFloatArray(dashArray, &n);
    int32_t code = 0;
    int32_t rc = pdf_page_builder_stroke_line_dashed(
        _handle, x1, y1, x2, y2, width, r, g, b, dash, (uintptr_t)n, phase, &code);
    if (dash)
        free(dash);
    return POXPageStatus(rc, code, @"pageStrokeLineDashed", error);
}

- (BOOL)textInRectX:(float)x
                  y:(float)y
                  w:(float)w
                  h:(float)h
               text:(NSString*)text
              align:(int32_t)align
              error:(NSError**)error {
    POX_PAGE_GUARD(@"pageTextInRect");
    if (!POXCheckString(text, @"pageTextInRect", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_text_in_rect(_handle, x, y, w, h,
                                                       text.UTF8String, align, &code),
                         code, @"pageTextInRect", error);
}

- (BOOL)newPageSameSize:(NSError**)error {
    POX_PAGE_GUARD(@"pageNewPageSameSize");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_new_page_same_size(_handle, &code), code,
                         @"pageNewPageSameSize", error);
}

- (BOOL)tableColumns:(NSArray<NSNumber*>*)widths
              aligns:(NSArray<NSNumber*>*)aligns
                rows:(NSArray<NSArray<NSString*>*>*)rows
           hasHeader:(BOOL)hasHeader
               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageTable");
    for (NSArray<NSString*>* row in rows) {
        if (!POXCheckStrings(row, @"pageTable", error))
            return NO;
    }
    NSUInteger nCols = widths.count;
    NSUInteger nRows = rows.count;
    NSUInteger nCells = nCols * nRows;
    float* fwidths = nCols ? (float*)malloc(sizeof(float) * nCols) : NULL;
    int32_t* ialigns = nCols ? (int32_t*)malloc(sizeof(int32_t) * nCols) : NULL;
    for (NSUInteger c = 0; c < nCols; ++c) {
        fwidths[c] = widths[c].floatValue;
        ialigns[c] = c < aligns.count ? (int32_t)aligns[c].integerValue : 0;
    }
    // Guard on (nRows && nCols), the exact conditions under which the fill
    // loops below run, so the analyzer can prove `cells` is non-NULL on that
    // path (matching fwidths/ialigns above). nCells == nCols * nRows.
    const char** cells =
        (nRows && nCols) ? (const char**)malloc(sizeof(char*) * nCells) : NULL;
    for (NSUInteger rIdx = 0; rIdx < nRows; ++rIdx) {
        NSArray<NSString*>* row = rows[rIdx];
        for (NSUInteger c = 0; c < nCols; ++c)
            cells[rIdx * nCols + c] = c < row.count ? row[c].UTF8String : "";
    }
    int32_t code = 0;
    int32_t rc =
        pdf_page_builder_table(_handle, (uintptr_t)nCols, fwidths, ialigns,
                               (uintptr_t)nRows, cells, hasHeader ? 1 : 0, &code);
    if (fwidths)
        free(fwidths);
    if (ialigns)
        free(ialigns);
    if (cells)
        free(cells);
    return POXPageStatus(rc, code, @"pageTable", error);
}

- (BOOL)streamingTableBeginHeaders:(NSArray<NSString*>*)headers
                            widths:(NSArray<NSNumber*>*)widths
                            aligns:(NSArray<NSNumber*>*)aligns
                      repeatHeader:(BOOL)repeatHeader
                             error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStreamingTableBegin");
    if (!POXCheckStrings(headers, @"pageStreamingTableBegin", error))
        return NO;
    NSUInteger n = headers.count;
    const char** hdrs = n ? (const char**)malloc(sizeof(char*) * n) : NULL;
    float* fwidths = n ? (float*)malloc(sizeof(float) * n) : NULL;
    int32_t* ialigns = n ? (int32_t*)malloc(sizeof(int32_t) * n) : NULL;
    for (NSUInteger i = 0; i < n; ++i) {
        hdrs[i] = headers[i].UTF8String;
        fwidths[i] = i < widths.count ? widths[i].floatValue : 0.0f;
        ialigns[i] = i < aligns.count ? (int32_t)aligns[i].integerValue : 0;
    }
    int32_t code = 0;
    int32_t rc = pdf_page_builder_streaming_table_begin(
        _handle, (uintptr_t)n, hdrs, fwidths, ialigns, repeatHeader ? 1 : 0, &code);
    if (hdrs)
        free(hdrs);
    if (fwidths)
        free(fwidths);
    if (ialigns)
        free(ialigns);
    return POXPageStatus(rc, code, @"pageStreamingTableBegin", error);
}

- (BOOL)streamingTableBeginV2Headers:(NSArray<NSString*>*)headers
                              widths:(NSArray<NSNumber*>*)widths
                              aligns:(NSArray<NSNumber*>*)aligns
                        repeatHeader:(BOOL)repeatHeader
                                mode:(int32_t)mode
                          sampleRows:(NSInteger)sampleRows
                       minColWidthPt:(float)minColWidthPt
                       maxColWidthPt:(float)maxColWidthPt
                          maxRowspan:(NSInteger)maxRowspan
                               error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStreamingTableBeginV2");
    if (!POXCheckStrings(headers, @"pageStreamingTableBeginV2", error))
        return NO;
    NSUInteger n = headers.count;
    const char** hdrs = n ? (const char**)malloc(sizeof(char*) * n) : NULL;
    float* fwidths = n ? (float*)malloc(sizeof(float) * n) : NULL;
    int32_t* ialigns = n ? (int32_t*)malloc(sizeof(int32_t) * n) : NULL;
    for (NSUInteger i = 0; i < n; ++i) {
        hdrs[i] = headers[i].UTF8String;
        fwidths[i] = i < widths.count ? widths[i].floatValue : 0.0f;
        ialigns[i] = i < aligns.count ? (int32_t)aligns[i].integerValue : 0;
    }
    int32_t code = 0;
    int32_t rc = pdf_page_builder_streaming_table_begin_v2(
        _handle, (uintptr_t)n, hdrs, fwidths, ialigns, repeatHeader ? 1 : 0, mode,
        (uintptr_t)sampleRows, minColWidthPt, maxColWidthPt, (uintptr_t)maxRowspan,
        &code);
    if (hdrs)
        free(hdrs);
    if (fwidths)
        free(fwidths);
    if (ialigns)
        free(ialigns);
    return POXPageStatus(rc, code, @"pageStreamingTableBeginV2", error);
}

- (BOOL)streamingTableSetBatchSize:(NSInteger)batchSize error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStreamingTableSetBatchSize");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_streaming_table_set_batch_size(
                             _handle, (uintptr_t)batchSize, &code),
                         code, @"pageStreamingTableSetBatchSize", error);
}

- (NSInteger)streamingTablePendingRowCount {
    POXRequireOpen(_handle, @"PageBuilder.streamingTablePendingRowCount");
    return (NSInteger)pdf_page_builder_streaming_table_pending_row_count(_handle);
}

- (NSInteger)streamingTableBatchCount {
    POXRequireOpen(_handle, @"PageBuilder.streamingTableBatchCount");
    return (NSInteger)pdf_page_builder_streaming_table_batch_count(_handle);
}

- (BOOL)streamingTableFlush:(NSError**)error {
    POX_PAGE_GUARD(@"pageStreamingTableFlush");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_streaming_table_flush(_handle, &code), code,
                         @"pageStreamingTableFlush", error);
}

- (BOOL)streamingTablePushRow:(NSArray<NSString*>*)cells error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStreamingTablePushRow");
    if (!POXCheckStrings(cells, @"pageStreamingTablePushRow", error))
        return NO;
    NSUInteger n = cells.count;
    const char** c = n ? (const char**)malloc(sizeof(char*) * n) : NULL;
    for (NSUInteger i = 0; i < n; ++i)
        c[i] = cells[i].UTF8String;
    int32_t code = 0;
    int32_t rc =
        pdf_page_builder_streaming_table_push_row(_handle, (uintptr_t)n, c, &code);
    if (c)
        free(c);
    return POXPageStatus(rc, code, @"pageStreamingTablePushRow", error);
}

- (BOOL)streamingTablePushRowV2:(NSArray<NSString*>*)cells
                       rowspans:(NSArray<NSNumber*>*)rowspans
                          error:(NSError**)error {
    POX_PAGE_GUARD(@"pageStreamingTablePushRowV2");
    if (!POXCheckStrings(cells, @"pageStreamingTablePushRowV2", error))
        return NO;
    NSUInteger n = cells.count;
    const char** c = n ? (const char**)malloc(sizeof(char*) * n) : NULL;
    for (NSUInteger i = 0; i < n; ++i)
        c[i] = cells[i].UTF8String;
    uintptr_t* spans =
        (rowspans && n) ? (uintptr_t*)malloc(sizeof(uintptr_t) * n) : NULL;
    if (spans)
        for (NSUInteger i = 0; i < n; ++i)
            spans[i] = i < rowspans.count ? (uintptr_t)rowspans[i].integerValue : 1;
    int32_t code = 0;
    int32_t rc = pdf_page_builder_streaming_table_push_row_v2(_handle, (uintptr_t)n, c,
                                                              spans, &code);
    if (c)
        free(c);
    if (spans)
        free(spans);
    return POXPageStatus(rc, code, @"pageStreamingTablePushRowV2", error);
}

- (BOOL)streamingTableFinish:(NSError**)error {
    POX_PAGE_GUARD(@"pageStreamingTableFinish");
    int32_t code = 0;
    return POXPageStatus(pdf_page_builder_streaming_table_finish(_handle, &code), code,
                         @"pageStreamingTableFinish", error);
}

- (BOOL)done:(NSError**)error {
    POX_PAGE_GUARD(@"pageDone");
    int32_t code = 0;
    int32_t rc = pdf_page_builder_done(_handle, &code);
    // _done consumes the native handle on success. On failure the handle is
    // still ours and its operations are spent, so it is freed here.
    if (rc != 0 || code != 0)
        pdf_page_builder_free(_handle);
    _handle = NULL;
    return POXPageStatus(rc, code, @"pageDone", error);
}

- (void)close {
    if (_handle) {
        pdf_page_builder_free(_handle);
        _handle = NULL;
    }
}

@end

@implementation POXDocumentBuilder {
    FfiDocumentBuilder* _handle;
}

+ (instancetype)createWithError:(NSError**)error {
    int32_t code = 0;
    FfiDocumentBuilder* h = pdf_document_builder_create(&code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"documentBuilderCreate");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(FfiDocumentBuilder*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (void)dealloc {
    if (_handle)
        pdf_document_builder_free(_handle);
}

- (BOOL)checkOpen:(NSString*)op error:(NSError**)error {
    return POXCheckOpen(_handle, op, error);
}

#define POX_DOC_GUARD(op)                                                              \
    if (![self checkOpen:(op) error:error])                                            \
    return NO

- (BOOL)setTitle:(NSString*)title error:(NSError**)error {
    POX_DOC_GUARD(@"setTitle");
    if (!POXCheckString(title, @"setTitle", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_document_builder_set_title(_handle, title.UTF8String, &code), code,
        @"setTitle", error);
}

- (BOOL)setAuthor:(NSString*)author error:(NSError**)error {
    POX_DOC_GUARD(@"setAuthor");
    if (!POXCheckString(author, @"setAuthor", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_document_builder_set_author(_handle, author.UTF8String, &code), code,
        @"setAuthor", error);
}

- (BOOL)setSubject:(NSString*)subject error:(NSError**)error {
    POX_DOC_GUARD(@"setSubject");
    if (!POXCheckString(subject, @"setSubject", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_document_builder_set_subject(_handle, subject.UTF8String, &code), code,
        @"setSubject", error);
}

- (BOOL)setKeywords:(NSString*)keywords error:(NSError**)error {
    POX_DOC_GUARD(@"setKeywords");
    if (!POXCheckString(keywords, @"setKeywords", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_document_builder_set_keywords(_handle, keywords.UTF8String, &code), code,
        @"setKeywords", error);
}

- (BOOL)setCreator:(NSString*)creator error:(NSError**)error {
    POX_DOC_GUARD(@"setCreator");
    if (!POXCheckString(creator, @"setCreator", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_document_builder_set_creator(_handle, creator.UTF8String, &code), code,
        @"setCreator", error);
}

- (BOOL)onOpen:(NSString*)script error:(NSError**)error {
    POX_DOC_GUARD(@"documentOnOpen");
    if (!POXCheckString(script, @"documentOnOpen", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(
        pdf_document_builder_on_open(_handle, script.UTF8String, &code), code,
        @"documentOnOpen", error);
}

- (BOOL)taggedPdfUa1:(NSError**)error {
    POX_DOC_GUARD(@"taggedPdfUa1");
    int32_t code = 0;
    return POXPageStatus(pdf_document_builder_tagged_pdf_ua1(_handle, &code), code,
                         @"taggedPdfUa1", error);
}

- (BOOL)language:(NSString*)lang error:(NSError**)error {
    POX_DOC_GUARD(@"language");
    if (!POXCheckString(lang, @"language", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_document_builder_language(_handle, lang.UTF8String, &code),
                         code, @"language", error);
}

- (BOOL)namedDestination:(NSString*)name page:(NSInteger)page error:(NSError**)error {
    POX_DOC_GUARD(@"namedDestination");
    if (!POXCheckString(name, @"namedDestination", error))
        return NO;
    if (page < 0) {
        if (error)
            *error = POXMakeError(1, @"namedDestination");
        return NO;
    }
    int32_t code = 0;
    return POXPageStatus(pdf_document_builder_named_destination(
                             _handle, name.UTF8String, (uintptr_t)page, &code),
                         code, @"namedDestination", error);
}

- (BOOL)roleMapCustom:(NSString*)custom
             standard:(NSString*)standard
                error:(NSError**)error {
    POX_DOC_GUARD(@"roleMap");
    if (!POXCheckString(custom, @"roleMap", error) ||
        !POXCheckString(standard, @"roleMap", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_document_builder_role_map(_handle, custom.UTF8String,
                                                       standard.UTF8String, &code),
                         code, @"roleMap", error);
}

- (BOOL)registerEmbeddedFont:(NSString*)name
                        font:(POXEmbeddedFont*)font
                       error:(NSError**)error {
    POX_DOC_GUARD(@"registerEmbeddedFont");
    if (!POXCheckString(name, @"registerEmbeddedFont", error))
        return NO;
    int32_t code = 0;
    // Pass the native handle WITHOUT consuming it first — on error it must
    // remain valid (and owned by the POXEmbeddedFont wrapper).
    EmbeddedFont* fh = [font takeHandle];
    int32_t rc = pdf_document_builder_register_embedded_font(_handle, name.UTF8String,
                                                             fh, &code);
    if (rc != 0 || code != 0) {
        // Not consumed: hand ownership back to the wrapper so it can free it.
        if (fh) {
            POXEmbeddedFont* re = [[POXEmbeddedFont alloc] initWithHandle:fh];
            (void)re; // re's dealloc will free fh
        }
        if (error)
            *error = POXMakeError(code, @"registerEmbeddedFont");
        return NO;
    }
    // Success: the builder owns fh; the wrapper was already nulled by takeHandle.
    return YES;
}

- (POXPageBuilder*)a4PageWithError:(NSError**)error {
    if (![self checkOpen:@"a4Page" error:error])
        return nil;
    int32_t code = 0;
    FfiPageBuilder* h = pdf_document_builder_a4_page(_handle, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"a4Page");
        return nil;
    }
    return [[POXPageBuilder alloc] initWithHandle:h];
}

- (POXPageBuilder*)letterPageWithError:(NSError**)error {
    if (![self checkOpen:@"letterPage" error:error])
        return nil;
    int32_t code = 0;
    FfiPageBuilder* h = pdf_document_builder_letter_page(_handle, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"letterPage");
        return nil;
    }
    return [[POXPageBuilder alloc] initWithHandle:h];
}

- (POXPageBuilder*)pageWithWidth:(float)width
                          height:(float)height
                           error:(NSError**)error {
    if (![self checkOpen:@"page" error:error])
        return nil;
    int32_t code = 0;
    FfiPageBuilder* h = pdf_document_builder_page(_handle, width, height, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"page");
        return nil;
    }
    return [[POXPageBuilder alloc] initWithHandle:h];
}

- (NSData*)buildWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"build", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_document_builder_build(_handle, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"build", error);
}

- (BOOL)saveToPath:(NSString*)path error:(NSError**)error {
    POX_DOC_GUARD(@"builderSave");
    if (!POXCheckString(path, @"builderSave", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_document_builder_save(_handle, path.UTF8String, &code),
                         code, @"builderSave", error);
}

- (BOOL)saveEncryptedToPath:(NSString*)path
               userPassword:(NSString*)userPassword
              ownerPassword:(NSString*)ownerPassword
                      error:(NSError**)error {
    POX_DOC_GUARD(@"builderSaveEncrypted");
    if (!POXCheckString(path, @"builderSaveEncrypted", error) ||
        !POXCheckString(userPassword, @"builderSaveEncrypted", error) ||
        !POXCheckString(ownerPassword, @"builderSaveEncrypted", error))
        return NO;
    int32_t code = 0;
    return POXPageStatus(pdf_document_builder_save_encrypted(
                             _handle, path.UTF8String, userPassword.UTF8String,
                             ownerPassword.UTF8String, &code),
                         code, @"builderSaveEncrypted", error);
}

- (NSData*)toBytesEncryptedWithUserPassword:(NSString*)userPassword
                              ownerPassword:(NSString*)ownerPassword
                                      error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"builderToBytesEncrypted", error))
        return nil;
    if (!POXCheckString(userPassword, @"builderToBytesEncrypted", error) ||
        !POXCheckString(ownerPassword, @"builderToBytesEncrypted", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_document_builder_to_bytes_encrypted(
        _handle, userPassword.UTF8String, ownerPassword.UTF8String, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"builderToBytesEncrypted", error);
}

- (void)close {
    if (_handle) {
        pdf_document_builder_free(_handle);
        _handle = NULL;
    }
}

@end

// ── Phase-6: digital signatures / PKI / timestamps / conformance ─────────────

// Copy a const byte buffer (NOT owned by the caller — do NOT free_bytes) into
// NSData. A null pointer is treated as a failure (sets `error`).
static NSData* _Nullable POXCopyConstBytes(const uint8_t* p, NSUInteger len,
                                           int32_t code, NSString* op,
                                           NSError** error) {
    if (p == NULL) {
        if (error)
            *error = POXMakeError(code, op);
        return nil;
    }
    return [NSData dataWithBytes:p length:len];
}

@implementation POXCertificate {
    void* _handle;
}

+ (instancetype)loadFromBytes:(NSData*)data
                     password:(NSString*)password
                        error:(NSError**)error {
    if (!POXCheckString(password, @"certificateLoadFromBytes", error))
        return nil;
    int32_t code = 0;
    // The C interface takes a 32-bit length: a longer input is refused.
    void* h = NULL;
    if (data.length > (NSUInteger)INT32_MAX) {
        code = 1;
    } else {
        h = pdf_certificate_load_from_bytes(data.bytes, (int32_t)data.length,
                                            password.UTF8String, &code);
    }
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"certificateLoadFromBytes");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)loadFromPemCert:(NSString*)certPem
                         keyPem:(NSString*)keyPem
                          error:(NSError**)error {
    if (!POXCheckString(certPem, @"certificateLoadFromPem", error) ||
        !POXCheckString(keyPem, @"certificateLoadFromPem", error))
        return nil;
    int32_t code = 0;
    void* h =
        pdf_certificate_load_from_pem(certPem.UTF8String, keyPem.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"certificateLoadFromPem");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(void*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

// Expose the raw handle to sibling Phase-6 types in this translation unit.
- (void*)POX_handle {
    return _handle;
}

- (NSString*)subjectError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Certificate.subjectError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_certificate_get_subject(_handle, &code), code,
                         @"certificateSubject", error);
}
- (NSString*)issuerError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Certificate.issuerError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_certificate_get_issuer(_handle, &code), code,
                         @"certificateIssuer", error);
}
- (NSString*)serialError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Certificate.serialError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_certificate_get_serial(_handle, &code), code,
                         @"certificateSerial", error);
}
- (BOOL)validityNotBefore:(int64_t*)notBefore
                 notAfter:(int64_t*)notAfter
                    error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Certificate.validityNotBefore", error))
        return NO;
    int32_t code = 0;
    int64_t nb = 0, na = 0;
    pdf_certificate_get_validity(_handle, &nb, &na, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"certificateValidity");
        return NO;
    }
    if (notBefore)
        *notBefore = nb;
    if (notAfter)
        *notAfter = na;
    return YES;
}
- (int32_t)isValidError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Certificate.isValidError", error))
        return -1;
    int32_t code = 0;
    int32_t v = pdf_certificate_is_valid(_handle, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"certificateIsValid");
        return -1;
    }
    return v;
}

- (void)close {
    if (_handle) {
        pdf_certificate_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_certificate_free(_handle);
}

@end

@implementation POXSignatureInfo {
    FfiSignatureInfo* _handle;
}

- (instancetype)initWithHandle:(FfiSignatureInfo*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (NSString*)signerNameError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.signerNameError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_signature_get_signer_name(_handle, &code), code,
                         @"signatureSignerName", error);
}
- (NSString*)signingReasonError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.signingReasonError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_signature_get_signing_reason(_handle, &code), code,
                         @"signatureSigningReason", error);
}
- (NSString*)signingLocationError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.signingLocationError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_signature_get_signing_location(_handle, &code), code,
                         @"signatureSigningLocation", error);
}
- (int64_t)signingTimeError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.signingTimeError", error))
        return -1;
    int32_t code = 0;
    int64_t t = pdf_signature_get_signing_time(_handle, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"signatureSigningTime");
    return t;
}
- (POXCertificate*)certificateError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.certificateError", error))
        return nil;
    int32_t code = 0;
    void* h = pdf_signature_get_certificate(_handle, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"signatureCertificate");
        return nil;
    }
    return [[POXCertificate alloc] initWithHandle:h];
}
- (int32_t)padesLevelError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.padesLevelError", error))
        return -1;
    int32_t code = 0;
    int32_t lvl = pdf_signature_get_pades_level(_handle, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"signaturePadesLevel");
        return -1;
    }
    return lvl;
}
- (BOOL)hasTimestampError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.hasTimestampError", error))
        return NO;
    int32_t code = 0;
    bool has = pdf_signature_has_timestamp(_handle, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"signatureHasTimestamp");
    return has ? YES : NO;
}
- (POXTimestamp*)timestampError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.timestampError", error))
        return nil;
    int32_t code = 0;
    void* h = pdf_signature_get_timestamp(_handle, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"signatureTimestamp");
        return nil;
    }
    return [[POXTimestamp alloc] initWithHandle:h];
}
- (BOOL)addTimestamp:(POXTimestamp*)timestamp error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.addTimestamp", error))
        return NO;
    int32_t code = 0;
    bool ok = pdf_signature_add_timestamp(_handle, [timestamp POX_handle], &code);
    if (!ok && error)
        *error = POXMakeError(code, @"signatureAddTimestamp");
    return ok ? YES : NO;
}
- (int32_t)verifyError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.verifyError", error))
        return -1;
    int32_t code = 0;
    int32_t r = pdf_signature_verify(_handle, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"signatureVerify");
        return -1;
    }
    return r;
}
- (int32_t)verifyDetached:(NSData*)pdf error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"SignatureInfo.verifyDetached", error))
        return -1;
    int32_t code = 0;
    int32_t r =
        pdf_signature_verify_detached(_handle, pdf.bytes, (uintptr_t)pdf.length, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"signatureVerifyDetached");
        return -1;
    }
    return r;
}

- (void)close {
    if (_handle) {
        pdf_signature_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_signature_free(_handle);
}

@end

@implementation POXTimestamp {
    void* _handle;
}

+ (instancetype)parse:(NSData*)data error:(NSError**)error {
    int32_t code = 0;
    void* h = pdf_timestamp_parse(data.bytes, (uintptr_t)data.length, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"timestampParse");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(void*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (void*)POX_handle {
    return _handle;
}

- (NSData*)tokenError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.tokenError", error))
        return nil;
    int32_t code = 0;
    uintptr_t len = 0;
    const uint8_t* p = pdf_timestamp_get_token(_handle, &len, &code);
    return POXCopyConstBytes(p, (NSUInteger)len, code, @"timestampToken", error);
}
- (NSData*)messageImprintError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.messageImprintError", error))
        return nil;
    int32_t code = 0;
    uintptr_t len = 0;
    const uint8_t* p = pdf_timestamp_get_message_imprint(_handle, &len, &code);
    return POXCopyConstBytes(p, (NSUInteger)len, code, @"timestampMessageImprint",
                             error);
}
- (int64_t)timeError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.timeError", error))
        return -1;
    int32_t code = 0;
    int64_t t = pdf_timestamp_get_time(_handle, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"timestampTime");
    return t;
}
- (NSString*)serialError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.serialError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_timestamp_get_serial(_handle, &code), code,
                         @"timestampSerial", error);
}
- (NSString*)tsaNameError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.tsaNameError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_timestamp_get_tsa_name(_handle, &code), code,
                         @"timestampTsaName", error);
}
- (NSString*)policyOidError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.policyOidError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_timestamp_get_policy_oid(_handle, &code), code,
                         @"timestampPolicyOid", error);
}
- (int32_t)hashAlgorithmError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.hashAlgorithmError", error))
        return -1;
    int32_t code = 0;
    int32_t a = pdf_timestamp_get_hash_algorithm(_handle, &code);
    if (a < 0 && error)
        *error = POXMakeError(code, @"timestampHashAlgorithm");
    return a;
}
- (BOOL)verifyError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Timestamp.verifyError", error))
        return NO;
    int32_t code = 0;
    bool ok = pdf_timestamp_verify(_handle, &code);
    if (!ok && code != 0 && error)
        *error = POXMakeError(code, @"timestampVerify");
    return ok ? YES : NO;
}

- (void)close {
    if (_handle) {
        pdf_timestamp_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_timestamp_free(_handle);
}

@end

@implementation POXTsaClient {
    void* _handle;
}

+ (instancetype)createWithUrl:(NSString*)url
                     username:(NSString*)username
                     password:(NSString*)password
                      timeout:(int32_t)timeout
                     hashAlgo:(int32_t)hashAlgo
                     useNonce:(BOOL)useNonce
                      certReq:(BOOL)certReq
                        error:(NSError**)error {
    if (!POXCheckString(url, @"tsaClientCreate", error) ||
        !POXCheckString(username, @"tsaClientCreate", error) ||
        !POXCheckString(password, @"tsaClientCreate", error))
        return nil;
    int32_t code = 0;
    void* h =
        pdf_tsa_client_create(url.UTF8String, username ? username.UTF8String : NULL,
                              password ? password.UTF8String : NULL, timeout, hashAlgo,
                              useNonce ? true : false, certReq ? true : false, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"tsaClientCreate");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(void*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (POXTimestamp*)requestTimestamp:(NSData*)data error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"TsaClient.requestTimestamp", error))
        return nil;
    int32_t code = 0;
    void* h =
        pdf_tsa_request_timestamp(_handle, data.bytes, (uintptr_t)data.length, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"tsaRequestTimestamp");
        return nil;
    }
    return [[POXTimestamp alloc] initWithHandle:h];
}
- (POXTimestamp*)requestTimestampHash:(NSData*)hash
                             hashAlgo:(int32_t)hashAlgo
                                error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"TsaClient.requestTimestampHash", error))
        return nil;
    int32_t code = 0;
    void* h = pdf_tsa_request_timestamp_hash(_handle, hash.bytes,
                                             (uintptr_t)hash.length, hashAlgo, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"tsaRequestTimestampHash");
        return nil;
    }
    return [[POXTimestamp alloc] initWithHandle:h];
}

- (void)close {
    if (_handle) {
        pdf_tsa_client_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_tsa_client_free(_handle);
}

@end

@implementation POXDss {
    void* _handle;
}

- (instancetype)initWithHandle:(void*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (int32_t)certCount {
    POXRequireOpen(_handle, @"Dss.certCount");
    return pdf_dss_cert_count(_handle);
}
- (int32_t)crlCount {
    POXRequireOpen(_handle, @"Dss.crlCount");
    return pdf_dss_crl_count(_handle);
}
- (int32_t)ocspCount {
    POXRequireOpen(_handle, @"Dss.ocspCount");
    return pdf_dss_ocsp_count(_handle);
}
- (int32_t)vriCount {
    POXRequireOpen(_handle, @"Dss.vriCount");
    return pdf_dss_vri_count(_handle);
}
- (NSData*)certAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Dss.certAtIndex", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_dss_get_cert(_handle, index, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"dssGetCert", error);
}
- (NSData*)crlAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Dss.crlAtIndex", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_dss_get_crl(_handle, index, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"dssGetCrl", error);
}
- (NSData*)ocspAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Dss.ocspAtIndex", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_dss_get_ocsp(_handle, index, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"dssGetOcsp", error);
}

- (void)close {
    if (_handle) {
        pdf_dss_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_dss_free(_handle);
}

@end

@implementation POXPdfAResults {
    FfiPdfAResults* _handle;
}
- (instancetype)initWithHandle:(FfiPdfAResults*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}
- (BOOL)isCompliantError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"PdfAResults.isCompliantError", error))
        return NO;
    int32_t code = 0;
    bool ok = pdf_pdf_a_is_compliant(_handle, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"pdfAIsCompliant");
    return ok ? YES : NO;
}
- (int32_t)errorCount {
    POXRequireOpen(_handle, @"PdfAResults.errorCount");
    return pdf_pdf_a_error_count(_handle);
}
- (int32_t)warningCount {
    POXRequireOpen(_handle, @"PdfAResults.warningCount");
    return pdf_pdf_a_warning_count(_handle);
}
- (NSArray<NSString*>*)errors {
    POXRequireOpen(_handle, @"PdfAResults.errors");
    int32_t n = pdf_pdf_a_error_count(_handle);
    NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* s = POXTakeString(pdf_pdf_a_get_error(_handle, i, &c), c,
                                    @"pdfAGetError", NULL);
        [out addObject:(s ?: @"")];
    }
    return out;
}
- (void)close {
    if (_handle) {
        pdf_pdf_a_results_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_pdf_a_results_free(_handle);
}
@end

@implementation POXUaResults {
    FfiUaResults* _handle;
}
- (instancetype)initWithHandle:(FfiUaResults*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}
- (BOOL)isAccessibleError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"UaResults.isAccessibleError", error))
        return NO;
    int32_t code = 0;
    bool ok = pdf_pdf_ua_is_accessible(_handle, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"pdfUaIsAccessible");
    return ok ? YES : NO;
}
- (int32_t)errorCount {
    POXRequireOpen(_handle, @"UaResults.errorCount");
    return pdf_pdf_ua_error_count(_handle);
}
- (int32_t)warningCount {
    POXRequireOpen(_handle, @"UaResults.warningCount");
    return pdf_pdf_ua_warning_count(_handle);
}
- (NSArray<NSString*>*)errors {
    POXRequireOpen(_handle, @"UaResults.errors");
    int32_t n = pdf_pdf_ua_error_count(_handle);
    NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* s = POXTakeString(pdf_pdf_ua_get_error(_handle, i, &c), c,
                                    @"pdfUaGetError", NULL);
        [out addObject:(s ?: @"")];
    }
    return out;
}
- (NSArray<NSString*>*)warnings {
    POXRequireOpen(_handle, @"UaResults.warnings");
    int32_t n = pdf_pdf_ua_warning_count(_handle);
    NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* s = POXTakeString(pdf_pdf_ua_get_warning(_handle, i, &c), c,
                                    @"pdfUaGetWarning", NULL);
        [out addObject:(s ?: @"")];
    }
    return out;
}
- (BOOL)stats:(POXUaStats*)stats error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"UaResults.stats", error))
        return NO;
    int32_t code = 0;
    int32_t st = 0, im = 0, tb = 0, fm = 0, an = 0, pg = 0;
    bool ok = pdf_pdf_ua_get_stats(_handle, &st, &im, &tb, &fm, &an, &pg, &code);
    if (!ok) {
        if (error)
            *error = POXMakeError(code, @"pdfUaGetStats");
        return NO;
    }
    if (stats) {
        stats->structElements = st;
        stats->images = im;
        stats->tables = tb;
        stats->forms = fm;
        stats->annotations = an;
        stats->pages = pg;
    }
    return YES;
}
- (void)close {
    if (_handle) {
        pdf_pdf_ua_results_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_pdf_ua_results_free(_handle);
}
@end

@implementation POXPdfXResults {
    FfiPdfXResults* _handle;
}
- (instancetype)initWithHandle:(FfiPdfXResults*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}
- (BOOL)isCompliantError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"PdfXResults.isCompliantError", error))
        return NO;
    int32_t code = 0;
    bool ok = pdf_pdf_x_is_compliant(_handle, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"pdfXIsCompliant");
    return ok ? YES : NO;
}
- (int32_t)errorCount {
    POXRequireOpen(_handle, @"PdfXResults.errorCount");
    return pdf_pdf_x_error_count(_handle);
}
- (NSArray<NSString*>*)errors {
    POXRequireOpen(_handle, @"PdfXResults.errors");
    int32_t n = pdf_pdf_x_error_count(_handle);
    NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* s = POXTakeString(pdf_pdf_x_get_error(_handle, i, &c), c,
                                    @"pdfXGetError", NULL);
        [out addObject:(s ?: @"")];
    }
    return out;
}
- (NSArray<NSString*>*)warnings {
    POXRequireOpen(_handle, @"PdfXResults.warnings");
    int32_t n = pdf_pdf_x_warning_count(_handle);
    NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* s = POXTakeString(pdf_pdf_x_get_warning(_handle, i, &c), c,
                                    @"pdfXGetWarning", NULL);
        [out addObject:(s ?: @"")];
    }
    return out;
}
- (NSArray<NSString*>*)uncheckedRules {
    POXRequireOpen(_handle, @"PdfXResults.uncheckedRules");
    int32_t n = pdf_pdf_x_unchecked_rule_count(_handle);
    NSMutableArray<NSString*>* out = [NSMutableArray arrayWithCapacity:(n < 0 ? 0 : n)];
    for (int32_t i = 0; i < n; ++i) {
        int32_t c = 0;
        NSString* s = POXTakeString(pdf_pdf_x_get_unchecked_rule(_handle, i, &c), c,
                                    @"pdfXGetUncheckedRule", NULL);
        [out addObject:(s ?: @"")];
    }
    return out;
}
- (void)close {
    if (_handle) {
        pdf_pdf_x_results_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_pdf_x_results_free(_handle);
}
@end

@implementation POXPadesSignOptions
- (instancetype)init {
    if ((self = [super init])) {
        _certs = @[];
        _crls = @[];
        _ocsps = @[];
    }
    return self;
}
@end

// Build three parallel C arrays of (pointer, length) for a list of NSData blobs.
// The returned pointers borrow each NSData's bytes — valid only while `blobs`
// is retained for the duration of the call. Frees nothing; caller frees `ptrs`
// and `lens` via free().
static void POXBuildByteArrays(NSArray<NSData*>* blobs, const uint8_t*** ptrs,
                               uintptr_t** lens, uintptr_t* count) {
    NSUInteger n = blobs.count;
    *count = (uintptr_t)n;
    *ptrs = n ? (const uint8_t**)malloc(sizeof(uint8_t*) * n) : NULL;
    *lens = n ? (uintptr_t*)malloc(sizeof(uintptr_t) * n) : NULL;
    for (NSUInteger i = 0; i < n; ++i) {
        (*ptrs)[i] = (const uint8_t*)blobs[i].bytes;
        (*lens)[i] = (uintptr_t)blobs[i].length;
    }
}

@implementation POXSigning

+ (NSData*)signBytes:(NSData*)pdf
         certificate:(POXCertificate*)certificate
              reason:(NSString*)reason
            location:(NSString*)location
               error:(NSError**)error {
    if (!POXCheckString(reason, @"signBytes", error) ||
        !POXCheckString(location, @"signBytes", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p =
        pdf_sign_bytes(pdf.bytes, (uintptr_t)pdf.length, [certificate POX_handle],
                       reason ? reason.UTF8String : NULL,
                       location ? location.UTF8String : NULL, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"signBytes", error);
}

+ (NSData*)signBytesIntoField:(NSData*)pdf
                  certificate:(POXCertificate*)certificate
                    fieldName:(NSString*)fieldName
                       reason:(NSString*)reason
                     location:(NSString*)location
                        error:(NSError**)error {
    if (!POXCheckString(fieldName, @"signBytesIntoField", error) ||
        !POXCheckString(reason, @"signBytesIntoField", error) ||
        !POXCheckString(location, @"signBytesIntoField", error))
        return nil;
    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_sign_bytes_into_field(
        pdf.bytes, (uintptr_t)pdf.length, [certificate POX_handle],
        fieldName.UTF8String, reason ? reason.UTF8String : NULL,
        location ? location.UTF8String : NULL, &len, &code);
    return POXTakeBytes(p, (NSUInteger)len, code, @"signBytesIntoField", error);
}

+ (NSData*)signBytesPades:(NSData*)pdf
              certificate:(POXCertificate*)certificate
                    level:(int32_t)level
                   tsaUrl:(NSString*)tsaUrl
                   reason:(NSString*)reason
                 location:(NSString*)location
                    certs:(NSArray<NSData*>*)certs
                     crls:(NSArray<NSData*>*)crls
                    ocsps:(NSArray<NSData*>*)ocsps
                    error:(NSError**)error {
    if (!POXCheckString(tsaUrl, @"signBytesPades", error) ||
        !POXCheckString(reason, @"signBytesPades", error) ||
        !POXCheckString(location, @"signBytesPades", error))
        return nil;
    const uint8_t** certPtrs = NULL;
    uintptr_t* certLens = NULL;
    uintptr_t nCerts = 0;
    const uint8_t** crlPtrs = NULL;
    uintptr_t* crlLens = NULL;
    uintptr_t nCrls = 0;
    const uint8_t** ocspPtrs = NULL;
    uintptr_t* ocspLens = NULL;
    uintptr_t nOcsps = 0;
    POXBuildByteArrays(certs ?: @[], &certPtrs, &certLens, &nCerts);
    POXBuildByteArrays(crls ?: @[], &crlPtrs, &crlLens, &nCrls);
    POXBuildByteArrays(ocsps ?: @[], &ocspPtrs, &ocspLens, &nOcsps);

    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p = pdf_sign_bytes_pades(
        pdf.bytes, (uintptr_t)pdf.length, [certificate POX_handle], level,
        tsaUrl ? tsaUrl.UTF8String : NULL, reason ? reason.UTF8String : NULL,
        location ? location.UTF8String : NULL, certPtrs, certLens, nCerts, crlPtrs,
        crlLens, nCrls, ocspPtrs, ocspLens, nOcsps, &len, &code);

    free(certPtrs);
    free(certLens);
    free(crlPtrs);
    free(crlLens);
    free(ocspPtrs);
    free(ocspLens);
    return POXTakeBytes(p, (NSUInteger)len, code, @"signBytesPades", error);
}

+ (NSData*)signBytesPadesOpts:(NSData*)pdf
                      options:(POXPadesSignOptions*)options
                        error:(NSError**)error {
    if (!POXCheckString(options.tsaUrl, @"signBytesPadesOpts", error) ||
        !POXCheckString(options.reason, @"signBytesPadesOpts", error) ||
        !POXCheckString(options.location, @"signBytesPadesOpts", error))
        return nil;
    const uint8_t** certPtrs = NULL;
    uintptr_t* certLens = NULL;
    uintptr_t nCerts = 0;
    const uint8_t** crlPtrs = NULL;
    uintptr_t* crlLens = NULL;
    uintptr_t nCrls = 0;
    const uint8_t** ocspPtrs = NULL;
    uintptr_t* ocspLens = NULL;
    uintptr_t nOcsps = 0;
    POXBuildByteArrays(options.certs ?: @[], &certPtrs, &certLens, &nCerts);
    POXBuildByteArrays(options.crls ?: @[], &crlPtrs, &crlLens, &nCrls);
    POXBuildByteArrays(options.ocsps ?: @[], &ocspPtrs, &ocspLens, &nOcsps);

    PadesSignOptionsC opts;
    memset(&opts, 0, sizeof(opts));
    opts.certificate_handle = [options.certificate POX_handle];
    opts.certs = certPtrs;
    opts.cert_lens = certLens;
    opts.n_certs = nCerts;
    opts.crls = crlPtrs;
    opts.crl_lens = crlLens;
    opts.n_crls = nCrls;
    opts.ocsps = ocspPtrs;
    opts.ocsp_lens = ocspLens;
    opts.n_ocsps = nOcsps;
    opts.tsa_url = options.tsaUrl ? options.tsaUrl.UTF8String : NULL;
    opts.reason = options.reason ? options.reason.UTF8String : NULL;
    opts.location = options.location ? options.location.UTF8String : NULL;
    opts.level = options.level;

    uintptr_t len = 0;
    int32_t code = 0;
    uint8_t* p =
        pdf_sign_bytes_pades_opts(pdf.bytes, (uintptr_t)pdf.length, &opts, &len, &code);

    free(certPtrs);
    free(certLens);
    free(crlPtrs);
    free(crlLens);
    free(ocspPtrs);
    free(ocspLens);
    return POXTakeBytes(p, (NSUInteger)len, code, @"signBytesPadesOpts", error);
}

+ (void)setLogLevel:(int32_t)level {
    pdf_oxide_set_log_level(level);
}
+ (int32_t)logLevel {
    return pdf_oxide_get_log_level();
}

@end

// ── Phase-7: barcodes / OCR / element list / merge + timestamp ───────────────

@implementation POXBarcode {
    FfiBarcodeImage* _handle;
}

+ (instancetype)generateQrCode:(NSString*)data
               errorCorrection:(int32_t)errorCorrection
                        sizePx:(int32_t)sizePx
                         error:(NSError**)error {
    if (!POXCheckString(data, @"generateQrCode", error))
        return nil;
    int32_t code = 0;
    FfiBarcodeImage* h =
        pdf_generate_qr_code(data.UTF8String, errorCorrection, sizePx, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"generateQrCode");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

+ (instancetype)generateBarcode:(NSString*)data
                         format:(int32_t)format
                         sizePx:(int32_t)sizePx
                          error:(NSError**)error {
    if (!POXCheckString(data, @"generateBarcode", error))
        return nil;
    int32_t code = 0;
    FfiBarcodeImage* h = pdf_generate_barcode(data.UTF8String, format, sizePx, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"generateBarcode");
        return nil;
    }
    return [[self alloc] initWithHandle:h];
}

- (instancetype)initWithHandle:(FfiBarcodeImage*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (const FfiBarcodeImage*)POX_handle {
    return _handle;
}

- (NSString*)dataError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Barcode.dataError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_barcode_get_data(_handle, &code), code, @"barcodeData",
                         error);
}

- (int32_t)formatError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Barcode.formatError", error))
        return -1;
    int32_t code = 0;
    int32_t f = pdf_barcode_get_format(_handle, &code);
    if (f < 0 && error)
        *error = POXMakeError(code, @"barcodeFormat");
    return f;
}

- (float)confidenceError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Barcode.confidenceError", error))
        return NAN;
    int32_t code = 0;
    float c = pdf_barcode_get_confidence(_handle, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"barcodeConfidence");
    return c;
}

- (NSData*)imagePngWithSizePx:(int32_t)sizePx error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Barcode.imagePngWithSizePx", error))
        return nil;
    int32_t outLen = 0, code = 0;
    uint8_t* p = pdf_barcode_get_image_png(_handle, sizePx, &outLen, &code);
    return POXTakeBytes(p, (outLen < 0 ? 0 : (NSUInteger)outLen), code,
                        @"barcodeImagePng", error);
}

- (NSString*)svgWithSizePx:(int32_t)sizePx error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"Barcode.svgWithSizePx", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_barcode_get_svg(_handle, sizePx, &code), code,
                         @"barcodeSvg", error);
}

- (void)close {
    if (_handle) {
        pdf_barcode_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_barcode_free(_handle);
}

@end

@implementation POXOcrEngine {
    void* _handle;
}

+ (instancetype)createWithDetModelPath:(NSString*)detModelPath
                          recModelPath:(NSString*)recModelPath
                              dictPath:(NSString*)dictPath
                                 error:(NSError**)error {
    if (!POXCheckString(detModelPath, @"ocrEngineCreate", error) ||
        !POXCheckString(recModelPath, @"ocrEngineCreate", error) ||
        !POXCheckString(dictPath, @"ocrEngineCreate", error))
        return nil;
    int32_t code = 0;
    void* h = pdf_ocr_engine_create(detModelPath.UTF8String, recModelPath.UTF8String,
                                    dictPath.UTF8String, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"ocrEngineCreate");
        return nil;
    }
    POXOcrEngine* e = [[self alloc] init];
    if (e)
        e->_handle = h;
    return e;
}

- (void*)POX_engineHandle {
    return _handle;
}

- (void)close {
    if (_handle) {
        pdf_ocr_engine_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_ocr_engine_free(_handle);
}

@end

@implementation POXElementList {
    FfiElementList* _handle;
}

- (instancetype)initWithHandle:(FfiElementList*)handle {
    if ((self = [super init])) {
        _handle = handle;
    }
    return self;
}

- (int32_t)count {
    POXRequireOpen(_handle, @"ElementList.count");
    return pdf_oxide_element_count(_handle);
}

- (int64_t)sequenceAtIndex:(int32_t)index error:(NSError**)error {
    POXRequireOpen(_handle, @"ElementList.sequenceAtIndex");
    int32_t code = 0;
    int64_t s = pdf_oxide_element_get_sequence(_handle, index, &code);
    if (code != 0) {
        if (error)
            *error = POXMakeError(code, @"ElementList.sequenceAtIndex");
        return -1;
    }
    return s;
}

- (NSString*)typeAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"ElementList.typeAtIndex", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_oxide_element_get_type(_handle, index, &code), code,
                         @"elementType", error);
}

- (NSString*)textAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"ElementList.textAtIndex", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_oxide_element_get_text(_handle, index, &code), code,
                         @"elementText", error);
}

- (NSString*)provenanceAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"ElementList.provenanceAtIndex", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_oxide_element_get_provenance(_handle, index, &code), code,
                         @"elementProvenance", error);
}

- (POXBbox)rectAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"ElementList.rectAtIndex", error))
        return ((POXBbox){0});
    int32_t code = 0;
    float x = 0, y = 0, w = 0, h = 0;
    pdf_oxide_element_get_rect(_handle, index, &x, &y, &w, &h, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"elementRect");
    POXBbox box = {x, y, w, h};
    return box;
}

- (POXBbox)pageRectAtIndex:(int32_t)index error:(NSError**)error {
    if (!POXCheckOpen(_handle, @"ElementList.pageRectAtIndex", error))
        return ((POXBbox){0});
    int32_t code = 0;
    float x = 0, y = 0, w = 0, h = 0;
    pdf_oxide_element_get_page_rect(_handle, index, &x, &y, &w, &h, &code);
    if (code != 0 && error)
        *error = POXMakeError(code, @"elementPageRect");
    POXBbox box = {x, y, w, h};
    return box;
}

- (NSString*)toJsonWithError:(NSError**)error {
    if (!POXCheckOpen(_handle, @"ElementList.toJsonWithError", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_oxide_elements_to_json(_handle, &code), code,
                         @"elementsToJson", error);
}

- (void)close {
    if (_handle) {
        pdf_oxide_elements_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_oxide_elements_free(_handle);
}

@end

@implementation POXTools

+ (NSData*)merge:(NSArray<NSString*>*)paths error:(NSError**)error {
    if (!POXCheckStrings(paths, @"merge", error))
        return nil;
    NSUInteger count = paths.count;
    const char** cpaths = count ? (const char**)malloc(sizeof(char*) * count) : NULL;
    for (NSUInteger i = 0; i < count; ++i)
        cpaths[i] = paths[i].UTF8String;
    int32_t dataLen = 0, code = 0;
    uint8_t* p = pdf_merge(cpaths, (int32_t)count, &dataLen, &code);
    if (cpaths)
        free(cpaths);
    return POXTakeBytes(p, (dataLen < 0 ? 0 : (NSUInteger)dataLen), code, @"merge",
                        error);
}

+ (NSData*)addTimestamp:(NSData*)pdfData
               sigIndex:(int32_t)sigIndex
                 tsaUrl:(NSString*)tsaUrl
                  error:(NSError**)error {
    if (!POXCheckString(tsaUrl, @"addTimestamp", error))
        return nil;
    uint8_t* out = NULL;
    uintptr_t outLen = 0;
    int32_t code = 0;
    bool ok = pdf_add_timestamp(pdfData.bytes, (uintptr_t)pdfData.length, sigIndex,
                                tsaUrl.UTF8String, &out, &outLen, &code);
    if (!ok || out == NULL) {
        if (out)
            free_bytes(out);
        if (error)
            *error = POXMakeError(code, @"addTimestamp");
        return nil;
    }
    return POXTakeBytes(out, (NSUInteger)outLen, code, @"addTimestamp", error);
}

@end

// ── Crypto / FIPS / models / config / renderer ───────────────────────────────

@implementation POXCrypto

+ (NSString*)activeProviderWithError:(NSError**)error {
    char* s = pdf_oxide_crypto_active_provider();
    return POXTakeString(s, -1, @"cryptoActiveProvider", error);
}
+ (NSString*)cbomWithError:(NSError**)error {
    char* s = pdf_oxide_crypto_cbom();
    return POXTakeString(s, -1, @"cryptoCbom", error);
}
+ (NSString*)inventoryWithError:(NSError**)error {
    char* s = pdf_oxide_crypto_inventory();
    return POXTakeString(s, -1, @"cryptoInventory", error);
}
+ (NSString*)policyWithError:(NSError**)error {
    char* s = pdf_oxide_crypto_policy();
    return POXTakeString(s, -1, @"cryptoPolicy", error);
}
+ (int32_t)fipsAvailable {
    return pdf_oxide_crypto_fips_available();
}
+ (int32_t)useFips {
    return pdf_oxide_crypto_use_fips();
}
+ (int32_t)setPolicy:(NSString*)spec {
    if (POXHasNUL(spec))
        return 1; // the core's invalid-argument status
    return pdf_oxide_crypto_set_policy(spec.UTF8String);
}

@end

@implementation POXModels

+ (NSString*)manifestWithError:(NSError**)error {
    char* s = pdf_oxide_model_manifest();
    return POXTakeString(s, -1, @"modelManifest", error);
}
+ (int32_t)prefetchAvailable {
    return pdf_oxide_prefetch_available();
}
+ (NSString*)prefetchModels:(NSString*)languagesCsv error:(NSError**)error {
    if (!POXCheckString(languagesCsv, @"prefetchModels", error))
        return nil;
    int32_t code = 0;
    return POXTakeString(pdf_oxide_prefetch_models(languagesCsv.UTF8String, &code),
                         code, @"prefetchModels", error);
}

@end

@implementation POXConfig

+ (int64_t)setMaxOpsPerStream:(int64_t)limit {
    return pdf_oxide_set_max_ops_per_stream(limit);
}
+ (int32_t)setPreserveUnmappedGlyphs:(int32_t)preserve {
    return pdf_oxide_set_preserve_unmapped_glyphs(preserve);
}

@end

@implementation POXRenderer {
    void* _handle;
}

+ (instancetype)createWithDpi:(int32_t)dpi
                       format:(int32_t)format
                      quality:(int32_t)quality
                    antiAlias:(BOOL)antiAlias
                        error:(NSError**)error {
    int32_t code = 0;
    void* h =
        pdf_create_renderer(dpi, format, quality, antiAlias ? true : false, &code);
    if (!h) {
        if (error)
            *error = POXMakeError(code, @"createRenderer");
        return nil;
    }
    POXRenderer* r = [[self alloc] init];
    if (r)
        r->_handle = h;
    return r;
}

- (void)close {
    if (_handle) {
        pdf_renderer_free(_handle);
        _handle = NULL;
    }
}
- (void)dealloc {
    if (_handle)
        pdf_renderer_free(_handle);
}

@end

// ── POXSharedDocument ────────────────────────────────────────────────────────
//
// A POXDocument behind a reader-writer lock and a concurrent dispatch queue.
// Reads take the lock shared, -close and the exclusive calls take it
// exclusively, so the handle is never freed under a running call and the C
// ABI's mutable calls never overlap another. Every block that runs a call
// captures self, so the wrapper (and the handle) outlives the calls in flight.

NSString* const POXSharedDocumentQueueLabel = @"fyi.oxide.pdf.SharedDocument";

// The error of a call whose progress was cancelled before the native call began.
static NSError* POXCancelledError(NSString* op) {
    return [NSError
        errorWithDomain:NSCocoaErrorDomain
                   code:NSUserCancelledError
               userInfo:@{
                   NSLocalizedDescriptionKey : [NSString
                       stringWithFormat:@"pdf_oxide: %@ cancelled before it started",
                                        op],
                   POXErrorOperationKey : op
               }];
}

// The error of a call made from inside one of the same document's calls. The
// lock is not re-entrant, and a nested exclusive call (or -close) would wait
// forever on the call that encloses it, so re-entry is refused instead.
static NSError* POXReentryError(NSString* op) {
    return [NSError
        errorWithDomain:POXErrorDomain
                   code:POXErrorInvalidArgument
               userInfo:@{
                   NSLocalizedDescriptionKey :
                       [NSString stringWithFormat:
                                     @"pdf_oxide: %@ called from inside a call on the "
                                     @"same POXSharedDocument",
                                     op],
                   POXErrorOperationKey : op
               }];
}

// The error of a lock the system refused (an error code from pthread).
static NSError* POXLockError(NSString* op, int rc) {
    return [NSError
        errorWithDomain:POXErrorDomain
                   code:POXErrorInternal
               userInfo:@{
                   NSLocalizedDescriptionKey :
                       [NSString stringWithFormat:
                                     @"pdf_oxide: %@ could not take the document lock "
                                     @"(error %d)",
                                     op, rc],
                   POXErrorOperationKey : op
               }];
}

// The error of a call that returned nil and set no error.
static NSError* POXNilResultError(NSString* op) {
    return [NSError
        errorWithDomain:POXErrorDomain
                   code:POXErrorInternal
               userInfo:@{
                   NSLocalizedDescriptionKey : [NSString
                       stringWithFormat:@"pdf_oxide: %@ returned nil without an error",
                                        op],
                   POXErrorOperationKey : op
               }];
}

@implementation POXSharedDocument {
    POXDocument* _document; // read under _lock, cleared under it exclusively
    pthread_rwlock_t _lock;
    dispatch_queue_t _queue;
    // The thread-dictionary key that marks a thread inside one of this document's
    // calls.
    NSString* _holdKey;
    // Calls submitted and not started, and the workers draining them; under
    // _pendingLock.
    NSLock* _pendingLock;
    NSMutableArray<dispatch_block_t>* _pending;
    NSInteger _workers;
    NSInteger _peakWorkers;
    NSInteger _submittedCalls;
}

+ (NSInteger)maxWorkers {
    NSInteger n = (NSInteger)NSProcessInfo.processInfo.activeProcessorCount;
    return n > 0 ? n : 1;
}

- (NSInteger)POX_peakWorkers {
    [_pendingLock lock];
    NSInteger n = _peakWorkers;
    [_pendingLock unlock];
    return n;
}

- (NSInteger)POX_submittedCalls {
    [_pendingLock lock];
    NSInteger n = _submittedCalls;
    [_pendingLock unlock];
    return n;
}

// Queues `work` and starts a worker on the document's queue when fewer than
// +maxWorkers run. A worker runs queued calls in order until none is left, so a
// call waiting for the lock holds at most one of +maxWorkers threads and the
// others wait in `_pending` without one.
- (void)POX_submit:(dispatch_block_t)work {
    [_pendingLock lock];
    [_pending addObject:work];
    _submittedCalls += 1;
    BOOL start = _workers < [POXSharedDocument maxWorkers];
    if (start) {
        _workers += 1;
        if (_workers > _peakWorkers)
            _peakWorkers = _workers;
    }
    [_pendingLock unlock];
    if (start)
        dispatch_async(_queue, ^{
          [self POX_drain];
        });
}

- (void)POX_drain {
    for (;;) {
        [_pendingLock lock];
        if (_pending.count == 0) {
            _workers -= 1;
            [_pendingLock unlock];
            return;
        }
        dispatch_block_t work = _pending.firstObject;
        [_pending removeObjectAtIndex:0];
        [_pendingLock unlock];
        @autoreleasepool {
            work();
        }
    }
}

- (BOOL)POX_heldByThisThread {
    return NSThread.currentThread.threadDictionary[_holdKey] != nil;
}

- (instancetype)initWithDocument:(POXDocument*)document {
    if ((self = [super init])) {
        _document = document;
        if (pthread_rwlock_init(&_lock, NULL) != 0)
            [NSException raise:NSInternalInconsistencyException
                        format:@"pdf_oxide: pthread_rwlock_init failed"];
#if defined(__APPLE__)
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_UTILITY, 0);
#else
        dispatch_queue_attr_t attr = DISPATCH_QUEUE_CONCURRENT;
#endif
        _queue = dispatch_queue_create(POXSharedDocumentQueueLabel.UTF8String, attr);
        _holdKey =
            [NSString stringWithFormat:@"fyi.oxide.pdf.SharedDocument.%p", (void*)self];
        _pendingLock = [[NSLock alloc] init];
        _pending = [NSMutableArray array];
    }
    return self;
}

- (void)dealloc {
    // No call is running: each one retains self for its length.
    [_document close];
    pthread_rwlock_destroy(&_lock);
}

+ (nullable instancetype)openPath:(NSString*)path error:(NSError**)error {
    POXDocument* d = [POXDocument openPath:path error:error];
    return d ? [[self alloc] initWithDocument:d] : nil;
}

+ (nullable instancetype)openFromBytes:(NSData*)data error:(NSError**)error {
    POXDocument* d = [POXDocument openFromBytes:data error:error];
    return d ? [[self alloc] initWithDocument:d] : nil;
}

+ (nullable instancetype)openWithPassword:(NSString*)path
                                 password:(NSString*)password
                                    error:(NSError**)error {
    POXDocument* d = [POXDocument openWithPassword:path password:password error:error];
    return d ? [[self alloc] initWithDocument:d] : nil;
}

// Runs `call` under the lock on the calling thread. A closed document, or a
// progress cancelled by the time the lock is held, never reaches the call. A
// call from inside another call on this document is refused (the lock is not
// re-entrant), every lock result is checked, and a nil result always comes with
// an error. Self is held for the whole call, so the last reference dropping
// elsewhere cannot free the handle under it.
- (nullable id)POX_run:(BOOL)exclusive
                    op:(NSString*)op
              progress:(nullable NSProgress*)progress
                  call:(NS_NOESCAPE POXDocumentCall)call
                 error:(NSError**)error {
    __attribute__((objc_precise_lifetime)) POXSharedDocument* keepAlive = self;
    (void)keepAlive;
    if ([self POX_heldByThisThread]) {
        if (error)
            *error = POXReentryError(op);
        return nil;
    }
    int rc = exclusive ? pthread_rwlock_wrlock(&_lock) : pthread_rwlock_rdlock(&_lock);
    if (rc != 0) {
        if (error)
            *error = POXLockError(op, rc);
        return nil;
    }
    NSMutableDictionary* threadState = NSThread.currentThread.threadDictionary;
    threadState[_holdKey] = @1;
    NSError* failure = nil;
    id result = nil;
    @try {
        POXDocument* document = _document;
        if (document == nil)
            failure = POXClosedError(op);
        else if (progress.isCancelled)
            failure = POXCancelledError(op);
        else {
            result = call(document, &failure);
            if (result == nil && failure == nil)
                failure = POXNilResultError(op);
        }
    } @finally {
        [threadState removeObjectForKey:_holdKey];
        rc = pthread_rwlock_unlock(&_lock);
        if (rc != 0)
            [NSException
                 raise:NSInternalInconsistencyException
                format:@"pdf_oxide: %@ could not release the document lock (error %d)",
                       op, rc];
    }
    if (result == nil && error)
        *error = failure;
    return result;
}

// Runs `call` on the document's queue and hands the result to `completion` on
// `completionQueue`. The returned progress, cancelled before the call starts,
// skips it.
- (NSProgress*)POX_async:(BOOL)exclusive
                      op:(NSString*)op
                    call:(POXDocumentCall)call
         completionQueue:(dispatch_queue_t)completionQueue
              completion:(void (^)(id _Nullable, NSError* _Nullable))completion {
    NSProgress* progress = [NSProgress discreteProgressWithTotalUnitCount:1];
    [self POX_submit:^{
      NSError* error = nil;
      id result = [self POX_run:exclusive
                             op:op
                       progress:progress
                           call:call
                          error:&error];
      progress.completedUnitCount = 1;
      dispatch_async(completionQueue, ^{
        completion(result, result ? nil : error);
      });
    }];
    return progress;
}

- (nullable id)read:(NS_NOESCAPE POXDocumentCall)call error:(NSError**)error {
    return [self POX_run:NO op:@"read" progress:nil call:call error:error];
}

- (nullable id)exclusive:(NS_NOESCAPE POXDocumentCall)call error:(NSError**)error {
    return [self POX_run:YES op:@"exclusive" progress:nil call:call error:error];
}

- (NSProgress*)read:(POXDocumentCall)call
    completionQueue:(dispatch_queue_t)completionQueue
         completion:(void (^)(id _Nullable, NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"read"
                      call:call
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)exclusive:(POXDocumentCall)call
         completionQueue:(dispatch_queue_t)completionQueue
              completion:(void (^)(id _Nullable, NSError* _Nullable))completion {
    return [self POX_async:YES
                        op:@"exclusive"
                      call:call
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)extractText:(NSInteger)page
           completionQueue:(dispatch_queue_t)completionQueue
                completion:
                    (void (^)(NSString* _Nullable, NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"extractText"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        return [d extractText:page error:e];
                      }
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)toMarkdown:(NSInteger)page
          completionQueue:(dispatch_queue_t)completionQueue
               completion:
                   (void (^)(NSString* _Nullable, NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"toMarkdown"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        return [d toMarkdown:page error:e];
                      }
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)toHtml:(NSInteger)page
      completionQueue:(dispatch_queue_t)completionQueue
           completion:(void (^)(NSString* _Nullable, NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"toHtml"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        return [d toHtml:page error:e];
                      }
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)toMarkdownAllWithCompletionQueue:(dispatch_queue_t)completionQueue
                                     completion:
                                         (void (^)(NSString* _Nullable,
                                                   NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"toMarkdownAll"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        return [d toMarkdownAllWithError:e];
                      }
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)toHtmlAllWithCompletionQueue:(dispatch_queue_t)completionQueue
                                 completion:(void (^)(NSString* _Nullable,
                                                      NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"toHtmlAll"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        return [d toHtmlAllWithError:e];
                      }
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)toPlainTextAllWithCompletionQueue:(dispatch_queue_t)completionQueue
                                      completion:
                                          (void (^)(NSString* _Nullable,
                                                    NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"toPlainTextAll"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        return [d toPlainTextAllWithError:e];
                      }
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)renderPage:(NSInteger)page
                   format:(int32_t)format
          completionQueue:(dispatch_queue_t)completionQueue
               completion:(void (^)(NSData* _Nullable, NSError* _Nullable))completion {
    return [self POX_async:NO
                        op:@"renderPage"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        POXRenderedImage* image = [d renderPage:page
                                                         format:format
                                                          error:e];
                        NSData* bytes = image.data;
                        [image close];
                        return bytes;
                      }
           completionQueue:completionQueue
                completion:completion];
}

- (NSProgress*)ocrExtractText:(NSInteger)page
                       engine:(nullable POXOcrEngine*)engine
              completionQueue:(dispatch_queue_t)completionQueue
                   completion:
                       (void (^)(NSString* _Nullable, NSError* _Nullable))completion {
    return [self POX_async:YES
                        op:@"ocrExtractText"
                      call:^id _Nullable(POXDocument* d, NSError** e) {
                        return [d ocrExtractText:page engine:engine error:e];
                      }
           completionQueue:completionQueue
                completion:completion];
}

// Reads page `pages.count` as its own task on the document's queue (learning
// the page count first when `count` is negative), then schedules the next page.
- (void)POX_readPagesFrom:(NSMutableArray<NSString*>*)pages
                    count:(NSInteger)count
                 progress:(NSProgress*)progress
                   onPage:(nullable void (^)(NSInteger, NSString*))onPage
          completionQueue:(dispatch_queue_t)completionQueue
               completion:(void (^)(NSArray<NSString*>* _Nullable,
                                    NSError* _Nullable))completion {
    [self POX_submit:^{
      void (^finish)(NSArray<NSString*>* _Nullable, NSError* _Nullable) =
          ^(NSArray<NSString*>* _Nullable result, NSError* _Nullable error) {
            dispatch_async(completionQueue, ^{
              completion(result, error);
            });
          };
      NSError* error = nil;
      NSInteger total = count;
      if (total < 0) {
          NSNumber* n = [self POX_run:NO
                                   op:@"pageCount"
                             progress:progress
                                 call:^id _Nullable(POXDocument* d, NSError** e) {
                                   NSInteger c = [d pageCountError:e];
                                   return c < 0 ? nil : @(c);
                                 }
                                error:&error];
          if (n == nil) {
              finish(nil, error);
              return;
          }
          total = n.integerValue;
          progress.totalUnitCount = total;
      }
      NSInteger page = (NSInteger)pages.count;
      if (page >= total) {
          finish([pages copy], nil);
          return;
      }
      NSString* text = [self POX_run:NO
                                  op:@"extractText"
                            progress:progress
                                call:^id _Nullable(POXDocument* d, NSError** e) {
                                  return [d extractText:page error:e];
                                }
                               error:&error];
      if (text == nil) {
          finish(nil, error);
          return;
      }
      [pages addObject:text];
      progress.completedUnitCount = page + 1;
      if (onPage)
          onPage(page, text);
      [self POX_readPagesFrom:pages
                        count:total
                     progress:progress
                       onPage:onPage
              completionQueue:completionQueue
                   completion:completion];
    }];
}

- (NSProgress*)
    extractTextPagesWithCompletionQueue:(dispatch_queue_t)completionQueue
                                 onPage:(nullable void (^)(NSInteger, NSString*))onPage
                             completion:(void (^)(NSArray<NSString*>* _Nullable,
                                                  NSError* _Nullable))completion {
    NSProgress* progress = [NSProgress discreteProgressWithTotalUnitCount:-1];
    [self POX_readPagesFrom:[NSMutableArray array]
                      count:-1
                   progress:progress
                     onPage:onPage
            completionQueue:completionQueue
                 completion:completion];
    return progress;
}

- (void)close {
    if ([self POX_heldByThisThread])
        [NSException raise:NSInternalInconsistencyException
                    format:@"pdf_oxide: close called from inside a call on the same "
                           @"POXSharedDocument; it would wait for that call forever"];
    int rc = pthread_rwlock_wrlock(&_lock);
    if (rc != 0)
        [NSException
             raise:NSInternalInconsistencyException
            format:@"pdf_oxide: close could not take the document lock (error %d)", rc];
    POXDocument* document = _document;
    _document = nil;
    [document close];
    rc = pthread_rwlock_unlock(&_lock);
    if (rc != 0)
        [NSException
             raise:NSInternalInconsistencyException
            format:@"pdf_oxide: close could not release the document lock (error %d)",
                   rc];
}

- (void)closeWithCompletionQueue:(dispatch_queue_t)completionQueue
                      completion:(nullable dispatch_block_t)completion {
    [self POX_submit:^{
      [self close];
      if (completion)
          dispatch_async(completionQueue, completion);
    }];
}

@end
