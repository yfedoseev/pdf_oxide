// pdf_oxide — idiomatic Swift bindings over the C ABI.
//
// Handles are owned by classes (freed in deinit); returned C strings/buffers
// are copied into Swift String/[UInt8] and freed via free_string; non-success
// C-ABI error codes are thrown as PdfOxideError.
//
// API surface mirrors the other language bindings; coverage is asserted by
// PdfOxideTests (one test per public method).
import CPdfOxide
import Foundation

/// Thrown on any non-success C-ABI error code.
public struct PdfOxideError: Error, CustomStringConvertible {
    public let code: Int32
    public let op: String
    public var description: String { "PdfOxideError: \(op) failed (error code \(code))" }
}

/// The core reads a string up to its first NUL: one with a NUL inside is
/// refused, not cut there.
private func checkNoNUL(_ args: String?...) throws {
    try checkNoNUL(args.compactMap { $0 })
}
private func checkNoNUL(_ args: [String]) throws {
    if args.contains(where: { $0.utf8.contains(0) }) {
        throw PdfOxideError(code: 1, op: "passing a string with a NUL inside")
    }
}

/// PDF version (e.g. 1.7).
public struct PdfVersion: CustomStringConvertible {
    public let major: Int
    public let minor: Int
    public var description: String { "\(major).\(minor)" }
}

/// An axis-aligned bounding box in PDF user-space units.
public struct Bbox {
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double
}

/// A single extracted character.
public struct Char {
    /// The Unicode scalar value (codepoint) of the character.
    public let character: UInt32
    public let bbox: Bbox
    public let fontName: String
    public let fontSize: Double
    /// True for a character the library inserted (the space at a `TJ` word
    /// gap), false for every character the content stream shows.
    public let synthetic: Bool
    /// Distance from the baseline to the top of the glyph box, in points.
    public var ascent: Double = 0
    /// Distance from the baseline to the bottom of the glyph box (negative).
    public var descent: Double = 0
    /// Advance to the next glyph's origin with character and word spacing.
    public var renderedAdvance: Double = 0
    /// The text rendering matrix `[a, b, c, d, e, f]`, or `nil`.
    public var matrix: [Double]? = nil
    /// The character's place in the content stream.
    public var sequence: UInt64 = 0
    /// The font's own ascent in em (descriptor `/Ascent` / 1000, or a
    /// standard 14 font's metric), or `nil` when it declares none.
    public var fontAscent: Double? = nil
    /// The font's own descent in em, or `nil` when it declares none.
    public var fontDescent: Double? = nil
    /// The fill colour as `[r, g, b]`, each in 0...1.
    public var color: [Double] = [0, 0, 0]
    /// The stroke colour as `[r, g, b]`, each in 0...1, or `nil` when the
    /// character does not record one.
    public var strokeColor: [Double]? = nil
    /// The text rendering mode `Tr`, 0...7 (3 is invisible, 7 is clip only).
    public var renderMode: UInt8 = 0
    /// Whether the character paints: its render mode is neither 3
    /// (invisible) nor 7 (clip only).
    public var isVisible: Bool { renderMode != 3 && renderMode != 7 }
}

/// The order of a page's characters and spans (the C ABI's
/// `PDF_READING_ORDER_*` values).
public enum ReadingOrder: Int32 {
    /// Top to bottom, left to right.
    case topToBottom = 0
    /// Columns found by an XY-cut, each top to bottom. Spans only.
    case columnAware = 1
    /// The tagged structure tree's order for table cells. Spans only.
    case structure = 2
    /// The order the page draws in: one span per text run, unmerged;
    /// characters by sequence.
    case contentStream = 3
}

/// A single extracted word.
public struct Word {
    public let text: String
    public let bbox: Bbox
    public let fontName: String
    public let fontSize: Double
    public let bold: Bool
    /// Content-stream emission order of the word's originating span. Words whose
    /// sequence values are adjacent were drawn consecutively, which distinguishes
    /// consecutively-drawn words from merely spatially-close ones, independent of
    /// reading order.
    public let sequence: Int
    /// Rotation of the word's glyph run in degrees, snapped to a quadrant
    /// (0 / 90 / 180 / -90). 90 means the text reads bottom-to-top on an
    /// unrotated page — a landscape table typeset on a portrait page — so
    /// callers can transform coordinates into the reading frame.
    public let rotationDegrees: Double
}

/// A single extracted line of text.
public struct TextLine {
    public let text: String
    public let bbox: Bbox
    public let wordCount: Int
}

/// A single extracted table. Every cell is read when the table is extracted;
/// `cell(_:_:)` indexes into them.
public struct Table {
    public let rowCount: Int
    public let colCount: Int
    public let hasHeader: Bool
    private let cells: [[String]]

    fileprivate init(rowCount: Int, colCount: Int, hasHeader: Bool, cells: [[String]]) {
        self.rowCount = rowCount
        self.colCount = colCount
        self.hasHeader = hasHeader
        self.cells = cells
    }

    /// The text of the cell at (row, col); empty string if out of bounds.
    public func cell(_ row: Int, _ col: Int) -> String {
        guard row >= 0, row < cells.count, col >= 0, col < cells[row].count else { return "" }
        return cells[row][col]
    }
}

/// A single embedded font.
public struct Font {
    public let name: String
    public let type: String
    public let encoding: String
    public let embedded: Bool
    public let subset: Bool
}

/// A single embedded image.
public struct Image {
    public let width: Int
    public let height: Int
    public let bitsPerComponent: Int
    public let format: String
    public let colorspace: String
    public let data: [UInt8]
    /// Where the image is drawn on the page, in PDF user space; nil when the
    /// image has no placement.
    public let bbox: Bbox?
    /// Rotation in degrees taken from the placement matrix; 0 when upright.
    public let rotation: Int
    /// The transformation matrix `[a, b, c, d, e, f]` in force when the image
    /// was painted.
    public let matrix: [Double]
}

/// An image a page paints, read without decoding it (`pageImageHandles`).
public struct ImageHandle {
    /// The image's `/Width` in samples.
    public let width: Int
    /// The image's `/Height` in samples.
    public let height: Int
    public let bitsPerComponent: Int
    public let colorspace: String
    /// Where the image is drawn on the page, in PDF user space.
    public let bbox: Bbox
    /// Rotation in degrees taken from the matrix; 0 when upright.
    public let rotation: Int
    /// The transformation matrix `[a, b, c, d, e, f]` the image is painted
    /// under.
    public let matrix: [Double]
    /// Whether the image is an inline image (`BI` ... `EI`).
    public let isInline: Bool
}

/// A single page annotation.
public struct Annotation {
    public let type: String
    public let subtype: String
    /// `/Contents`; nil when the annotation has none.
    public let content: String?
    /// `/T`; nil when the annotation has none.
    public let author: String?
    public let rect: Bbox
    public let borderWidth: Double
}

/// A single vector path.
public struct Path {
    public let bbox: Bbox
    /// Rendered extents of the path: `bbox` inflated by the stroke (half the
    /// line width straddles each side of the path), so a thin stroked rule
    /// reports the bar the reader sees. Identical to `bbox` for unstroked
    /// paths.
    public let renderedBbox: Bbox
    public let strokeWidth: Double
    public let hasStroke: Bool
    public let hasFill: Bool
    public let operationCount: Int
}

/// A single full-text search hit.
public struct SearchResult {
    public let text: String
    public let page: Int
    /// The union of `spanBoxes`.
    public let bbox: Bbox
    /// One box per text run the match touches, so one per line: highlight or
    /// redact these, not `bbox`, which also covers the text between lines.
    public let spanBoxes: [Bbox]
    /// False when a run kept its whole box because its glyph positions were
    /// not recorded (or it is right-to-left, rotated, vertical or mirrored).
    public let bboxFromGlyphs: Bool
}

/// A single interactive form (AcroForm) field.
public struct FormField {
    public let name: String
    public let value: String
    public let type: String
    public let readonly: Bool
    public let required: Bool
}

/// A single quadrilateral of a highlight/markup annotation (4 corner points).
public struct QuadPoint {
    public let x1: Double, y1: Double
    public let x2: Double, y2: Double
    public let x3: Double, y3: Double
    public let x4: Double, y4: Double
}

/// The document information dictionary (`/Info`). A field is `nil` when the
/// document does not carry that entry. Dates are raw PDF date strings
/// (e.g. `D:20090401163925-07'00'`).
public struct DocumentInfo: Decodable, Equatable, Hashable, Sendable {
    public let title: String?
    public let author: String?
    public let subject: String?
    public let keywords: String?
    public let creator: String?
    public let producer: String?
    public let creationDate: String?
    public let modificationDate: String?

    /// The wire is snake_case; the API is Swift-cased.
    private enum CodingKeys: String, CodingKey {
        case title, author, subject, keywords, creator, producer
        case creationDate = "creation_date"
        case modificationDate = "mod_date"
    }
}

/// A rendered page image. Owns the native FfiRenderedImage handle so that
/// `save(_:)` can delegate to the renderer's own encoder; `width`/`height`/`data`
/// are read eagerly at construction. The handle is freed in `deinit`/`close()`.
public final class RenderedImage {
    private var handle: OpaquePointer?

    /// Pixel width of the rendered image.
    public let width: Int
    /// Pixel height of the rendered image.
    public let height: Int
    /// The encoded image bytes (e.g. PNG), copied from the native buffer.
    public let data: [UInt8]

    // Takes ownership of `handle`; reads width/height/data eagerly. Each read is
    // checked: a failed read throws (and frees the handle) rather than leaving a
    // zero size or an empty image. A null buffer with a success code is an
    // image with no bytes.
    fileprivate init(_ handle: OpaquePointer, _ op: String) throws {
        var code: Int32 = 0
        let width = pdf_get_rendered_image_width(handle, &code)
        if code != 0 {
            pdf_rendered_image_free(handle)
            throw PdfOxideError(code: code, op: op + ".width")
        }
        let height = pdf_get_rendered_image_height(handle, &code)
        if code != 0 {
            pdf_rendered_image_free(handle)
            throw PdfOxideError(code: code, op: op + ".height")
        }
        // The bytes are borrowed from the image and copied once, into `data`.
        var dataLen: UInt = 0
        let p = pdf_get_rendered_image_data_borrowed(handle, &dataLen, &code)
        if code != 0 || (p == nil && dataLen != 0) {
            pdf_rendered_image_free(handle)
            throw PdfOxideError(code: code, op: op + ".data")
        }
        // An image of 2 GiB or more is refused, as every binding refuses it.
        if dataLen > UInt(Int32.max) {
            pdf_rendered_image_free(handle)
            throw PdfOxideError(code: 1, op: op + ".data")
        }
        self.handle = handle
        self.width = Int(width)
        self.height = Int(height)
        self.data = p.map { Array(UnsafeBufferPointer(start: $0, count: Int(dataLen))) } ?? []
    }

    deinit { if let h = handle { pdf_rendered_image_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "RenderedImage is closed") }
        return h
    }

    /// Save the rendered image to `path` using the renderer's own encoder.
    public func save(_ path: String) throws {
        try checkNoNUL(path)
        var code: Int32 = 0
        if pdf_save_rendered_image(try ptr(), path, &code) != 0 {
            throw PdfOxideError(code: code, op: "RenderedImage.save")
        }
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_rendered_image_free(h); handle = nil }
    }
}

// Copy a C string return into a Swift String and free it via free_string.
private func takeString(_ ptr: UnsafeMutablePointer<CChar>?, _ code: Int32, _ op: String) throws
    -> String
{
    guard let ptr else { throw PdfOxideError(code: code, op: op) }
    defer { free_string(ptr) }
    return String(cString: ptr)
}

// Copy a C string return that may be absent: the C ABI signals "no value"
// with a null return and code 0, and a failure with a null return and a
// non-zero code. Absent gives nil; a failure throws.
private func takeOptionalString(
    _ ptr: UnsafeMutablePointer<CChar>?, _ code: Int32, _ op: String
) throws -> String? {
    guard let ptr else {
        if code != 0 { throw PdfOxideError(code: code, op: op) }
        return nil
    }
    defer { free_string(ptr) }
    return String(cString: ptr)
}

// A string borrowed from a native list (`pdf_oxide_*_list_records`), copied
// into a Swift string; nil when the list has none there.
private func borrowedString(_ s: PdfOxideStr) -> String? {
    guard let p = s.ptr else { return nil }
    return String(decoding: UnsafeRawBufferPointer(start: p, count: Int(s.len)), as: UTF8.self)
}

// The records of a native list as a buffer, read in one call; throws on a
// nonzero error code.
private func listRecords<R>(
    _ op: String,
    _ read: (UnsafeMutablePointer<Int32>, UnsafeMutablePointer<Int32>) -> UnsafePointer<R>?
) throws -> UnsafeBufferPointer<R> {
    var count: Int32 = 0
    var code: Int32 = 0
    let records = read(&count, &code)
    if code != 0 { throw PdfOxideError(code: code, op: op) }
    return UnsafeBufferPointer(start: count > 0 ? records : nil, count: Int(max(0, count)))
}

// Every word of a native word list.
private func wordsOf(_ list: OpaquePointer, _ op: String) throws -> [Word] {
    let records = try listRecords(op) { pdf_oxide_word_list_records(list, $0, $1) }
    return records.map { r in
        Word(
            text: borrowedString(r.text) ?? "",
            bbox: Bbox(
                x: Double(r.x), y: Double(r.y), width: Double(r.width), height: Double(r.height)),
            fontName: borrowedString(r.font_name) ?? "",
            fontSize: Double(r.font_size),
            bold: r.is_bold != 0,
            sequence: Int(r.sequence),
            rotationDegrees: Double(r.rotation_degrees)
        )
    }
}

// Every line of a native text-line list.
private func linesOf(_ list: OpaquePointer, _ op: String) throws -> [TextLine] {
    let records = try listRecords(op) { pdf_oxide_line_list_records(list, $0, $1) }
    return records.map { r in
        TextLine(
            text: borrowedString(r.text) ?? "",
            bbox: Bbox(
                x: Double(r.x), y: Double(r.y), width: Double(r.width), height: Double(r.height)),
            wordCount: Int(r.word_count)
        )
    }
}

// Every table of a native table list, cells included. A cell past the end of
// its row throws, as reading it on its own does (an invalid index).
private func tablesOf(_ list: OpaquePointer, _ op: String) throws -> [Table] {
    let records = try listRecords(op) { pdf_oxide_table_list_records(list, $0, $1) }
    return try records.map { t in
        let rowCount = Int(t.row_count)
        let colCount = Int(t.col_count)
        var cells: [[String]] = []
        cells.reserveCapacity(max(0, rowCount))
        for r in 0..<max(0, rowCount) {
            var row: [String] = []
            row.reserveCapacity(max(0, colCount))
            for c in 0..<max(0, colCount) {
                // A cell past the end of its row reads as empty, in every binding.
                row.append(t.cells.flatMap { borrowedString($0[r * colCount + c]) } ?? "")
            }
            cells.append(row)
        }
        return Table(
            rowCount: rowCount, colCount: colCount, hasHeader: t.has_header != 0, cells: cells)
    }
}

// Return `value` when `code` is success; throw the C-ABI error code otherwise, so
// a failed call never passes for a false, a zero or a -1 verdict.
private func checked<T>(_ value: T, _ code: Int32, _ op: String) throws -> T {
    if code != 0 { throw PdfOxideError(code: code, op: op) }
    return value
}

// Read an image's placement (bbox, rotation, matrix); throws on a nonzero error.
// The bbox is nil when the C call reports no placement with a zero error code.
private func imagePlacement(_ list: OpaquePointer, _ idx: Int32, _ op: String) throws
    -> (bbox: Bbox?, rotation: Int, matrix: [Double])
{
    var code: Int32 = 0
    var x: Float = 0, y: Float = 0, w: Float = 0, h: Float = 0
    let hasBbox = pdf_oxide_image_get_bbox(list, idx, &x, &y, &w, &h, &code)
    if code != 0 { throw PdfOxideError(code: code, op: op + ".bbox") }
    let bbox =
        hasBbox ? Bbox(x: Double(x), y: Double(y), width: Double(w), height: Double(h)) : nil
    let rotation = Int(pdf_oxide_image_get_rotation(list, idx, &code))
    if code != 0 { throw PdfOxideError(code: code, op: op + ".rotation") }
    var m = [Float](repeating: 0, count: 6)
    pdf_oxide_image_get_matrix(list, idx, &m, &code)
    if code != 0 { throw PdfOxideError(code: code, op: op + ".matrix") }
    return (bbox, rotation, m.map(Double.init))
}

/// An opened PDF for extraction/inspection.
public final class Document {
    private var handle: OpaquePointer?

    private init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_document_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "Document is closed") }
        return h
    }

    /// Open a PDF from a filesystem path.
    public static func open(_ path: String) throws -> Document {
        try checkNoNUL(path)
        var code: Int32 = 0
        guard let h = pdf_document_open(path, &code) else {
            throw PdfOxideError(code: code, op: "open")
        }
        return Document(h)
    }

    /// Open a PDF from in-memory bytes.
    public static func openFromBytes(_ bytes: [UInt8]) throws -> Document {
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer { buf in
            pdf_document_open_from_bytes(buf.baseAddress, UInt(buf.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "openFromBytes") }
        return Document(h)
    }

    /// Open a password-protected PDF.
    public static func openWithPassword(_ path: String, password: String) throws -> Document {
        try checkNoNUL(path, password)
        var code: Int32 = 0
        guard let h = pdf_document_open_with_password(path, password, &code) else {
            throw PdfOxideError(code: code, op: "openWithPassword")
        }
        return Document(h)
    }

    public func pageCount() throws -> Int {
        var code: Int32 = 0
        let n = pdf_document_get_page_count(try ptr(), &code)
        if n < 0 { throw PdfOxideError(code: code, op: "pageCount") }
        return Int(n)
    }

    public func version() throws -> PdfVersion {
        var major: UInt8 = 0, minor: UInt8 = 0
        pdf_document_get_version(try ptr(), &major, &minor)
        return PdfVersion(major: Int(major), minor: Int(minor))
    }

    public func isEncrypted() throws -> Bool { pdf_document_is_encrypted(try ptr()) }
    public func hasStructureTree() throws -> Bool { pdf_document_has_structure_tree(try ptr()) }

    public func extractText(_ page: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_extract_text(try ptr(), Int32(page), &code), code, "extractText")
    }
    public func toPlainText(_ page: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_to_plain_text(try ptr(), Int32(page), &code), code, "toPlainText")
    }
    public func toMarkdown(_ page: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_to_markdown(try ptr(), Int32(page), &code), code, "toMarkdown")
    }
    public func toHtml(_ page: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(pdf_document_to_html(try ptr(), Int32(page), &code), code, "toHtml")
    }
    /// One read of the C ABI's `pdf_document_read_json`, decoded (`nil` for
    /// JSON null; byte strings as base64 text).
    private func readJson(_ name: String, _ pageIndex: Int, _ arg: String?) throws -> Any? {
        try checkNoNUL(name, arg)
        var code: Int32 = 0
        let p = try ptr()
        let json: String
        if let arg = arg {
            json = try takeString(
                pdf_document_read_json(p, name, Int32(pageIndex), arg, &code), code, name)
        } else {
            json = try takeString(
                pdf_document_read_json(p, name, Int32(pageIndex), nil, &code), code, name)
        }
        let value = try JSONSerialization.jsonObject(
            with: Data(json.utf8), options: [.fragmentsAllowed])
        return value is NSNull ? nil : value
    }

    /// The document information with the XMP metadata's precedence applied.
    public func effectiveMetadata() throws -> Any? { try readJson("effective_metadata", -1, nil) }
    /// The trailer /ID pair as two base64 strings, or null.
    public func fileIdentifier() throws -> Any? { try readJson("file_identifier", -1, nil) }
    /// The optional content properties (/OCProperties), or null.
    public func optionalContent() throws -> Any? { try readJson("optional_content", -1, nil) }
    /// The catalog's additional actions (/AA) as [{event, action}].
    public func documentAdditionalActions() throws -> Any? {
        try readJson("document_actions", -1, nil)
    }
    /// The /Lock and /SV entries of each signature field.
    public func signatureFieldConstraints() throws -> Any? {
        try readJson("signature_field_constraints", -1, nil)
    }
    /// The developer extensions the catalog declares (/Extensions).
    public func pdfExtensions() throws -> Any? { try readJson("extensions", -1, nil) }
    /// The items of a portable collection.
    public func collectionItems() throws -> Any? { try readJson("collection_items", -1, nil) }
    /// The alternate presentations (slide shows).
    public func alternatePresentations() throws -> Any? {
        try readJson("alternate_presentations", -1, nil)
    }
    /// The related-files arrays (/RF) of the embedded files.
    public func relatedFiles() throws -> Any? { try readJson("related_files", -1, nil) }
    /// The document-level JavaScript as [{name, script}].
    public func documentJavascript() throws -> Any? { try readJson("document_javascript", -1, nil) }
    /// The web capture information, or null.
    public func webCapture() throws -> Any? { try readJson("web_capture", -1, nil) }
    /// The entries of one name tree, by its key (Dests, AP, JavaScript, Pages, Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions).
    public func nameTree(_ tree: String) throws -> Any? { try readJson("name_tree", -1, tree) }
    /// The structure element with this /ID, or null.
    public func structureElementById(_ id: String) throws -> Any? {
        try readJson("structure_element", -1, id)
    }
    /// The associated files (/AF) of a page, or of the document when no page is given.
    public func associatedFiles(_ pageIndex: Int? = nil) throws -> Any? {
        try readJson("associated_files", pageIndex ?? -1, nil)
    }
    /// The page-piece data (/PieceInfo) of a page, or of the document when no page is given.
    public func pieceInfo(_ pageIndex: Int? = nil) throws -> Any? {
        try readJson("piece_info", pageIndex ?? -1, nil)
    }
    /// The page's own XMP metadata, or null.
    public func pageXmpMetadata(_ pageIndex: Int) throws -> Any? {
        try readJson("xmp_metadata", pageIndex, nil)
    }
    /// The page's thumbnail as {width, height, png}, or null.
    public func pageThumbnail(_ pageIndex: Int) throws -> Any? {
        try readJson("thumbnail", pageIndex, nil)
    }
    /// The page's transition (/Trans), or null.
    public func pageTransition(_ pageIndex: Int) throws -> Any? {
        try readJson("transition", pageIndex, nil)
    }
    /// The page's user unit (/UserUnit, 1 when absent).
    public func pageUserUnit(_ pageIndex: Int) throws -> Any? {
        try readJson("user_unit", pageIndex, nil)
    }
    /// The page's tab order (/Tabs), or null.
    public func pageTabOrder(_ pageIndex: Int) throws -> Any? {
        try readJson("tab_order", pageIndex, nil)
    }
    /// The page's display duration in seconds (/Dur), or null.
    public func pageDisplayDuration(_ pageIndex: Int) throws -> Any? {
        try readJson("display_duration", pageIndex, nil)
    }
    /// The page's modification date (/LastModified), or null.
    public func pageLastModified(_ pageIndex: Int) throws -> Any? {
        try readJson("last_modified", pageIndex, nil)
    }
    /// The font descriptors of the page's fonts.
    public func pageFontDescriptors(_ pageIndex: Int) throws -> Any? {
        try readJson("font_descriptors", pageIndex, nil)
    }
    /// The page's viewports (/VP) and their measures.
    public func pageViewports(_ pageIndex: Int) throws -> Any? {
        try readJson("viewports", pageIndex, nil)
    }
    /// The page's separation information, or null.
    public func separationInfo(_ pageIndex: Int) throws -> Any? {
        try readJson("separation_info", pageIndex, nil)
    }
    /// The page's box colour information, or null.
    public func pageBoxColorInfo(_ pageIndex: Int) throws -> Any? {
        try readJson("box_color_info", pageIndex, nil)
    }
    /// The page's additional actions (/AA) as [{event, action}].
    public func pageAdditionalActions(_ pageIndex: Int) throws -> Any? {
        try readJson("page_actions", pageIndex, nil)
    }
    /// The page's 3D annotations.
    public func threeD(_ pageIndex: Int) throws -> Any? { try readJson("three_d", pageIndex, nil) }
    /// The page's rich media annotations.
    public func richMedia(_ pageIndex: Int) throws -> Any? {
        try readJson("rich_media", pageIndex, nil)
    }

    private func optionsJson(_ options: [String: Any], _ op: String) throws -> String {
        guard JSONSerialization.isValidJSONObject(options),
            let data = try? JSONSerialization.data(withJSONObject: options),
            let json = String(data: data, encoding: .utf8)
        else { throw PdfOxideError(code: 1, op: op) }
        return json
    }

    /// Markdown for a (0-based) page with `options`, `ConversionOptions` fields
    /// by their Rust names (e.g. `["include_artifacts": false]`); an unknown
    /// key throws.
    public func toMarkdown(_ page: Int, options: [String: Any]) throws -> String {
        var code: Int32 = 0
        let o = try optionsJson(options, "toMarkdown")
        return try takeString(
            pdf_document_to_markdown_with_options(try ptr(), Int32(page), o, &code), code,
            "toMarkdown")
    }
    /// HTML for a (0-based) page with `options`.
    public func toHtml(_ page: Int, options: [String: Any]) throws -> String {
        var code: Int32 = 0
        let o = try optionsJson(options, "toHtml")
        return try takeString(
            pdf_document_to_html_with_options(try ptr(), Int32(page), o, &code), code, "toHtml")
    }
    /// Plain text for a (0-based) page with `options`.
    public func toPlainText(_ page: Int, options: [String: Any]) throws -> String {
        var code: Int32 = 0
        let o = try optionsJson(options, "toPlainText")
        return try takeString(
            pdf_document_to_plain_text_with_options(try ptr(), Int32(page), o, &code), code,
            "toPlainText")
    }
    /// Markdown for every page with `options`.
    public func toMarkdownAll(options: [String: Any]) throws -> String {
        var code: Int32 = 0
        let o = try optionsJson(options, "toMarkdownAll")
        return try takeString(
            pdf_document_to_markdown_all_with_options(try ptr(), o, &code), code, "toMarkdownAll")
    }
    /// HTML for every page with `options`.
    public func toHtmlAll(options: [String: Any]) throws -> String {
        var code: Int32 = 0
        let o = try optionsJson(options, "toHtmlAll")
        return try takeString(
            pdf_document_to_html_all_with_options(try ptr(), o, &code), code, "toHtmlAll")
    }
    /// Plain text for every page with `options`.
    public func toPlainTextAll(options: [String: Any]) throws -> String {
        var code: Int32 = 0
        let o = try optionsJson(options, "toPlainTextAll")
        return try takeString(
            pdf_document_to_plain_text_all_with_options(try ptr(), o, &code), code,
            "toPlainTextAll")
    }
    public func toMarkdownAll() throws -> String {
        var code: Int32 = 0
        return try takeString(pdf_document_to_markdown_all(try ptr(), &code), code, "toMarkdownAll")
    }
    public func toHtmlAll() throws -> String {
        var code: Int32 = 0
        return try takeString(pdf_document_to_html_all(try ptr(), &code), code, "toHtmlAll")
    }
    public func toPlainTextAll() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_to_plain_text_all(try ptr(), &code), code, "toPlainTextAll")
    }

    /// Authenticate against an encrypted document. Returns true on success;
    /// returns false for a wrong password without throwing. Throws when the
    /// password cannot be tried (a security handler the library does not
    /// support, or a decryption failure).
    public func authenticate(_ password: String) throws -> Bool {
        try checkNoNUL(password)
        var code: Int32 = 0
        let ok = pdf_document_authenticate(try ptr(), password, &code)
        return try checked(ok, code, "authenticate")
    }
    public func extractStructuredJson(_ page: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_extract_structured_to_json(try ptr(), Int32(page), &code), code,
            "extractStructuredJson")
    }

    // ── Phase-1 element extraction ───────────────────────────────────────────

    /// Extract individual characters from a (0-based) page, in `readingOrder`:
    /// `.topToBottom` (default) or `.contentStream` (sorted by `sequence`);
    /// another order throws.
    ///
    /// With `useToUnicode` false every font is read as one that has no
    /// `/ToUnicode`: by its encoding and by the tables of its own program. It
    /// is for a file whose `/ToUnicode` is known to be wrong; where the map is
    /// right, the text read without it is poorer.
    public func extractChars(
        _ pageIndex: Int, readingOrder: ReadingOrder = .topToBottom, useToUnicode: Bool = true
    ) throws -> [Char] {
        var code: Int32 = 0
        guard
            let list = pdf_document_extract_chars_with_options(
                try ptr(), Int32(pageIndex), readingOrder.rawValue, useToUnicode, &code)
        else {
            throw PdfOxideError(code: code, op: "extractChars")
        }
        defer { pdf_oxide_char_list_free(list) }
        let records = try listRecords("extractChars") {
            pdf_oxide_char_list_records(list, $0, $1)
        }
        return records.map { r in
            var c = Char(
                character: r.character,
                bbox: Bbox(
                    x: Double(r.x), y: Double(r.y), width: Double(r.width), height: Double(r.height)
                ),
                fontName: borrowedString(r.font_name) ?? "",
                fontSize: Double(r.font_size),
                synthetic: r.synthetic != 0
            )
            c.ascent = Double(r.ascent)
            c.descent = Double(r.descent)
            c.renderedAdvance = Double(r.rendered_advance)
            c.sequence = r.sequence
            if r.has_matrix != 0 {
                let m = r.matrix
                c.matrix = [m.0, m.1, m.2, m.3, m.4, m.5].map(Double.init)
            }
            if r.has_font_ascent != 0 { c.fontAscent = Double(r.font_ascent) }
            if r.has_font_descent != 0 { c.fontDescent = Double(r.font_descent) }
            let fill = r.color
            c.color = [fill.0, fill.1, fill.2].map(Double.init)
            if r.has_stroke_color != 0 {
                let s = r.stroke_color
                c.strokeColor = [s.0, s.1, s.2].map(Double.init)
            }
            c.renderMode = r.render_mode
            return c
        }
    }

    /// Extract words from a (0-based) page.
    public func extractWords(_ pageIndex: Int) throws -> [Word] {
        var code: Int32 = 0
        guard let list = pdf_document_extract_words(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "extractWords")
        }
        defer { pdf_oxide_word_list_free(list) }
        return try wordsOf(list, "extractWords")
    }

    /// Extract text lines from a (0-based) page.
    public func extractTextLines(_ pageIndex: Int) throws -> [TextLine] {
        var code: Int32 = 0
        guard let list = pdf_document_extract_text_lines(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "extractTextLines")
        }
        defer { pdf_oxide_line_list_free(list) }
        return try linesOf(list, "extractTextLines")
    }

    /// Extract tables from a (0-based) page.
    public func extractTables(_ pageIndex: Int) throws -> [Table] {
        var code: Int32 = 0
        guard let list = pdf_document_extract_tables(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "extractTables")
        }
        defer { pdf_oxide_table_list_free(list) }
        return try tablesOf(list, "extractTables")
    }

    // ── Phase-2 element extraction ───────────────────────────────────────────

    /// Extract embedded fonts from a (0-based) page.
    public func embeddedFonts(_ pageIndex: Int) throws -> [Font] {
        var code: Int32 = 0
        guard let list = pdf_document_get_embedded_fonts(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "embeddedFonts")
        }
        defer { pdf_oxide_font_list_free(list) }
        let n = Int(pdf_oxide_font_count(list))
        var result: [Font] = []
        result.reserveCapacity(n)
        for i in 0..<n {
            let idx = Int32(i)
            let name = try takeString(
                pdf_oxide_font_get_name(list, idx, &code), code, "embeddedFonts.name")
            let type = try takeString(
                pdf_oxide_font_get_type(list, idx, &code), code, "embeddedFonts.type")
            let encoding = try takeString(
                pdf_oxide_font_get_encoding(list, idx, &code), code, "embeddedFonts.encoding")
            let embedded = pdf_oxide_font_is_embedded(list, idx, &code) != 0
            let subset = pdf_oxide_font_is_subset(list, idx, &code) != 0
            result.append(
                Font(name: name, type: type, encoding: encoding, embedded: embedded, subset: subset)
            )
        }
        return result
    }

    /// Extract embedded images from a (0-based) page.
    public func embeddedImages(_ pageIndex: Int) throws -> [Image] {
        var code: Int32 = 0
        guard let list = pdf_document_get_embedded_images(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "embeddedImages")
        }
        defer { pdf_oxide_image_list_free(list) }
        let n = Int(pdf_oxide_image_count(list))
        var result: [Image] = []
        result.reserveCapacity(n)
        for i in 0..<n {
            let idx = Int32(i)
            let width = Int(pdf_oxide_image_get_width(list, idx, &code))
            let height = Int(pdf_oxide_image_get_height(list, idx, &code))
            let bpc = Int(pdf_oxide_image_get_bits_per_component(list, idx, &code))
            let format = try takeString(
                pdf_oxide_image_get_format(list, idx, &code), code, "embeddedImages.format")
            let colorspace = try takeString(
                pdf_oxide_image_get_colorspace(list, idx, &code), code, "embeddedImages.colorspace")
            // The bytes are borrowed from the list and copied once, into `data`;
            // an image of 2 GiB or more is refused, as every binding refuses it.
            var dataLen: UInt = 0
            code = 0
            let p = pdf_oxide_image_get_data_borrowed(list, idx, &dataLen, &code)
            if code != 0 {
                throw PdfOxideError(code: code, op: "embeddedImages.data")
            }
            if dataLen > UInt(Int32.max) {
                throw PdfOxideError(code: 1, op: "embeddedImages.data")
            }
            let data: [UInt8] =
                p.map { Array(UnsafeBufferPointer(start: $0, count: Int(dataLen))) } ?? []
            let placement = try imagePlacement(list, idx, "embeddedImages")
            result.append(
                Image(
                    width: width, height: height, bitsPerComponent: bpc,
                    format: format, colorspace: colorspace, data: data,
                    bbox: placement.bbox, rotation: placement.rotation, matrix: placement.matrix
                ))
        }
        return result
    }

    /// The images a (0-based) page paints, in paint order, read without
    /// decoding any of them: the size, colour space and depth each image
    /// dictionary declares and where the page paints it, as `embeddedImages`
    /// reports them, without format or data. An Indexed image reports the
    /// colour space `Indexed`.
    public func pageImageHandles(_ pageIndex: Int) throws -> [ImageHandle] {
        let op = "pageImageHandles"
        var code: Int32 = 0
        guard let list = pdf_document_get_image_handles(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: op)
        }
        defer { pdf_oxide_image_handle_list_free(list) }
        let n = Int(pdf_oxide_image_handle_count(list))
        var result: [ImageHandle] = []
        result.reserveCapacity(n)
        for i in 0..<n {
            let idx = Int32(i)
            let width = Int(pdf_oxide_image_handle_get_width(list, idx, &code))
            if code != 0 { throw PdfOxideError(code: code, op: op) }
            let height = Int(pdf_oxide_image_handle_get_height(list, idx, &code))
            if code != 0 { throw PdfOxideError(code: code, op: op) }
            let bpc = Int(pdf_oxide_image_handle_get_bits_per_component(list, idx, &code))
            if code != 0 { throw PdfOxideError(code: code, op: op) }
            let colorspace = try takeString(
                pdf_oxide_image_handle_get_colorspace(list, idx, &code), code, op + ".colorspace")
            var x: Float = 0, y: Float = 0, w: Float = 0, h: Float = 0
            _ = pdf_oxide_image_handle_get_bbox(list, idx, &x, &y, &w, &h, &code)
            if code != 0 { throw PdfOxideError(code: code, op: op + ".bbox") }
            let rotation = Int(pdf_oxide_image_handle_get_rotation(list, idx, &code))
            if code != 0 { throw PdfOxideError(code: code, op: op + ".rotation") }
            var m = [Float](repeating: 0, count: 6)
            pdf_oxide_image_handle_get_matrix(list, idx, &m, &code)
            if code != 0 { throw PdfOxideError(code: code, op: op + ".matrix") }
            let isInline = pdf_oxide_image_handle_is_inline(list, idx, &code)
            if code != 0 { throw PdfOxideError(code: code, op: op + ".inline") }
            result.append(
                ImageHandle(
                    width: width, height: height, bitsPerComponent: bpc, colorspace: colorspace,
                    bbox: Bbox(x: Double(x), y: Double(y), width: Double(w), height: Double(h)),
                    rotation: rotation, matrix: m.map(Double.init), isInline: isInline
                ))
        }
        return result
    }

    /// Extract annotations from a (0-based) page.
    public func pageAnnotations(_ pageIndex: Int) throws -> [Annotation] {
        var code: Int32 = 0
        guard let list = pdf_document_get_page_annotations(try ptr(), Int32(pageIndex), &code)
        else {
            throw PdfOxideError(code: code, op: "pageAnnotations")
        }
        defer { pdf_oxide_annotation_list_free(list) }
        let n = Int(pdf_oxide_annotation_count(list))
        var result: [Annotation] = []
        result.reserveCapacity(n)
        for i in 0..<n {
            let idx = Int32(i)
            let type = try takeString(
                pdf_oxide_annotation_get_type(list, idx, &code), code, "pageAnnotations.type")
            let subtype = try takeString(
                pdf_oxide_annotation_get_subtype(list, idx, &code), code, "pageAnnotations.subtype")
            code = 0
            let content = try takeOptionalString(
                pdf_oxide_annotation_get_content(list, idx, &code), code, "pageAnnotations.content")
            code = 0
            let author = try takeOptionalString(
                pdf_oxide_annotation_get_author(list, idx, &code), code, "pageAnnotations.author")
            let borderWidth = pdf_oxide_annotation_get_border_width(list, idx, &code)
            var x: Float = 0, y: Float = 0, w: Float = 0, h: Float = 0
            pdf_oxide_annotation_get_rect(list, idx, &x, &y, &w, &h, &code)
            result.append(
                Annotation(
                    type: type, subtype: subtype, content: content, author: author,
                    rect: Bbox(x: Double(x), y: Double(y), width: Double(w), height: Double(h)),
                    borderWidth: Double(borderWidth)
                ))
        }
        return result
    }

    /// Extract vector paths from a (0-based) page.
    public func extractPaths(_ pageIndex: Int) throws -> [Path] {
        var code: Int32 = 0
        guard let list = pdf_document_extract_paths(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "extractPaths")
        }
        defer { pdf_oxide_path_list_free(list) }
        let n = Int(pdf_oxide_path_count(list))
        var result: [Path] = []
        result.reserveCapacity(n)
        for i in 0..<n {
            let idx = Int32(i)
            let strokeWidth = pdf_oxide_path_get_stroke_width(list, idx, &code)
            let hasStroke = pdf_oxide_path_has_stroke(list, idx, &code)
            let hasFill = pdf_oxide_path_has_fill(list, idx, &code)
            let operationCount = Int(pdf_oxide_path_get_operation_count(list, idx, &code))
            var x: Float = 0, y: Float = 0, w: Float = 0, h: Float = 0
            pdf_oxide_path_get_bbox(list, idx, &x, &y, &w, &h, &code)
            var rx: Float = 0, ry: Float = 0, rw: Float = 0, rh: Float = 0
            pdf_oxide_path_get_rendered_bbox(list, idx, &rx, &ry, &rw, &rh, &code)
            result.append(
                Path(
                    bbox: Bbox(x: Double(x), y: Double(y), width: Double(w), height: Double(h)),
                    renderedBbox: Bbox(
                        x: Double(rx), y: Double(ry), width: Double(rw), height: Double(rh)),
                    strokeWidth: Double(strokeWidth),
                    hasStroke: hasStroke, hasFill: hasFill, operationCount: operationCount
                ))
        }
        return result
    }

    // Marshal an FfiSearchResults handle into [SearchResult]; frees the handle.
    private func collectSearchResults(_ list: OpaquePointer, _ op: String) throws -> [SearchResult]
    {
        defer { pdf_oxide_search_result_free(list) }
        var code: Int32 = 0
        let n = Int(pdf_oxide_search_result_count(list))
        var result: [SearchResult] = []
        result.reserveCapacity(n)
        for i in 0..<n {
            let idx = Int32(i)
            let text = try takeString(
                pdf_oxide_search_result_get_text(list, idx, &code), code, "\(op).text")
            let page = Int(pdf_oxide_search_result_get_page(list, idx, &code))
            var x: Float = 0, y: Float = 0, w: Float = 0, h: Float = 0
            pdf_oxide_search_result_get_bbox(list, idx, &x, &y, &w, &h, &code)
            let boxCount = Int(pdf_oxide_search_result_get_span_box_count(list, idx, &code))
            if code != 0 { throw PdfOxideError(code: code, op: "\(op).spanBoxes") }
            var spanBoxes: [Bbox] = []
            spanBoxes.reserveCapacity(max(0, boxCount))
            for b in 0..<max(0, boxCount) {
                var bx: Float = 0, by: Float = 0, bw: Float = 0, bh: Float = 0
                pdf_oxide_search_result_get_span_box(list, idx, Int32(b), &bx, &by, &bw, &bh, &code)
                if code != 0 { throw PdfOxideError(code: code, op: "\(op).spanBoxes") }
                spanBoxes.append(
                    Bbox(x: Double(bx), y: Double(by), width: Double(bw), height: Double(bh)))
            }
            let measured = pdf_oxide_search_result_get_bbox_from_glyphs(list, idx, &code)
            if code != 0 { throw PdfOxideError(code: code, op: "\(op).bboxFromGlyphs") }
            result.append(
                SearchResult(
                    text: text, page: page,
                    bbox: Bbox(x: Double(x), y: Double(y), width: Double(w), height: Double(h)),
                    spanBoxes: spanBoxes, bboxFromGlyphs: measured
                ))
        }
        return result
    }

    /// Search a single (0-based) page for `term`.
    public func search(_ pageIndex: Int, _ term: String, _ caseSensitive: Bool) throws
        -> [SearchResult]
    {
        try checkNoNUL(term)
        var code: Int32 = 0
        guard
            let list = pdf_document_search_page(
                try ptr(), Int32(pageIndex), term, caseSensitive, &code)
        else {
            throw PdfOxideError(code: code, op: "search")
        }
        return try collectSearchResults(list, "search")
    }

    /// Search the entire document for `term`.
    public func searchAll(_ term: String, _ caseSensitive: Bool) throws -> [SearchResult] {
        try checkNoNUL(term)
        var code: Int32 = 0
        guard let list = pdf_document_search_all(try ptr(), term, caseSensitive, &code) else {
            throw PdfOxideError(code: code, op: "searchAll")
        }
        return try collectSearchResults(list, "searchAll")
    }

    /// Build the search index for every page up front, instead of the lazy
    /// per-page build ``search`` / ``searchAll`` otherwise do on first use.
    public func prepareSearch() throws {
        var code: Int32 = 0
        pdf_document_prepare_search(try ptr(), &code)
        if code != 0 {
            throw PdfOxideError(code: code, op: "prepareSearch")
        }
    }

    /// Drop the cached search index, if any, freeing its memory.
    /// ``search`` / ``searchAll`` rebuild it lazily on next use.
    public func clearSearchIndex() throws {
        var code: Int32 = 0
        pdf_document_clear_search_index(try ptr(), &code)
        if code != 0 {
            throw PdfOxideError(code: code, op: "clearSearchIndex")
        }
    }

    // ── Phase-3 page rendering ───────────────────────────────────────────────

    /// Render a (0-based) page to an image. `format` is 0=PNG (default), 1=JPEG.
    public func renderPage(_ pageIndex: Int, format: Int32 = 0) throws -> RenderedImage {
        var code: Int32 = 0
        guard let img = pdf_render_page(try ptr(), Int32(pageIndex), format, &code) else {
            throw PdfOxideError(code: code, op: "renderPage")
        }
        return try RenderedImage(img, "renderPage")
    }

    /// Render a (0-based) page at the given `zoom` factor. `format` is 0=PNG, 1=JPEG.
    public func renderPageZoom(_ pageIndex: Int, zoom: Float, format: Int32 = 0) throws
        -> RenderedImage
    {
        var code: Int32 = 0
        guard let img = pdf_render_page_zoom(try ptr(), Int32(pageIndex), zoom, format, &code)
        else {
            throw PdfOxideError(code: code, op: "renderPageZoom")
        }
        return try RenderedImage(img, "renderPageZoom")
    }

    /// Render a thumbnail of a (0-based) page fitting `size` pixels. `format` is 0=PNG, 1=JPEG.
    public func renderPageThumbnail(_ pageIndex: Int, size: Int, format: Int32 = 0) throws
        -> RenderedImage
    {
        var code: Int32 = 0
        guard
            let img = pdf_render_page_thumbnail(
                try ptr(), Int32(pageIndex), Int32(size), format, &code)
        else {
            throw PdfOxideError(code: code, op: "renderPageThumbnail")
        }
        return try RenderedImage(img, "renderPageThumbnail")
    }

    // ── Phase-7 render variants ──────────────────────────────────────────────

    /// Render with the full RenderOptions surface. Background channels are 0.0..1.0;
    /// set `transparentBackground` to true to drop the fill. `format`: 0=PNG 1=JPEG.
    public func renderPageWithOptions(
        _ pageIndex: Int, dpi: Int32 = 150, format: Int32 = 0,
        bgR: Float = 1, bgG: Float = 1, bgB: Float = 1, bgA: Float = 1,
        transparentBackground: Bool = false, renderAnnotations: Bool = true, jpegQuality: Int32 = 90
    ) throws -> RenderedImage {
        var code: Int32 = 0
        guard
            let img = pdf_render_page_with_options(
                try ptr(), Int32(pageIndex), dpi, format, bgR, bgG, bgB, bgA,
                transparentBackground ? 1 : 0, renderAnnotations ? 1 : 0, jpegQuality, &code
            )
        else {
            throw PdfOxideError(code: code, op: "renderPageWithOptions")
        }
        return try RenderedImage(img, "renderPageWithOptions")
    }

    /// Render with full RenderOptions plus a list of OCG `/Name`s to suppress.
    public func renderPageWithOptionsEx(
        _ pageIndex: Int, dpi: Int32 = 150, format: Int32 = 0,
        bgR: Float = 1, bgG: Float = 1, bgB: Float = 1, bgA: Float = 1,
        transparentBackground: Bool = false, renderAnnotations: Bool = true,
        jpegQuality: Int32 = 90,
        excludedLayers: [String] = []
    ) throws -> RenderedImage {
        try checkNoNUL(excludedLayers)
        let h = try ptr()
        var code: Int32 = 0
        let img = withCStringArray(excludedLayers) { layersPtr in
            pdf_render_page_with_options_ex(
                h, Int32(pageIndex), dpi, format, bgR, bgG, bgB, bgA,
                transparentBackground ? 1 : 0, renderAnnotations ? 1 : 0, jpegQuality,
                excludedLayers.isEmpty ? nil : layersPtr, UInt(excludedLayers.count), &code
            )
        }
        guard let img else { throw PdfOxideError(code: code, op: "renderPageWithOptionsEx") }
        return try RenderedImage(img, "renderPageWithOptionsEx")
    }

    /// Render a rectangular region (PDF user-space points, origin bottom-left).
    public func renderPageRegion(
        _ pageIndex: Int, cropX: Float, cropY: Float, cropWidth: Float, cropHeight: Float,
        format: Int32 = 0
    ) throws -> RenderedImage {
        var code: Int32 = 0
        guard
            let img = pdf_render_page_region(
                try ptr(), Int32(pageIndex), cropX, cropY, cropWidth, cropHeight, format, &code
            )
        else {
            throw PdfOxideError(code: code, op: "renderPageRegion")
        }
        return try RenderedImage(img, "renderPageRegion")
    }

    /// Render the page to fit inside `width`×`height` pixels, preserving aspect ratio.
    public func renderPageFit(_ pageIndex: Int, width: Int32, height: Int32, format: Int32 = 0)
        throws -> RenderedImage
    {
        var code: Int32 = 0
        guard
            let img = pdf_render_page_fit(try ptr(), Int32(pageIndex), width, height, format, &code)
        else {
            throw PdfOxideError(code: code, op: "renderPageFit")
        }
        return try RenderedImage(img, "renderPageFit")
    }

    /// Render to a raw premultiplied RGBA8888 buffer; also returns the pixel dimensions.
    public func renderPageRaw(_ pageIndex: Int, dpi: Int32 = 150) throws -> (
        image: RenderedImage, width: Int, height: Int
    ) {
        var code: Int32 = 0
        var outW: Int32 = 0, outH: Int32 = 0
        guard let img = pdf_render_page_raw(try ptr(), Int32(pageIndex), dpi, &outW, &outH, &code)
        else {
            throw PdfOxideError(code: code, op: "renderPageRaw")
        }
        return (try RenderedImage(img, "renderPageRaw"), Int(outW), Int(outH))
    }

    /// Estimate the render time (implementation-defined units) for a page.
    public func estimateRenderTime(_ pageIndex: Int) throws -> Int32 {
        var code: Int32 = 0
        let r = pdf_estimate_render_time(UnsafeRawPointer(try ptr()), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "estimateRenderTime") }
        return r
    }

    // ── Phase-7 page getters (0-based) ───────────────────────────────────────

    private typealias PageBoxGetter = (
        OpaquePointer?, Int32, UnsafeMutablePointer<Float>?, UnsafeMutablePointer<Float>?,
        UnsafeMutablePointer<Float>?, UnsafeMutablePointer<Float>?, UnsafeMutablePointer<Int32>?
    ) -> Void

    private func pageBox(_ pageIndex: Int, _ op: String, _ get: PageBoxGetter) throws -> Bbox {
        var code: Int32 = 0
        var x: Float = 0, y: Float = 0, w: Float = 0, h: Float = 0
        get(try ptr(), Int32(pageIndex), &x, &y, &w, &h, &code)
        if code != 0 { throw PdfOxideError(code: code, op: op) }
        return Bbox(x: Double(x), y: Double(y), width: Double(w), height: Double(h))
    }

    /// The page's /MediaBox (ISO 32000-1 §14.11.2).
    public func mediaBox(_ pageIndex: Int) throws -> Bbox {
        try pageBox(pageIndex, "mediaBox") { pdf_page_get_media_box($0, $1, $2, $3, $4, $5, $6) }
    }
    /// The page's /CropBox (default: the media box), clipped to the media box.
    public func cropBox(_ pageIndex: Int) throws -> Bbox {
        try pageBox(pageIndex, "cropBox") { pdf_page_get_crop_box($0, $1, $2, $3, $4, $5, $6) }
    }
    /// The page's /ArtBox (default: the crop box), clipped to the media box.
    public func artBox(_ pageIndex: Int) throws -> Bbox {
        try pageBox(pageIndex, "artBox") { pdf_page_get_art_box($0, $1, $2, $3, $4, $5, $6) }
    }
    /// The page's /BleedBox (default: the crop box), clipped to the media box.
    public func bleedBox(_ pageIndex: Int) throws -> Bbox {
        try pageBox(pageIndex, "bleedBox") { pdf_page_get_bleed_box($0, $1, $2, $3, $4, $5, $6) }
    }
    /// The page's /TrimBox (default: the crop box), clipped to the media box.
    public func trimBox(_ pageIndex: Int) throws -> Bbox {
        try pageBox(pageIndex, "trimBox") { pdf_page_get_trim_box($0, $1, $2, $3, $4, $5, $6) }
    }

    public func pageWidth(_ pageIndex: Int) throws -> Float {
        var code: Int32 = 0
        let w = pdf_page_get_width(try ptr(), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "pageWidth") }
        return w
    }
    public func pageHeight(_ pageIndex: Int) throws -> Float {
        var code: Int32 = 0
        let h = pdf_page_get_height(try ptr(), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "pageHeight") }
        return h
    }
    public func pageRotation(_ pageIndex: Int) throws -> Int {
        var code: Int32 = 0
        let r = pdf_page_get_rotation(try ptr(), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "pageRotation") }
        return Int(r)
    }

    /// Extract the page's elements as an `ElementList` (freed on `close()`/`deinit`).
    /// `readingOrder` `.contentStream` gives one span per text run, unmerged,
    /// in drawing order (`ElementList.sequence(_:)`).
    public func pageElements(_ pageIndex: Int, readingOrder: ReadingOrder = .topToBottom) throws
        -> ElementList
    {
        var code: Int32 = 0
        guard
            let h = pdf_page_get_elements_with_reading_order(
                try ptr(), Int32(pageIndex), readingOrder.rawValue, &code)
        else {
            throw PdfOxideError(code: code, op: "pageElements")
        }
        return ElementList(h)
    }

    // ── Phase-7 OCR ──────────────────────────────────────────────────────────

    /// Whether a (0-based) page needs OCR (i.e. is scanned/hybrid).
    public func ocrPageNeedsOcr(_ pageIndex: Int) throws -> Bool {
        var code: Int32 = 0
        let needs = pdf_ocr_page_needs_ocr(try ptr(), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "ocrPageNeedsOcr") }
        return needs
    }

    /// Extract text from a page via OCR. `engine` may be nil for native-only extraction.
    public func ocrExtractText(_ pageIndex: Int, engine: OcrEngine? = nil) throws -> String {
        let h = try ptr()
        var code: Int32 = 0
        let enginePtr = engine.flatMap { $0.handle }
        return try takeString(
            pdf_ocr_extract_text(
                h, Int32(pageIndex), enginePtr.map { UnsafeRawPointer($0) }, &code),
            code, "ocrExtractText"
        )
    }

    /// A lightweight view of a single (0-based) page. Holds a strong reference to
    /// its Document so the native handle outlives the Page.
    public func page(_ index: Int) -> Page {
        Page(document: self, index: index)
    }

    // ── Phase-6 validation (PDF/A, PDF/UA, PDF/X) ────────────────────────────

    /// Validate the document against a PDF/A conformance level.
    /// `level`: 0=A1b 1=A1a 2=A2b 3=A2a 4=A2u 5=A3b 6=A3a 7=A3u.
    public func validatePdfA(_ level: Int32) throws -> PdfAResults {
        var code: Int32 = 0
        guard let h = pdf_validate_pdf_a_level(try ptr(), level, &code) else {
            throw PdfOxideError(code: code, op: "validatePdfA")
        }
        return PdfAResults(h)
    }

    /// Validate the document against a PDF/UA accessibility level.
    public func validatePdfUa(_ level: Int32) throws -> UaResults {
        var code: Int32 = 0
        guard let h = pdf_validate_pdf_ua(try ptr(), level, &code) else {
            throw PdfOxideError(code: code, op: "validatePdfUa")
        }
        return UaResults(h)
    }

    /// Validate the document against a PDF/X conformance level.
    public func validatePdfX(_ level: Int32) throws -> PdfXResults {
        var code: Int32 = 0
        guard let h = pdf_validate_pdf_x_level(try ptr(), level, &code) else {
            throw PdfOxideError(code: code, op: "validatePdfX")
        }
        return PdfXResults(h)
    }

    /// Read the document's `/DSS` (Document Security Store), if present.
    /// Returns `nil` when the document carries no DSS.
    public func dss() throws -> Dss? {
        var code: Int32 = 0
        guard let h = pdf_document_get_dss(UnsafeRawPointer(try ptr()), &code) else {
            if code != 0 { throw PdfOxideError(code: code, op: "dss") }
            return nil  // no DSS is not an error
        }
        return Dss(OpaquePointer(h))
    }

    // ── Final phase: office import/export ────────────────────────────────────

    /// Open a DOCX document from in-memory bytes (converted to a PDF Document).
    public static func openFromDocxBytes(_ bytes: [UInt8]) throws -> Document {
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer {
            pdf_document_open_from_docx_bytes($0.baseAddress, UInt($0.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "openFromDocxBytes") }
        return Document(h)
    }
    /// Open a PPTX document from in-memory bytes (converted to a PDF Document).
    public static func openFromPptxBytes(_ bytes: [UInt8]) throws -> Document {
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer {
            pdf_document_open_from_pptx_bytes($0.baseAddress, UInt($0.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "openFromPptxBytes") }
        return Document(h)
    }
    /// Open an XLSX document from in-memory bytes (converted to a PDF Document).
    public static func openFromXlsxBytes(_ bytes: [UInt8]) throws -> Document {
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer {
            pdf_document_open_from_xlsx_bytes($0.baseAddress, UInt($0.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "openFromXlsxBytes") }
        return Document(h)
    }

    /// Export this document to DOCX bytes.
    public func toDocx() throws -> [UInt8] {
        var len = 0, code: Int32 = 0
        let p = pdf_document_to_docx(try ptr(), &len, &code)
        return try takeBytes(p, len, code, "toDocx")
    }
    /// Export this document to PPTX bytes.
    public func toPptx() throws -> [UInt8] {
        var len = 0, code: Int32 = 0
        let p = pdf_document_to_pptx(try ptr(), &len, &code)
        return try takeBytes(p, len, code, "toPptx")
    }
    /// Export this document to XLSX bytes.
    public func toXlsx() throws -> [UInt8] {
        var len = 0, code: Int32 = 0
        let p = pdf_document_to_xlsx(try ptr(), &len, &code)
        return try takeBytes(p, len, code, "toXlsx")
    }

    // ── Final phase: in-rect extraction ──────────────────────────────────────

    /// Extract plain text inside a (x, y, w, h) rectangle on a (0-based) page.
    public func extractTextInRect(_ pageIndex: Int, x: Float, y: Float, w: Float, h: Float) throws
        -> String
    {
        var code: Int32 = 0
        return try takeString(
            pdf_document_extract_text_in_rect(try ptr(), Int32(pageIndex), x, y, w, h, &code),
            code, "extractTextInRect"
        )
    }

    /// Extract words inside a (x, y, w, h) rectangle on a (0-based) page.
    public func extractWordsInRect(_ pageIndex: Int, x: Float, y: Float, w: Float, h: Float) throws
        -> [Word]
    {
        var code: Int32 = 0
        guard
            let list = pdf_document_extract_words_in_rect(
                try ptr(), Int32(pageIndex), x, y, w, h, &code)
        else {
            throw PdfOxideError(code: code, op: "extractWordsInRect")
        }
        defer { pdf_oxide_word_list_free(list) }
        return try wordsOf(list, "extractWordsInRect")
    }

    /// Extract text lines inside a (x, y, w, h) rectangle on a (0-based) page.
    public func extractLinesInRect(_ pageIndex: Int, x: Float, y: Float, w: Float, h: Float) throws
        -> [TextLine]
    {
        var code: Int32 = 0
        guard
            let list = pdf_document_extract_lines_in_rect(
                try ptr(), Int32(pageIndex), x, y, w, h, &code)
        else {
            throw PdfOxideError(code: code, op: "extractLinesInRect")
        }
        defer { pdf_oxide_line_list_free(list) }
        return try linesOf(list, "extractLinesInRect")
    }

    /// Extract tables inside a (x, y, w, h) rectangle on a (0-based) page.
    public func extractTablesInRect(_ pageIndex: Int, x: Float, y: Float, w: Float, h: Float) throws
        -> [Table]
    {
        var code: Int32 = 0
        guard
            let list = pdf_document_extract_tables_in_rect(
                try ptr(), Int32(pageIndex), x, y, w, h, &code)
        else {
            throw PdfOxideError(code: code, op: "extractTablesInRect")
        }
        defer { pdf_oxide_table_list_free(list) }
        return try tablesOf(list, "extractTablesInRect")
    }

    /// Extract images inside a (x, y, w, h) rectangle on a (0-based) page.
    public func extractImagesInRect(_ pageIndex: Int, x: Float, y: Float, w: Float, h: Float) throws
        -> [Image]
    {
        var code: Int32 = 0
        guard
            let list = pdf_document_extract_images_in_rect(
                try ptr(), Int32(pageIndex), x, y, w, h, &code)
        else {
            throw PdfOxideError(code: code, op: "extractImagesInRect")
        }
        defer { pdf_oxide_image_list_free(list) }
        let n = Int(pdf_oxide_image_count(list))
        var result: [Image] = []
        result.reserveCapacity(n)
        for i in 0..<n {
            let idx = Int32(i)
            let width = Int(pdf_oxide_image_get_width(list, idx, &code))
            let height = Int(pdf_oxide_image_get_height(list, idx, &code))
            let bpc = Int(pdf_oxide_image_get_bits_per_component(list, idx, &code))
            let format = try takeString(
                pdf_oxide_image_get_format(list, idx, &code), code, "extractImagesInRect.format")
            let colorspace = try takeString(
                pdf_oxide_image_get_colorspace(list, idx, &code), code,
                "extractImagesInRect.colorspace")
            // The bytes are borrowed from the list and copied once, into `data`;
            // an image of 2 GiB or more is refused, as every binding refuses it.
            var dataLen: UInt = 0
            code = 0
            let p = pdf_oxide_image_get_data_borrowed(list, idx, &dataLen, &code)
            if code != 0 {
                throw PdfOxideError(code: code, op: "extractImagesInRect.data")
            }
            if dataLen > UInt(Int32.max) {
                throw PdfOxideError(code: 1, op: "extractImagesInRect.data")
            }
            let data: [UInt8] =
                p.map { Array(UnsafeBufferPointer(start: $0, count: Int(dataLen))) } ?? []
            let placement = try imagePlacement(list, idx, "extractImagesInRect")
            result.append(
                Image(
                    width: width, height: height, bitsPerComponent: bpc,
                    format: format, colorspace: colorspace, data: data,
                    bbox: placement.bbox, rotation: placement.rotation, matrix: placement.matrix
                ))
        }
        return result
    }

    // ── Final phase: auto extraction & classification ────────────────────────

    /// Auto-detect the best extraction path and return text for a (0-based) page.
    public func extractTextAuto(_ pageIndex: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_extract_text_auto(try ptr(), Int32(pageIndex), &code), code,
            "extractTextAuto")
    }
    /// Extract text for every page concatenated.
    public func extractAllText() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_extract_all_text(try ptr(), &code), code, "extractAllText")
    }
    /// Auto-extract a single (0-based) page with an options-JSON string.
    public func extractPageAuto(_ pageIndex: Int, optionsJson: String = "{}") throws -> String {
        try checkNoNUL(optionsJson)
        var code: Int32 = 0
        return try takeString(
            pdf_document_extract_page_auto(try ptr(), Int32(pageIndex), optionsJson, &code),
            code, "extractPageAuto"
        )
    }
    /// Classify a single (0-based) page; returns a JSON classification.
    public func classifyPage(_ pageIndex: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_classify_page(try ptr(), Int32(pageIndex), &code), code, "classifyPage")
    }
    /// Classify the whole document; returns a JSON classification.
    public func classifyDocument() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_classify_document(try ptr(), &code), code, "classifyDocument")
    }
    /// The document's structured diagnostics as the raw C ABI JSON array ("[]"
    /// when there are none). Prefer ``structuredWarnings()``, which returns
    /// records; this is for callers forwarding the wire format verbatim.
    public func structuredWarningsJson() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_structured_warnings(try ptr(), &code), code, "structuredWarnings")
    }
    /// As ``structuredWarningsJson()``, but drains: the returned entries are
    /// removed.
    public func takeStructuredWarningsJson() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_document_take_structured_warnings(try ptr(), &code), code,
            "takeStructuredWarningsJson")
    }

    /// The document's structured diagnostics as ``PdfWarning`` records.
    /// Non-destructive: a later call returns the same entries plus any raised
    /// since.
    ///
    /// Each `category` is an open `String`, never an `enum`: the underlying set
    /// gains variants in minor releases, and an unrecognised token is returned
    /// verbatim rather than failing to decode.
    public func structuredWarnings() throws -> [PdfWarning] {
        try PdfWarning.parseList(try structuredWarningsJson())
    }

    /// As ``structuredWarnings()``, but drains: the returned entries are
    /// removed, so a batch pipeline can read per document without the sink
    /// growing across the run.
    public func takeStructuredWarnings() throws -> [PdfWarning] {
        try PdfWarning.parseList(try takeStructuredWarningsJson())
    }

    // ── Final phase: header / footer / artifact removal ──────────────────────

    /// Erase the detected header on a (0-based) page. Returns the status code.
    @discardableResult public func eraseHeader(_ pageIndex: Int) throws -> Int32 {
        var code: Int32 = 0
        let r = pdf_document_erase_header(try ptr(), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "eraseHeader") }
        return r
    }
    /// Erase the detected footer on a (0-based) page. Returns the status code.
    @discardableResult public func eraseFooter(_ pageIndex: Int) throws -> Int32 {
        var code: Int32 = 0
        let r = pdf_document_erase_footer(try ptr(), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "eraseFooter") }
        return r
    }
    /// Erase detected artifacts on a (0-based) page. Returns the status code.
    @discardableResult public func eraseArtifacts(_ pageIndex: Int) throws -> Int32 {
        var code: Int32 = 0
        let r = pdf_document_erase_artifacts(try ptr(), Int32(pageIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "eraseArtifacts") }
        return r
    }
    /// Remove repeated headers across the document above `threshold`. Returns the count.
    @discardableResult public func removeHeaders(threshold: Float) throws -> Int32 {
        var code: Int32 = 0
        let r = pdf_document_remove_headers(try ptr(), threshold, &code)
        if code != 0 { throw PdfOxideError(code: code, op: "removeHeaders") }
        return r
    }
    /// Remove repeated footers across the document above `threshold`. Returns the count.
    @discardableResult public func removeFooters(threshold: Float) throws -> Int32 {
        var code: Int32 = 0
        let r = pdf_document_remove_footers(try ptr(), threshold, &code)
        if code != 0 { throw PdfOxideError(code: code, op: "removeFooters") }
        return r
    }
    /// Remove repeated artifacts across the document above `threshold`. Returns the count.
    @discardableResult public func removeArtifacts(threshold: Float) throws -> Int32 {
        var code: Int32 = 0
        let r = pdf_document_remove_artifacts(try ptr(), threshold, &code)
        if code != 0 { throw PdfOxideError(code: code, op: "removeArtifacts") }
        return r
    }

    // ── Final phase: forms ───────────────────────────────────────────────────

    /// Read the document's AcroForm fields (empty list if none).
    public func formFields() throws -> [FormField] {
        var code: Int32 = 0
        guard let list = pdf_document_get_form_fields(try ptr(), &code) else {
            throw PdfOxideError(code: code, op: "formFields")
        }
        defer { pdf_oxide_form_field_list_free(list) }
        let n = Int(pdf_oxide_form_field_count(list))
        var result: [FormField] = []
        result.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) {
            let idx = Int32(i)
            let name = try takeString(
                pdf_oxide_form_field_get_name(list, idx, &code), code, "formFields.name")
            let value = try takeString(
                pdf_oxide_form_field_get_value(list, idx, &code), code, "formFields.value")
            let type = try takeString(
                pdf_oxide_form_field_get_type(list, idx, &code), code, "formFields.type")
            let readonly = pdf_oxide_form_field_is_readonly(list, idx, &code)
            let required = pdf_oxide_form_field_is_required(list, idx, &code)
            result.append(
                FormField(
                    name: name, value: value, type: type, readonly: readonly, required: required))
        }
        return result
    }

    /// Export the document's form data to bytes in `formatType` (e.g. 0=FDF, 1=XFDF).
    public func exportFormData(formatType: Int32) throws -> [UInt8] {
        var len = 0, code: Int32 = 0
        let p = pdf_document_export_form_data_to_bytes(try ptr(), formatType, &len, &code)
        return try takeBytes(p, len, code, "exportFormData")
    }

    // ── Final phase: structure & metadata ────────────────────────────────────

    /// The document outline (bookmarks) as a JSON string.
    public func outline() throws -> String {
        var code: Int32 = 0
        return try takeString(pdf_document_get_outline(try ptr(), &code), code, "outline")
    }
    /// The document's page labels as a JSON string.
    public func pageLabels() throws -> String {
        var code: Int32 = 0
        return try takeString(pdf_document_get_page_labels(try ptr(), &code), code, "pageLabels")
    }
    /// The document's XMP metadata as an XML string.
    public func xmpMetadata() throws -> String {
        var code: Int32 = 0
        return try takeString(pdf_document_get_xmp_metadata(try ptr(), &code), code, "xmpMetadata")
    }
    /// The document information dictionary (`/Info`).
    public func documentInfo() throws -> DocumentInfo {
        var code: Int32 = 0
        let json = try takeString(
            pdf_document_get_info_json(try ptr(), &code), code, "documentInfo")
        return try JSONDecoder().decode(DocumentInfo.self, from: Data(json.utf8))
    }
    /// The catalog's viewer settings (ISO 32000-1 §7.7.2 Table 28, §12.2
    /// Table 150) in the C ABI's JSON shape: `page_mode`, `page_layout`,
    /// `preferences` (`hide_toolbar`, `fit_window`, `right_to_left`, ...),
    /// `uri_base`, `needs_rendering`, `requirements`, `permissions`, `legal`
    /// and `collection`. An entry the document leaves out reads as its default.
    public func viewerSettings() throws -> [String: Any] {
        var code: Int32 = 0
        let json = try takeString(
            pdf_document_get_viewer_settings(try ptr(), &code), code, "viewerSettings")
        guard let object = try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        else { throw PdfOxideError(code: 5, op: "viewerSettings") }
        return object
    }
    /// What the document does when opened (the catalog's `/OpenAction`), or
    /// `nil` when it has none: `kind` is `destination` (with a `destination`
    /// whose `type` is `explicit`, with a 0-based `page`, `fit` and `params`,
    /// or `named`, with a `name`) or `action` (with an `action` whose `type`
    /// is the PDF action name, e.g. `URI`).
    public func openAction() throws -> [String: Any]? {
        var code: Int32 = 0
        let json = try takeString(
            pdf_document_get_open_action(try ptr(), &code), code, "openAction")
        if json == "null" { return nil }
        guard let object = try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
        else { throw PdfOxideError(code: 5, op: "openAction") }
        return object
    }
    /// The original source bytes backing this document.
    public func sourceBytes() throws -> [UInt8] {
        var len = 0, code: Int32 = 0
        let p = pdf_document_get_source_bytes(try ptr(), &len, &code)
        return try takeBytes(p, len, code, "sourceBytes")
    }
    /// Whether the document carries an XFA form.
    public func hasXfa() throws -> Bool { pdf_document_has_xfa(try ptr()) }

    /// Plan a split-by-bookmarks operation; returns a JSON plan.
    public func planSplitByBookmarks(optionsJson: String = "{}") throws -> String {
        try checkNoNUL(optionsJson)
        var code: Int32 = 0
        return try takeString(
            pdf_document_plan_split_by_bookmarks(try ptr(), optionsJson, &code),
            code, "planSplitByBookmarks"
        )
    }

    // ── Final phase: signatures ──────────────────────────────────────────────

    /// Sign this document in place with `certificate`. Returns the status code.
    @discardableResult
    public func sign(_ certificate: Certificate, reason: String, location: String) throws -> Int32 {
        try checkNoNUL(reason, location)
        var code: Int32 = 0
        let r = pdf_document_sign(
            UnsafeMutableRawPointer(try ptr()), try certificate.rawPtr(), reason, location, &code
        )
        if code != 0 { throw PdfOxideError(code: code, op: "sign") }
        return r
    }

    /// The number of signatures present in the document.
    public func signatureCount() throws -> Int {
        var code: Int32 = 0
        let n = pdf_document_get_signature_count(UnsafeRawPointer(try ptr()), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "signatureCount") }
        return Int(n)
    }

    /// The signature at `index`, or `nil` when none is present at that slot.
    public func signature(_ index: Int) throws -> SignatureInfo? {
        var code: Int32 = 0
        guard let s = pdf_document_get_signature(UnsafeRawPointer(try ptr()), Int32(index), &code)
        else {
            if code != 0 { throw PdfOxideError(code: code, op: "signature") }
            return nil
        }
        return SignatureInfo(OpaquePointer(s))
    }

    /// Verify every signature; returns 1=all valid, 2=all valid but a file updated after
    /// signing, 0=invalid, -1=no signature to verify. Throws when a verdict cannot be
    /// reached (a signature this reader cannot check, or a build without signatures).
    public func verifyAllSignatures() throws -> Int32 {
        var code: Int32 = 0
        let verdict = pdf_document_verify_all_signatures(UnsafeRawPointer(try ptr()), &code)
        return try checked(verdict, code, "verifyAllSignatures")
    }

    /// Whether the document carries a document-level timestamp (1=yes).
    public func hasTimestamp() throws -> Bool {
        var code: Int32 = 0
        let r = pdf_document_has_timestamp(UnsafeRawPointer(try ptr()), &code)
        return try checked(r, code, "hasTimestamp") == 1
    }

    // ── Final phase: PDF/A conversion ────────────────────────────────────────

    /// Convert this document to PDF/A at `level` in place. Returns true on success.
    @discardableResult public func convertToPdfA(_ level: Int32) throws -> Bool {
        var code: Int32 = 0
        let ok = pdf_convert_to_pdf_a(try ptr(), level, &code)
        if code != 0 { throw PdfOxideError(code: code, op: "convertToPdfA") }
        return ok
    }

    // ── Final phase: JSON serialisers over per-page element lists ─────────────

    /// Serialise a (0-based) page's annotations to JSON.
    public func annotationsToJson(_ pageIndex: Int) throws -> String {
        var code: Int32 = 0
        guard let list = pdf_document_get_page_annotations(try ptr(), Int32(pageIndex), &code)
        else {
            throw PdfOxideError(code: code, op: "annotationsToJson")
        }
        defer { pdf_oxide_annotation_list_free(list) }
        return try takeString(pdf_oxide_annotations_to_json(list, &code), code, "annotationsToJson")
    }

    /// Serialise a (0-based) page's embedded fonts to JSON.
    public func fontsToJson(_ pageIndex: Int) throws -> String {
        var code: Int32 = 0
        guard let list = pdf_document_get_embedded_fonts(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "fontsToJson")
        }
        defer { pdf_oxide_font_list_free(list) }
        return try takeString(pdf_oxide_fonts_to_json(list, &code), code, "fontsToJson")
    }

    /// The font size of the font at `fontIndex` on a (0-based) page.
    public func fontSize(_ pageIndex: Int, fontIndex: Int) throws -> Float {
        var code: Int32 = 0
        guard let list = pdf_document_get_embedded_fonts(try ptr(), Int32(pageIndex), &code) else {
            throw PdfOxideError(code: code, op: "fontSize")
        }
        defer { pdf_oxide_font_list_free(list) }
        let sz = pdf_oxide_font_get_size(list, Int32(fontIndex), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "fontSize") }
        return sz
    }

    /// Serialise a page's search results for `term` to JSON.
    public func searchResultsToJson(_ pageIndex: Int, _ term: String, caseSensitive: Bool) throws
        -> String
    {
        try checkNoNUL(term)
        var code: Int32 = 0
        guard
            let list = pdf_document_search_page(
                try ptr(), Int32(pageIndex), term, caseSensitive, &code)
        else {
            throw PdfOxideError(code: code, op: "searchResultsToJson")
        }
        defer { pdf_oxide_search_result_free(list) }
        return try takeString(
            pdf_oxide_search_results_to_json(list, &code), code, "searchResultsToJson")
    }

    // ── Final phase: annotation extras (per-page annotation list) ────────────

    /// Read extended attributes for the annotation at `index` on a (0-based) page.
    public func annotationExtras(_ pageIndex: Int, index: Int) throws -> AnnotationExtras {
        var code: Int32 = 0
        guard let list = pdf_document_get_page_annotations(try ptr(), Int32(pageIndex), &code)
        else {
            throw PdfOxideError(code: code, op: "annotationExtras")
        }
        defer { pdf_oxide_annotation_list_free(list) }
        let idx = Int32(index)
        let color = pdf_oxide_annotation_get_color(list, idx, &code)
        let creationDate = pdf_oxide_annotation_get_creation_date(list, idx, &code)
        let modificationDate = pdf_oxide_annotation_get_modification_date(list, idx, &code)
        let hidden = pdf_oxide_annotation_is_hidden(list, idx, &code)
        let markedDeleted = pdf_oxide_annotation_is_marked_deleted(list, idx, &code)
        let printable = pdf_oxide_annotation_is_printable(list, idx, &code)
        let readOnly = pdf_oxide_annotation_is_read_only(list, idx, &code)
        code = 0
        let uri = try takeOptionalString(
            pdf_oxide_link_annotation_get_uri(list, idx, &code), code, "uri")
        code = 0
        let iconName = try takeOptionalString(
            pdf_oxide_text_annotation_get_icon_name(list, idx, &code), code, "icon")
        // Highlight quad points.
        var quads: [QuadPoint] = []
        let qn = pdf_oxide_highlight_annotation_get_quad_points_count(list, idx, &code)
        if qn > 0 {
            for q in 0..<qn {
                var x1: Float = 0, y1: Float = 0, x2: Float = 0, y2: Float = 0
                var x3: Float = 0, y3: Float = 0, x4: Float = 0, y4: Float = 0
                pdf_oxide_highlight_annotation_get_quad_point(
                    list, idx, q, &x1, &y1, &x2, &y2, &x3, &y3, &x4, &y4, &code
                )
                quads.append(
                    QuadPoint(
                        x1: Double(x1), y1: Double(y1), x2: Double(x2), y2: Double(y2),
                        x3: Double(x3), y3: Double(y3), x4: Double(x4), y4: Double(y4)
                    ))
            }
        }
        return AnnotationExtras(
            color: color, creationDate: creationDate, modificationDate: modificationDate,
            hidden: hidden, markedDeleted: markedDeleted, printable: printable, readOnly: readOnly,
            uri: uri, iconName: iconName, quadPoints: quads
        )
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_document_free(h); handle = nil }
    }
}

/// Extended attributes for a single page annotation (final-phase accessors).
public struct AnnotationExtras {
    public let color: UInt32
    public let creationDate: Int64
    public let modificationDate: Int64
    public let hidden: Bool
    public let markedDeleted: Bool
    public let printable: Bool
    public let readOnly: Bool
    /// A link's URI; nil when the annotation has none.
    public let uri: String?
    /// A note's icon name; nil when the annotation has none.
    public let iconName: String?
    public let quadPoints: [QuadPoint]
}

/// A single page of a Document. Keeps the owning Document alive via a strong
/// reference; each accessor delegates to the corresponding per-page Document method.
public final class Page {
    private let document: Document
    public let index: Int

    fileprivate init(document: Document, index: Int) {
        self.document = document
        self.index = index
    }

    public func text() throws -> String { try document.extractText(index) }
    public func markdown() throws -> String { try document.toMarkdown(index) }
    public func html() throws -> String { try document.toHtml(index) }
    public func plainText() throws -> String { try document.toPlainText(index) }
}

/// A PDF produced by a builder.
public final class Pdf {
    private var handle: OpaquePointer?

    private init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "Pdf is closed") }
        return h
    }

    public static func fromMarkdown(_ md: String) throws -> Pdf {
        try checkNoNUL(md)
        var code: Int32 = 0
        guard let h = pdf_from_markdown(md, &code) else {
            throw PdfOxideError(code: code, op: "fromMarkdown")
        }
        return Pdf(h)
    }
    public static func fromHtml(_ html: String) throws -> Pdf {
        try checkNoNUL(html)
        var code: Int32 = 0
        guard let h = pdf_from_html(html, &code) else {
            throw PdfOxideError(code: code, op: "fromHtml")
        }
        return Pdf(h)
    }
    public static func fromText(_ text: String) throws -> Pdf {
        try checkNoNUL(text)
        var code: Int32 = 0
        guard let h = pdf_from_text(text, &code) else {
            throw PdfOxideError(code: code, op: "fromText")
        }
        return Pdf(h)
    }

    // ── Phase-7 image / HTML+CSS constructors ────────────────────────────────

    /// Build a single-page PDF wrapping the image at `path`.
    public static func fromImage(_ path: String) throws -> Pdf {
        try checkNoNUL(path)
        var code: Int32 = 0
        guard let h = pdf_from_image(path, &code) else {
            throw PdfOxideError(code: code, op: "fromImage")
        }
        return Pdf(h)
    }

    /// Build a single-page PDF wrapping the in-memory image `bytes`.
    public static func fromImageBytes(_ bytes: [UInt8]) throws -> Pdf {
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer { buf in
            pdf_from_image_bytes(buf.baseAddress, Int32(buf.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "fromImageBytes") }
        return Pdf(h)
    }

    /// Build a PDF from HTML + CSS with a single optional embedded font.
    public static func fromHtmlCss(html: String, css: String, fontBytes: [UInt8] = []) throws -> Pdf
    {
        try checkNoNUL(html, css)
        var code: Int32 = 0
        let h = fontBytes.withUnsafeBufferPointer { buf in
            pdf_from_html_css(
                html, css, fontBytes.isEmpty ? nil : buf.baseAddress, UInt(buf.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "fromHtmlCss") }
        return Pdf(h)
    }

    /// Build a PDF from HTML + CSS with a multi-font cascade. `families` and
    /// `fonts` are parallel arrays.
    public static func fromHtmlCssWithFonts(
        html: String, css: String, families: [String], fonts: [[UInt8]]
    ) throws -> Pdf {
        try checkNoNUL(html, css)
        try checkNoNUL(families)
        var code: Int32 = 0
        let h = withCStringArray(families) { famPtr -> OpaquePointer? in
            withByteArrayArray(fonts) { fontPtrs, fontLens in
                pdf_from_html_css_with_fonts(
                    html, css, famPtr, fontPtrs, fontLens, UInt(families.count), &code)
            }
        }
        guard let h else { throw PdfOxideError(code: code, op: "fromHtmlCssWithFonts") }
        return Pdf(h)
    }

    public func save(_ path: String) throws {
        try checkNoNUL(path)
        var code: Int32 = 0
        if pdf_save(try ptr(), path, &code) != 0 { throw PdfOxideError(code: code, op: "save") }
    }

    public func toBytes() throws -> [UInt8] {
        var len: Int32 = 0, code: Int32 = 0
        guard let p = pdf_save_to_bytes(try ptr(), &len, &code) else {
            throw PdfOxideError(code: code, op: "toBytes")
        }
        // Raw byte buffers free via free_bytes, not free_string.
        defer { free_bytes(p) }
        let n = len < 0 ? 0 : Int(len)
        return Array(UnsafeBufferPointer(start: p, count: n))
    }

    /// The page count of this generated PDF (alias of `pdf_get_page_count`).
    public func pageCount() throws -> Int {
        var code: Int32 = 0
        let n = pdf_get_page_count(try ptr(), &code)
        if n < 0 { throw PdfOxideError(code: code, op: "pageCount") }
        return Int(n)
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_free(h); handle = nil }
    }
}

/// An opened PDF for in-place editing (rotate / crop / redact / flatten / merge / save).
///
/// Wraps every `document_editor_*` C function. Status-returning functions throw
/// `PdfOxideError` on a non-zero status or a set error code; the `is_*` query
/// functions are surfaced as `Bool` (1 == true).
public final class DocumentEditor {
    private var handle: OpaquePointer?

    private init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { document_editor_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "DocumentEditor is closed") }
        return h
    }

    // ── open / lifecycle ─────────────────────────────────────────────────────

    /// Open a PDF for editing from a filesystem path.
    public static func openEditor(_ path: String) throws -> DocumentEditor {
        try checkNoNUL(path)
        var code: Int32 = 0
        guard let h = document_editor_open(path, &code) else {
            throw PdfOxideError(code: code, op: "openEditor")
        }
        return DocumentEditor(h)
    }

    /// Alias for `openEditor(_:)`.
    public static func open(_ path: String) throws -> DocumentEditor { try openEditor(path) }

    /// Open a PDF for editing from in-memory bytes.
    public static func openFromBytes(_ bytes: [UInt8]) throws -> DocumentEditor {
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer { buf in
            document_editor_open_from_bytes(buf.baseAddress, UInt(buf.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "openFromBytes") }
        return DocumentEditor(h)
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { document_editor_free(h); handle = nil }
    }

    /// Alias for `close()`.
    public func free() { close() }

    // ── document-level queries ───────────────────────────────────────────────

    public func pageCount() throws -> Int {
        var code: Int32 = 0
        let n = document_editor_get_page_count(try ptr(), &code)
        if n < 0 { throw PdfOxideError(code: code, op: "pageCount") }
        return Int(n)
    }

    public func version() throws -> PdfVersion {
        var major: UInt8 = 0, minor: UInt8 = 0
        document_editor_get_version(try ptr(), &major, &minor)
        return PdfVersion(major: Int(major), minor: Int(minor))
    }

    public func isModified() throws -> Bool { document_editor_is_modified(try ptr()) }

    public func getSourcePath() throws -> String {
        var code: Int32 = 0
        return try takeString(
            document_editor_get_source_path(try ptr(), &code), code, "getSourcePath")
    }

    /// `/Info.Producer`, or nil when the document has none.
    public func getProducer() throws -> String? {
        var code: Int32 = 0
        return try takeOptionalString(
            document_editor_get_producer(try ptr(), &code), code, "getProducer")
    }
    public func setProducer(_ value: String) throws {
        try checkNoNUL(value)
        var code: Int32 = 0
        if document_editor_set_producer(try ptr(), value, &code) != 0 {
            throw PdfOxideError(code: code, op: "setProducer")
        }
    }

    /// `/Info.CreationDate` (raw PDF date string), or nil when the document has none.
    public func getCreationDate() throws -> String? {
        var code: Int32 = 0
        return try takeOptionalString(
            document_editor_get_creation_date(try ptr(), &code), code, "getCreationDate")
    }
    public func setCreationDate(_ date: String) throws {
        try checkNoNUL(date)
        var code: Int32 = 0
        if document_editor_set_creation_date(try ptr(), date, &code) != 0 {
            throw PdfOxideError(code: code, op: "setCreationDate")
        }
    }

    // ── page operations ──────────────────────────────────────────────────────

    public func deletePage(_ page: Int) throws {
        var code: Int32 = 0
        if document_editor_delete_page(try ptr(), Int32(page), &code) != 0 {
            throw PdfOxideError(code: code, op: "deletePage")
        }
    }

    public func movePage(_ from: Int, _ to: Int) throws {
        var code: Int32 = 0
        if document_editor_move_page(try ptr(), Int32(from), Int32(to), &code) != 0 {
            throw PdfOxideError(code: code, op: "movePage")
        }
    }

    public func rotatePageBy(_ page: Int, _ degrees: Int) throws {
        var code: Int32 = 0
        if document_editor_rotate_page_by(try ptr(), UInt(page), Int32(degrees), &code) != 0 {
            throw PdfOxideError(code: code, op: "rotatePageBy")
        }
    }

    public func rotateAllPages(_ degrees: Int) throws {
        var code: Int32 = 0
        if document_editor_rotate_all_pages(try ptr(), Int32(degrees), &code) != 0 {
            throw PdfOxideError(code: code, op: "rotateAllPages")
        }
    }

    public func setPageRotation(_ page: Int, _ degrees: Int) throws {
        var code: Int32 = 0
        if document_editor_set_page_rotation(try ptr(), Int32(page), Int32(degrees), &code) != 0 {
            throw PdfOxideError(code: code, op: "setPageRotation")
        }
    }

    public func getPageRotation(_ page: Int) throws -> Int {
        var code: Int32 = 0
        let r = document_editor_get_page_rotation(try ptr(), Int32(page), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "getPageRotation") }
        return Int(r)
    }

    public func cropMargins(left: Float, right: Float, top: Float, bottom: Float) throws {
        var code: Int32 = 0
        if document_editor_crop_margins(try ptr(), left, right, top, bottom, &code) != 0 {
            throw PdfOxideError(code: code, op: "cropMargins")
        }
    }

    // ── page boxes ───────────────────────────────────────────────────────────

    public func getPageCropBox(_ page: Int) throws -> Bbox {
        var code: Int32 = 0
        var x = 0.0, y = 0.0, w = 0.0, h = 0.0
        if document_editor_get_page_crop_box(try ptr(), UInt(page), &x, &y, &w, &h, &code) != 0 {
            throw PdfOxideError(code: code, op: "getPageCropBox")
        }
        return Bbox(x: x, y: y, width: w, height: h)
    }
    public func setPageCropBox(_ page: Int, x: Double, y: Double, width: Double, height: Double)
        throws
    {
        var code: Int32 = 0
        if document_editor_set_page_crop_box(try ptr(), UInt(page), x, y, width, height, &code) != 0
        {
            throw PdfOxideError(code: code, op: "setPageCropBox")
        }
    }

    public func getPageMediaBox(_ page: Int) throws -> Bbox {
        var code: Int32 = 0
        var x = 0.0, y = 0.0, w = 0.0, h = 0.0
        if document_editor_get_page_media_box(try ptr(), UInt(page), &x, &y, &w, &h, &code) != 0 {
            throw PdfOxideError(code: code, op: "getPageMediaBox")
        }
        return Bbox(x: x, y: y, width: w, height: h)
    }
    public func setPageMediaBox(_ page: Int, x: Double, y: Double, width: Double, height: Double)
        throws
    {
        var code: Int32 = 0
        if document_editor_set_page_media_box(try ptr(), UInt(page), x, y, width, height, &code)
            != 0
        {
            throw PdfOxideError(code: code, op: "setPageMediaBox")
        }
    }

    // ── redaction / erase ────────────────────────────────────────────────────

    public func applyAllRedactions() throws {
        var code: Int32 = 0
        if document_editor_apply_all_redactions(try ptr(), &code) != 0 {
            throw PdfOxideError(code: code, op: "applyAllRedactions")
        }
    }
    public func applyPageRedactions(_ page: Int) throws {
        var code: Int32 = 0
        if document_editor_apply_page_redactions(try ptr(), UInt(page), &code) != 0 {
            throw PdfOxideError(code: code, op: "applyPageRedactions")
        }
    }

    public func eraseRegion(_ page: Int, x: Float, y: Float, width: Float, height: Float) throws {
        var code: Int32 = 0
        if document_editor_erase_region(try ptr(), Int32(page), x, y, width, height, &code) != 0 {
            throw PdfOxideError(code: code, op: "eraseRegion")
        }
    }

    /// Erase multiple regions on a page. Each rectangle is `(x, y, width, height)`.
    public func eraseRegions(_ page: Int, _ rects: [(Double, Double, Double, Double)]) throws {
        let h = try ptr()
        var code: Int32 = 0
        var flat: [Double] = []
        flat.reserveCapacity(rects.count * 4)
        for r in rects { flat.append(r.0); flat.append(r.1); flat.append(r.2); flat.append(r.3) }
        let status = flat.withUnsafeBufferPointer { buf in
            document_editor_erase_regions(h, UInt(page), buf.baseAddress, UInt(rects.count), &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "eraseRegions") }
    }

    public func clearEraseRegions(_ page: Int) throws {
        var code: Int32 = 0
        if document_editor_clear_erase_regions(try ptr(), UInt(page), &code) != 0 {
            throw PdfOxideError(code: code, op: "clearEraseRegions")
        }
    }

    /// 1 == marked, 0 == not. Throws on a -1 error status.
    public func isPageMarkedForRedaction(_ page: Int) throws -> Bool {
        let r = document_editor_is_page_marked_for_redaction(try ptr(), UInt(page))
        if r < 0 { throw PdfOxideError(code: r, op: "isPageMarkedForRedaction") }
        return r == 1
    }
    public func unmarkPageForRedaction(_ page: Int) throws {
        var code: Int32 = 0
        if document_editor_unmark_page_for_redaction(try ptr(), UInt(page), &code) != 0 {
            throw PdfOxideError(code: code, op: "unmarkPageForRedaction")
        }
    }

    // ── Phase-7 redaction (geometric add / apply / scrub) ────────────────────

    /// Queue a redaction rectangle (`x1,y1`–`x2,y2`) with an overlay colour
    /// (`r,g,b`, DeviceRGB 0..1) on a (0-based) page.
    public func redactionAdd(
        _ page: Int, x1: Double, y1: Double, x2: Double, y2: Double, r: Double, g: Double, b: Double
    ) throws {
        var code: Int32 = 0
        if pdf_redaction_add(try ptr(), UInt(page), x1, y1, x2, y2, r, g, b, &code) != 0 {
            throw PdfOxideError(code: code, op: "redactionAdd")
        }
    }

    /// Number of queued redaction regions for a (0-based) page.
    public func redactionCount(_ page: Int) throws -> Int {
        var code: Int32 = 0
        let n = pdf_redaction_count(try ptr(), UInt(page), &code)
        if n < 0 { throw PdfOxideError(code: code, op: "redactionCount") }
        return Int(n)
    }

    /// Destructively apply all queued redactions. Returns the number of glyphs
    /// physically removed. `r,g,b` is the overlay colour (DeviceRGB 0..1).
    @discardableResult
    public func redactionApply(scrubMetadata: Bool, r: Double, g: Double, b: Double) throws -> Int {
        var code: Int32 = 0
        let n = pdf_redaction_apply(try ptr(), scrubMetadata, r, g, b, &code)
        if n < 0 { throw PdfOxideError(code: code, op: "redactionApply") }
        return Int(n)
    }

    /// Strip document metadata / JavaScript / embedded files without geometric
    /// redaction. Returns the number of top-level constructs removed.
    @discardableResult
    public func redactionScrubMetadata() throws -> Int {
        var code: Int32 = 0
        let n = pdf_redaction_scrub_metadata(try ptr(), &code)
        if n < 0 { throw PdfOxideError(code: code, op: "redactionScrubMetadata") }
        return Int(n)
    }

    // ── Phase-7 barcode placement ────────────────────────────────────────────

    /// Draw `barcode` onto a (0-based) page at `(x, y)` sized `width`×`height`
    /// (PDF user-space points).
    public func addBarcodeToPage(
        _ page: Int, _ barcode: BarcodeImage, x: Float, y: Float, width: Float, height: Float
    ) throws {
        let h = try ptr()
        guard let bc = barcode.handle else {
            throw PdfOxideError(code: 0, op: "addBarcodeToPage: barcode is closed")
        }
        var code: Int32 = 0
        if pdf_add_barcode_to_page(h, Int32(page), bc, x, y, width, height, &code) != 0 {
            throw PdfOxideError(code: code, op: "addBarcodeToPage")
        }
    }

    // ── flattening (forms + annotations) ─────────────────────────────────────

    public func flattenForms() throws {
        var code: Int32 = 0
        if document_editor_flatten_forms(try ptr(), &code) != 0 {
            throw PdfOxideError(code: code, op: "flattenForms")
        }
    }
    public func flattenFormsOnPage(_ page: Int) throws {
        var code: Int32 = 0
        if document_editor_flatten_forms_on_page(try ptr(), Int32(page), &code) != 0 {
            throw PdfOxideError(code: code, op: "flattenFormsOnPage")
        }
    }

    public func flattenAnnotations(_ page: Int) throws {
        var code: Int32 = 0
        if document_editor_flatten_annotations(try ptr(), Int32(page), &code) != 0 {
            throw PdfOxideError(code: code, op: "flattenAnnotations")
        }
    }
    public func flattenAllAnnotations() throws {
        var code: Int32 = 0
        if document_editor_flatten_all_annotations(try ptr(), &code) != 0 {
            throw PdfOxideError(code: code, op: "flattenAllAnnotations")
        }
    }

    /// Number of warnings from the last form-flattening save (-1 if handle null).
    public func flattenWarningsCount() throws -> Int {
        Int(document_editor_flatten_warnings_count(try ptr()))
    }
    public func flattenWarning(_ index: Int) throws -> String {
        var code: Int32 = 0
        return try takeString(
            document_editor_flatten_warning(try ptr(), Int32(index), &code), code, "flattenWarning")
    }

    /// 1 == marked for flatten, 0 == not. Throws on a -1 error status.
    public func isPageMarkedForFlatten(_ page: Int) throws -> Bool {
        let r = document_editor_is_page_marked_for_flatten(try ptr(), UInt(page))
        if r < 0 { throw PdfOxideError(code: r, op: "isPageMarkedForFlatten") }
        return r == 1
    }
    public func unmarkPageForFlatten(_ page: Int) throws {
        var code: Int32 = 0
        if document_editor_unmark_page_for_flatten(try ptr(), UInt(page), &code) != 0 {
            throw PdfOxideError(code: code, op: "unmarkPageForFlatten")
        }
    }

    // ── forms / merge / embed / convert ──────────────────────────────────────

    public func setFormFieldValue(_ name: String, _ value: String) throws {
        try checkNoNUL(name, value)
        var code: Int32 = 0
        if document_editor_set_form_field_value(try ptr(), name, value, &code) != 0 {
            throw PdfOxideError(code: code, op: "setFormFieldValue")
        }
    }

    public func mergeFrom(_ sourcePath: String) throws {
        try checkNoNUL(sourcePath)
        var code: Int32 = 0
        if document_editor_merge_from(try ptr(), sourcePath, &code) != 0 {
            throw PdfOxideError(code: code, op: "mergeFrom")
        }
    }
    public func mergeFromBytes(_ bytes: [UInt8]) throws {
        let h = try ptr()
        var code: Int32 = 0
        let status = bytes.withUnsafeBufferPointer { buf in
            document_editor_merge_from_bytes(h, buf.baseAddress, UInt(buf.count), &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "mergeFromBytes") }
    }

    /// Convert to PDF/A in place. level: 0=A1b 1=A1a 2=A2b 3=A2a 4=A2u 5=A3b 6=A3a 7=A3u.
    public func convertToPdfA(_ level: Int) throws {
        var code: Int32 = 0
        if document_editor_convert_to_pdf_a(try ptr(), Int32(level), &code) != 0 {
            throw PdfOxideError(code: code, op: "convertToPdfA")
        }
    }

    public func embedFile(_ name: String, _ data: [UInt8]) throws {
        try checkNoNUL(name)
        let h = try ptr()
        var code: Int32 = 0
        let status = data.withUnsafeBufferPointer { buf in
            document_editor_embed_file(h, name, buf.baseAddress, UInt(buf.count), &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "embedFile") }
    }

    /// Import FDF form data from bytes. Returns the status code.
    @discardableResult public func importFdfBytes(_ data: [UInt8]) throws -> Int32 {
        let h = try ptr()
        var code: Int32 = 0
        let r = data.withUnsafeBufferPointer { buf in
            pdf_editor_import_fdf_bytes(
                UnsafeRawPointer(h), buf.baseAddress, UInt(buf.count), &code)
        }
        if code != 0 { throw PdfOxideError(code: code, op: "importFdfBytes") }
        return r
    }

    /// Import XFDF form data from bytes. Returns the status code.
    @discardableResult public func importXfdfBytes(_ data: [UInt8]) throws -> Int32 {
        let h = try ptr()
        var code: Int32 = 0
        let r = data.withUnsafeBufferPointer { buf in
            pdf_editor_import_xfdf_bytes(
                UnsafeRawPointer(h), buf.baseAddress, UInt(buf.count), &code)
        }
        if code != 0 { throw PdfOxideError(code: code, op: "importXfdfBytes") }
        return r
    }

    /// Extract a subset of (0-based) pages to a new in-memory PDF.
    public func extractPagesToBytes(_ pages: [Int]) throws -> [UInt8] {
        let h = try ptr()
        var code: Int32 = 0
        var len = 0
        let idx = pages.map { Int32($0) }
        let p = idx.withUnsafeBufferPointer { buf in
            document_editor_extract_pages_to_bytes(
                h, buf.baseAddress, UInt(pages.count), &len, &code)
        }
        return try takeBytes(p, len, code, "extractPagesToBytes")
    }

    // ── save ─────────────────────────────────────────────────────────────────

    public func save(_ path: String) throws {
        try checkNoNUL(path)
        var code: Int32 = 0
        if document_editor_save(try ptr(), path, &code) != 0 {
            throw PdfOxideError(code: code, op: "save")
        }
    }

    public func saveToBytes() throws -> [UInt8] {
        var code: Int32 = 0
        var len = 0
        let p = document_editor_save_to_bytes(try ptr(), &len, &code)
        return try takeBytes(p, len, code, "saveToBytes")
    }

    public func saveToBytesWithOptions(compress: Bool, garbageCollect: Bool, linearize: Bool) throws
        -> [UInt8]
    {
        var code: Int32 = 0
        var len = 0
        let p = document_editor_save_to_bytes_with_options(
            try ptr(), compress, garbageCollect, linearize, &len, &code)
        return try takeBytes(p, len, code, "saveToBytesWithOptions")
    }

    public func saveEncrypted(_ path: String, userPassword: String, ownerPassword: String) throws {
        try checkNoNUL(path, userPassword, ownerPassword)
        var code: Int32 = 0
        if document_editor_save_encrypted(try ptr(), path, userPassword, ownerPassword, &code) != 0
        {
            throw PdfOxideError(code: code, op: "saveEncrypted")
        }
    }

    public func saveEncryptedToBytes(userPassword: String, ownerPassword: String) throws -> [UInt8]
    {
        try checkNoNUL(userPassword, ownerPassword)
        var code: Int32 = 0
        var len = 0
        let p = document_editor_save_encrypted_to_bytes(
            try ptr(), userPassword, ownerPassword, &len, &code)
        return try takeBytes(p, len, code, "saveEncryptedToBytes")
    }
}

// ── PDF creation: builder API ────────────────────────────────────────────────

/// A loadable TTF/OTF font, ready to be registered with a `DocumentBuilder`.
///
/// Wraps the `pdf_embedded_font_*` C functions. The native handle is freed in
/// `deinit`/`close()` — BUT a successful `DocumentBuilder.registerEmbeddedFont`
/// **consumes** the handle (the builder takes ownership); this wrapper nulls its
/// handle out at that point so it is not double-freed.
public final class EmbeddedFont {
    fileprivate var handle: OpaquePointer?

    private init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_embedded_font_free(h) } }

    /// Load a TTF/OTF font from a filesystem path.
    public static func fromFile(_ path: String) throws -> EmbeddedFont {
        try checkNoNUL(path)
        var code: Int32 = 0
        guard let h = pdf_embedded_font_from_file(path, &code) else {
            throw PdfOxideError(code: code, op: "EmbeddedFont.fromFile")
        }
        return EmbeddedFont(h)
    }

    /// Load a font from a byte buffer. `name` may be nil to use the font's own
    /// PostScript name.
    public static func fromBytes(_ bytes: [UInt8], name: String? = nil) throws -> EmbeddedFont {
        try checkNoNUL(name)
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer { buf in
            pdf_embedded_font_from_bytes(buf.baseAddress, UInt(buf.count), name, &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "EmbeddedFont.fromBytes") }
        return EmbeddedFont(h)
    }

    // The builder takes ownership on a successful register; this releases the
    // wrapper's claim so deinit/close won't double-free.
    fileprivate func release() -> OpaquePointer? {
        let h = handle
        handle = nil
        return h
    }

    /// Free the native handle now (idempotent). No-op once consumed by a builder.
    public func close() {
        if let h = handle { pdf_embedded_font_free(h); handle = nil }
    }
}

/// A page being built inside a `DocumentBuilder`.
///
/// Wraps every `pdf_page_builder_*` C function as a fluent op (each returns
/// `self`, throwing on a non-success status). Obtain one from
/// `DocumentBuilder.page(_:_:)` / `.a4Page()` / `.letterPage()`. Commit it with
/// `done()` (consumes the native handle) or discard it with `close()`. The
/// native handle is also freed in `deinit` if neither was called.
public final class PageBuilder {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_page_builder_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "PageBuilder is closed") }
        return h
    }

    // Run a status-returning op and return self for chaining.
    @discardableResult
    private func op(_ name: String, _ body: (OpaquePointer, inout Int32) -> Int32) throws
        -> PageBuilder
    {
        let h = try ptr()
        var code: Int32 = 0
        if body(h, &code) != 0 { throw PdfOxideError(code: code, op: name) }
        return self
    }

    // ── text / layout ─────────────────────────────────────────────────────────

    @discardableResult public func font(_ name: String, _ size: Float) throws -> PageBuilder {
        try checkNoNUL(name)
        return try op("font") { pdf_page_builder_font($0, name, size, &$1) }
    }
    @discardableResult public func at(_ x: Float, _ y: Float) throws -> PageBuilder {
        try op("at") { pdf_page_builder_at($0, x, y, &$1) }
    }
    @discardableResult public func text(_ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("text") { pdf_page_builder_text($0, text, &$1) }
    }
    @discardableResult public func heading(_ level: Int, _ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("heading") { pdf_page_builder_heading($0, UInt8(level), text, &$1) }
    }
    @discardableResult public func paragraph(_ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("paragraph") { pdf_page_builder_paragraph($0, text, &$1) }
    }
    @discardableResult public func space(_ points: Float) throws -> PageBuilder {
        try op("space") { pdf_page_builder_space($0, points, &$1) }
    }
    @discardableResult public func horizontalRule() throws -> PageBuilder {
        try op("horizontalRule") { pdf_page_builder_horizontal_rule($0, &$1) }
    }
    @discardableResult public func columns(_ columnCount: UInt32, _ gapPt: Float, _ text: String)
        throws -> PageBuilder
    {
        try checkNoNUL(text)
        return try op("columns") { pdf_page_builder_columns($0, columnCount, gapPt, text, &$1) }
    }
    @discardableResult public func footnote(_ refMark: String, _ noteText: String) throws
        -> PageBuilder
    {
        try checkNoNUL(refMark, noteText)
        return try op("footnote") { pdf_page_builder_footnote($0, refMark, noteText, &$1) }
    }

    // ── inline runs ─────────────────────────────────────────────────────────────

    @discardableResult public func inline(_ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("inline") { pdf_page_builder_inline($0, text, &$1) }
    }
    @discardableResult public func inlineBold(_ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("inlineBold") { pdf_page_builder_inline_bold($0, text, &$1) }
    }
    @discardableResult public func inlineItalic(_ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("inlineItalic") { pdf_page_builder_inline_italic($0, text, &$1) }
    }
    @discardableResult public func inlineColor(_ r: Float, _ g: Float, _ b: Float, _ text: String)
        throws -> PageBuilder
    {
        try checkNoNUL(text)
        return try op("inlineColor") { pdf_page_builder_inline_color($0, r, g, b, text, &$1) }
    }
    @discardableResult public func newline() throws -> PageBuilder {
        try op("newline") { pdf_page_builder_newline($0, &$1) }
    }

    // ── links ─────────────────────────────────────────────────────────────────

    @discardableResult public func linkUrl(_ url: String) throws -> PageBuilder {
        try checkNoNUL(url)
        return try op("linkUrl") { pdf_page_builder_link_url($0, url, &$1) }
    }
    @discardableResult public func linkPage(_ page: Int) throws -> PageBuilder {
        try op("linkPage") { pdf_page_builder_link_page($0, UInt(page), &$1) }
    }
    @discardableResult public func linkNamed(_ destination: String) throws -> PageBuilder {
        try checkNoNUL(destination)
        return try op("linkNamed") { pdf_page_builder_link_named($0, destination, &$1) }
    }
    @discardableResult public func linkJavascript(_ script: String) throws -> PageBuilder {
        try checkNoNUL(script)
        return try op("linkJavascript") { pdf_page_builder_link_javascript($0, script, &$1) }
    }

    // ── page / field actions ─────────────────────────────────────────────────────

    @discardableResult public func onOpen(_ script: String) throws -> PageBuilder {
        try checkNoNUL(script)
        return try op("onOpen") { pdf_page_builder_on_open($0, script, &$1) }
    }
    @discardableResult public func onClose(_ script: String) throws -> PageBuilder {
        try checkNoNUL(script)
        return try op("onClose") { pdf_page_builder_on_close($0, script, &$1) }
    }
    @discardableResult public func fieldKeystroke(_ script: String) throws -> PageBuilder {
        try checkNoNUL(script)
        return try op("fieldKeystroke") { pdf_page_builder_field_keystroke($0, script, &$1) }
    }
    @discardableResult public func fieldFormat(_ script: String) throws -> PageBuilder {
        try checkNoNUL(script)
        return try op("fieldFormat") { pdf_page_builder_field_format($0, script, &$1) }
    }
    @discardableResult public func fieldValidate(_ script: String) throws -> PageBuilder {
        try checkNoNUL(script)
        return try op("fieldValidate") { pdf_page_builder_field_validate($0, script, &$1) }
    }
    @discardableResult public func fieldCalculate(_ script: String) throws -> PageBuilder {
        try checkNoNUL(script)
        return try op("fieldCalculate") { pdf_page_builder_field_calculate($0, script, &$1) }
    }

    // ── text-markup annotations ──────────────────────────────────────────────────

    @discardableResult public func highlight(_ r: Float, _ g: Float, _ b: Float) throws
        -> PageBuilder
    {
        try op("highlight") { pdf_page_builder_highlight($0, r, g, b, &$1) }
    }
    @discardableResult public func underline(_ r: Float, _ g: Float, _ b: Float) throws
        -> PageBuilder
    {
        try op("underline") { pdf_page_builder_underline($0, r, g, b, &$1) }
    }
    @discardableResult public func strikeout(_ r: Float, _ g: Float, _ b: Float) throws
        -> PageBuilder
    {
        try op("strikeout") { pdf_page_builder_strikeout($0, r, g, b, &$1) }
    }
    @discardableResult public func squiggly(_ r: Float, _ g: Float, _ b: Float) throws
        -> PageBuilder
    {
        try op("squiggly") { pdf_page_builder_squiggly($0, r, g, b, &$1) }
    }

    // ── notes / stamps / watermarks ──────────────────────────────────────────────

    @discardableResult public func stickyNote(_ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("stickyNote") { pdf_page_builder_sticky_note($0, text, &$1) }
    }
    @discardableResult public func stickyNoteAt(_ x: Float, _ y: Float, _ text: String) throws
        -> PageBuilder
    {
        try checkNoNUL(text)
        return try op("stickyNoteAt") { pdf_page_builder_sticky_note_at($0, x, y, text, &$1) }
    }
    @discardableResult public func watermark(_ text: String) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("watermark") { pdf_page_builder_watermark($0, text, &$1) }
    }
    @discardableResult public func watermarkConfidential() throws -> PageBuilder {
        try op("watermarkConfidential") { pdf_page_builder_watermark_confidential($0, &$1) }
    }
    @discardableResult public func watermarkDraft() throws -> PageBuilder {
        try op("watermarkDraft") { pdf_page_builder_watermark_draft($0, &$1) }
    }
    @discardableResult public func stamp(_ typeName: String) throws -> PageBuilder {
        try checkNoNUL(typeName)
        return try op("stamp") { pdf_page_builder_stamp($0, typeName, &$1) }
    }
    @discardableResult public func freetext(
        _ x: Float, _ y: Float, _ w: Float, _ h: Float, _ text: String
    ) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("freetext") { pdf_page_builder_freetext($0, x, y, w, h, text, &$1) }
    }

    // ── form fields ──────────────────────────────────────────────────────────────

    @discardableResult public func textField(
        _ name: String, _ x: Float, _ y: Float, _ w: Float, _ h: Float, defaultValue: String? = nil
    ) throws -> PageBuilder {
        try checkNoNUL(name, defaultValue)
        return try op("textField") {
            pdf_page_builder_text_field($0, name, x, y, w, h, defaultValue, &$1)
        }
    }
    @discardableResult public func checkbox(
        _ name: String, _ x: Float, _ y: Float, _ w: Float, _ h: Float, checked: Bool
    ) throws -> PageBuilder {
        try checkNoNUL(name)
        return try op("checkbox") {
            pdf_page_builder_checkbox($0, name, x, y, w, h, checked ? 1 : 0, &$1)
        }
    }
    @discardableResult public func pushButton(
        _ name: String, _ x: Float, _ y: Float, _ w: Float, _ h: Float, _ caption: String
    ) throws -> PageBuilder {
        try checkNoNUL(name, caption)
        return try op("pushButton") {
            pdf_page_builder_push_button($0, name, x, y, w, h, caption, &$1)
        }
    }
    @discardableResult public func signatureField(
        _ name: String, _ x: Float, _ y: Float, _ w: Float, _ h: Float
    ) throws -> PageBuilder {
        try checkNoNUL(name)
        return try op("signatureField") {
            pdf_page_builder_signature_field($0, name, x, y, w, h, &$1)
        }
    }

    /// Add a dropdown combo-box. `selected` may be nil for no initial selection.
    @discardableResult public func comboBox(
        _ name: String, _ x: Float, _ y: Float, _ w: Float, _ h: Float, options: [String],
        selected: String? = nil
    ) throws -> PageBuilder {
        try checkNoNUL(name, selected)
        try checkNoNUL(options)
        let h0 = try ptr()
        var code: Int32 = 0
        let status = withCStringArray(options) { optsPtr in
            pdf_page_builder_combo_box(
                h0, name, x, y, w, h, optsPtr, UInt(options.count), selected, &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "comboBox") }
        return self
    }

    /// Add a radio-button group. `values`/`xs`/`ys`/`ws`/`hs` are parallel arrays.
    @discardableResult public func radioGroup(
        _ name: String, values: [String], xs: [Float], ys: [Float], ws: [Float], hs: [Float],
        selected: String? = nil
    ) throws -> PageBuilder {
        try checkNoNUL(name, selected)
        try checkNoNUL(values)
        let h0 = try ptr()
        var code: Int32 = 0
        let count = values.count
        let status = withCStringArray(values) { valsPtr in
            xs.withUnsafeBufferPointer { xsP in
                ys.withUnsafeBufferPointer { ysP in
                    ws.withUnsafeBufferPointer { wsP in
                        hs.withUnsafeBufferPointer { hsP in
                            pdf_page_builder_radio_group(
                                h0, name, valsPtr,
                                xsP.baseAddress, ysP.baseAddress, wsP.baseAddress, hsP.baseAddress,
                                UInt(count), selected, &code
                            )
                        }
                    }
                }
            }
        }
        if status != 0 { throw PdfOxideError(code: code, op: "radioGroup") }
        return self
    }

    // ── barcodes ─────────────────────────────────────────────────────────────────

    @discardableResult public func barcode1d(
        _ barcodeType: Int32, _ data: String, _ x: Float, _ y: Float, _ w: Float, _ h: Float
    ) throws -> PageBuilder {
        try checkNoNUL(data)
        return try op("barcode1d") {
            pdf_page_builder_barcode_1d($0, barcodeType, data, x, y, w, h, &$1)
        }
    }
    @discardableResult public func barcodeQr(_ data: String, _ x: Float, _ y: Float, _ size: Float)
        throws -> PageBuilder
    {
        try checkNoNUL(data)
        return try op("barcodeQr") { pdf_page_builder_barcode_qr($0, data, x, y, size, &$1) }
    }

    // ── images ───────────────────────────────────────────────────────────────────

    @discardableResult public func image(
        _ bytes: [UInt8], _ x: Float, _ y: Float, _ w: Float, _ h: Float
    ) throws -> PageBuilder {
        let h0 = try ptr()
        var code: Int32 = 0
        let status = bytes.withUnsafeBufferPointer { buf in
            pdf_page_builder_image(h0, buf.baseAddress, UInt(buf.count), x, y, w, h, &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "image") }
        return self
    }
    @discardableResult public func imageWithAlt(
        _ bytes: [UInt8], _ x: Float, _ y: Float, _ w: Float, _ h: Float, altText: String
    ) throws -> PageBuilder {
        try checkNoNUL(altText)
        let h0 = try ptr()
        var code: Int32 = 0
        let status = bytes.withUnsafeBufferPointer { buf in
            pdf_page_builder_image_with_alt(
                h0, buf.baseAddress, UInt(buf.count), x, y, w, h, altText, &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "imageWithAlt") }
        return self
    }
    @discardableResult public func imageArtifact(
        _ bytes: [UInt8], _ x: Float, _ y: Float, _ w: Float, _ h: Float
    ) throws -> PageBuilder {
        let h0 = try ptr()
        var code: Int32 = 0
        let status = bytes.withUnsafeBufferPointer { buf in
            pdf_page_builder_image_artifact(h0, buf.baseAddress, UInt(buf.count), x, y, w, h, &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "imageArtifact") }
        return self
    }

    // ── vector graphics ──────────────────────────────────────────────────────────

    @discardableResult public func rect(_ x: Float, _ y: Float, _ w: Float, _ h: Float) throws
        -> PageBuilder
    {
        try op("rect") { pdf_page_builder_rect($0, x, y, w, h, &$1) }
    }
    @discardableResult public func filledRect(
        _ x: Float, _ y: Float, _ w: Float, _ h: Float, _ r: Float, _ g: Float, _ b: Float
    ) throws -> PageBuilder {
        try op("filledRect") { pdf_page_builder_filled_rect($0, x, y, w, h, r, g, b, &$1) }
    }
    @discardableResult public func line(_ x1: Float, _ y1: Float, _ x2: Float, _ y2: Float) throws
        -> PageBuilder
    {
        try op("line") { pdf_page_builder_line($0, x1, y1, x2, y2, &$1) }
    }
    @discardableResult public func strokeRect(
        _ x: Float, _ y: Float, _ w: Float, _ h: Float, width: Float, _ r: Float, _ g: Float,
        _ b: Float
    ) throws -> PageBuilder {
        try op("strokeRect") { pdf_page_builder_stroke_rect($0, x, y, w, h, width, r, g, b, &$1) }
    }
    @discardableResult public func strokeLine(
        _ x1: Float, _ y1: Float, _ x2: Float, _ y2: Float, width: Float, _ r: Float, _ g: Float,
        _ b: Float
    ) throws -> PageBuilder {
        try op("strokeLine") {
            pdf_page_builder_stroke_line($0, x1, y1, x2, y2, width, r, g, b, &$1)
        }
    }

    @discardableResult public func strokeRectDashed(
        _ x: Float, _ y: Float, _ w: Float, _ h: Float, width: Float, _ r: Float, _ g: Float,
        _ b: Float, dashArray: [Float], phase: Float
    ) throws -> PageBuilder {
        let h0 = try ptr()
        var code: Int32 = 0
        let status = dashArray.withUnsafeBufferPointer { buf in
            pdf_page_builder_stroke_rect_dashed(
                h0, x, y, w, h, width, r, g, b, buf.baseAddress, UInt(dashArray.count), phase, &code
            )
        }
        if status != 0 { throw PdfOxideError(code: code, op: "strokeRectDashed") }
        return self
    }
    @discardableResult public func strokeLineDashed(
        _ x1: Float, _ y1: Float, _ x2: Float, _ y2: Float, width: Float, _ r: Float, _ g: Float,
        _ b: Float, dashArray: [Float], phase: Float
    ) throws -> PageBuilder {
        let h0 = try ptr()
        var code: Int32 = 0
        let status = dashArray.withUnsafeBufferPointer { buf in
            pdf_page_builder_stroke_line_dashed(
                h0, x1, y1, x2, y2, width, r, g, b, buf.baseAddress, UInt(dashArray.count), phase,
                &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "strokeLineDashed") }
        return self
    }

    @discardableResult public func textInRect(
        _ x: Float, _ y: Float, _ w: Float, _ h: Float, _ text: String, align: Int32
    ) throws -> PageBuilder {
        try checkNoNUL(text)
        return try op("textInRect") {
            pdf_page_builder_text_in_rect($0, x, y, w, h, text, align, &$1)
        }
    }
    @discardableResult public func newPageSameSize() throws -> PageBuilder {
        try op("newPageSameSize") { pdf_page_builder_new_page_same_size($0, &$1) }
    }

    // ── tables ───────────────────────────────────────────────────────────────────

    /// Buffer a static table. `cellStrings` is row-major (`row * nColumns + col`).
    @discardableResult public func table(
        nColumns: Int, widths: [Float], aligns: [Int32], nRows: Int, cellStrings: [String],
        hasHeader: Bool
    ) throws -> PageBuilder {
        try checkNoNUL(cellStrings)
        let h0 = try ptr()
        var code: Int32 = 0
        let status = widths.withUnsafeBufferPointer { wP in
            aligns.withUnsafeBufferPointer { aP in
                withCStringArray(cellStrings) { cellsPtr in
                    pdf_page_builder_table(
                        h0, UInt(nColumns), wP.baseAddress, aP.baseAddress, UInt(nRows), cellsPtr,
                        hasHeader ? 1 : 0, &code)
                }
            }
        }
        if status != 0 { throw PdfOxideError(code: code, op: "table") }
        return self
    }

    @discardableResult public func streamingTableBegin(
        nColumns: Int, headers: [String], widths: [Float], aligns: [Int32], repeatHeader: Bool
    ) throws -> PageBuilder {
        try checkNoNUL(headers)
        let h0 = try ptr()
        var code: Int32 = 0
        let status = widths.withUnsafeBufferPointer { wP in
            aligns.withUnsafeBufferPointer { aP in
                withCStringArray(headers) { hdrPtr in
                    pdf_page_builder_streaming_table_begin(
                        h0, UInt(nColumns), hdrPtr, wP.baseAddress, aP.baseAddress,
                        repeatHeader ? 1 : 0,
                        &code)
                }
            }
        }
        if status != 0 { throw PdfOxideError(code: code, op: "streamingTableBegin") }
        return self
    }

    @discardableResult public func streamingTableBeginV2(
        nColumns: Int, headers: [String], widths: [Float], aligns: [Int32], repeatHeader: Bool,
        mode: Int32, sampleRows: Int, minColWidthPt: Float, maxColWidthPt: Float, maxRowspan: Int
    ) throws -> PageBuilder {
        try checkNoNUL(headers)
        let h0 = try ptr()
        var code: Int32 = 0
        let status = widths.withUnsafeBufferPointer { wP in
            aligns.withUnsafeBufferPointer { aP in
                withCStringArray(headers) { hdrPtr in
                    pdf_page_builder_streaming_table_begin_v2(
                        h0, UInt(nColumns), hdrPtr, wP.baseAddress, aP.baseAddress,
                        repeatHeader ? 1 : 0,
                        mode, UInt(sampleRows), minColWidthPt, maxColWidthPt, UInt(maxRowspan),
                        &code)
                }
            }
        }
        if status != 0 { throw PdfOxideError(code: code, op: "streamingTableBeginV2") }
        return self
    }

    @discardableResult public func streamingTableSetBatchSize(_ batchSize: Int) throws
        -> PageBuilder
    {
        try op("streamingTableSetBatchSize") {
            pdf_page_builder_streaming_table_set_batch_size($0, UInt(batchSize), &$1)
        }
    }
    public func streamingTablePendingRowCount() throws -> Int {
        Int(pdf_page_builder_streaming_table_pending_row_count(try ptr()))
    }
    public func streamingTableBatchCount() throws -> Int {
        Int(pdf_page_builder_streaming_table_batch_count(try ptr()))
    }
    @discardableResult public func streamingTableFlush() throws -> PageBuilder {
        try op("streamingTableFlush") { pdf_page_builder_streaming_table_flush($0, &$1) }
    }

    @discardableResult public func streamingTablePushRow(_ cells: [String]) throws -> PageBuilder {
        try checkNoNUL(cells)
        let h0 = try ptr()
        var code: Int32 = 0
        let status = withCStringArray(cells) { cellsPtr in
            pdf_page_builder_streaming_table_push_row(h0, UInt(cells.count), cellsPtr, &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "streamingTablePushRow") }
        return self
    }

    @discardableResult public func streamingTablePushRowV2(_ cells: [String], rowspans: [Int]?)
        throws -> PageBuilder
    {
        try checkNoNUL(cells)
        let h0 = try ptr()
        var code: Int32 = 0
        let spans = rowspans
        let status = withCStringArray(cells) { cellsPtr -> Int32 in
            if let spans {
                return spans.withUnsafeBufferPointer { sP in
                    pdf_page_builder_streaming_table_push_row_v2(
                        h0, UInt(cells.count), cellsPtr, sP.baseAddress, &code)
                }
            }
            return pdf_page_builder_streaming_table_push_row_v2(
                h0, UInt(cells.count), cellsPtr, nil, &code)
        }
        if status != 0 { throw PdfOxideError(code: code, op: "streamingTablePushRowV2") }
        return self
    }

    @discardableResult public func streamingTableFinish() throws -> PageBuilder {
        try op("streamingTableFinish") { pdf_page_builder_streaming_table_finish($0, &$1) }
    }

    // ── commit / discard ─────────────────────────────────────────────────────────

    /// Commit this page's buffered ops to its parent builder. **Consumes** the
    /// native handle — the wrapper is invalid afterwards (idempotent guard).
    public func done() throws {
        let h = try ptr()
        var code: Int32 = 0
        if pdf_page_builder_done(h, &code) != 0 {
            throw PdfOxideError(code: code, op: "done")
        }
        // done() consumed the native handle; do not free it again.
        handle = nil
    }

    /// Drop this page's uncommitted handle (idempotent). Does NOT apply ops.
    public func close() {
        if let h = handle { pdf_page_builder_free(h); handle = nil }
    }
}

/// Builds a brand-new PDF from scratch.
///
/// Wraps every `pdf_document_builder_*` C function. Set metadata, start pages
/// via `page(_:_:)` / `a4Page()` / `letterPage()`, then `build()` / `save(_:)`.
/// The native handle is freed in `deinit`/`close()`.
public final class DocumentBuilder {
    private var handle: OpaquePointer?

    private init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_document_builder_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "DocumentBuilder is closed") }
        return h
    }

    @discardableResult
    private func op(_ name: String, _ body: (OpaquePointer, inout Int32) -> Int32) throws
        -> DocumentBuilder
    {
        let h = try ptr()
        var code: Int32 = 0
        if body(h, &code) != 0 { throw PdfOxideError(code: code, op: name) }
        return self
    }

    /// Create a new, empty document builder.
    public static func create() throws -> DocumentBuilder {
        var code: Int32 = 0
        guard let h = pdf_document_builder_create(&code) else {
            throw PdfOxideError(code: code, op: "DocumentBuilder.create")
        }
        return DocumentBuilder(h)
    }

    // ── metadata ─────────────────────────────────────────────────────────────────

    @discardableResult public func setTitle(_ title: String) throws -> DocumentBuilder {
        try checkNoNUL(title)
        return try op("setTitle") { pdf_document_builder_set_title($0, title, &$1) }
    }
    @discardableResult public func setAuthor(_ author: String) throws -> DocumentBuilder {
        try checkNoNUL(author)
        return try op("setAuthor") { pdf_document_builder_set_author($0, author, &$1) }
    }
    @discardableResult public func setSubject(_ subject: String) throws -> DocumentBuilder {
        try checkNoNUL(subject)
        return try op("setSubject") { pdf_document_builder_set_subject($0, subject, &$1) }
    }
    @discardableResult public func setKeywords(_ keywords: String) throws -> DocumentBuilder {
        try checkNoNUL(keywords)
        return try op("setKeywords") { pdf_document_builder_set_keywords($0, keywords, &$1) }
    }
    @discardableResult public func setCreator(_ creator: String) throws -> DocumentBuilder {
        try checkNoNUL(creator)
        return try op("setCreator") { pdf_document_builder_set_creator($0, creator, &$1) }
    }
    @discardableResult public func onOpen(_ script: String) throws -> DocumentBuilder {
        try checkNoNUL(script)
        return try op("onOpen") { pdf_document_builder_on_open($0, script, &$1) }
    }
    @discardableResult public func taggedPdfUa1() throws -> DocumentBuilder {
        try op("taggedPdfUa1") { pdf_document_builder_tagged_pdf_ua1($0, &$1) }
    }
    @discardableResult public func language(_ lang: String) throws -> DocumentBuilder {
        try checkNoNUL(lang)
        return try op("language") { pdf_document_builder_language($0, lang, &$1) }
    }
    /// Register a named destination: `name` goes to the (0-based) page
    /// `page`. A page's `linkNamed` must name a registered destination, or
    /// `build` throws.
    @discardableResult public func namedDestination(_ name: String, page: Int) throws
        -> DocumentBuilder
    {
        try checkNoNUL(name)
        guard page >= 0 else { throw PdfOxideError(code: 1, op: "namedDestination") }
        return try op("namedDestination") {
            pdf_document_builder_named_destination($0, name, UInt(page), &$1)
        }
    }
    @discardableResult public func roleMap(custom: String, standard: String) throws
        -> DocumentBuilder
    {
        try checkNoNUL(custom, standard)
        return try op("roleMap") { pdf_document_builder_role_map($0, custom, standard, &$1) }
    }

    /// Register a TTF/OTF font under `name`. On success the builder **consumes**
    /// `font` (its handle is released so it won't be double-freed).
    @discardableResult public func registerEmbeddedFont(_ name: String, _ font: EmbeddedFont) throws
        -> DocumentBuilder
    {
        try checkNoNUL(name)
        let h = try ptr()
        guard let fontHandle = font.handle else {
            throw PdfOxideError(code: 0, op: "registerEmbeddedFont: font already consumed")
        }
        var code: Int32 = 0
        if pdf_document_builder_register_embedded_font(h, name, fontHandle, &code) != 0 {
            // On error the font handle is NOT consumed; leave the wrapper owning it.
            throw PdfOxideError(code: code, op: "registerEmbeddedFont")
        }
        // Success: builder took ownership. Detach so deinit won't double-free.
        _ = font.release()
        return self
    }

    // ── pages ────────────────────────────────────────────────────────────────────

    /// Start an A4 page.
    public func a4Page() throws -> PageBuilder {
        var code: Int32 = 0
        guard let p = pdf_document_builder_a4_page(try ptr(), &code) else {
            throw PdfOxideError(code: code, op: "a4Page")
        }
        return PageBuilder(p)
    }
    /// Start a US Letter page.
    public func letterPage() throws -> PageBuilder {
        var code: Int32 = 0
        guard let p = pdf_document_builder_letter_page(try ptr(), &code) else {
            throw PdfOxideError(code: code, op: "letterPage")
        }
        return PageBuilder(p)
    }
    /// Start a custom-size page (dimensions in PDF points, 72pt = 1in).
    public func page(_ width: Float, _ height: Float) throws -> PageBuilder {
        var code: Int32 = 0
        guard let p = pdf_document_builder_page(try ptr(), width, height, &code) else {
            throw PdfOxideError(code: code, op: "page")
        }
        return PageBuilder(p)
    }

    // ── build / save ───────────────────────────────────────────────────────────

    /// Build the PDF and return its bytes. Consumes the builder *state*; the
    /// wrapper handle remains valid and is freed on `close()`/`deinit`.
    public func build() throws -> [UInt8] {
        var len = 0, code: Int32 = 0
        let p = pdf_document_builder_build(try ptr(), &len, &code)
        return try takeBytes(p, len, code, "build")
    }

    /// Build and save the PDF to `path`.
    public func save(_ path: String) throws {
        try checkNoNUL(path)
        var code: Int32 = 0
        if pdf_document_builder_save(try ptr(), path, &code) != 0 {
            throw PdfOxideError(code: code, op: "save")
        }
    }

    /// Build and save with AES-256 encryption.
    public func saveEncrypted(_ path: String, userPassword: String, ownerPassword: String) throws {
        try checkNoNUL(path, userPassword, ownerPassword)
        var code: Int32 = 0
        if pdf_document_builder_save_encrypted(try ptr(), path, userPassword, ownerPassword, &code)
            != 0
        {
            throw PdfOxideError(code: code, op: "saveEncrypted")
        }
    }

    /// Build encrypted bytes (AES-256).
    public func toBytesEncrypted(userPassword: String, ownerPassword: String) throws -> [UInt8] {
        try checkNoNUL(userPassword, ownerPassword)
        var len = 0, code: Int32 = 0
        let p = pdf_document_builder_to_bytes_encrypted(
            try ptr(), userPassword, ownerPassword, &len, &code)
        return try takeBytes(p, len, code, "toBytesEncrypted")
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_document_builder_free(h); handle = nil }
    }
}

// ── Phase-6: digital signatures / PKI / timestamps / TSA / validation ─────────

// Copy an owned C byte buffer into [UInt8] and free it via free_bytes; throws if NULL.
private func takeBytes(_ p: UnsafeMutablePointer<UInt8>?, _ len: Int, _ code: Int32, _ op: String)
    throws -> [UInt8]
{
    guard let p else { throw PdfOxideError(code: code, op: op) }
    defer { free_bytes(p) }
    let n = len < 0 ? 0 : len
    return Array(UnsafeBufferPointer(start: p, count: n))
}

/// Validity window of a certificate, as Unix epoch seconds.
public struct CertificateValidity {
    public let notBefore: Int64
    public let notAfter: Int64
}

/// Per-PDF/UA structural statistics returned by `UaResults.stats()`.
public struct UaStats {
    public let structElements: Int
    public let images: Int
    public let tables: Int
    public let forms: Int
    public let annotations: Int
    public let pages: Int
}

/// A signing certificate / credentials handle (opaque, freed in `deinit`/`close()`).
///
/// Obtain one via `Certificate.loadFromBytes` (PKCS#12) or `Certificate.loadFromPem`,
/// or from `SignatureInfo.certificate()`. Wraps the `pdf_certificate_*` C functions.
public final class Certificate {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_certificate_free(UnsafeMutableRawPointer(h)) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "Certificate is closed") }
        return h
    }

    // Expose the raw handle (for signing) — throws if closed.
    fileprivate func rawPtr() throws -> UnsafeRawPointer {
        UnsafeRawPointer(try ptr())
    }

    /// Load a PKCS#12 (PFX) certificate + key from bytes, decrypting with `password`.
    public static func loadFromBytes(_ bytes: [UInt8], password: String) throws -> Certificate {
        try checkNoNUL(password)
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer { buf in
            pdf_certificate_load_from_bytes(buf.baseAddress, Int32(buf.count), password, &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "Certificate.loadFromBytes") }
        return Certificate(OpaquePointer(h))
    }

    /// Load signing credentials from PEM-encoded certificate + private-key strings.
    public static func loadFromPem(certPem: String, keyPem: String) throws -> Certificate {
        try checkNoNUL(certPem, keyPem)
        var code: Int32 = 0
        guard let h = pdf_certificate_load_from_pem(certPem, keyPem, &code) else {
            throw PdfOxideError(code: code, op: "Certificate.loadFromPem")
        }
        return Certificate(OpaquePointer(h))
    }

    public func subject() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_certificate_get_subject(UnsafeRawPointer(try ptr()), &code), code,
            "Certificate.subject")
    }
    public func issuer() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_certificate_get_issuer(UnsafeRawPointer(try ptr()), &code), code,
            "Certificate.issuer")
    }
    public func serial() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_certificate_get_serial(UnsafeRawPointer(try ptr()), &code), code,
            "Certificate.serial")
    }

    /// The certificate's validity window (epoch seconds).
    public func validity() throws -> CertificateValidity {
        var code: Int32 = 0
        var notBefore: Int64 = 0, notAfter: Int64 = 0
        pdf_certificate_get_validity(UnsafeRawPointer(try ptr()), &notBefore, &notAfter, &code)
        if code != 0 { throw PdfOxideError(code: code, op: "Certificate.validity") }
        return CertificateValidity(notBefore: notBefore, notAfter: notAfter)
    }

    /// Whether the certificate is currently valid (1 == valid).
    public func isValid() throws -> Bool {
        var code: Int32 = 0
        let r = pdf_certificate_is_valid(UnsafeRawPointer(try ptr()), &code)
        return try checked(r, code, "Certificate.isValid") == 1
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_certificate_free(UnsafeMutableRawPointer(h)); handle = nil }
    }
}

/// Information about a single PDF signature (opaque `FfiSignatureInfo`, freed in
/// `deinit`/`close()`). Wraps the `pdf_signature_*` C functions.
public final class SignatureInfo {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_signature_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "SignatureInfo is closed") }
        return h
    }

    /// The signer's name, or nil when the signature has none (likewise the
    /// signing reason and location below).
    public func signerName() throws -> String? {
        var code: Int32 = 0
        return try takeOptionalString(
            pdf_signature_get_signer_name(try ptr(), &code), code, "SignatureInfo.signerName")
    }
    public func signingReason() throws -> String? {
        var code: Int32 = 0
        return try takeOptionalString(
            pdf_signature_get_signing_reason(try ptr(), &code), code, "SignatureInfo.signingReason")
    }
    public func signingLocation() throws -> String? {
        var code: Int32 = 0
        return try takeOptionalString(
            pdf_signature_get_signing_location(try ptr(), &code), code,
            "SignatureInfo.signingLocation")
    }

    /// Signing time as Unix epoch seconds.
    public func signingTime() throws -> Int64 {
        var code: Int32 = 0
        let t = pdf_signature_get_signing_time(try ptr(), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "SignatureInfo.signingTime") }
        return t
    }

    /// The signer's certificate, if available.
    public func certificate() throws -> Certificate? {
        var code: Int32 = 0
        guard let c = pdf_signature_get_certificate(UnsafeRawPointer(try ptr()), &code) else {
            return nil
        }
        return Certificate(OpaquePointer(c))
    }

    /// The PAdES level code classified from the signature's CMS attributes.
    public func padesLevel() throws -> Int32 {
        var code: Int32 = 0
        let level = pdf_signature_get_pades_level(UnsafeRawPointer(try ptr()), &code)
        return try checked(level, code, "SignatureInfo.padesLevel")
    }

    /// Whether this signature carries an embedded RFC 3161 timestamp.
    public func hasTimestamp() throws -> Bool {
        var code: Int32 = 0
        let r = pdf_signature_has_timestamp(UnsafeRawPointer(try ptr()), &code)
        return try checked(r, code, "SignatureInfo.hasTimestamp")
    }

    /// The signature's embedded timestamp, if any.
    public func timestamp() throws -> Timestamp? {
        var code: Int32 = 0
        guard let t = pdf_signature_get_timestamp(UnsafeRawPointer(try ptr()), &code) else {
            if code != 0 { throw PdfOxideError(code: code, op: "SignatureInfo.timestamp") }
            return nil
        }
        return Timestamp(OpaquePointer(t))
    }

    /// Attach `ts` to this signature. Returns true on success.
    @discardableResult
    public func addTimestamp(_ ts: Timestamp) throws -> Bool {
        var code: Int32 = 0
        let ok = pdf_signature_add_timestamp(UnsafeRawPointer(try ptr()), try ts.rawPtr(), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "SignatureInfo.addTimestamp") }
        return ok
    }

    /// Run the signer-attributes crypto check. Returns 1=valid, 0=invalid. Throws when
    /// no verdict can be reached: a CMS blob that does not parse, an algorithm the
    /// library cannot judge, or a build without signatures.
    public func verify() throws -> Int32 {
        var code: Int32 = 0
        let verdict = pdf_signature_verify(UnsafeRawPointer(try ptr()), &code)
        return try checked(verdict, code, "SignatureInfo.verify")
    }

    /// End-to-end verify against the full PDF bytes. Returns 1=valid, 2=valid for the signed
    /// revision but the file was updated after it, 0=invalid. Throws when no verdict can be
    /// reached, as `verify()` does.
    public func verifyDetached(_ pdf: [UInt8]) throws -> Int32 {
        let h = UnsafeRawPointer(try ptr())
        var code: Int32 = 0
        let verdict = pdf.withUnsafeBufferPointer { buf in
            pdf_signature_verify_detached(h, buf.baseAddress, UInt(buf.count), &code)
        }
        return try checked(verdict, code, "SignatureInfo.verifyDetached")
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_signature_free(h); handle = nil }
    }
}

/// A parsed RFC 3161 timestamp token (opaque, freed in `deinit`/`close()`).
/// Wraps the `pdf_timestamp_*` C functions.
public final class Timestamp {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_timestamp_free(UnsafeMutableRawPointer(h)) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "Timestamp is closed") }
        return h
    }
    fileprivate func rawPtr() throws -> UnsafeRawPointer { UnsafeRawPointer(try ptr()) }

    /// Parse a DER-encoded RFC 3161 TimeStampToken (or bare TSTInfo).
    public static func parse(_ bytes: [UInt8]) throws -> Timestamp {
        var code: Int32 = 0
        let h = bytes.withUnsafeBufferPointer { buf in
            pdf_timestamp_parse(buf.baseAddress, UInt(buf.count), &code)
        }
        guard let h else { throw PdfOxideError(code: code, op: "Timestamp.parse") }
        return Timestamp(OpaquePointer(h))
    }

    // The token / message-imprint accessors return a BORROWED const pointer that
    // must be copied (NOT freed) — the bytes are owned by the handle.
    private func copyConstBytes(_ p: UnsafePointer<UInt8>?, _ len: Int, _ code: Int32, _ op: String)
        throws -> [UInt8]
    {
        guard let p else { throw PdfOxideError(code: code, op: op) }
        let n = len < 0 ? 0 : len
        return Array(UnsafeBufferPointer(start: p, count: n))
    }

    /// The raw timestamp token bytes (copied from a borrowed buffer).
    public func token() throws -> [UInt8] {
        let h = UnsafeRawPointer(try ptr())
        var outLen: UInt = 0, code: Int32 = 0
        let p = pdf_timestamp_get_token(h, &outLen, &code)
        return try copyConstBytes(p, Int(outLen), code, "Timestamp.token")
    }

    /// The message imprint bytes (copied from a borrowed buffer).
    public func messageImprint() throws -> [UInt8] {
        let h = UnsafeRawPointer(try ptr())
        var outLen: UInt = 0, code: Int32 = 0
        let p = pdf_timestamp_get_message_imprint(h, &outLen, &code)
        return try copyConstBytes(p, Int(outLen), code, "Timestamp.messageImprint")
    }

    /// Timestamp time as Unix epoch seconds.
    public func time() throws -> Int64 {
        var code: Int32 = 0
        let t = pdf_timestamp_get_time(UnsafeRawPointer(try ptr()), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "Timestamp.time") }
        return t
    }
    public func serial() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_timestamp_get_serial(UnsafeRawPointer(try ptr()), &code), code, "Timestamp.serial")
    }
    public func tsaName() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_timestamp_get_tsa_name(UnsafeRawPointer(try ptr()), &code), code,
            "Timestamp.tsaName")
    }
    public func policyOid() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_timestamp_get_policy_oid(UnsafeRawPointer(try ptr()), &code), code,
            "Timestamp.policyOid")
    }
    public func hashAlgorithm() throws -> Int32 {
        var code: Int32 = 0
        let algorithm = pdf_timestamp_get_hash_algorithm(UnsafeRawPointer(try ptr()), &code)
        return try checked(algorithm, code, "Timestamp.hashAlgorithm")
    }

    /// Verify the timestamp token: the TSA's signature and the token's messageDigest.
    /// Returns false when a check fails (a tampered token or the wrong key); throws
    /// when no verdict can be reached (a bare TSTInfo with no CMS wrapper, a token
    /// whose signed content is not a TSTInfo, or a signer algorithm the library
    /// cannot judge).
    public func verify() throws -> Bool {
        var code: Int32 = 0
        let ok = pdf_timestamp_verify(UnsafeRawPointer(try ptr()), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "Timestamp.verify") }
        return ok
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_timestamp_free(UnsafeMutableRawPointer(h)); handle = nil }
    }
}

/// An RFC 3161 Time-Stamp Authority client (opaque, freed in `deinit`/`close()`).
/// Wraps the `pdf_tsa_client_*` and `pdf_tsa_request_*` C functions.
public final class TsaClient {
    private var handle: OpaquePointer?

    private init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_tsa_client_free(UnsafeMutableRawPointer(h)) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "TsaClient is closed") }
        return h
    }

    /// Create a TSA client. `username`/`password` may be nil for unauthenticated TSAs.
    public static func create(
        url: String, username: String? = nil, password: String? = nil,
        timeout: Int32 = 30, hashAlgo: Int32 = 0, useNonce: Bool = true, certReq: Bool = true
    ) throws -> TsaClient {
        try checkNoNUL(url, username, password)
        var code: Int32 = 0
        guard
            let h = pdf_tsa_client_create(
                url, username, password, timeout, hashAlgo, useNonce, certReq, &code)
        else {
            throw PdfOxideError(code: code, op: "TsaClient.create")
        }
        return TsaClient(OpaquePointer(h))
    }

    /// Request a timestamp over `data` (the TSA hashes it). Returns the token.
    public func requestTimestamp(_ data: [UInt8]) throws -> Timestamp {
        let h = UnsafeRawPointer(try ptr())
        var code: Int32 = 0
        let t = data.withUnsafeBufferPointer { buf in
            pdf_tsa_request_timestamp(h, buf.baseAddress, UInt(buf.count), &code)
        }
        guard let t else { throw PdfOxideError(code: code, op: "TsaClient.requestTimestamp") }
        return Timestamp(OpaquePointer(t))
    }

    /// Request a timestamp over a pre-computed `hash` (algorithm = `hashAlgo`).
    public func requestTimestampHash(_ hash: [UInt8], hashAlgo: Int32) throws -> Timestamp {
        let h = UnsafeRawPointer(try ptr())
        var code: Int32 = 0
        let t = hash.withUnsafeBufferPointer { buf in
            pdf_tsa_request_timestamp_hash(h, buf.baseAddress, UInt(buf.count), hashAlgo, &code)
        }
        guard let t else { throw PdfOxideError(code: code, op: "TsaClient.requestTimestampHash") }
        return Timestamp(OpaquePointer(t))
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_tsa_client_free(UnsafeMutableRawPointer(h)); handle = nil }
    }
}

/// A document Security Store (`/DSS`) handle (opaque, freed in `deinit`/`close()`).
/// Wraps the `pdf_dss_*` C functions.
public final class Dss {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_dss_free(UnsafeMutableRawPointer(h)) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "Dss is closed") }
        return h
    }

    public func certCount() throws -> Int { Int(pdf_dss_cert_count(UnsafeRawPointer(try ptr()))) }
    public func crlCount() throws -> Int { Int(pdf_dss_crl_count(UnsafeRawPointer(try ptr()))) }
    public func ocspCount() throws -> Int { Int(pdf_dss_ocsp_count(UnsafeRawPointer(try ptr()))) }
    public func vriCount() throws -> Int { Int(pdf_dss_vri_count(UnsafeRawPointer(try ptr()))) }

    /// The DER bytes of the certificate at `index`.
    public func cert(_ index: Int) throws -> [UInt8] {
        let h = UnsafeRawPointer(try ptr())
        var outLen: UInt = 0, code: Int32 = 0
        let p = pdf_dss_get_cert(h, Int32(index), &outLen, &code)
        return try takeBytes(p, Int(outLen), code, "Dss.cert")
    }
    /// The DER bytes of the CRL at `index`.
    public func crl(_ index: Int) throws -> [UInt8] {
        let h = UnsafeRawPointer(try ptr())
        var outLen: UInt = 0, code: Int32 = 0
        let p = pdf_dss_get_crl(h, Int32(index), &outLen, &code)
        return try takeBytes(p, Int(outLen), code, "Dss.crl")
    }
    /// The DER bytes of the OCSP response at `index`.
    public func ocsp(_ index: Int) throws -> [UInt8] {
        let h = UnsafeRawPointer(try ptr())
        var outLen: UInt = 0, code: Int32 = 0
        let p = pdf_dss_get_ocsp(h, Int32(index), &outLen, &code)
        return try takeBytes(p, Int(outLen), code, "Dss.ocsp")
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_dss_free(UnsafeMutableRawPointer(h)); handle = nil }
    }
}

/// Result of a PDF/A validation (opaque `FfiPdfAResults`, freed in `deinit`/`close()`).
public final class PdfAResults {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_pdf_a_results_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "PdfAResults is closed") }
        return h
    }

    /// Whether the document is PDF/A compliant.
    public func isCompliant() throws -> Bool {
        var code: Int32 = 0
        let r = pdf_pdf_a_is_compliant(try ptr(), &code)
        return try checked(r, code, "PdfAResults.isCompliant")
    }

    /// The list of compliance errors.
    public func errors() throws -> [String] {
        let h = try ptr()
        var code: Int32 = 0
        let n = Int(pdf_pdf_a_error_count(h))
        var out: [String] = []
        out.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) {
            out.append(
                try takeString(pdf_pdf_a_get_error(h, Int32(i), &code), code, "PdfAResults.error"))
        }
        return out
    }

    /// Number of warnings.
    public func warningCount() throws -> Int { Int(pdf_pdf_a_warning_count(try ptr())) }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_pdf_a_results_free(h); handle = nil }
    }
}

/// Result of a PDF/UA validation (opaque `FfiUaResults`, freed in `deinit`/`close()`).
public final class UaResults {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_pdf_ua_results_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "UaResults is closed") }
        return h
    }

    /// Whether the document is PDF/UA accessible.
    public func isAccessible() throws -> Bool {
        var code: Int32 = 0
        let r = pdf_pdf_ua_is_accessible(try ptr(), &code)
        return try checked(r, code, "UaResults.isAccessible")
    }

    /// The list of accessibility errors.
    public func errors() throws -> [String] {
        let h = try ptr()
        var code: Int32 = 0
        let n = Int(pdf_pdf_ua_error_count(h))
        var out: [String] = []
        out.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) {
            out.append(
                try takeString(pdf_pdf_ua_get_error(h, Int32(i), &code), code, "UaResults.error"))
        }
        return out
    }

    /// The list of accessibility warnings.
    public func warnings() throws -> [String] {
        let h = try ptr()
        var code: Int32 = 0
        let n = Int(pdf_pdf_ua_warning_count(h))
        var out: [String] = []
        out.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) {
            out.append(
                try takeString(
                    pdf_pdf_ua_get_warning(h, Int32(i), &code), code, "UaResults.warning"))
        }
        return out
    }

    /// Structural statistics for the document.
    public func stats() throws -> UaStats {
        let h = try ptr()
        var s: Int32 = 0, im: Int32 = 0, t: Int32 = 0, f: Int32 = 0, a: Int32 = 0, p: Int32 = 0,
            code: Int32 = 0
        if !pdf_pdf_ua_get_stats(h, &s, &im, &t, &f, &a, &p, &code) {
            throw PdfOxideError(code: code, op: "UaResults.stats")
        }
        return UaStats(
            structElements: Int(s), images: Int(im), tables: Int(t),
            forms: Int(f), annotations: Int(a), pages: Int(p)
        )
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_pdf_ua_results_free(h); handle = nil }
    }
}

/// Result of a PDF/X validation (opaque `FfiPdfXResults`, freed in `deinit`/`close()`).
public final class PdfXResults {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_pdf_x_results_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "PdfXResults is closed") }
        return h
    }

    /// Whether the document is PDF/X compliant.
    public func isCompliant() throws -> Bool {
        var code: Int32 = 0
        let r = pdf_pdf_x_is_compliant(try ptr(), &code)
        return try checked(r, code, "PdfXResults.isCompliant")
    }

    /// The list of compliance errors.
    public func errors() throws -> [String] {
        let h = try ptr()
        var code: Int32 = 0
        let n = Int(pdf_pdf_x_error_count(h))
        var out: [String] = []
        out.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) {
            out.append(
                try takeString(pdf_pdf_x_get_error(h, Int32(i), &code), code, "PdfXResults.error"))
        }
        return out
    }

    /// The list of compliance warnings.
    public func warnings() throws -> [String] {
        let h = try ptr()
        var code: Int32 = 0
        let n = Int(pdf_pdf_x_warning_count(h))
        var out: [String] = []
        out.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) {
            out.append(
                try takeString(
                    pdf_pdf_x_get_warning(h, Int32(i), &code), code, "PdfXResults.warning"))
        }
        return out
    }

    /// The rules the validator did not check: their absence from `errors()`
    /// is no pass.
    public func uncheckedRules() throws -> [String] {
        let h = try ptr()
        var code: Int32 = 0
        let n = Int(pdf_pdf_x_unchecked_rule_count(h))
        var out: [String] = []
        out.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) {
            out.append(
                try takeString(
                    pdf_pdf_x_get_unchecked_rule(h, Int32(i), &code), code,
                    "PdfXResults.uncheckedRule"))
        }
        return out
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_pdf_x_results_free(h); handle = nil }
    }
}

// ── Phase-6 top-level: signing + log level ───────────────────────────────────

/// Sign raw PDF `pdf` bytes with `certificate`, returning the signed PDF bytes.
public func signBytes(
    _ pdf: [UInt8], certificate: Certificate, reason: String? = nil, location: String? = nil
) throws -> [UInt8] {
    try checkNoNUL(reason, location)
    let cert = try certificate.rawPtr()
    var outLen: UInt = 0, code: Int32 = 0
    let p = pdf.withUnsafeBufferPointer { buf in
        pdf_sign_bytes(buf.baseAddress, UInt(buf.count), cert, reason, location, &outLen, &code)
    }
    return try takeBytes(p, Int(outLen), code, "signBytes")
}

/// Sign raw PDF `pdf` bytes into the document's existing, empty signature
/// field named `fieldName` (its fully qualified name: its ancestors' names and
/// its own, joined by periods), returning the signed PDF bytes. The field's
/// seed values (/SV) are checked and its lock (/Lock) recorded. A field the
/// document does not have, one that is not a signature field or one already
/// signed throws; the signature never goes into a new field instead.
public func signBytesIntoField(
    _ pdf: [UInt8], certificate: Certificate, fieldName: String,
    reason: String? = nil, location: String? = nil
) throws -> [UInt8] {
    try checkNoNUL(fieldName, reason, location)
    let cert = try certificate.rawPtr()
    var outLen: UInt = 0, code: Int32 = 0
    let p = pdf.withUnsafeBufferPointer { buf in
        pdf_sign_bytes_into_field(
            buf.baseAddress, UInt(buf.count), cert, fieldName, reason, location, &outLen, &code)
    }
    return try takeBytes(p, Int(outLen), code, "signBytesIntoField")
}

/// Sign raw PDF `pdf` bytes at a PAdES baseline `level` (0=B-B 1=B-T 2=B-LT).
/// `tsaUrl` is required for level >= 1. The three revocation-material arrays
/// (DER certs / CRLs / OCSPs) carry the B-LT validation data.
public func signBytesPades(
    _ pdf: [UInt8], certificate: Certificate, level: Int32,
    tsaUrl: String? = nil, reason: String? = nil, location: String? = nil,
    certs: [[UInt8]] = [], crls: [[UInt8]] = [], ocsps: [[UInt8]] = []
) throws -> [UInt8] {
    try checkNoNUL(tsaUrl, reason, location)
    let cert = try certificate.rawPtr()
    var outLen: UInt = 0, code: Int32 = 0
    let p = withByteArrayArray(certs) { certsPtr, certLens in
        withByteArrayArray(crls) { crlsPtr, crlLens in
            withByteArrayArray(ocsps) { ocspsPtr, ocspLens in
                pdf.withUnsafeBufferPointer { buf -> UnsafeMutablePointer<UInt8>? in
                    pdf_sign_bytes_pades(
                        buf.baseAddress, UInt(buf.count), cert, level, tsaUrl, reason, location,
                        certsPtr, certLens, UInt(certs.count),
                        crlsPtr, crlLens, UInt(crls.count),
                        ocspsPtr, ocspLens, UInt(ocsps.count),
                        &outLen, &code
                    )
                }
            }
        }
    }
    return try takeBytes(p, Int(outLen), code, "signBytesPades")
}

/// Struct-options variant of `signBytesPades` — builds a `PadesSignOptionsC`
/// and delegates to the native struct-pointer entry point.
public func signBytesPadesOpts(
    _ pdf: [UInt8], certificate: Certificate, level: Int32,
    tsaUrl: String? = nil, reason: String? = nil, location: String? = nil,
    certs: [[UInt8]] = [], crls: [[UInt8]] = [], ocsps: [[UInt8]] = []
) throws -> [UInt8] {
    try checkNoNUL(tsaUrl, reason, location)
    let cert = try certificate.rawPtr()
    var outLen: UInt = 0, code: Int32 = 0

    // C strings must outlive the call; strdup them and free afterwards.
    let tsaC = tsaUrl.map { strdup($0) } ?? nil
    let reasonC = reason.map { strdup($0) } ?? nil
    let locationC = location.map { strdup($0) } ?? nil
    defer {
        if let p = tsaC { free(p) }
        if let p = reasonC { free(p) }
        if let p = locationC { free(p) }
    }

    let p = withByteArrayArray(certs) { certsPtr, certLens in
        withByteArrayArray(crls) { crlsPtr, crlLens in
            withByteArrayArray(ocsps) { ocspsPtr, ocspLens in
                pdf.withUnsafeBufferPointer { buf -> UnsafeMutablePointer<UInt8>? in
                    var opts = PadesSignOptionsC(
                        certificate_handle: cert,
                        certs: certsPtr, cert_lens: certLens, n_certs: UInt(certs.count),
                        crls: crlsPtr, crl_lens: crlLens, n_crls: UInt(crls.count),
                        ocsps: ocspsPtr, ocsp_lens: ocspLens, n_ocsps: UInt(ocsps.count),
                        tsa_url: tsaC.map { UnsafePointer($0) },
                        reason: reasonC.map { UnsafePointer($0) },
                        location: locationC.map { UnsafePointer($0) }, level: level
                    )
                    return pdf_sign_bytes_pades_opts(
                        buf.baseAddress, UInt(buf.count), &opts, &outLen, &code)
                }
            }
        }
    }
    return try takeBytes(p, Int(outLen), code, "signBytesPadesOpts")
}

/// Set the global library log level (0=Off 1=Error 2=Warn 3=Info 4=Debug 5=Trace).
public func setLogLevel(_ level: Int32) {
    pdf_oxide_set_log_level(level)
}

/// Get the current global library log level (0-5).
public func getLogLevel() -> Int32 {
    pdf_oxide_get_log_level()
}

// ── Phase-7 top-level: merge + timestamp ─────────────────────────────────────

/// Merge the PDFs at `paths` (in order) into a single in-memory PDF.
public func merge(_ paths: [String]) throws -> [UInt8] {
    try checkNoNUL(paths)
    var dataLen: Int32 = 0, code: Int32 = 0
    let p = withCStringArray(paths) { pathsPtr in
        pdf_merge(pathsPtr, Int32(paths.count), &dataLen, &code)
    }
    guard let p else { throw PdfOxideError(code: code, op: "merge") }
    defer { free_bytes(p) }
    let n = dataLen < 0 ? 0 : Int(dataLen)
    return Array(UnsafeBufferPointer(start: p, count: n))
}

/// Add an RFC 3161 timestamp to the signature at `sigIndex` in `pdfData`,
/// fetched from `tsaUrl`. Returns the re-saved PDF bytes.
public func addTimestamp(_ pdfData: [UInt8], sigIndex: Int32, tsaUrl: String) throws -> [UInt8] {
    try checkNoNUL(tsaUrl)
    var outData: UnsafeMutablePointer<UInt8>? = nil
    var outLen: UInt = 0
    var code: Int32 = 0
    let ok = pdfData.withUnsafeBufferPointer { buf in
        pdf_add_timestamp(
            buf.baseAddress, UInt(buf.count), sigIndex, tsaUrl, &outData, &outLen, &code)
    }
    if !ok { throw PdfOxideError(code: code, op: "addTimestamp") }
    return try takeBytes(outData, Int(outLen), code, "addTimestamp")
}

// ── Phase-7: barcodes / OCR / render variants / redaction / constructors /
//            page getters / element lists / timestamp ────────────────────────

/// A single extracted page element (text run / image / path) read from an
/// `ElementList`. `text` is empty for non-text elements.
public struct Element {
    public let type: String
    public let text: String
    public let rect: Bbox
    /// Where the run physically sits on the page: `rect` with any text-matrix
    /// rotation resolved into an axis-aligned page-space hull. Identical to
    /// `rect` for upright runs.
    public let pageRect: Bbox
    /// ISO 32000-1 §9.10.2 mapping-provenance label ("to_unicode"/"encoding"/
    /// "predefined_cmap"/"embedded_cmap"/"actual_text"/"fallback"), or nil when
    /// unknown. "fallback" means the text is a fabricated glyph-index echo, not
    /// read from the file.
    public let provenance: String?
}

/// An opaque list of page elements (`FfiElementList`), freed in `deinit`/`close()`.
/// Wraps `pdf_page_get_elements` and the `pdf_oxide_element_*` accessor family.
public final class ElementList {
    private var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_oxide_elements_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "ElementList is closed") }
        return h
    }

    /// Number of elements in the list.
    public func count() throws -> Int { Int(pdf_oxide_element_count(try ptr())) }

    /// The place of the element at `index` in the content stream.
    public func sequence(_ index: Int) throws -> Int64 {
        var code: Int32 = 0
        let s = pdf_oxide_element_get_sequence(try ptr(), Int32(index), &code)
        if code != 0 { throw PdfOxideError(code: code, op: "ElementList.sequence") }
        return s
    }

    /// The element at `index`.
    public func element(_ index: Int) throws -> Element {
        let h = try ptr()
        var code: Int32 = 0
        let idx = Int32(index)
        let type = try takeString(
            pdf_oxide_element_get_type(h, idx, &code), code, "ElementList.type")
        let text = try takeString(
            pdf_oxide_element_get_text(h, idx, &code), code, "ElementList.text")
        var x: Float = 0, y: Float = 0, w: Float = 0, hgt: Float = 0
        pdf_oxide_element_get_rect(h, idx, &x, &y, &w, &hgt, &code)
        var px: Float = 0, py: Float = 0, pw: Float = 0, phgt: Float = 0
        pdf_oxide_element_get_page_rect(h, idx, &px, &py, &pw, &phgt, &code)
        var pcode: Int32 = 0
        let provPtr = pdf_oxide_element_get_provenance(h, idx, &pcode)
        let provenance: String? =
            provPtr != nil ? try takeString(provPtr, pcode, "ElementList.provenance") : nil
        return Element(
            type: type, text: text,
            rect: Bbox(x: Double(x), y: Double(y), width: Double(w), height: Double(hgt)),
            pageRect: Bbox(x: Double(px), y: Double(py), width: Double(pw), height: Double(phgt)),
            provenance: provenance
        )
    }

    /// Materialise every element into an array.
    public func all() throws -> [Element] {
        let n = try count()
        var out: [Element] = []
        out.reserveCapacity(max(0, n))
        for i in 0..<max(0, n) { out.append(try element(i)) }
        return out
    }

    /// Serialise the whole list to JSON.
    public func toJson() throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_oxide_elements_to_json(try ptr(), &code), code, "ElementList.toJson")
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_oxide_elements_free(h); handle = nil }
    }
}

/// A generated/decoded barcode or QR-code image (opaque `FfiBarcodeImage`,
/// freed in `deinit`/`close()`). Wraps the `pdf_barcode_*` / `pdf_generate_*`
/// C functions. Add it to an editor page via `DocumentEditor.addBarcodeToPage`.
public final class BarcodeImage {
    fileprivate var handle: OpaquePointer?

    fileprivate init(_ handle: OpaquePointer) { self.handle = handle }
    deinit { if let h = handle { pdf_barcode_free(h) } }

    private func ptr() throws -> OpaquePointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "BarcodeImage is closed") }
        return h
    }

    /// Generate a QR code. `errorCorrection`: 0=L 1=M 2=Q 3=H. `sizePx` is the
    /// requested module-grid pixel size.
    public static func generateQrCode(
        _ data: String, errorCorrection: Int32 = 1, sizePx: Int32 = 256
    ) throws -> BarcodeImage {
        try checkNoNUL(data)
        var code: Int32 = 0
        guard let h = pdf_generate_qr_code(data, errorCorrection, sizePx, &code) else {
            throw PdfOxideError(code: code, op: "BarcodeImage.generateQrCode")
        }
        return BarcodeImage(h)
    }

    /// Generate a 1-D / 2-D barcode of the given `format` code.
    public static func generateBarcode(_ data: String, format: Int32, sizePx: Int32 = 256) throws
        -> BarcodeImage
    {
        try checkNoNUL(data)
        var code: Int32 = 0
        guard let h = pdf_generate_barcode(data, format, sizePx, &code) else {
            throw PdfOxideError(code: code, op: "BarcodeImage.generateBarcode")
        }
        return BarcodeImage(h)
    }

    /// The barcode's decoded payload string.
    public func data() throws -> String {
        var code: Int32 = 0
        return try takeString(pdf_barcode_get_data(try ptr(), &code), code, "BarcodeImage.data")
    }

    /// The barcode format code.
    public func format() throws -> Int32 {
        var code: Int32 = 0
        let format = pdf_barcode_get_format(try ptr(), &code)
        return try checked(format, code, "BarcodeImage.format")
    }

    /// The decode confidence (1.0 for generated barcodes).
    public func confidence() throws -> Float {
        var code: Int32 = 0
        let confidence = pdf_barcode_get_confidence(try ptr(), &code)
        return try checked(confidence, code, "BarcodeImage.confidence")
    }

    /// Render the barcode to PNG bytes at `sizePx` pixels.
    public func imagePng(sizePx: Int32 = 256) throws -> [UInt8] {
        let h = try ptr()
        var outLen: Int32 = 0, code: Int32 = 0
        guard let p = pdf_barcode_get_image_png(h, sizePx, &outLen, &code) else {
            throw PdfOxideError(code: code, op: "BarcodeImage.imagePng")
        }
        defer { free_bytes(p) }
        let n = outLen < 0 ? 0 : Int(outLen)
        return Array(UnsafeBufferPointer(start: p, count: n))
    }

    /// Render the barcode to an SVG string at `sizePx` pixels.
    public func svg(sizePx: Int32 = 256) throws -> String {
        var code: Int32 = 0
        return try takeString(
            pdf_barcode_get_svg(try ptr(), sizePx, &code), code, "BarcodeImage.svg")
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_barcode_free(h); handle = nil }
    }
}

/// An OCR engine (opaque `void*` `Box<OcrEngine>`, freed in `deinit`/`close()`).
/// Wraps `pdf_ocr_engine_create` / `pdf_ocr_engine_free`. Pass to
/// `Document.ocrExtractText` to run recognition over a page's images.
public final class OcrEngine {
    fileprivate var handle: UnsafeMutableRawPointer?

    fileprivate init(_ handle: UnsafeMutableRawPointer) { self.handle = handle }
    deinit { if let h = handle { pdf_ocr_engine_free(h) } }

    fileprivate func rawPtr() throws -> UnsafeMutableRawPointer {
        guard let h = handle else { throw PdfOxideError(code: 0, op: "OcrEngine is closed") }
        return h
    }

    /// Create an OCR engine from detection / recognition model + dictionary paths.
    public static func create(detModelPath: String, recModelPath: String, dictPath: String) throws
        -> OcrEngine
    {
        try checkNoNUL(detModelPath, recModelPath, dictPath)
        var code: Int32 = 0
        guard let h = pdf_ocr_engine_create(detModelPath, recModelPath, dictPath, &code) else {
            throw PdfOxideError(code: code, op: "OcrEngine.create")
        }
        return OcrEngine(h)
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_ocr_engine_free(h); handle = nil }
    }
}

/// A standalone renderer config handle (opaque `void*`, freed in `deinit`/`close()`).
/// Wraps `pdf_create_renderer` / `pdf_renderer_free`.
public final class Renderer {
    private var handle: UnsafeMutableRawPointer?

    private init(_ handle: UnsafeMutableRawPointer) { self.handle = handle }
    deinit { if let h = handle { pdf_renderer_free(h) } }

    /// Create a renderer. `format`: 0=PNG 1=JPEG.
    public static func create(
        dpi: Int32 = 150, format: Int32 = 0, quality: Int32 = 90, antiAlias: Bool = true
    ) throws -> Renderer {
        var code: Int32 = 0
        guard let h = pdf_create_renderer(dpi, format, quality, antiAlias, &code) else {
            throw PdfOxideError(code: code, op: "Renderer.create")
        }
        return Renderer(h)
    }

    /// Free the native handle now (idempotent).
    public func close() {
        if let h = handle { pdf_renderer_free(h); handle = nil }
    }
}

// Marshal `[[UInt8]]` into a C `const uint8_t* const*` + parallel `const uintptr_t*`
// lengths array for the duration of `body`. Pointers are valid only inside `body`.
private func withByteArrayArray<R>(
    _ arrays: [[UInt8]],
    _ body: (UnsafePointer<UnsafePointer<UInt8>?>?, UnsafePointer<UInt>?) throws -> R
) rethrows -> R {
    // Recursively pin each inner buffer so its baseAddress stays valid for `body`.
    var ptrs: [UnsafePointer<UInt8>?] = []
    var lens: [UInt] = []
    ptrs.reserveCapacity(arrays.count)
    lens.reserveCapacity(arrays.count)

    func pin(_ i: Int) throws -> R {
        if i == arrays.count {
            return try ptrs.withUnsafeBufferPointer { pBuf in
                try lens.withUnsafeBufferPointer { lBuf in
                    try body(pBuf.baseAddress, lBuf.baseAddress)
                }
            }
        }
        return try arrays[i].withUnsafeBufferPointer { buf in
            ptrs.append(buf.baseAddress)
            lens.append(UInt(buf.count))
            return try pin(i + 1)
        }
    }
    return try pin(0)
}

// Marshal a [String] into a C `const char* const*` for the duration of `body`.
// The C strings (and their backing buffer) are valid only inside `body`.
private func withCStringArray<R>(
    _ strings: [String], _ body: (UnsafePointer<UnsafePointer<CChar>?>?) -> R
) -> R {
    var cstrs: [UnsafeMutablePointer<CChar>?] = strings.map { strdup($0) }
    defer { for p in cstrs where p != nil { free(p) } }
    return cstrs.withUnsafeMutableBufferPointer { buf in
        // Reinterpret [char*] as `const char* const*`.
        // An empty array has no base address: the C side gets a NULL pointer.
        guard let base = buf.baseAddress else { return body(nil) }
        return base.withMemoryRebound(to: UnsafePointer<CChar>?.self, capacity: buf.count) {
            rebased in
            body(rebased)
        }
    }
}

// ── Final phase: process-global crypto / models / config namespace ───────────

/// Library-global configuration, cryptographic policy, and model-prefetch
/// utilities. These wrap the process-wide `pdf_oxide_*` C functions that take no
/// document handle.
public enum PdfOxide {
    // Crypto / FIPS ──────────────────────────────────────────────────────────

    /// The name of the active cryptographic provider.
    public static func cryptoActiveProvider() -> String {
        guard let p = pdf_oxide_crypto_active_provider() else { return "" }
        defer { free_string(p) }
        return String(cString: p)
    }
    /// The Cryptographic Bill of Materials (CBOM) as JSON.
    public static func cryptoCbom() -> String {
        guard let p = pdf_oxide_crypto_cbom() else { return "" }
        defer { free_string(p) }
        return String(cString: p)
    }
    /// Whether a FIPS-validated provider is available (1 == yes).
    public static func cryptoFipsAvailable() -> Int32 { pdf_oxide_crypto_fips_available() }
    /// A crypto inventory of available algorithms/providers as JSON.
    public static func cryptoInventory() -> String {
        guard let p = pdf_oxide_crypto_inventory() else { return "" }
        defer { free_string(p) }
        return String(cString: p)
    }
    /// The currently active crypto policy as JSON.
    public static func cryptoPolicy() -> String {
        guard let p = pdf_oxide_crypto_policy() else { return "" }
        defer { free_string(p) }
        return String(cString: p)
    }
    /// Set the crypto policy from a spec string. Returns the status code.
    @discardableResult public static func cryptoSetPolicy(_ spec: String) -> Int32 {
        if spec.utf8.contains(0) { return 1 }  // the core's invalid argument
        return pdf_oxide_crypto_set_policy(spec)
    }
    /// Switch to the FIPS provider. Returns the status code.
    @discardableResult public static func cryptoUseFips() -> Int32 { pdf_oxide_crypto_use_fips() }

    // Models / prefetch ───────────────────────────────────────────────────────

    /// The bundled/available model manifest as JSON.
    public static func modelManifest() -> String {
        guard let p = pdf_oxide_model_manifest() else { return "" }
        defer { free_string(p) }
        return String(cString: p)
    }
    /// Whether model prefetch is available (1 == yes).
    public static func prefetchAvailable() -> Int32 { pdf_oxide_prefetch_available() }
    /// Prefetch models for the comma-separated language codes; returns a JSON result.
    public static func prefetchModels(languagesCsv: String) throws -> String {
        try checkNoNUL(languagesCsv)
        var code: Int32 = 0
        return try takeString(
            pdf_oxide_prefetch_models(languagesCsv, &code), code, "prefetchModels")
    }

    // Engine config ───────────────────────────────────────────────────────────

    /// Set the maximum number of content-stream operations per stream; returns the previous limit.
    @discardableResult public static func setMaxOpsPerStream(_ limit: Int64) -> Int64 {
        pdf_oxide_set_max_ops_per_stream(limit)
    }
    /// Toggle preservation of unmapped glyphs (non-zero == preserve); returns the previous setting.
    @discardableResult public static func setPreserveUnmappedGlyphs(_ preserve: Int32) -> Int32 {
        pdf_oxide_set_preserve_unmapped_glyphs(preserve)
    }
}
