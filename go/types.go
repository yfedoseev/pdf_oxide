// Package pdfoxide provides Go bindings to the pdf_oxide Rust PDF toolkit.
//
// This file holds the build-tag-agnostic type surface: error sentinels,
// the structured *Error value, and error-code mapping. Both the cgo
// backend (pdf_oxide.go, //go:build cgo) and the purego backend
// (pdf_oxide_purego.go, //go:build !cgo) build on top of these.
package pdfoxide

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"runtime"
	"strings"
	"unicode"
	"unicode/utf8"
)

// ─── Comprehensive auto extraction — functional options ─────────────
//
// Go-idiomatic functional options (the locked decision); they reduce to
// the same `AutoExtractOptions` JSON the frozen C-ABI parses, so cgo and
// purego are signature-identical and consistent with every other
// binding. Build-tag-agnostic (shared by both backends).

type autoOpts struct {
	Mode                   string   `json:"mode,omitempty"`
	ReconstructImageTables *bool    `json:"reconstruct_image_tables,omitempty"`
	EmitPlaceholders       *bool    `json:"emit_placeholders,omitempty"`
	OcrLanguages           []string `json:"ocr_languages,omitempty"`
	MinTextConfidence      *float32 `json:"min_text_confidence,omitempty"`
	TableConfidence        *float32 `json:"table_confidence,omitempty"`
	ForceOcrPages          []uint   `json:"force_ocr_pages,omitempty"`
}

// AutoOption configures an auto-extraction call. Pass zero or more to
// ExtractPageAuto; none = the `balanced` defaults.
type AutoOption func(*autoOpts)

// WithMode sets the text-vs-OCR mode ("text_only" | "auto" | "force_ocr").
func WithMode(mode string) AutoOption { return func(o *autoOpts) { o.Mode = mode } }

// WithImageTables toggles image-table reconstruction.
func WithImageTables(yes bool) AutoOption {
	return func(o *autoOpts) { o.ReconstructImageTables = &yes }
}

// WithPlaceholders toggles figure/table placeholders in the text flow.
func WithPlaceholders(yes bool) AutoOption {
	return func(o *autoOpts) { o.EmitPlaceholders = &yes }
}

// WithOCRLanguages sets OCR language hints.
func WithOCRLanguages(langs ...string) AutoOption {
	return func(o *autoOpts) { o.OcrLanguages = langs }
}

// WithForceOCRPages forces OCR on the given 0-based page indices
// (additive on the mode; does not change it).
func WithForceOCRPages(pages ...uint) AutoOption {
	return func(o *autoOpts) { o.ForceOcrPages = pages }
}

// autoOptionsJSON reduces the functional options to the C-ABI JSON
// (empty string when no options were given → C-ABI uses defaults).
func autoOptionsJSON(opts []AutoOption) string {
	if len(opts) == 0 {
		return ""
	}
	var o autoOpts
	for _, f := range opts {
		f(&o)
	}
	b, err := json.Marshal(&o)
	if err != nil {
		return ""
	}
	return string(b)
}

// Sentinel errors for errors.Is comparisons. Every failure path in this
// package reports one of these wrapped in an *Error for FFI errors, or
// returns the sentinel directly for non-FFI failures.
var (
	// ErrInvalidPath indicates the path argument was invalid. FFI code 1.
	ErrInvalidPath = errors.New("pdf_oxide: invalid path")
	// ErrDocumentNotFound indicates the document could not be opened. FFI code 2.
	ErrDocumentNotFound = errors.New("pdf_oxide: document not found")
	// ErrInvalidArgument is ErrInvalidPath under the name that says what FFI
	// code 1 means: an argument was invalid. errors.Is matches either name.
	ErrInvalidArgument = ErrInvalidPath
	// ErrIO is ErrDocumentNotFound under the name that says what FFI code 2
	// means: an I/O failure. errors.Is matches either name.
	ErrIO = ErrDocumentNotFound
	// ErrUnsupported indicates the operation is not available in this build of
	// the library (FFI code 8).
	ErrUnsupported = errors.New("pdf_oxide: operation not supported by this build of the library")
	// ErrInvalidFormat indicates the PDF could not be parsed. FFI code 3
	// (ERR_PARSE). Historically documented as "FFI code 3" with the
	// aliased ErrParseError also matching code 5 — see below.
	ErrInvalidFormat = errors.New("pdf_oxide: invalid PDF format")
	// ErrExtractionFailed indicates extraction failed. FFI code 4.
	ErrExtractionFailed = errors.New("pdf_oxide: extraction failed")
	// ErrParseError is a legacy alias for parse-time failures. Kept for
	// backward compatibility with v0.3.38 code that matched against
	// `errors.Is(err, ErrParseError)` when Rust emitted ERR_INTERNAL
	// (code 5) — the v0.3.38 behaviour. As of v0.3.39 the canonical
	// sentinel for code 5 is ErrInternal; code-3 failures match both
	// ErrInvalidFormat (new canonical) and ErrParseError (alias).
	//
	// Deprecated: use ErrInvalidFormat for parse failures or ErrInternal
	// for native-layer failures.
	ErrParseError = ErrInvalidFormat
	// ErrInvalidPageIndex indicates an out-of-range page index. FFI code 6.
	ErrInvalidPageIndex = errors.New("pdf_oxide: invalid page index")
	// ErrSearchFailed indicates a search operation failed. FFI code 7.
	ErrSearchFailed = errors.New("pdf_oxide: search failed")
	// ErrInternal indicates an internal/unknown error. FFI code 5
	// (ERR_INTERNAL). Fixed in v0.3.39 per an earlier report — previously
	// misreported as "FFI code 8" in the docstring and `sentinelForCode`
	// mapped code 5 to ErrParseError, masking native-layer races
	// behind a misleading parse-error message.
	ErrInternal = errors.New("pdf_oxide: internal error")

	// ErrDocumentClosed indicates the document has been closed.
	ErrDocumentClosed = errors.New("pdf_oxide: document is closed")
	// ErrInvalidPassword is returned when a password does not open an encrypted document.
	ErrInvalidPassword = errors.New("pdf_oxide: the password does not open the document")
	// ErrEditorClosed indicates the editor has been closed.
	ErrEditorClosed = errors.New("pdf_oxide: editor is closed")
	// ErrCreatorClosed indicates the PDF creator has been closed.
	ErrCreatorClosed = errors.New("pdf_oxide: creator is closed")
	// ErrIndexOutOfBounds indicates an out-of-range index.
	ErrIndexOutOfBounds = errors.New("pdf_oxide: index out of bounds")
	// ErrEmptyContent indicates required content was empty.
	ErrEmptyContent = errors.New("pdf_oxide: content must not be empty")

	// ErrNotImplementedInPurego was meant for methods that exist in the cgo
	// backend but not in the purego backend. Nothing returns it: a method the
	// purego backend lacks is absent at compile time (see README, "purego
	// backend").
	//
	// Deprecated: nothing returns it. Removed in 0.4.0.
	ErrNotImplementedInPurego = errors.New("pdf_oxide: not implemented in pure-Go (purego) build; rebuild with CGO_ENABLED=1")

	// ErrCryptoPolicyInvalidArg is returned by SetCryptoPolicy for a
	// null/non-UTF-8 spec.
	ErrCryptoPolicyInvalidArg = errors.New("invalid crypto policy spec (not valid UTF-8)")
	// ErrCryptoPolicyParse is returned by SetCryptoPolicy when the spec
	// string is rejected (fail-closed: the policy is NOT installed).
	ErrCryptoPolicyParse = errors.New("crypto policy spec rejected (parse error)")
	// ErrCryptoPolicyAlreadySet is returned by SetCryptoPolicy when a
	// policy was already installed (set-once).
	ErrCryptoPolicyAlreadySet = errors.New("crypto policy already set")
)

// Error is a structured PDF error that carries an FFI error code alongside a
// canonical sentinel. It implements Unwrap so errors.Is works with the exported
// Err* sentinels, and Is so two *Error values with the same Code compare equal.
type Error struct {
	Code    int
	Message string
	// Op is the name of the API function that hit the failure ("Open",
	// "ExtractText", ...), empty when it could not be determined.
	Op       string
	sentinel error
}

// Error returns a human-readable description of the error.
func (e *Error) Error() string {
	if e.Message == "" {
		return fmt.Sprintf("pdf_oxide: error %d", e.Code)
	}
	if e.Op != "" {
		return fmt.Sprintf("pdf_oxide: %s: %s (code %d)", e.Op, e.Message, e.Code)
	}
	return fmt.Sprintf("pdf_oxide: %s (code %d)", e.Message, e.Code)
}

// Unwrap returns the canonical sentinel so errors.Is(err, ErrInvalidPath) works.
func (e *Error) Unwrap() error { return e.sentinel }

// Is reports whether target is the same canonical sentinel, or another *Error
// carrying the same Code.
func (e *Error) Is(target error) bool {
	if e.sentinel != nil && target == e.sentinel {
		return true
	}
	var other *Error
	if errors.As(target, &other) {
		return e.Code == other.Code
	}
	return false
}

// ffiErrorFromInt wraps a plain int FFI error code into a fully populated
// *Error. Used by the purego backend, which speaks plain int32 rather
// than C.int. The cgo backend has its own typed wrapper (ffiError) that
// converts C.int before calling this.
func ffiErrorFromInt(code int) error {
	return newFFIError(code, 3)
}

// newFFIError builds the *Error for code. Its Op is the exported API function
// that called into the library: the first exported function above the caller of
// the constructor, so an unexported helper that hit the failure is skipped.
//
// Its Message is the sentinel's text followed by the reason the core gave for
// the failure, when it gave one.
func newFFIError(code, skip int) error {
	return buildError(code, skip+1, true)
}

// localError is the *Error for a failure the binding finds itself, before any
// native call: the core has no reason for it, and the reason it keeps for an
// earlier failure on this thread is not this one's.
func localError(code int) error {
	return buildError(code, 3, false)
}

func buildError(code, skip int, withReason bool) error {
	sentinel := sentinelForCode(code)
	message := sentinel.Error()
	if withReason {
		if reason := nativeReason(); reason != "" {
			message += ": " + reason
		}
	}
	return &Error{
		Code:     code,
		Message:  message,
		Op:       callerName(skip),
		sentinel: sentinel,
	}
}

// lockOSThread keeps the calling goroutine on its OS thread until the returned
// function runs: `defer lockOSThread()()`. The core keeps the reason for a
// failure per OS thread, so a call that may fail holds its thread from the
// native call until newFFIError has read the reason; a goroutine moved to
// another thread in between would read another call's reason, or none.
func lockOSThread() func() {
	runtime.LockOSThread()
	return runtime.UnlockOSThread
}

// callerName is the name of the first exported function or method at or above
// `skip` frames up the stack (callerName itself is frame 0), without package or
// receiver: "(*PdfDocument).ExtractText" is "ExtractText". It is empty when no
// exported frame is found.
func callerName(skip int) string {
	pcs := make([]uintptr, 16)
	// runtime.Callers counts itself as frame 0, so skip+1 reaches the frame
	// callerName's own skip counts from.
	n := runtime.Callers(skip+1, pcs)
	if n == 0 {
		return ""
	}
	frames := runtime.CallersFrames(pcs[:n])
	for {
		frame, more := frames.Next()
		name := frame.Function
		if i := strings.LastIndex(name, "."); i >= 0 {
			name = name[i+1:]
		}
		if r, _ := utf8.DecodeRuneInString(name); unicode.IsUpper(r) {
			return name
		}
		if !more {
			return ""
		}
	}
}

// sentinelForCode returns the canonical sentinel for an FFI error code,
// matching the Rust-side table at `src/ffi.rs:48-56`:
//
//	0 ERR_SUCCESS       — no sentinel
//	1 ERR_INVALID_ARG   — ErrInvalidPath (historical name; is really
//	                     "invalid argument", not path-specific)
//	2 ERR_IO            — ErrDocumentNotFound (historical name; is
//	                     really generic IO)
//	3 ERR_PARSE         — ErrInvalidFormat
//	4 ERR_EXTRACTION    — ErrExtractionFailed
//	5 ERR_INTERNAL      — ErrInternal (fixed in v0.3.39 per an earlier report;
//	                     previously mapped to ErrParseError, which
//	                     masked native-layer races as "parse error")
//	6 ERR_INVALID_PAGE  — ErrInvalidPageIndex
//	7 ERR_SEARCH        — ErrSearchFailed
//	8 _ERR_UNSUPPORTED  — ErrUnsupported
//
// The historical names at codes 1, 2, and the former code-5/8 swap are
// legacy API commitments kept for backward compatibility. Renaming to
// accurate labels is tracked as a v0.3.40 cleanup.
func sentinelForCode(code int) error {
	switch code {
	case 1:
		return ErrInvalidPath
	case 2:
		return ErrDocumentNotFound
	case 3:
		return ErrInvalidFormat
	case 4:
		return ErrExtractionFailed
	case 5:
		return ErrInternal
	case 6:
		return ErrInvalidPageIndex
	case 7:
		return ErrSearchFailed
	case 8:
		return ErrUnsupported
	default:
		return ErrInternal
	}
}

// ─── Extraction result types ────────────────────────────────────────────────
//
// These types are marshaled from JSON payloads returned by the Rust FFI's
// bulk extractors (`pdf_oxide_*_to_json`). The JSON tags match the Rust
// schema so one FFI call per list is enough for the Go layer.

// DocumentInfo is the document information dictionary (/Info). A field
// is nil when the document does not carry that entry. Dates are the raw
// PDF date strings (e.g. "D:20090401163925-07'00'").
type DocumentInfo struct {
	Title            *string `json:"title"`
	Author           *string `json:"author"`
	Subject          *string `json:"subject"`
	Keywords         *string `json:"keywords"`
	Creator          *string `json:"creator"`
	Producer         *string `json:"producer"`
	CreationDate     *string `json:"creation_date"`
	ModificationDate *string `json:"mod_date"`
}

// SearchResult represents a single search hit.
type SearchResult struct {
	Text   string  `json:"text"`
	Page   int     `json:"page"`
	X      float32 `json:"x"`
	Y      float32 `json:"y"`
	Width  float32 `json:"width"`
	Height float32 `json:"height"`
	// SpanBoxes holds one box per text run the match touches (so one per
	// line); X/Y/Width/Height are their union.
	SpanBoxes []SearchBox `json:"span_boxes"`
	// BboxFromGlyphs is false when a run kept its whole box because its
	// glyph positions were not recorded (or it is right-to-left, rotated,
	// vertical or mirrored).
	BboxFromGlyphs bool `json:"bbox_from_glyphs"`
}

// SearchBox is the part of one text run a search match covers.
type SearchBox struct {
	X      float32 `json:"x"`
	Y      float32 `json:"y"`
	Width  float32 `json:"width"`
	Height float32 `json:"height"`
}

// Font represents a font embedded in or used by a PDF page.
type Font struct {
	Name       string  `json:"name"`
	Type       string  `json:"type"`
	Encoding   string  `json:"encoding"`
	IsEmbedded bool    `json:"isEmbedded"`
	IsSubset   bool    `json:"isSubset"`
	Size       float32 `json:"size"`
}

// Annotation represents a single annotation on a PDF page with all its
// metadata already materialized.
type Annotation struct {
	Type             string  `json:"type"`
	Subtype          string  `json:"subtype"`
	Content          string  `json:"content"`
	X                float32 `json:"x"`
	Y                float32 `json:"y"`
	Width            float32 `json:"width"`
	Height           float32 `json:"height"`
	Author           string  `json:"author"`
	BorderWidth      float32 `json:"borderWidth"`
	Color            uint32  `json:"color"`
	CreationDate     int64   `json:"creationDate"`
	ModificationDate int64   `json:"modificationDate"`
	LinkURI          string  `json:"linkURI"`
	TextIconName     string  `json:"textIconName"`
	IsHidden         bool    `json:"isHidden"`
	IsPrintable      bool    `json:"isPrintable"`
	IsReadOnly       bool    `json:"isReadOnly"`
	IsMarkedDeleted  bool    `json:"isMarkedDeleted"`
}

// Element represents a layout element on a PDF page (text block, image, etc.).
type Element struct {
	Type   string  `json:"type"`
	Text   string  `json:"text"`
	X      float32 `json:"x"`
	Y      float32 `json:"y"`
	Width  float32 `json:"width"`
	Height float32 `json:"height"`
	// PageX/PageY/PageWidth/PageHeight are the page-space extents of the
	// element: the X/Y/Width/Height rect with any text-matrix rotation
	// resolved into an axis-aligned page-space hull. Identical to it for
	// upright runs.
	PageX      float32 `json:"pageX"`
	PageY      float32 `json:"pageY"`
	PageWidth  float32 `json:"pageWidth"`
	PageHeight float32 `json:"pageHeight"`
	// Provenance is the ISO 32000-1 §9.10.2 mapping tier the span's font
	// offered ("to_unicode"/"encoding"/"predefined_cmap"/"embedded_cmap"/
	// "actual_text"/"fallback"), or "" when unknown. "fallback" means the
	// text is a fabricated glyph-index echo, not read from the file.
	Provenance string `json:"provenance,omitempty"`
	// Sequence is the span's place in the content stream: the order in
	// which the page draws its runs.
	Sequence int64 `json:"sequence"`
}

// ─── DocumentBuilder write-side value types ──────────────────────────────
//
// These types are pure data + tag-agnostic so both backends see them even
// though only the cgo backend currently wires them to the FFI. The purego
// backend lacks DocumentBuilder entirely (the types here are therefore
// just field carriers until purego parity lands).

// Alignment encodes the horizontal alignment of text inside a rectangle
// or column. Values mirror the FFI encoding (0/1/2).
type Alignment int

const (
	// AlignLeft left-aligns text within the rect or column (default).
	AlignLeft Alignment = 0
	// AlignCenter horizontally centers text within the rect or column.
	AlignCenter Alignment = 1
	// AlignRight right-aligns text within the rect or column.
	AlignRight Alignment = 2
)

// Column describes one column of a Table or StreamingTable.
//
//   - Header is the header-row label. For Table with HasHeader=false, the
//     field is ignored. For StreamingTable, the header row is emitted at
//     the top of each new page when RepeatHeader is true.
//   - Width is the column width in PDF points.
//   - Align is the per-column body alignment. Headers always center by
//     default in the underlying writer.
type Column struct {
	Header string
	Width  float32
	Align  Alignment
}

// TableSpec is the buffered-table surface consumed by PageBuilder.Table.
// The whole row matrix is held in managed memory until the page commits.
//
//   - Columns drive column widths + alignments. If HasHeader is true the
//     column headers are promoted into a bold header row.
//   - Rows is a row-major matrix of cell strings; len(row) must equal
//     len(Columns) for each row.
//   - HasHeader toggles the header row synthesized from Columns[i].Header.
type TableSpec struct {
	Columns   []Column
	Rows      [][]string
	HasHeader bool
}

// TableModeKind selects the column-sizing strategy for a StreamingTable.
type TableModeKind int

const (
	// TableModeFixed uses the Width from each Column as-is (default).
	TableModeFixed TableModeKind = 0
	// TableModeSample buffers the first N rows, measures content widths,
	// then freezes column widths for the remainder of the stream.
	TableModeSample TableModeKind = 1
)

// TableMode configures how a StreamingTable sizes its columns.
// Use the TableModeFixed or TableModeSample constants for Kind.
type TableMode struct {
	Kind          TableModeKind
	SampleRows    int     // used when Kind == TableModeSample (default 20)
	MinColWidthPt float32 // used when Kind == TableModeSample (default 0)
	MaxColWidthPt float32 // used when Kind == TableModeSample (default 9999)
}

// StreamingTableConfig configures a StreamingTable — the row-at-a-time
// adapter returned by PageBuilder.StreamingTable.
//
//   - Columns drives widths, alignments, and the header labels.
//   - RepeatHeader repeats the header row on every page break.
//   - Mode selects the column-sizing strategy (default: TableModeFixed).
//   - MaxRowspan allows cells to span multiple rows via PushRowSpan.
//     0 or 1 disables rowspan (default); ≥2 enables it.
//   - BatchSize is the maximum number of rows accumulated in the
//     client-side buffer before an automatic flush to the native layer.
//     0 or unset defaults to 256.
type StreamingTableConfig struct {
	Columns      []Column
	RepeatHeader bool
	Mode         TableMode
	MaxRowspan   int
	BatchSize    int
}

// LogLevel represents the log verbosity level.
type LogLevel int

const (
	// LogOff disables all logging.
	LogOff LogLevel = 0
	// LogError enables error messages only.
	LogError LogLevel = 1
	// LogWarn enables warnings and errors.
	LogWarn LogLevel = 2
	// LogInfo enables informational messages.
	LogInfo LogLevel = 3
	// LogDebug enables debug messages.
	LogDebug LogLevel = 4
	// LogTrace enables verbose trace messages.
	LogTrace LogLevel = 5
)

// ─── Structured diagnostics ────────────────────────────────────────

// Warning is one structured diagnostic raised while a document was parsed.
//
// Category is deliberately a plain string and NOT a Go constant set. The Rust
// WarningCategory is #[non_exhaustive] and gains variants in minor releases; a
// binding that modelled it as a closed enum would turn a routine minor release
// into a deserialisation failure for every caller. Compare against the
// WarningCategory* constants below when you recognise a token, and pass
// anything else through.
type Warning struct {
	// Category is the snake_case token, e.g. "spec_violation". Open set.
	Category string `json:"category"`
	// Page is the 0-based page index, or nil for a document-scoped
	// warning (xref recovery, trailer parse, and so on).
	Page *int `json:"page"`
	// Message is the free-form text, matching the library's log output.
	Message string `json:"message"`
	// SpecSection is the ISO 32000-1 clause, e.g. "7.3.8.1", when the
	// warning references one.
	SpecSection *string `json:"spec_section"`
}

// The category tokens known at the time this binding was generated. The set is
// open: never switch on it exhaustively, and never reject an unknown token.
const (
	WarningCategorySpecViolation       = "spec_violation"
	WarningCategoryToUnicodeMissing    = "to_unicode_missing"
	WarningCategoryXrefRecovery        = "xref_recovery"
	WarningCategoryOperatorCapExceeded = "operator_cap_exceeded"
	WarningCategoryType3Font           = "type3_font"
	WarningCategoryEofPremature        = "eof_premature"
	WarningCategoryEncryption          = "encryption"
	WarningCategoryFont                = "font"
)

// parseWarnings decodes the C-ABI's JSON wire format into records. JSON is the
// right wire format across the ABI — it is the frozen contract and lets fields
// be added without touching a C signature — but it is the wrong API format, so
// the parse happens here rather than in every caller.
//
// An empty or absent payload is not an error: it is a document with no
// warnings, which is the common case.
func parseWarnings(raw string) ([]Warning, error) {
	if raw == "" || raw == "[]" || raw == "null" {
		return nil, nil
	}
	var out []Warning
	if err := json.Unmarshal([]byte(raw), &out); err != nil {
		return nil, fmt.Errorf("pdf_oxide: decoding structured warnings: %w", err)
	}
	return out, nil
}

// StructuredWarnings returns the document's structured diagnostics as records.
// Non-destructive: a later call returns the same entries plus any raised since.
//
// Backend-agnostic: both the cgo and purego backends supply the JSON through
// StructuredWarningsJSON, and the parse lives here once.
func (doc *PdfDocument) StructuredWarnings() ([]Warning, error) {
	raw, err := doc.StructuredWarningsJSON()
	if err != nil {
		return nil, err
	}
	return parseWarnings(raw)
}

// TakeStructuredWarnings is StructuredWarnings but draining: the returned
// entries are removed, so a batch pipeline can read per document without the
// set growing without bound.
func (doc *PdfDocument) TakeStructuredWarnings() ([]Warning, error) {
	raw, err := doc.TakeStructuredWarningsJSON()
	if err != nil {
		return nil, err
	}
	return parseWarnings(raw)
}

// SignatureVerdict is what VerifyAllSignatures says of every signature in a
// document taken together. It is not trust: no certificate chain is validated.
type SignatureVerdict int

const (
	// SignaturesAbsent means the document carries no signature, so nothing was
	// verified. It is not a pass.
	SignaturesAbsent SignatureVerdict = iota
	// SignaturesInvalid means at least one signature does not hold, or the file was
	// changed after a certification signature in a way it does not allow.
	SignaturesInvalid
	// SignaturesIntact means every signature holds and the latest covers the whole file.
	SignaturesIntact
	// SignaturesModified means every signature holds for the revision it covers and
	// the file was updated after the latest one.
	SignaturesModified
)

// String names the verdict.
func (v SignatureVerdict) String() string {
	switch v {
	case SignaturesAbsent:
		return "absent"
	case SignaturesInvalid:
		return "invalid"
	case SignaturesIntact:
		return "intact"
	case SignaturesModified:
		return "modified"
	}
	return fmt.Sprintf("SignatureVerdict(%d)", int(v))
}

// signatureVerdictFromCode maps the C ABI's verdict code (-1 none, 0 invalid,
// 1 intact, 2 modified). Any other code is an error, never a pass.
func signatureVerdictFromCode(code int) (SignatureVerdict, error) {
	switch code {
	case -1:
		return SignaturesAbsent, nil
	case 0:
		return SignaturesInvalid, nil
	case 1:
		return SignaturesIntact, nil
	case 2:
		return SignaturesModified, nil
	}
	return SignaturesAbsent, fmt.Errorf("pdf_oxide: unknown signature verdict %d: %w", code, ErrInternal)
}

// nativeLen is a native buffer length as an int, or an error when the
// platform's int cannot hold it.
func nativeLen(n uint64) (int, error) {
	if n > uint64(math.MaxInt) {
		return 0, fmt.Errorf("pdf_oxide: a native buffer of %d bytes is larger than this platform can hold: %w", n, ErrInvalidArgument)
	}
	return int(n), nil
}

// checkInputLen refuses an input longer than the C interface's 32-bit
// length can carry, instead of letting the length wrap.
func checkInputLen(n int) error {
	if uint64(n) > math.MaxInt32 {
		return fmt.Errorf("pdf_oxide: an input of %d bytes is longer than the library accepts (%d): %w", n, math.MaxInt32, ErrInvalidArgument)
	}
	return nil
}

// checkNoNUL refuses a string with a NUL inside: the C interface reads a
// string up to its first NUL, so a password or a path would be cut there
// without an error.
func checkNoNUL(args ...string) error {
	for _, arg := range args {
		if strings.IndexByte(arg, 0) >= 0 {
			return fmt.Errorf("pdf_oxide: a string argument contains a NUL byte: %w", ErrInvalidArgument)
		}
	}
	return nil
}
