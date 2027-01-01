// SPDX-License-Identifier: MIT OR Apache-2.0

package pdfoxide

import (
	"encoding/json"
	"fmt"
)

// This file holds the backend-agnostic surface of the document and page
// reads, the conversion options and the text orders: the cgo and purego
// backends each provide readJSON, convertWithOptions and the char and
// element calls.

// ReadingOrder selects the order of ExtractCharsWithReadingOrder and
// PageElementsWithReadingOrder (the C ABI's PDF_READING_ORDER_* values).
type ReadingOrder int32

const (
	// ReadingOrderTopToBottom is top to bottom, left to right (the order of
	// ExtractChars and PageElements).
	ReadingOrderTopToBottom ReadingOrder = 0
	// ReadingOrderColumnAware reads columns found by an XY-cut, each top to
	// bottom. Spans only.
	ReadingOrderColumnAware ReadingOrder = 1
	// ReadingOrderStructure follows the tagged structure tree for table
	// cells. Spans only.
	ReadingOrderStructure ReadingOrder = 2
	// ReadingOrderContentStream is the order the page draws in: one span per
	// text run, unmerged; characters sorted by Sequence.
	ReadingOrderContentStream ReadingOrder = 3
)

// CharReadOptions says how ExtractCharsWithOptions reads a page's characters.
// The zero value reads them as ExtractChars does.
type CharReadOptions struct {
	// ReadingOrder is ReadingOrderTopToBottom or ReadingOrderContentStream.
	ReadingOrder ReadingOrder
	// IgnoreToUnicode reads every font as one that has no /ToUnicode: by its
	// encoding and by the tables of its own program. It is for a file whose
	// /ToUnicode is known to be wrong; where the map is right, the text read
	// without it is poorer.
	IgnoreToUnicode bool
}

// ConversionOptions are the Markdown, HTML and plain-text conversion
// options by their Rust names: "preserve_layout", "detect_headings",
// "extract_tables", "table_mode" ("full", "ruled-only", "off"),
// "include_images", "image_output_dir", "embed_images",
// "include_form_fields", "include_artifacts",
// "strip_running_headers_footers", "expand_ligatures", "max_image_pixels"
// and "reading_order". A key left out keeps its default; an unknown key or a
// value of the wrong type is an ErrInvalidArgument-class error.
type ConversionOptions map[string]any

// Char represents a single character with position and metrics.
type Char struct {
	Char                rune
	X, Y, Width, Height float32
	FontName            string
	FontSize            float32
	// Synthetic is true for a character the library inserted (the space at a
	// TJ word gap) and false for every character the content stream shows.
	Synthetic bool
	// Ascent and Descent are the distances from the baseline to the top and
	// bottom (negative) of the glyph box, in points.
	Ascent, Descent float32
	// RenderedAdvance is the advance to the next glyph's origin with
	// character and word spacing, in points.
	RenderedAdvance float32
	// Matrix is the text rendering matrix [a b c d e f]; HasMatrix is false
	// when the character has none.
	Matrix    [6]float32
	HasMatrix bool
	// Sequence is the character's place in the content stream.
	Sequence uint64
	// FontAscent and FontDescent are the font's own declared ascent and
	// descent in em (descriptor /Ascent, /Descent ÷ 1000, or a standard 14
	// font's metric), nil when the font declares none and Ascent/Descent are
	// the library's default.
	FontAscent, FontDescent *float32
	// Color is the fill colour as RGB in 0..1.
	Color [3]float32
	// StrokeColor is the stroke colour as RGB in 0..1, nil when the
	// character does not record one.
	StrokeColor *[3]float32
	// RenderMode is the text rendering mode Tr, 0..7.
	RenderMode uint8
}

// IsVisible reports whether the character paints: its render mode is
// neither 3 (invisible) nor 7 (clip only).
func (c Char) IsVisible() bool {
	return c.RenderMode != 3 && c.RenderMode != 7
}

func (doc *PdfDocument) readPage(name string, pageIndex int) (any, error) {
	return doc.readJSON(name, pageIndex, nil)
}

func (doc *PdfDocument) readDocument(name string) (any, error) {
	return doc.readJSON(name, -1, nil)
}

// The document and page reads, decoded from the C ABI's JSON
// (pdf_document_read_json): objects are map[string]any, lists []any,
// numbers float64, absent values nil, byte strings base64 text.

// EffectiveMetadata returns the document information with the XMP metadata's precedence applied.
func (doc *PdfDocument) EffectiveMetadata() (any, error) {
	return doc.readDocument("effective_metadata")
}

// FileIdentifier returns the trailer /ID pair as two base64 strings, or null.
func (doc *PdfDocument) FileIdentifier() (any, error) { return doc.readDocument("file_identifier") }

// OptionalContent returns the optional content properties (/OCProperties), or null.
func (doc *PdfDocument) OptionalContent() (any, error) { return doc.readDocument("optional_content") }

// DocumentAdditionalActions returns the catalog's additional actions (/AA) as [{event, action}].
func (doc *PdfDocument) DocumentAdditionalActions() (any, error) {
	return doc.readDocument("document_actions")
}

// SignatureFieldConstraints returns the /Lock and /SV entries of each signature field.
func (doc *PdfDocument) SignatureFieldConstraints() (any, error) {
	return doc.readDocument("signature_field_constraints")
}

// PdfExtensions returns the developer extensions the catalog declares (/Extensions).
func (doc *PdfDocument) PdfExtensions() (any, error) { return doc.readDocument("extensions") }

// CollectionItems returns the items of a portable collection.
func (doc *PdfDocument) CollectionItems() (any, error) { return doc.readDocument("collection_items") }

// AlternatePresentations returns the alternate presentations (slide shows).
func (doc *PdfDocument) AlternatePresentations() (any, error) {
	return doc.readDocument("alternate_presentations")
}

// RelatedFiles returns the related-files arrays (/RF) of the embedded files.
func (doc *PdfDocument) RelatedFiles() (any, error) { return doc.readDocument("related_files") }

// DocumentJavascript returns the document-level JavaScript as [{name, script}].
func (doc *PdfDocument) DocumentJavascript() (any, error) {
	return doc.readDocument("document_javascript")
}

// WebCapture returns the web capture information, or null.
func (doc *PdfDocument) WebCapture() (any, error) { return doc.readDocument("web_capture") }

// NameTree returns the entries of one name tree, by its key (Dests, AP, JavaScript, Pages, Templates, IDS, URLS, EmbeddedFiles, AlternatePresentations, Renditions).
func (doc *PdfDocument) NameTree(tree string) (any, error) {
	return doc.readJSON("name_tree", -1, &tree)
}

// StructureElementByID returns the structure element with this /ID, or null.
func (doc *PdfDocument) StructureElementByID(id string) (any, error) {
	return doc.readJSON("structure_element", -1, &id)
}

// AssociatedFiles returns the associated files (/AF) of a page, or of the document when no page is given. Pass -1 for the document.
func (doc *PdfDocument) AssociatedFiles(pageIndex int) (any, error) {
	return doc.readJSON("associated_files", pageIndex, nil)
}

// PieceInfo returns the page-piece data (/PieceInfo) of a page, or of the document when no page is given. Pass -1 for the document.
func (doc *PdfDocument) PieceInfo(pageIndex int) (any, error) {
	return doc.readJSON("piece_info", pageIndex, nil)
}

// PageXMPMetadata returns the page's own XMP metadata, or null.
func (doc *PdfDocument) PageXMPMetadata(pageIndex int) (any, error) {
	return doc.readPage("xmp_metadata", pageIndex)
}

// PageThumbnail returns the page's thumbnail as {width, height, png}, or null.
func (doc *PdfDocument) PageThumbnail(pageIndex int) (any, error) {
	return doc.readPage("thumbnail", pageIndex)
}

// PageTransition returns the page's transition (/Trans), or null.
func (doc *PdfDocument) PageTransition(pageIndex int) (any, error) {
	return doc.readPage("transition", pageIndex)
}

// PageUserUnit returns the page's user unit (/UserUnit, 1 when absent).
func (doc *PdfDocument) PageUserUnit(pageIndex int) (any, error) {
	return doc.readPage("user_unit", pageIndex)
}

// PageTabOrder returns the page's tab order (/Tabs), or null.
func (doc *PdfDocument) PageTabOrder(pageIndex int) (any, error) {
	return doc.readPage("tab_order", pageIndex)
}

// PageDisplayDuration returns the page's display duration in seconds (/Dur), or null.
func (doc *PdfDocument) PageDisplayDuration(pageIndex int) (any, error) {
	return doc.readPage("display_duration", pageIndex)
}

// PageLastModified returns the page's modification date (/LastModified), or null.
func (doc *PdfDocument) PageLastModified(pageIndex int) (any, error) {
	return doc.readPage("last_modified", pageIndex)
}

// PageFontDescriptors returns the font descriptors of the page's fonts.
func (doc *PdfDocument) PageFontDescriptors(pageIndex int) (any, error) {
	return doc.readPage("font_descriptors", pageIndex)
}

// PageViewports returns the page's viewports (/VP) and their measures.
func (doc *PdfDocument) PageViewports(pageIndex int) (any, error) {
	return doc.readPage("viewports", pageIndex)
}

// SeparationInfo returns the page's separation information, or null.
func (doc *PdfDocument) SeparationInfo(pageIndex int) (any, error) {
	return doc.readPage("separation_info", pageIndex)
}

// PageBoxColorInfo returns the page's box colour information, or null.
func (doc *PdfDocument) PageBoxColorInfo(pageIndex int) (any, error) {
	return doc.readPage("box_color_info", pageIndex)
}

// PageAdditionalActions returns the page's additional actions (/AA) as [{event, action}].
func (doc *PdfDocument) PageAdditionalActions(pageIndex int) (any, error) {
	return doc.readPage("page_actions", pageIndex)
}

// ThreeD returns the page's 3D annotations.
func (doc *PdfDocument) ThreeD(pageIndex int) (any, error) { return doc.readPage("three_d", pageIndex) }

// RichMedia returns the page's rich media annotations.
func (doc *PdfDocument) RichMedia(pageIndex int) (any, error) {
	return doc.readPage("rich_media", pageIndex)
}

type conversion int

const (
	convMarkdown conversion = iota
	convHTML
	convPlainText
)

// ToMarkdownWithOptions converts a page to Markdown with the given options.
func (doc *PdfDocument) ToMarkdownWithOptions(pageIndex int, opts ConversionOptions) (string, error) {
	return doc.convertWithOptions(convMarkdown, false, pageIndex, opts)
}

// ToHtmlWithOptions converts a page to HTML with the given options.
func (doc *PdfDocument) ToHtmlWithOptions(pageIndex int, opts ConversionOptions) (string, error) {
	return doc.convertWithOptions(convHTML, false, pageIndex, opts)
}

// ToPlainTextWithOptions converts a page to plain text with the given options.
func (doc *PdfDocument) ToPlainTextWithOptions(pageIndex int, opts ConversionOptions) (string, error) {
	return doc.convertWithOptions(convPlainText, false, pageIndex, opts)
}

// ToMarkdownAllWithOptions converts every page to Markdown with the given options.
func (doc *PdfDocument) ToMarkdownAllWithOptions(opts ConversionOptions) (string, error) {
	return doc.convertWithOptions(convMarkdown, true, 0, opts)
}

// ToHtmlAllWithOptions converts every page to HTML with the given options.
func (doc *PdfDocument) ToHtmlAllWithOptions(opts ConversionOptions) (string, error) {
	return doc.convertWithOptions(convHTML, true, 0, opts)
}

// ToPlainTextAllWithOptions converts every page to plain text with the given options.
func (doc *PdfDocument) ToPlainTextAllWithOptions(opts ConversionOptions) (string, error) {
	return doc.convertWithOptions(convPlainText, true, 0, opts)
}

func conversionOptionsJSON(opts ConversionOptions) (string, error) {
	if opts == nil {
		return "{}", nil
	}
	b, err := json.Marshal(map[string]any(opts))
	if err != nil {
		return "", fmt.Errorf("pdf_oxide: encode conversion options: %w", err)
	}
	return string(b), nil
}
