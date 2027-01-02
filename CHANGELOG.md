# Changelog

All notable changes to PDFOxide are documented here.

## [0.3.84] - 2027-01-03

> Safer reading of damaged and hostile files, redaction that refuses what it cannot tell, signing that refuses what it cannot extend, and much less time on crowded pages

This version is the result of a security review of the whole library, which began with the findings of Anthropic's OSS Scanner. Files made to cost much time or memory are now read within limits, and an operation that could not be carried out fully says so instead of giving a result that looks complete. An upgrade is recommended wherever files from others are opened. What is left out at a limit is named by a warning in `structured_warnings` in most cases; where a result would be wrong without it, the call is an error.

### Changed

- **Redaction refuses a page whose content it cannot place.** Text in a font it cannot measure, damaged content, and whatever else has a place or an extent it cannot tell are an error. So is a page drawn with an object that the file's cross-reference table does not have in use, which other readers leave out: save the document and redact the saved file.
- **Text beside a redacted area moves up to it.**
- **Signing refuses a file it cannot extend safely:** one whose last object nothing ends, and one whose cross-reference table points past its end.
- **The check of a signature is stricter about what was signed.** `covers_whole_document` is false when the signature leaves out more than its own value, and a signature that was accepted before may not be now.
- **An incremental save of an encrypted document is refused** where its streams and strings use different crypt filters, and together with a new encryption.
- **The crypto policy is asked for every algorithm a file uses,** also for keys that need MD5, for crypt filters of single streams and for an incremental update.
- **`save` into a device or a pipe writes to it** and does not put a file in its place.
- **A time stamp token has to sign time stamp content,** and one whose authority has a name of more than 256 attributes is refused.
- **More of the file names that Windows keeps for devices are changed** when they are written out.
- **The box of a run of text reaches over the glyphs the pen went back over,** when they are more than its last one.
- **A field is found by its whole name,** and a field that was edited is listed once.
- **Colour spaces of more than 32 colorants are drawn in grey.** That is the most a PDF may have (ISO 32000-1, Annex C).
- **The list of a validation ends at 100,000 findings,** and a fault of PDF/X, or one in a list that several pages share, is counted once.
- **Several numbers between two strings of a `TJ` array give one space,** not one for each.
- **HTML to PDF: generated content and list markers are painted once** for a box that goes over several pages, and `:has()` inside `:has()` is not a valid selector, as CSS says.

### Fixed

- **A spot colour that overprints is shown on a page with a CMYK output intent.** Text in such a colour was missing from the picture of the page.
- **Reading order, Markdown and HTML of pages with very many short runs take time about in proportion to the runs.** Several steps compared each run with every other.
- **A gradient, a pattern's graphics state and a colour palette are read once for a page,** however often they are painted.
- **Mesh gradients in the patterns of a password-protected file are drawn.**
- **Erased and redacted areas are not shown in the pictures of a Word, PowerPoint or Excel export,** and the forms and pictures of a password-protected document are in it.
- **Text that touches an edited piece of text keeps its letters,** and so does the line above where lines are set close.
- **A redaction takes the marks below the baseline with their text.**
- **Text taken from a page goes with all its glyphs,** and the box of a text found by a search has them all, also where the pen went back over some.
- **Turned text set with a negative size or scale is removed with its element.** It stayed in the page, and no error said so. An erased area hides such text from what is read too.
- **Annotations drawn into a page stay there when the page is redacted or its text is replaced.**
- **An incremental save of a file with bytes before its header states its offsets as the file does.** Other readers could not find what was changed.
- **A damaged Flate stream gives what was read before the damage,** and a stream with a wrong checksum is read to its end.
- **A file whose cross-reference table is wrong is read by its objects in more cases.** An object that was found in this way is named by a warning.
- **An element of a page keeps its identifier** when another element is removed.
- **A soft mask uses the resources of its own group,** and separation plates use the default colour spaces of each form.
- **`/StmF` or `/StrF` with a value that is no name, and an `/Encrypt` dictionary over 16 MiB, are an error.**
- **`--5` is one number,** and a ToUnicode range that gives a text of more than 512 bytes is left out.

### Performance

- Reading a layer's list, page labels, destinations, signatures, outlines, form fields and the structure tree takes time in proportion to what the file holds, however often one entry names another.
- A clip costs what it covers and not what the page does, on a page and on a separation plate.
- An Office export opens the document once and not once for each page.

## [0.3.83] - 2027-01-01

> Python edits and forms that took too long, Python methods that never returned, word gaps, pages without text, text outside a text object, bullets and subscripts, letters on a host without fonts, and characters read without `/ToUnicode`

### Added

- **The characters of a page can be read without `/ToUnicode`.** For a file whose map is known to be wrong, `extract_chars` takes `use_to_unicode=False` in Python, and the same option in every binding that reads characters: each font is then read by its encoding and by the tables of its own program. In Rust it is `extract_chars_with_options` with `CharReadOptions`, in C `pdf_document_extract_chars_with_options`. Requested by @Tsafaras (#3515).
- **Node.js: `PdfDocument.exportFormData('fdf' | 'xfdf')`** gives the values of the form as an FDF or XFDF file.

### Fixed

- **A code that WinAnsiEncoding leaves unused is its bullet.** Code 127, which some producers put before each item of a list, was no character: nothing was read or drawn for it, and the text after it stood too far to the right. An embedded font that has a bullet draws it for such a code too, where it has no glyph of its own there. Reported by @longlho (#3547).
- **Text shown outside a text object is read and drawn.** A file that leaves out `BT` and `ET` is in error, but its text is on the page. Pages and forms with no `BT` read as empty, as did such text between the text objects of a long page, and no image of a page showed it. Reported by @longlho (#3546).
- **The subscripts of several letters each go to their letter** where they are shown one after another, or by one string that is spread by its character spacing. Those of `A` and `B` were read as one piece of text, `2 2`, after the `A`. Reported by @Tsafaras (#3537).
- **Text in a font that is neither embedded nor installed is drawn as letters.** On a host with no fonts, such as a small container, a page in Helvetica, Times or Courier was drawn as one box for each character. It is now drawn in the DejaVu Sans that the library holds, regular or bold, each letter no wider than the document says. An installed font is still taken first. A redaction takes out a letter of such a font where the letter of either font meets the region. Reported by @longlho (#3549).
- **Separation plates: a Type 3 glyph that holds a text object leaves the clip of the text around it.** What was painted after such text covered the whole page on the plates, where the page showed it inside the letters.
- **Separation plates: a group blended with Difference or Exclusion treats spot inks as Normal does.** Under an opaque group that does not use a spot ink, the plate of that ink came out inverted: full where the page had none of it. ISO 32000-1 §11.7.4.2 allows only blend modes that preserve white on spot colours, and puts Normal in place of any other (#3557).
- **Separation plates: a spot ink painted with a blend mode on the bare page is on its plate.** With Screen, Overlay, Lighten, ColorDodge, ColorBurn, HardLight or SoftLight the plate was empty or too light: the bare page was blended with as if it were white paper. A blend counts only as far as there is something under it (ISO 32000-1 §11.3.6), as it did for cyan, magenta, yellow and black (#3558).
- **A character of slanted text has the box of its advance.** Where the text matrix leans the letters, as an italic made of an upright font does, the lean was added to the width, so each box ran over the next character. Reported by @Tsafaras (#3514).
- **The space put in at a word gap has the width of the gap.** Where the size of the text is set in the text matrix its box was too narrow, and in turned text it lay across the line. Reported by @Tsafaras (#3504).
- **`has_text_layer` (Rust and Python) is false for a page whose text objects show nothing.** An empty text object, an empty string or only spaces counted, so such a scan was not sent to OCR. It now reads the page's text, so text in a hidden layer, under a clip, off the page or in a font without Unicode does not count either, and an encrypted document that was not opened with its password is an error. Where part of a page with fonts or forms could not be read, or is past a limit, it is true, as that part may have held text. Reported by @Tsafaras (#3508).
- **Labels hundreds of millions of units up a very tall page are read.** Text, words, Markdown and HTML ended in a panic at a number or another short label there, as a line's height is lost in the rounding of such a place (#3538).
- **Two columns millions of units from the origin are read in bounded time.** The search for the gutter between them steps along the page, and the step was lost in the same way, so it never ended (#3538).
- **A word gap in vertical writing is read as one.** Down a vertical line a positive number in a `TJ` array opens a gap; only negative ones, which draw the glyphs together, were taken for word gaps (#3512).
- **Python methods return on a long document that raises a warning.** `extract_text_auto`, `extract_page_auto`, `classify_page`, `classify_document`, `page_layout_params`, `page`, the `remove_*` and `erase_*` methods of headers, footers and artifacts, and the conversions to DOCX, PPTX and XLSX held the GIL while threads that needed it for logging read the pages, from 256 pages on. They now release it, and so do the other methods that several threads can call on one document at once, which could wait for each other for ever at any length, and `Pdf.from_html_css`. A method that needs the document for itself (an edit, `page`, `metadata`, `page_rotation` and others) raises `RuntimeError` while another thread reads it, as it already did beside `extract_text`, and a `Page` that is read meanwhile raises it as well, not a panic (#3513).
- **A document keeps at most 1,000 warnings.** Read again and again, a damaged page added its warnings to `structured_warnings` each time, without end. One last entry now says that further ones were dropped.
- **Node.js: `FormFieldManager` makes no answer up.** It reported edits it never made, called every field valid and exported nothing. It now reads the fields of the document, changes values and flattens through a `DocumentEditor`, exports FDF and XFDF, and throws `UnsupportedFeatureException` for what the package cannot do. Asking whether an unknown field is read-only or required is an error, `getBatchValues` leaves unknown names out, and a failed read rejects instead of emitting `error` (#3517).
- **A logger that waits for another thread does not stop the reading of documents.** The locks of the `/ToUnicode` maps were held while the logger was called.
- **A document is saved when a page was edited, an earlier page removed and another file merged.** The save looked for the edits of the merged page and failed with "Page is not a dictionary". A merged page is also written once, where it was written twice under one object number (#3521).
- **A form field added after a page was removed or moved is on the page that was named.** It went to the page that had this index in the opened file. A field for a merged page, which has no such index, is refused (#3521).
- **Python: an edit costs the edit, however long the document is.** Every method that changes a `PdfDocument` wrote the whole document and read it again at once, so 100 calls of `merge_from` did that 100 times over a growing file. The document is now read again once, by the first method that reads it after the edits, with the GIL released. An edit that cannot be applied raises there or at the save. A log handler that asks the document something while it is being read again gets a `RuntimeError`. The slow merges were reported by @xusheng-tw (#3267).
- **Filling a form takes time in proportion to its fields.** Each value read the whole form of the document again, once to find the field and once to ask whether a signature locks it. Every binding that fills forms gains from it (#3522).
- **What had become slower since 0.3.78 is fast again.** Every function was timed against that version:
  - Building a page read the metrics of the standard fonts again for each font of each document (#3523).
  - Reading any text unpacked the tables of all predefined CMaps, about 12 MB, also where no font names one, or only `Identity-H` (#3524, #3530).
  - Saving a filled form read its font again for each field and set up a compressor for each stream (#3525).
  - The PDF/A, PDF/UA and PDF/X checks read each content stream once for every rule. They now read it once, and inline images of one page with the same fault give one error. The conversion to PDF/A drew and compressed more than the part of the page a field covers (#3526).
  - Counting pages, opening an editor, signing and sanitizing copied the objects they looked at (#3527, #3528), and so did listing the annotations of a page and the fields of a form (#3529).
  - Writing a new document copied each of its objects first (#3523).
  - A structured page placed each character of the page and used none.
  - The order of a page of many small boxes, as a tax form, was searched for twice, and most of what the search looked at it had looked at before. Markdown and HTML of such a page take about half the time (#3522).
  - A gradient was worked out for the whole page, and from as many as a thousand colours and more at each pixel, also where it fills a thin line.
  - A full save gathered the numbers of all objects written so far anew at each page with a font, a cost that grew with the square of the pages (#3525).
  - The compliance checks copied each annotation, field and element of the structure tree they looked at (#3526).
- **Character spacing after the last glyph of a run is no part of the run,** where it is wider than a twentieth of the font size. `Tc` is added after every glyph, the last one too, so the box of a run ran on over the gap that followed it and the space there was lost. This holds for upright horizontal text written from left to right; the dots that lead to a number keep the spacing after the last one. It holds too for a string of several glyphs, where the next run is set back into the last spacing by more than a kern and still stands further off than a word space, and for a string with glyphs of other strings between its own, as an equation editor draws `B(g) →`, where a run is placed in its last spacing. Reported by @Tsafaras (#3502).
- **A word gap is read alike whether `Td`, `TJ` or `Tm` leaves it.** Before a `Tm` in one text object the gap had to be twice as wide, so "Page No" read "PageNo". Reported by @ankursri494 (#3519).
- **A `TJ` number that moves back past the start of a run begins another run.** Texts drawn from right to left by one array were joined into one, as "N:ORTHWIND". Reported by @ankursri494 (#3518).
- **A ligature with no Unicode value reads as its letters** where the glyph in the embedded font is made of the glyphs of those letters side by side: "Profile", not "Pro�le". A glyph the font itself gives a character or a name is read as that, unless it is a private-use character. Reported by @ankursri494 (#3516).
- **Text slanted by its matrix is italic.** `is_italic` looked at the font alone. Markdown and HTML now mark such text as emphasised too. Reported by @Tsafaras (#3520).
- **A gradient whose function leaves the range of its colours is painted in the nearest ones.** The places where a component was out of range, or no number, were black.
- **A full save leaves out what a redaction or `sanitize_document` took out also where the resources of a page name it.** The old content of a redacted page was saved where it was listed as a form too, and resources or a content stream that are objects of their own were saved as they had been.
- **An object that an update of the file deleted stays deleted.** A full save could find it in an older object stream and write it again. An object of an object stream that is marked free with generation 65535 is still read: faulty writers do that.
- **Pages that are not selected are not saved.** After `select_pages`, after a page was removed and another moved, and in the files `extract_pages` writes, the pages left out were still in the file, though not in its page tree. They are gone as after `remove_page`, with the bookmarks, named destinations and form fields that lead to them.
- **A page the page tree lists twice is redacted in both places.** Where only one of them was marked, the page could be saved as it had been. The text of a redacted page is edited in both places too.
- **A further redaction starts from what the last one left.** `apply_redactions_destructive` redacts every page again that was redacted before, also when it is called for another page. It began from the page as it was opened, so a text edit made in between was lost. The glyphs and bytes in its report are those the call itself removed.
- **A field that a removed page and a remaining one both show stays in the form.**
- **A file associated with a stream of an encrypted document leaves the stream readable.** The stream was saved without being decrypted.
- **A save without garbage collection leaves out the object streams of the opened file.** Each object is saved on its own, so they held everything a second time, also what had been removed or redacted.
- **A redaction that takes out a hidden layer keeps the font, the position and the clip the layer set.** What follows the layer is drawn with them whether it is shown or not (ISO 32000-1 §8.11.3.2); without them the text after it was looked for, and left, in another place. A clip that is no box and meets a region is refused, since its outline can be that of hidden letters, and the replacement text (`/ActualText`, `/Alt`) of what was hidden goes too.
- **A redaction keeps two numbers of a `TJ` array apart.** Written without a space between them, `100` and `200` read as other numbers, and the text after them moved (#3531).
- **XFA forms are read whole.** The fields of every page are kept, where a form of several pages had given those of the last one; so are fields written as empty elements, and the defaults of fields, except where the data has the field without a value; its `value` is then empty, not `None`. Text with a reference in it, such as `Smith &amp; Sons`, is read to its end. A choice with separate lists for what is shown and what is saved has each option once, an element of the data that is named `data` is data, and a subform without a name takes nothing from the names of the fields after it. Converted fields without a position stand below each other and go on to a further page when one is full, where they had been put over each other or below its edge (#3532).
- **Plain text: a value beside a table is a word of its own.** Text in the area of a table that is in none of its cells touched the word after it: `Value1Value2Footer` (#3533).
- **An image drawn very long along one side is not scaled to that length.** The work is bounded by the samples of the image and the size of the page (#3534).
- **Long runs of numbers in a content stream, and one line at very many places of a page, are searched in linear time.** Each took time that grew with its square (#3535).
- **A space that draws nothing is not reported as a glyph that was lost.** Rendering warned "painted nothing" for each space of an embedded font. Reported by @Tsafaras (#3503).
- **Text before a NUL or stray bytes is read on a page without fonts.** Such a page is only parsed where its content shows text, and that look missed `Tj` before a NUL, which is white space, and before the stray bytes of a damaged stream, where the parser reads it. `extract_text` gave nothing where `extract_chars` gave the text (#3551).
- **A document whose page tree root is itself its page is saved as one.** The page and the new root were written under one object number, so the tree named itself, and a `/Count` left on the page was read as a number of pages. A root named a page over other pages, which are not read, is refused (#3552).
- **A JBIG2 image whose data states a page far larger than the image is not decoded.** A few bytes could take much time and memory. An image is left out, and reported, where that page has more than four times its pixels and more than four million (#3553).
- **An entry of a font or an annotation may be an object of its own.** The type of a font and of its descendant font, the matrix and the box of a Type 3 font, the numbers of a font descriptor, the name of a form field, and the type of a widget, of another annotation or of a metadata stream were read as missing where they were written as a reference (ISO 32000-1 §7.3.10). Text is measured and drawn with the widths the font states, and redaction, `sanitize_document` and the removal of pages and annotations know what they look at. So do the lock of a signed form field and the merging of pages (#3556).
- **A redaction refuses text in a font whose type is missing or unknown**, in a composite font whose descendant font cannot be read, and in a Type 3 font that does not say how far its glyphs reach. The error names these cases.

### Changed

- **The development packages of the PHP binding install on any PHP 8.3** (#3511).

### Dependencies

- Every dependency of the library and of its bindings is at its newest release of 31 December that supports Rust 1.92 and Java 11, among them flate2 1.2, wasm-bindgen 0.2.131, p12-keystore 0.4.4, JUnit 5.14.5 and sbt 1.13.2. As before, quick-xml stays at the one office_oxide uses, ureq below 3.6, and PHPUnit at the last version for PHP 8.3; smallvec 2 needs a newer Rust.

## [0.3.82] - 2026-12-25

> Rendering memory, separation plates, the simple converters, and limits for damaged files; every dependency updated

### Added

- **Python: a pixel budget for a render, and its size beforehand.** `render_page`, `render_page_fit`, `render_pixmap` and `render_pages` take `max_output_pixels`, and `render_page_info` tells the width, height and scale an image will have without rendering it. In Rust, `rendering::render_output_size` and `render_output_size_fit` do the same. Requested, with a first version, by @karup (#3383, #3390).
- **The streams of an encrypted document can be read through the public Rust API.** `PdfDocument::decode_stream_with_encryption` gives the decoded data and `decrypt_stream_for_copy` the stream as stored, decrypted. Requested by @metheglin (#3487).
- **`TabOrder` is exported**, so `FluentPageBuilder::tab_order` can be called (#3495).

### Fixed

- **A page with many images and many colour spaces renders in ordinary memory again.** Each image kept a copy of every colour space of the page. Reported by @metheglin (#3471).
- **A large black-and-white scan stored with an Indexed colour space is drawn.** It was expanded to three colours a pixel, found too large, and dropped. Reported by @metheglin (#3486).
- **Words and lines stand where their characters do.** The moves drawn inside one `TJ` array were left out of the place of the words after them, which drifted along the line. Reported by @karup (#3386).
- **A list whose numbers are drawn apart from its entries is read down its columns.** A reference list in three columns was read across the page, and a heading over such a list went before the column beside it (#3466).
- **Rows set without rules under a titled header of boxes join its table.** `extract_tables` gave the header as a table of its own (#3433).
- **The separation plates hold the ink the page shows.** The strokes of the closing paint operators, a page of one gray or RGB image, JPEG images in gray, RGB or a spot colour, a spot colour that only an image or a gradient names, a stencil in the initial black and forms that share a name were missing, and a stencil inked its whole box, not only what it marks; a hidden layer leaves no ink, where a JPEG has fewer rows or columns than its image the plate keeps what is under it, and what the plates leave out is reported (#3496, #3497).
- **Colours and lines on the separation plates.** Text in a CMYK colour with a profile was solid black, and gray and RGB paints with a profile had no ink. A line in a spot colour or a colour with a profile has its width, caps, joins and dashes. A frame made of two opposite rectangles was filled solid and hid what is inside it, and a rectangle without a height or a width was not drawn.
- **Forms on the separation plates.** Text in a form is in the font the form names, where another font, wrong letters or nothing was drawn, and a form starts with the line width, dashes and text settings in force where it is used. The font set by a graphics state is used, a colour profile that does not give its number of components is read by the colour space it names instead, and a transfer function, which the plates do not apply, is reported.
- **Images on the separation plates.** Fax-coded images, stencils coded as JBIG2, JPEG 2000 or fax, inline images and images with a palette or in `CalGray`, `CalRGB` or `Lab` are on the plates, and so are the letters of bitmap fonts and spot colours that only a palette, an inline image or a drawn letter names; an image's own mask hides it there too; and an image takes away the ink under it, as other paints do, unless it overprints.
- **Gradients, patterns and transparency on the separation plates.** Gradients and patterns were left out. Those in process or spot inks have the tint of each point, and what a tiling pattern shows is on the process plates. On a page with transparency, text, stencils, images and some fills had no ink; overprint, `/All`, `/None` and knockout groups now work there as on any page, a very thin line has its own ink and not that of a line a pixel wide, and annotations are left out as on any page.
- **A spot-colour JPEG is shown in its colour**, not as its negative or not at all.
- **A fax-coded image in a spot colour, or in a gray with a profile, is shown and extracted in its colours**, also where it does not say that it has one bit a sample.
- **A soft mask of the graphics state applies to an inline image** as to every other paint.
- **Letters with a dot are drawn in compact fonts made from Type 1 fonts.** An `i` whose outline holds the old `dotsection` operator was left out.
- **The simple converters keep what they are given.** A page of blank lines no longer brings the next text over the first page (#3488); `h5`, `h6` and numbered lists are written as such, and a list indented in the source is not set further apart (#3489); `PdfBuilder::font_size` sets the size of `from_text` (#3490); text the standard fonts lack is drawn in a bundled font, and what no font has is reported (#3491); `from_markdown_with_fonts` uses its fonts, and says so when it cannot read one (#3492); keywords and subject are written (#3493).
- **The separator line of a page template's header or footer is drawn** (#3494).
- **The choices of a list field are written to XFDF as one `<value>` each.** They were joined with commas, and read back as one text.
- **Accented letters beside CJK text in a flattened form field are right, and exported XML holds no control characters** (#3498).
- **An annotation just added to a page takes a new rectangle, contents and colour.** The setters did nothing before the file was saved. A kind that has no contents or colour stays as it is, with a warning in the log (#3499).
- **Python, WebAssembly and C: a streamed table row that is refused fails the page.** The row was missing from the PDF without an error (#3258).
- **C: page labels that cannot be read are an error.** `pdf_document_get_page_labels` answered with an empty list, and its header described another form of JSON than it returns (#3265).
- **A file with the 40-bit encryption of version 1 opens whatever `/Length` it gives.** The right password was refused where the length was not 40 (ISO 32000-1 Table 20).
- **Merging, flattening, validating and saving finish on chains of objects of any length**, and on objects that name themselves.
- **A small file with one very high object number is saved at once.** The save looked up every number up to the highest one.
- **`pdf-oxide metadata --strip` removes the XMP packet and the `/Metadata` of pages and images too.** It emptied `/Info` only. The private data of applications (`/PieceInfo`) goes too. What stands inside an image's own data, as a camera writes it into a JPEG, stays, and the command says so.
- **A redaction rectangle with a coordinate that is not a finite number is refused.** It removed nothing, or not all of what it named.
- **A redaction refuses more of what it cannot remove**: a fill or a smooth shading that a clip gives a shape or an edge inside the region, a turned rectangle, shapes in one path with a rectangle, a line whose width reaches into the region from outside, the stroke on top of a filled rectangle where it shows in the region, and a form whose `/Matrix` cannot be read. Text drawn as an outline is removed where the width of its line reaches the region.
- **The time of a signature or an annotation keeps its time zone when the date has no seconds.** Such a date was read as UTC, hours off, in C, Python and WebAssembly. A day, an hour or a time zone that does not exist, a time zone without an hour, or other text after the date makes it no date any more (ISO 32000-1 §7.9.4), PDF/A conversion does not copy it into the XMP packet, and an attached file's date that does not exist is left out, while one with a space for its `T` keeps its time.

### Changed

- **What a damaged file can ask for is limited** in JBIG2 images, image masks, tiling patterns, font character maps, XFA forms, objects without `endobj`, Brotli windows, accented Type 1 characters, JPEG scans and CSS `calc()`; what is left out is reported.
- **A redaction refuses a page whose content is damaged.** Where an operator is unknown, has the wrong operands or cannot be read, what the page shows cannot be located with certainty; the error says what is wrong.
- **`from_markdown_with_fonts` fails for a font it cannot read.** It ignored the font.
- **The MCP server answers with an error when a tool fails unexpectedly**, and goes on.
- **The Rust version the packages are built with is written down** in `rust-toolchain.toml` (1.101.0), so a build does not change when a new Rust comes out.

### Dependencies

- Every dependency of the library and of its bindings is at its newest release that supports Rust 1.92 and Java 11 (quick-xml stays at the one office_oxide uses, and ureq below 3.6, which would replace the TLS cryptography library of the native packages), among them hayro-jbig2 0.5, hayro-jpeg2000 0.6, taffy 0.17 and datamatrix 0.4.

## [0.3.81] - 2026-12-24

> Reading order, tables, merging and redaction: the regressions found since 0.3.78, and the reports on 0.3.80

### Fixed

- **A page whose `/Annots` names a missing object renders.** Such a reference is null (ISO 32000-1 §7.3.10), so the page is read as having no annotations, with a warning, instead of failing `render_page` and `get_annotations` with a parse error. Reported by @metheglin (#3470).
- **Arial, Times New Roman and Courier New without `/Widths` have their own widths.** Such a font without `/Widths` is measured with the metrics of Helvetica, Times or Courier, bold and italic included; every character had one width. Reported by @ankursri494 (#3474).
- **`page_crop_box` answers with an inherited box.** A `/CropBox` set on a page-tree node was used by extraction but reported as absent, and each call read every page reference of the document. Reported by @ankursri494 (#3475).
- **A character's advance holds at every text angle.** `advance_width` and `rendered_advance` are the distance along the writing direction; they were zero for text turned 90° and too short for slanted text. Vertical text gives a positive distance, and the advance of the word gap an offset makes is measured on the page, not in unscaled text space. Reported by @ankursri494 (#3476).
- **Merging keeps shared resources shared.** Pages merged in one call name one copy of the fonts, images and other streams they share, where each page had its own copy and the file grew with every page. Reported by @xusheng-tw (#3408).
- **A merged or duplicated page keeps what it inherits.** Its page size, crop box, rotation and resources were lost when they stood on a page-tree node that is not brought along, and a copy lost its content when the page it copies was removed. A reference to an object the source does not hold no longer fails the merge.
- **A redaction leaves nothing on copied or merged pages.** A page duplicated or merged in the same session kept the content, annotations and scripts a redaction or `sanitize_document` removed from the original, without an error. Redacting now fails and says which page to remove, or to save and reopen first, and `sanitize_document` cleans those pages too.
- **A redacted form field's value is not saved.** When the value stood on the widget's parent field, or in an object of its own, it was still in the saved file.
- **A title page with a logo is not taken for a scan.** A page of a few clean characters beside a picture smaller than the page classifies as text with an image region. Reported by @rcbevans (#3394).
- **`page_image_handles` reports what it leaves out.** A drawn XObject that the resources do not name, that is missing or not a stream, or that is an image without usable dimensions gives a warning; the list was silently shorter. Reported by @rcbevans (#3395).
- **Columns on part of a page are read one after the other.** A few lines set in two or more columns under a figure or a table, between full-width sections or in a corner of a wide page were read across, a line of each column in turn, in text, Markdown and HTML; 0.3.78 read them right (#3463, #3464, #3465, #3467).
- **A small word stays in its line.** In scanned text, where each word has a size of its own, a small first word was taken for a margin note and moved to the end of the line (#3468).
- **A value typed over a dot leader or a rule of underscores stays whole.** Text drawn over other text was woven into it glyph by glyph in words, lines and text; what is painted later is now read as a piece of its own, after the leader it covers. Reported by @karup (#3387).
- **Words and lines report the baseline their glyphs were drawn on.** Where a line's runs stand at slightly different heights, `extract_words` and `extract_text_lines` gave some characters the height of their neighbours; they now agree with `extract_chars`. Reported by @karup (#3386).
- **Curly quotes and dashes are no control codes.** In a font that maps the WinAnsi codes 0x80–0x9F to themselves, or maps them to nothing, those codes are read through WinAnsiEncoding (ISO 32000-1 Annex D.2) by every method; characters dropped them, and lines and text returned C1 controls. A code WinAnsi leaves unused is its bullet (Annex D.2, note 3). The codes of Symbol and ZapfDingbats, which are not WinAnsi's, give no such characters, and those of the Wingdings fonts and Webdings are read as the arrows, numbers and signs they show. Reported by @karup (#3381).
- **A header row of boxes over a table is part of it.** A lone row of boxed header cells above the table's rows, with a title band between them or with other columns, was a one-row table of its own (#3433).
- **Group names over the columns of a table are kept.** The upper row of a two-level header was left out where the corner over the row labels is blank (#3434).
- **Captions under a row of pictures are text.** The captions of a figure's panels, with rules over or under them, were read as a table of one or two rows, split between words (#3435).
- **A label turned up the margin no longer breaks the columns beside it.** Where the page number stands over such a label, the page was read across its columns (#3466).
- **A subscript beside a denominator stays with its own base.** In a display equation, the index of a term next to a fraction was read as a superscript of the denominator and moved after it (#3436).
- **A glyph name with no known character is reported.** Where `/Differences` names a glyph by a name with no Unicode value, the text holds the base encoding's character, which may not be the one shown; a structured warning now says so (ISO 32000-1 §9.10.2). Reported by @karup (#3379).
- **Double-spaced text beside another column is a paragraph.** Each line of such a column was a paragraph of its own; a column of eight lines or more is now read whole (#3439).

- **An exponent, an index or a limit drawn in pieces stays with its base.** The rest of a sum's limit or of an index was left on a line of its own when its first letter was set on the line, and an exponent beside its own subscript was read with the next line.
- **A denominator wider than its numerator is read after it.** `∂xj` under `∂φ` came before it.
- **An index beside a tall brace stays with its letter.** The end piece of a brace over several lines was taken for a line of text, and an index level with it was read there.
- **A glyph a TrueType font's Unicode table leaves out is drawn.** Where an embedded font's (3,1) `cmap` subtable does not cover a code, its glyph is found through the (1,0) subtable or by its name in the `post` table (ISO 32000-1 §9.6.6.4); an empty box, or nothing, was drawn.
- **Large bullets stay on the rows of their items.** A bullet in much larger type than its text was read as a line of its own, and two columns of such items were read across.
- **A value written on a rule stays on it.** A value on a rule of underscores before a printed number, and a stamp over a contents line's dots, were read as part of what they stand on.
- **Annotations added to a page in separate steps are all kept.** A page read again from a `DocumentEditor` had the annotations of the file, without those added or removed since, so saving it a second time lost the earlier change.
- **Converting an edited document to PDF/A keeps the edits.** `document_editor_convert_to_pdf_a`, which the bindings call, converted the document as it was opened, under edits made for the original. The edits are now written first, and a conversion that fails, or has nothing to change, leaves the editor as it was.
- **C#: a document stays open while a call on it runs.** In optimised code the garbage collector could free a document that nothing referred to after the call began, as in `PdfDocument.Open(path).ExtractAllText()`, and the process crashed.
- **A redaction covers text however it was set, and works beside other edits.** Text state set in one place and used in another, copies of the content held elsewhere in the file, redactions a file brings itself, and edits made in the same session are all taken into account.
- **A signature check reports what the signature does not cover.** Changes saved after signing are held to the signature's permission in every update, each page a signature stands on is looked at, and a time stamp needs a time-stamping certificate.
- **A page's own markup is text in Markdown.** Tags and image marks printed on a page are escaped, not written as markup. A footnote is written in the syntax of its output: HTML no longer shows a linked footnote as `[text](address)`.
- **PDF/X-1a and PDF/X-3 files are identified by the keys their standards name.** The validator asked PDF/X-1a:2003 and PDF/X-3 files for `/GTS_PDFXConformance`, which PDF/X-1a:2001 alone has, asked all of them for XMP metadata, and did not notice a file that names another level.
- **Saving keeps the permissions of the file it replaces**, and turning a `Pdf` into bytes writes no temporary file.
- **PHP and Ruby: an object that owns a native handle cannot be copied.** `clone` and `dup` raise an error; both copies freed the same handle.

### Changed

- **R on Windows: a combination of Rust and linker that crashes is refused at installation.** Rust 1.101 and later need GNU ld 2.44 or later there; the message says how to install with an earlier Rust. The MinGW library for Go is built with Rust 1.100.1 for the same reason.
- **A bookmark split replaces no file.** The command line needs `--force` to replace one, and a split that fails leaves none of its files.
- **MCP server:** `extract` replaces a file only with `overwrite`, and `--root DIR` keeps every path inside a directory.
- **All bindings refuse a string argument with a NUL character inside**; it was cut there.
- **Dart and Julia look for a development build beside the package**, no longer relative to the current directory.
- **A lattice mesh shading with a row longer than its data is skipped.** The page is rendered without it.
- **Content repeated many thousands of times on a page is read up to a limit**, with a warning on the document that says what was left out.
- **The command line prints no control characters to a terminal.**

### Performance

- **Column detection looks at each strip of a page once.** Pages with aligned columns made about a quarter more allocations for each glyph than in 0.3.78 (#3438).
- **A page with a ruled table is read with less repeated work.** Such a page took about a third more instructions than in 0.3.78 for the same text; it now takes about 7 % more (#3151).
- **A PDF made from text, Markdown or HTML is laid out without building the font tables for each word.** 166 KB of Markdown took about 50 seconds; it takes a twentieth of one.

## [0.3.80] - 2026-12-22

> The 0.3.79 content, released with the license texts in every archive

The v0.3.79 tag was cut, but its release stopped at the license check before crates.io: the CLI, Go FFI and PHP native archives held only binaries. PyPI (`pdf_oxide`, `pdf_oxide_fips`) and Packagist received 0.3.79 from workflows of their own; crates.io and the GitHub release's downloads did not. 0.3.80 supersedes it everywhere.

### Fixed

- **Linux files load on glibc 2.35 and later.** The command-line programs, the `.deb`, and the C#, Java, Ruby, PHP, Dart and Julia libraries for Linux are linked on Ubuntu 22.04. The build machines had moved to a newer Ubuntu, whose files load on nothing older. Pull requests and the release now fail when a Linux file asks for a newer glibc.
- **The FIPS NuGet package carries its native libraries.** `PdfOxide.Fips` was published without any: they were staged where the project file does not look. The Linux (x64, arm64), macOS (x64, arm64) and Windows x64 libraries are packed now, and a pull-request check fails when one is missing.
- **Release archives carry the license texts.** The CLI, Go FFI and PHP native archives now include `LICENSE-MIT`, `LICENSE-APACHE` and `NOTICE`, and a pull-request check fails any release step that builds an archive without them.
- **A smaller crate.** The published `pdf_oxide` crate is 8.2 MB, down from 10.4 MB: unit tests live in `_tests/` directories that the package leaves out, the predefined CMap table is stored Brotli-compressed, and the CID-to-Unicode tables are compact binary files instead of Rust source. Behaviour is unchanged; a pull-request job builds the packaged crate and fails it above 8.5 MB.
- **Fixes found by the fuzz targets.** A document asked the same question twice answers the same: an object body unreadable at an offset the table does not hold no longer caches null over the object the table's definition gave. A page tree behind a cross-reference offset at or past the end of the file is read from the object's own header. A page-tree kid whose `/Type` is neither a page nor a page tree node is no page, and a structured warning names it; a page taken out of the tree does not come back as one. A saved file's new objects take no number the page tree already names. A Catalog rebuilt for a file that lost its own takes no number a page's `/Contents` or another reference still names. An object whose cross-reference entry says it is in use but cannot be read otherwise is found by its header, and an incremental save no longer leaves it out. JBIG2 regions over the decode budget or far larger than the page they are drawn on and JPEG 2000 codestreams declaring more tiles than they have bytes are refused before decoding. An XMP packet or an XFA template whose closing tag comes before its opening one no longer panics, and a whole one after a stray closing tag is read.
- **Every page of a tree that counts too few is read, once, and saved.** When the page tree root's `/Count` was smaller than the pages it holds, the pages past it were looked for by scanning the file, in another order: one page could read twice and another never, and a full save could drop one without an error. They are now numbered in the order the tree lists them. A content stream met in that scan is no longer taken for a page.
- **Damaged pages past the fourth are recovered.** An object whose own body is unreadable is read from the copy an object stream holds however many such objects a file has; 0.3.79 stopped after four. A damaged object read twice gives the same answer twice, whichever of its bodies recovery tried. One object numbered in the millions no longer makes a saved file a hundred megabytes of empty table. An incremental save of a file whose cross-reference table was rebuilt no longer depends on whether its warnings were read first.
- **The Node.js addon loads on the newest Linux systems.** On x86-64 the addon asked for an executable stack, which glibc 2.41 and later refuse to grant, so `require` failed there. The addon and Go programs that link the static library no longer ask for one. A Go program that sets `CGO_LDFLAGS` itself should add `-Wl,-z,noexecstack`, or run the installer again.
- **The CocoaPods package compiles.** Its C header is where the sources import it from, and the podspec names the frameworks and libraries the static library uses.
- Everything listed under 0.3.79 below is in this release.

## [0.3.79] - 2026-12-21

> About 1,800 changes over about 1,780 issues: speed and memory, rendering, text and tables, security, and all 19 language bindings

This release is grouped by area below; each line names the issues it closes.

Before release, v0.3.79 and v0.3.78 were run side by side over 3,257 documents (text, Markdown and HTML on up to twenty pages each, and a 72 dpi render of up to four), and every document whose output changed was read, not scored. No document loses words that the reading did not confirm as a correct change, and no page renders blank that v0.3.78 painted.

### Highlights

- **Faster and leaner.** Opening a large file needs about half the memory, a large content stream's peak drops from 2.24 GB to 406 MB, the first page of a long document extracts up to 5.7× faster, and dozens of quadratic paths on large or unusual pages are linear. Pages can be read, converted and rendered on threads sharing one document.
- **Reading order that follows the document.** Tagged pages read in structure-tree order on every surface; hyphenated words rejoin across lines, columns and pages; word gaps survive fonts that omit the space glyph.
- **Rendering per the specification.** Type 3 and embedded Type 1 fonts, text render modes, transparency groups, soft masks, shadings, overprint and separation plates were brought in line with ISO 32000-1, measured against reference renderers.
- **Tables.** More real tables found and far fewer false ones, merged and tagged cells kept whole, and one `table_mode` setting for Markdown and HTML.
- **Safer documents.** Destructive redaction removes images and form content in the region or refuses; sanitising removes scripts, embedded files and metadata everywhere they can hide; signatures verify against their own revision and certificate.
- **Hardened against hostile files.** Certificate (public-key) encryption, stricter decryption, bounded decompression and memory, and no hangs, panics or stack overflows on the crafted inputs found.
- **Bindings that behave alike.** The C ABI catches panics instead of aborting the host, every binding reports the core's error reason, reads are thread-safe, and native calls are batched.
- **OCR without native dependencies.** A pure-Rust OCR engine is the default; ONNX Runtime is opt-in.

See **Migration** below before upgrading: Rust 1.92 and Python 3.11 are now the minimums, and a few binding APIs changed shape.

### Migration

- **Rust:** the minimum supported Rust is 1.92 (was 1.88).
- **Python:** the minimum supported Python is 3.11; wheels use the 3.11 stable ABI, and 3.15 is supported.
- **Java, Kotlin, Scala, Clojure:** the `fyi.oxide:pdf-oxide` jar no longer bundles the native libraries; it fetches and verifies the one for your platform (#1386).
- **Swift:** `Package.swift` moved to the repository root, and the native library comes from pkg-config; depend on the repository root, not `swift/` (#2683, #3031).
- **Rust:** `PdfDocument::source_bytes` is a method, `doc.source_bytes()?`, not a field (#1414, #2661).
- **C#:** `PdfDocument.Pages` is a lazy `IReadOnlyList<Page>`; call `.ToArray()` for an array (#2536).
- **WASM:** `version()` returns `{ major, minor }` instead of an array (#2612).
- **PHP:** `PdfPage::mediaBoxNotYetSupported()` is gone; read `mediaBox()`, `cropBox()` and the other page boxes (#2578). The Composer package can be published from a split of `php/` (#1347).
- **Native library location (PHP, Ruby, C#, Go):** `PDF_OXIDE_LIB_PATH` / `PDF_OXIDE_LIB_DIR` take precedence over the packaged library, a library of another version is refused, `PDF_OXIDE_CDYLIB_PATH` is renamed `PDF_OXIDE_LIB_PATH`, and `PDF_OXIDE_SKIP_DOWNLOAD=1` stops every download (#2666).
- **Tooling:** the private corpus root is read from one variable, `PDF_OXIDE_CORPUS` (#2666).
- **Cargo features:** the `table-ml` feature is removed; it gated no code, so drop it from your feature list (#1555).

### Performance

About 190 speed-ups and memory reductions across opening, extraction, tables, rendering and conversion; many quadratic paths on large or unusual pages became linear.

- **Lower memory to open files** — `PdfDocument::from_bytes` no longer copies the whole file, halving the memory needed to open large documents; `PdfDocument::open(path)` reads by file offset instead of loading the file; an editor opened on an already-read document shares its bytes. (#1350, #2614, #2661)
- **Peak extraction memory** — A large content stream's peak memory drops from 2.24 GB to 406 MB, and a short document's first page no longer uses three times the memory of the previous release. Page caches share an 8 MiB budget instead of 24 MiB and count their full contents; running-head pages, hyphen candidates and span lists are stored compactly, and glyphs drawn far off the page are dropped during the walk. (#1414, #3084)
- **Bounded caches** — Global font and CMap caches are bounded by retained bytes, glyph outlines are capped per face and per process, form-XObject images are bounded by bytes, and the search index holds at most 16,384 pages and 256 MiB of text. Shared document caches fill once under concurrency and keep their budget. (#1421, #1451, #2022, #2025, #2658, #2659)
- **Document open and object parsing** — Pages are found through one resumable page-tree walk without loading earlier pages, and `/Count` cannot force huge allocations. Xref tables are read in place into a right-sized buffer, cached objects are shared instead of deep-copied, a structure tree no longer parses a whole object stream for one object, and CR-only files are read line by line. The lexer is linear in input size, content streams with unbalanced parentheses parse once, and Flate streams reuse a per-thread decompressor, cutting gigabytes of allocation on files with many small streams. (#1392, #1475, #2281, #2704, #3067, #3131, #3136, #3137, #3161)
- **Page lookup, merge and save** — Page reference lookups and `get_annotations` use a table built once, removing O(pages²) cost in editing, conversion and whole-document reads. Merging documents no longer costs quadratic page lookups, and saving sparsely numbered documents is no longer quadratic in the highest object number. (#1600, #2609, #2889)
- **Parallel reading** — Page ranges can be extracted, converted or rendered on threads sharing one document, and whole-document conversions accept a thread count. Threads sharing a document compute each page and each document-wide pass once, and read-ahead turns off when several threads read one document. (#1589, #2284, #2697)
- **Long documents and first-page latency** — Long documents are no longer read twice, and the first page extracts up to 5.7× faster; stripping running headers and footers is linear in page count. Reading the first page no longer records glyphs for every other page, per-page caches hold more pages so several API calls do not re-interpret a page, and whole-document and page-by-page reads walk each page once, reading each page-break seam with its page. (#1388, #1389, #1411, #1584, #1585, #2280, #2705, #3072)
- **Fewer passes and copies in text extraction** — Extraction borrows the page content stream instead of copying it (about 5% of `extract_text` time), and `extract_spans` walks the stream once instead of twice. Path-heavy pages parse paths once (about 19% fewer instructions), inline images and figure-page curves are skipped by text passes, pages with huge type extract as fast as ordinary pages, and pages build only the fonts their content selects. Form XObjects are drawn without copying page resources and cached across pages under layer filters, and `q` saves share unchanged style data. (#885, #2283, #2698, #2700, #2703, #2902, #3116, #3117, #3130, #3133, #3138, #3139, #3156, #3158)
- **Fonts and glyph decoding** — Font programs, glyph outlines and TrueType faces are parsed once per font instead of per page or per show, and fonts sharing one embedded program decode it once. ToUnicode and CID CMaps are parsed by a scanner instead of regular expressions (a large share of cold extraction) and keep sequential ranges as ranges. A glyph's Unicode text is decoded once per code, CID widths come from an indexed table, glyph names are read in linear time, and fast hashes replace SHA-256 and SipHash in font caches. (#1586, #3061, #3062, #3064, #3066, #3075, #3076, #3079, #3080, #3081, #3082, #3132, #3155, #3203, #3227, #3239, #3242)
- **Colour conversion** — Device CMYK text builds one colour transform per document instead of per page walk, ICC profiles compile once per document, and CMYK profile conversion interpolates instead of building a full 4D table. Text reads no longer build transforms for path colours, and indirect tint functions cache results. (#3071)
- **Reading order, rows and columns (quadratic cases)** — Many narrow or overlapping runs drawn at one point snap to rows in linear instead of quadratic work, and pages with one glyph per run finish promptly instead of taking minutes. Block ordering uses band indexes and a heap, lines drawn one glyph per show join in linear time, column search uses a spatial tree, and row snapping is memoised per page so text, Markdown and HTML do not repeat it; runs are moved instead of copied. (#1391, #1479, #2814, #3070, #3073, #3074, #3118, #3119, #3121, #3122, #3150, #3160)
- **Tables** — Table assembly is no longer quadratic when mapping cells to marked content, a ruling far from its table no longer inflates the cell index to hundreds of megabytes, and tagged tables spanning many pages use linear rather than quadratic memory. Cells find rules and neighbours through sorted indexes, Markdown and HTML convert long tables in linear time, page words are assembled once and shared, and table search is skipped on tagged, textless or rule-less pages. (#1091, #1103, #1480, #1601, #2701, #3026, #3063, #3110, #3112, #3114, #3115, #3120, #3123, #3151, #3154). Thanks @MattDavis00 (#3110, #3112, #3114).
- **Markdown and HTML conversion** — Markdown and HTML share one page layout, and repeated conversions reuse it. A page's annotations are parsed once, link and markup annotations are matched through an index, named destinations use a one-time name-tree index, form-field values are placed in N log N instead of N² time, and pages with filled form fields are ordered once. (#2976, #3083, #3124, #3125, #3126, #3153, #3157)
- **Tagged PDF** — The structure tree's `/ClassMap` loads lazily, structure elements are read without copying file bytes, and tagged pages share structure content and table elements from caches and are annotated in one walk. (#3069, #3159)
- **Rendering** — `q` shares the clip mask instead of copying it, zero-area fills skip rasterisation, and clips and transparency groups work within their own bounds instead of the whole page. Overprint diffs only touched rows, soft masks modulate only the painted shape, off-canvas paths are rejected early, Type 4 functions compile once, and separation plates with a page-sized clip render in about a second instead of minutes. (#1128, #1174, #1205, #1213, #1221, #1425, #1481)
- **Images** — JPEGs painted into small boxes decode at reduced scale, images drawn smaller than stored are scaled before RGBA expansion, and repeated forms, Type 3 glyphs, images and soft masks decode once per page. Image placement is found without full content parsing or loading images. (#1244, #1245, #1397, #2702, #3078)
- **OCR text layer** — OCR pages sort glyph positions and one-word-span lines once per line, and page labels are read once per document. (#3068, #3085)
- **HTML/CSS to PDF** — Each element's styles are computed once, each rule's selectors are parsed once (exposed as `QualifiedRule::selectors`), and CSS descendant selectors match in linear instead of exponential time. (#2080)
- **Content-stream numbers parse faster** — Number operands in content streams were parsed through a UTF-8 check and the general float parser, about 40% of the time on pages full of vector plots. They are now read straight from the bytes with the same result, and plot-heavy pages extract several times faster. (#2282)
- **Placed-PDF check once per page** — Deciding whether a page's placed-PDF layer should be skipped parsed the page and every form again, in both the span walk and the glyph-origin walk (about a fifth of the time on an image-heavy catalogue). The verdict is now reached once per page and kept for the document; a page whose placed forms cannot be measured still warns. (#3077)

### Text extraction, reading order and output

About 380 fixes and changes to character mapping, word and line building, reading order, headings, lists, scripts and Markdown/HTML output.

#### Words and spacing

- **A tall drop cap is not glued to the word on its baseline** — A drop cap three lines tall, its baseline on the third line, was glued to that line's first word as a cross-font word, and pulled the word up to the first line with it. A run more than twice the size of its neighbour spans lines and is not glued to it; the drop-cap rule reads it where its first line begins. (#2260)
- **A hyphen kerned into the word before it takes no space** — A hyphen drawn a point and a half inside the last letter of the run before it was taken for a width-table artefact and given a space (`Two -Step`). In a font with real metrics such an overlap is the font's kerning, and the compound reads whole.
- **Words are not split or glued at drawn seams** — A space the next run is drawn over parts nothing (a value and its unit symbol in two fonts read with a space); a blank run lying under a line no longer splits a word drawn in two runs (`e ffort` for `effort`). In HTML a heading's word drawn in two touching runs takes no space (`How ’s`), a raised script set on from its base takes none either side (`X <sup>2</sup> Y`), and a line of code ending in a hyphen is no longer joined to the next inside `<pre>`.
- **A word after a subscript joined to an italic letter keeps its space** — After a subscript joined to its italic base, an upright word a small gap on was glued to it (`a1and`): the gap was judged in the base's em, where it is under a word space, and not in the subscript's, where it is over one. A change of slant there now sets the gap in the subscript's em; a letter in the same slant after it (a product of variables) is read as before.
- **A large name or a one-letter word beside smaller lines keeps its word gap** — A form's name of several glyphs set large beside two smaller lines was taken for a drop cap and glued to the next word, and a one-letter word set well off its line lost its space: only a single letter is an initial, and only one tucked within half an em reaches its word.
- **Word gaps made by spacing are kept** — A word gap made by character spacing a rounding hair short of a space glyph, a space widened by word spacing past the next word, a space overdrawn by the same font's next word, and a space before a word in another face were lost; a space is dropped only between two subsets of one face, where a value's unit is drawn over it.
- **Word pieces of an invisible text layer read whole** — In an OCR text layer whose word pieces overlap each other's letters, the pieces read as one word again (`Lead`, not `Le ad`); drawn labels and rules keep their spaces.
- **Word gaps** — Word gaps are kept for fonts whose widths omit the space glyph (such as TeX subsets), identity-encoded fonts, wide character spacing and spaces mapped to U+0000. Justified lines, `Tm`-sized text and pieced numbers like `3.4` no longer gain mid-word spaces. (#1301, #1321, #1650, #1669, #2094, #2133, #2170, #2262, #2318, #2391, #2447, #2448, #2936, #2945, #3034, #3087). Thanks @Tsafaras (#1323, #1556, #3087).
- **Geometric word segmentation** — Word splitting follows the drawn page and each script's rules instead of letter-case, spelling, email, URL or citation patterns, whose switches are deprecated. Kerned multi-run words, OCR fragments and `TJ`-positioned runs read whole. (#1331, #1551, #1561, #1837, #2436, #2468, #2642, #2644, #2646, #3051, #3108). Thanks @schelip (#1551).
- **Word-gap thresholds in the right units** — The word-boundary tiebreaker estimated a glyph's width from the string's byte length, and the adaptive `TJ` word-break threshold was in points while `TJ` numbers are thousandths of an em, so a small kern could split a word. Widths are now estimated per character, and the threshold is in thousandths of an em at every font size. (#2445, #2446)

#### Lines and line breaks

- **A soft hyphen after a space joins no word** — A soft hyphen drawn after a run that already ends in a space was taken as a line-end hyphen seam and glued the next line's first word to the word before the space. A run ending in whitespace now opens no seam.
- **An author line broken by an icon stays one line** — An author line with an icon after a raised affiliation number was split at the icon, and the next author line was read between its two parts. A run that opens with closing punctuation, in any script, goes on with the run before it on its line; across a white corridor only after a raised affiliation number, within an icon's width.
- **A wrap after a slash closes** — A line that ended in a syllable break inside the last of two words joined by a slash (`input/out-` / `put`) kept its hyphen in plain text, as if the pair were a web address. Only a scheme, a `www.` or root-slash start, or a dotted host before the first slash marks an address now.
- **A soft hyphen ending a tagged line closes** — Plain text of a tagged page kept a word broken at a soft hyphen in two halves on two lines (`inspec` / `tors`); the wrap now closes at the seam, as on untagged pages and in Markdown and HTML.
- **An author line broken by an icon reads as one line** — An author line broken by an icon's width after a raised affiliation number was read as two lines with the next author line between them: the icon's gap is bridged only after a raised script, and the superscript snap had already set the number's baseline down onto its name's line, so none stood raised. The script is now told by the baseline it was drawn on.
- **A line-end hyphen inside a web address, or inside a part of a compound the page draws, is kept** — Plain text kept a URL's hyphen only in Markdown; it now keeps it in text too. A wrap at `fetch-garden-` / `time` beside a drawn `store-garden-state` keeps its hyphen in text and Markdown.
- **Line heads and accents** — A line's first glyphs (a subscripted variable, `(γ₁`) are no longer read before the line above when that line is indented; a spacing accent is composed only with a letter drawn under it, so `dell´asta`, `patient´s`, `solar˙model`, a regex `[ˆa]` and a backtick in code stay as drawn while TeX's `Poincaré` still composes.
- **Hyphenated line wraps** — Words broken at line, column and page ends rejoin in any script on every surface, while hard hyphens of compounds are kept when the text or the tag tree proves them. Digits, citation superscripts and soft hyphens in the seam no longer break the rejoin. (#1095, #1239, #1254, #1412, #1448, #1649, #1786, #1787, #1793, #1807, #2168, #2198, #2316, #2433, #2435, #2803, #2806, #3092).
- **Runs, lines and duplicates** — Indented lines under tight leading, overlapping runs below a line, character-spaced runs and `Tj` runs interrupted by `TJ` arrays keep their place. Repainted prefixes are read once, while words drawn twice from one point in two directions and text under 4 pt are no longer dropped as duplicates. (#1336, #1391, #2167, #2273, #2515, #2729, #3109, #3347, #3350).
- **`/ActualText` keeps its line whole** — A run replaced by `/ActualText` broke its visual line into several output lines, separating contents entries from their page numbers. The line now stays whole. (#1420)
- **Widely spaced lines and indented paragraphs** — In text, Markdown and HTML, double-spaced lines or a scan's widely spaced text layer became one paragraph per line, and paragraphs marked only by an indented first line ran together. Line spacing is now judged against the page's own line pitch, and an indented first line after a short line that ends a sentence opens a paragraph. (#3004)

#### Reading order and columns

- **A line drawn in kerned pieces stays in place** — A line drawn a glyph or two per run, each run started a point inside the last and repeated on every page, had a piece taken for an overlay drawn over the text and moved to the page's end (`t -harbour…`, with `ide` alone at the bottom). One run after another on one baseline, in one size, overlapping by a fraction of an em, is the line's next piece.
- **A centred line cut at the gutter reads whole** — A centred address line above two columns, drawn in runs that touch across the gutter, had its second half read as the right column's first line and printed at the page's end. Runs that touch are one line on a row centred on the gutter and set in from both text edges.
- **Markdown and HTML find a page's columns as the text surface does** — The converters looked for a page's columns with a turned margin stamp and a watermark still on it. The stamp's stored box, laid along x, hid the columns: a left-column paragraph was read inside a right-column word, a two-column reference list was interleaved, and a column's last lines were mixed with a bullet beside them. They are taken out first and read after the page, as on the text surface. (#1469, #2257, #2267)
- **Headings over two columns open their columns** — Two section headings set on one line, each centred over its own column, were both read before either column (`1. FIRST PART 2. SECOND PART`). A heading over one side's column, within a paragraph's gap of its first line, now opens that column; a running head in two pieces across the page stays one line.
- **A column opening beside a figure reads after the other column** — On a two-column page whose left column opens with a figure, the right column's first paragraph was read inside the figure's labels; it now follows the left column, and a word broken across the columns reads whole.
- **An overfull column line stays in its column** — A left-column line set overfull, its last word's box ending against the right column's first word on its row, was read as one line across both columns (`sailfield`) in text and Markdown. When both runs start where their columns' lines start, the line is no longer stitched to the next column's line; the white corridor the row interrupts is one corridor, which the line reaches into without crossing (a divider set in the corridor still parts it); and read by columns, such a line ending against the next column's first word is no band across the page.
- **A citation at a line end stays on its line** — The promotion of a table's stub labels to the top of their rows ran on pages with no table, and took a coloured citation number and the rest of its line at the right margin for a label: the reference was read lines early, apart from its sentence. It runs only where the page has a table again.
- **A table of figures no longer makes a two-column page one table** — On a page of two prose columns under or beside a table of figures, the table's rows outnumbered the lines of columns set a few points off each other's baselines, and the page was read as one table: its two columns were joined line by line across the gutter. The prose around such a table is now read column by column, and each row of a table standing across the gutter is read across.
- **A column's longest line is not a band across both columns** — A line of the left column that runs past the gutter's middle but stops short of the right column is read in its column; read as a full-width band, it cut the left column in two and put the right column's first lines between the halves. A caption or title centred on the gutter still reads across both columns.
- **Column detection** — Two- and three-column pages read down each column with narrow, unequal or pica gutters, full-width tables, inline mathematics, sidebars and irregular run splitting. Headlines and banners spanning columns are read by band, and false gutters in titles, captions and charts are refused. (#1271, #1319, #1410, #1524, #1527, #1532, #1533, #1536, #1537, #1538, #1542, #1545, #1646, #1791, #1792, #2093, #2156, #2442, #2516, #2517, #2714, #2921, #2970, #2978, #2982, #3003, #3095).
- **Page reading order** — `ReadingOrder::ContentStream` returns spans in drawing order and the choice reaches the C ABI. Paper title blocks, unruled tables of figures, grids of short labels, ruled tables, bibliographies, footnote blocks and right-aligned value columns read in their natural order. Tagged scans with unmarked OCR layers read by column, and skewed or drifting OCR lines stay one row. (#1170, #1187, #1292, #1300, #1302, #1315, #1353, #1471, #1541, #1608, #1610, #1806, #2185, #2195, #2256, #2276, #2279, #2481, #2950, #2983, #3021). Thanks @asarkhipov (#1610).
- **Centred lines drawn one text object each read in order** — Centred lines in an imprint block, each drawn as its own text object, were swapped in pairs and joined across the break (`AmericaNew`); they now read in page order as separate lines. (#2692)
- **Reading-order edge cases** — `extract_spans` moved rotated table headers inside the body to the end of the page (only margin stamps move now, as in `extract_text`); words of one line in an article bead with slightly different baselines read in order; and a line whose runs straddle a 3 pt band boundary is no longer split. (#2810, #2812, #2813)

#### Headings

- **A wrapped title is one heading** — A title broken over two or three lines at its own leading (after a colon, or in a column narrower than the page) came out as one heading per line, because the continuation asked whether the next line's first word would have fitted before the page's right edge. A flush-left line now continues the heading when the line above fills a good part of its column's measure (the lines that start where it does), and the pitch window reaches to under 1.4 em; a stack of short separate headings stays separate.
- **A line in the page's paragraph style is no heading** — On a page where more runs of a smaller size (a grid of short cells, small notes) set the base a fifth under the prose, a one-line note, a paragraph's last line or a link run in mid-line set in the prose's size and weight was made a level-three heading. A regular-weight run in a style the page sets its paragraphs in — lines whose sentence runs on into the next at their left edge — is body text wherever it stands, in Markdown and HTML.
- **A lone line a little over a large body is a heading again** — Against a 17 pt body a 20 pt regular line standing alone fell under the ratio a heading needs (1.2), and lost the level it had. A regular line 1.1 to 1.2 times the body that is a block of its own (more than one and a half body sizes clear above and below, only its own size on its line) is a level-four heading.
- **Headings: stacked titles stay apart, a lone label is no heading, run-in text goes on in its size** — Two stacked titles each closing a sentence or a question were merged into one line and lost their heading; a line now continues a heading only when the next word would not have fitted in its column or after a colon. A lone regular line a tenth to a fifth over the body is a heading only when it also steps two and a half points or more over it (a figure label, a running head, a form value a point over is not). A heading's own second run up to a quarter over the body is no text after a run-in label unless the next line goes on in its size. Contents leaders are any mark repeated three times or more, with the page number in the same run.
- **Wrapped numbered items and hanging-indent titles** — A numbered item whose first line fills the measure is no longer taken for a heading, and a section title wrapped under its text past its number stays one heading.
- **Outline entries that are paragraphs stay paragraphs** — A document outline that names whole paragraphs no longer turns them into headings; outline titles set apart by size, weight, small capitals or a section number still are.
- **Stacked titles and wrapped titles in HTML** — Two stacked titles that each close a sentence or a question are two headings, a title wrapped after an initial stays one, and the rest of a web address broken at its dot is no longer taken for a numbered section title.
- **A display title stays one heading** — A title wrapped over several lines at its size was demoted for its length once joined, and one tagged as a paragraph a line was split into a heading per line; a wrapped title is held to a longer length only, its wrap told by its size, leading and alignment on both Markdown and HTML.
- **Headings** — One tagged heading element is one Markdown heading over every line it wraps to; a large title stays a heading when a run of its own size follows on its baseline (only body-sized text after a label makes the line a run-in label).
- **Headings and paragraphs** — Headings are found in small-print and large-body documents, wrapped titles become one heading, and body lines, pull quotes, bylines and contents lines stop being headings. Section numbers in any script open headings, drop caps join their word, and paragraphs break by the page's line pitch. Contents pages read as whole entries, with leader-dot columns not taken as tables and page numbers kept with titles. (#1214, #1788, #1789, #1815, #2186, #2192, #2193, #2197, #2265, #2434, #2441, #2474, #2690, #2711, #2918, #2933, #2934, #2942, #2943, #2946, #2952, #2981, #3004, #3091, #3094, #3096).
- **Section headings** — Same-size bold or small-caps numbered section titles never became headings, heading levels shifted from page to page because the base size was measured per page, and datasheet section titles came out as bold text while labels became headings. Heading sizes are now judged per document, numbered same-size titles are recognised, and the document outline informs heading choice. (#1812, #1863, #2277)
- **Headings decided by layout, in any language** — English function-word lists, a title-case ratio and journal keywords no longer decide headings, page furniture or units, and heading length is counted in characters (display columns), not bytes, so a Chinese or Cyrillic heading is no longer refused as too long. Large titles are headings whatever their number form or last word; one tagged heading wrapped over two lines stays a heading; HTML keeps tagged headings when `detect_headings` is off, as Markdown does; Markdown and HTML apply one rule to untagged lines; a wrapped title-case heading is one heading in Markdown; and a body paragraph opening with a decimal number, or a bold label followed by body text on its line, is no heading. (#2438, #2439, #2827, #2828, #2829, #2830, #2835, #2837, #2909)

#### Lists, contents pages and references

- **A numbered contents entry is no heading** — A contents entry with a section number, whose leader dots or page number stand on its baseline, was made a level-two heading when its leader began past the page's centre and was read on a line of its own. A numbered run with only marks (dots, a page number) after it on its baseline is an entry pointing at its section, in Markdown and HTML.
- **Tagged numbered lists keep their numbers in HTML** — An item whose body opened with a blank run before its drawn `1.` opened the list as a bullet list and dropped the numbers; a list whose first item tagged its number as a label and whose next item drew its number in its body lost the first number. Blank runs open no item, and a list that numbers its items takes a drawn number as the item's marker.
- **A contents entry is no heading** — Contents entries whose leaders are drawn one dot to a run, whose title ends in a symbol or mark set against it, or that are set large (a part's line) were written as Markdown and HTML headings; a page's contents entries are told from their leaders or page numbers by one index of the page, bounded on crafted input, and each numbered entry, or one refused as a heading, opens its own line while a wrapped entry's lines stay together.
- **Reference keys in a column read with their entries** — A reference list whose keys (`[9]`) stand in a column a gutter left of their entries had every key read before every entry; each key now reads at the start of its entry. Markers and keys are matched to their lines by position, and a marker already read with its line keeps its place.
- **Terms and their descriptions read row by row** — A list setting each term and its description on one line with a wide space (the description starting where the term leaves off) was read as two columns, every term before every description; it now reads term by term in text, Markdown and HTML.
- **Contents entries are no headings** — Contents lines whose leaders were left mostly undrawn, or whose page number follows the title closely without leaders, are written as lines of the contents, not as headings.
- **Lists** — Nested bullets, hanging bullets, tagged items with separate labels and Symbol/Wingdings bullets become proper list items with one marker. Lists numbered in Arabic, Persian, Hebrew, Devanagari or full-width digits are recognised, and HTML keeps starting numbers and letter or roman markers. (#1554, #1562, #1648, #1839, #2169, #2187, #2266, #2269, #2270, #2287, #2713, #2718, #2937, #2944, #2984, #3037).
- **A list item's trailing number stays in its item in HTML** — HTML split a number at the end of a list item into a separate paragraph. The continuation now stays in the item. (#2163)
- **List nesting** — A bullet note under a numbered item keeps its own list kind, Markdown indents a child to its parent's content column, an item's depth survives a long item before it and four levels of indent, lettered items (`a)`, `b)`) each open their own block, and only a run that opens its line can be an item's marker. (#2824, #2825, #2831, #2836)
- **Contents pages in Markdown and HTML** — A page number set flush right after a short title stays on its entry's line instead of making a paragraph of its own, and entries ending in leader dots at ordinary leading are separate lines, not one paragraph. (#2972)

#### Formulas, scripts and fractions

- **A large operator reads in its formula** — A summation or integral sign set in a math extension font, whose glyph box hangs below the baseline, was boxed by that declared box and read on a line of its own, away from its formula. Its run is now boxed on the glyphs' ink, measured from the embedded font program, so it reads on the line it stands on; braces, accents and blank delimiter pieces keep their place.
- **A stacked fraction reads numerator first; a subscript stays with its base** — A script with no base to its left was prepended to the next run even when it was half of a stacked fraction or trailed a host ending where it begins: a numerator was read after its own denominator (`< 1/4` read `< 41`, `1/2(1 ± i)` read `21(1 ± i)`) and a subscript set back into its italic base moved to the punctuation after it. Such a script now leads no run.
- **Subscript digits read alike, and lowered once in HTML** — Of two subscripts of one shape on one line, one was rewritten as a subscript character and the other left plain: the second's base run opened with a space drawn at the script's level, and a subscript before a space or punctuation was asked for a letter after it as a footnote callout is. A lowered digit now needs only the base it is set on (starting within a third of the base's em), measured from the line's baseline when the base reports the script's level; a digit ending a script of other glyphs (`t−1`) is left as drawn with them. HTML writes the plain digit inside `<sub>`/`<sup>`, where a subscript character was lowered twice.
- **A small fraction in a line reads its numerator first** — A fraction set in a line as one run over one run, its denominator centred under the numerator and drawn a hair further left (a producer's rounding) or wider than it, was read denominator first (`5 3,` for three fifths). The numerator is read first now, on the line or broken from its denominator as other readers break it.
- **A script overlapped by the run beside it takes no space** — A subscript set under a superscript joined to its base, and a raised marker the comma after it is drawn over, were read as two labels drawn across each other and took a space in plain text (`xq 2,`, `Name3* ,`). They are read as one token.
- **A footnote's subscript stays with its base** — Markdown and HTML joined a footnote definition's runs with a space between every two, so a formula in a note read `H 2 O` and a hyphenated compound `KQ -Ledger` where the body and the plain text read them whole. A note's runs now meet with a space only where the body's runs would: a word gap, a space drawn at a run's edge, or after the note's mark.
- **A brace drawn across lines is a word apart** — A brace drawn ten times the text's size beside a stack of lines was glued to the word before it: the gap was measured in the brace's size, as the gap before a sign after a script is. A sign more than two and a half times the run before it is no base of that run, and the gap is measured in the smaller run.
- **A fraction's numerator drawn in pieces stays whole on its line** — A numerator set a space after the relation before it and drawn as several runs had only its first pieces moved onto the line; the rest stayed raised and was read with the line above (`2(` here, `d+1)` there). It is moved onto its line whole, except over a denominator that carries a script of its own, which keeps the reading it had.
- **A fraction under a tall radical sign stays beside it** — A fraction set under a radical sign hung from above the line, each half carrying an index of its own, had its numerator read as the sign's subscript: the numerator's index was left alone at the start of a line of its own and the line broke there. Two runs of one size stacked on one side of a run's baseline, each with a script of its own, are no longer read as that run's scripts; the limits of a sign, which carry none, are read as before.
- **A limit over a sign keeps its order** — An upper limit drawn in pieces over a summation sign, its first piece overlapping the sign less than the rest, had that piece read on the sign's row and after the rest of the limit (`-mn` for `n-m`). The pieces of one run drawn on one baseline, each beginning where the last one ends, are now read on one row.
- **A glyph far smaller than its line is no script** — A pin's number drawn a tenth of a point high beside a label was written as a lone subscript; a run under a third of its line's size is left as drawn.
- **A text subscript reads the same at every occurrence** — A digit set as a subscript of the letter before it (a chemical formula's `2`, a resistor's index) is judged against that letter, not against the largest run in its band: one drawing of `H₂O` read `H₂O`, `H2O` or `H²O`, and `R₁` read `R¹`. Raised numbers such as citations are read as before.
- **A subscript under a superscript stays on its line** — When a superscript was moved onto its base's line and joined to the base's run, the subscript stacked under it began inside that run and was set on a row of its own: it was read as a line of its own or glued to the next word (`pre-` + `k` read `prek`). It is now a script of the part of the run it begins at the end of, and the stack reads on its line.
- **Sub/superscripts and mathematics** — Sub- and superscripts stay beside their base and attach without a space on every surface, including `Ts`-raised runs and stacked limits. Fractions read numerator first, displayed equations stay in their column, and raised digits in expressions are not taken as footnotes. (#1531, #1535, #1563, #2194, #2259, #2274, #2454, #2730, #2947, #2951, #2953, #2989, #2990, #3007, #3097).
- **Text after a subscript is kept in Markdown and HTML** — `to_markdown_all` dropped the rest of a line after a subscript, which `extract_text` kept; Markdown and HTML now keep it. (#2695)

#### Labels, notes and margins

- **A form's box numbers are no footnotes** — A form's small box number beside a field became a footnote mark (`[^12]`) linked to the row of boxes at the page's foot, which opens with the same number. A foot line where two more numbers of the mark's size follow along it, each before a larger field value, is a row of box labels, not a note.
- **A turned label is no script of the text beside it** — A weekday label turned up a table's margin, set smaller than the cell text on its row, was prepended to that text as its script (`TueCalm day`). A run on another writing axis neither hosts nor leads a script.
- **A figure's panel label stays out of a column's line** — A large panel label just past the gutter, its baseline between two lines of the left column, was read into the column's line and cut a hyphenated word (`sea- a.` / `wall`): the gap at the gutter was measured in the label's large size. It is measured in the smaller size of the two runs that meet there.
- **A turned label drawn in pieces reads whole in place** — An axis label turned up the page, drawn one glyph per text object inside the upright text's width, was read in place with its glyphs sorted as upright rows (`) Q(`). The runs of one turned line are joined into one run before the page is read.
- **A margin note is read after its line** — A note set small in the margin beside a line was read at the line's start and taken into the word the line above broke (`hand-` + a note `index` gave `handindex`); a figure's label on the line's baseline was joined the same way. The note is read after its line, and a run of another size never continues a hyphenated word.
- **Row labels read with the lines they label** — A table's row labels, a contents page's section numbers or a list's bullets, standing a gutter's width before the lines they label, made a block of their own, and on a page read block by block every label came before any of the lines (a class column, then all the catalogues). A block of two lines or more, each line short (ten ems at most), at most half as wide as the block to its right and set within four ems of it, with no gutter and no other block between them, each of its lines on the baseline of a line of that block, is now read in it, line by line. Longer labels count only where they run ragged or are all of one width (dates, codes), so a narrow column of prose stays a column of its own.
- **Raised affiliation numbers read with their lines** — A column of raised affiliation numbers beside their lines was read as one block before the lines; each number now reads before the line it marks, while a formula's digits and written scripts stay where they are. (#1314)
- **Margin notes no longer split hyphenated words** — A short note set small in the margin beside a line ending in a hyphenated word was read between the word's two halves; it now follows the line that completes the word.
- **A line-number gutter stays out of the prose** — A column of line numbers beside the text was interleaved into the prose and split words. It is now kept apart. (#2177)
- **A repeated overlay stamp stays out of the sentences it crosses** — A watermark stamp repeated on every page was glued into headings and sentences, and on larger stamps written as a top-level heading mid-paragraph; it is no longer merged into the body text flow. (#2712)

#### Tables in text output

- **White boxes behind text are no table** — Filled white rectangles drawn as paper-coloured backgrounds were read as cell rules, and the prose over them came out as a table of one-cell rows. A white fill-only rectangle over no earlier coloured fill paints nothing visible and now bounds no cell.
- **A heat map's lightest rows and a line-item table's white rows bound their cells** — A white box over nothing coloured is taken as unseen, so that a word processor's shaded lines make no table; the same test took a heat map's lightest cells (0.985 grey) and a line-item table's white cells for unseen, and a table's first row fell out of it while the next group's label was read into a cell, or a wrapped description split into a row of its own and the totals below were pulled in. A white box that stands in a row of boxes, and whose column of boxes, stacked edge to edge, reaches a coloured box of its width standing in a row of boxes too, is a cell of the grid the page draws and bounds its cell again, however many white rows lie between it and that header. A box alone in its row — a callout's body under its title bar, a paragraph's shaded lines — still bounds none.
- **A table beside a figure takes no column from it** — Where a table's rules do not cross, the grid is projected from every column rule across every row rule; column rules up to half the page's width away were kept, and a figure's nearly upright strokes beside a small table made the figure's labels cells of the table. A column rule is now kept only within the extent of the row rules level with the column rules, taken together, give or take a tenth of it; a running head's rule across the page does not widen it.
- **A table cell's runs read in their line order in Markdown and HTML** — The runs of a ruled cell were handed to Markdown and HTML ordered by a row band of each run's box; a run that took in a lowered subscript reported the script's lower box and fell into the band below, so a title's `(T` with its subscript came after the rest of the title. A cell's runs now follow the line order its text is read in.
- **An unshaded row's middle cell keeps its text** — In a table shaded a row at a time, an unshaded row between shaded ones draws no box, and where the row above spans two columns with one box the unshaded row's middle cell had no corner of its own: its text was left out and read after the table. A run standing between two cells of its row, in a column whose edges the rows above and below draw as sides of their cells, is now that cell; a stamp in open space between a form row's boxes stays out.
- **A wrapped column heading is continued in its own column** — In Markdown and HTML a table's column heading wrapped at a hyphen was joined to the first heading of another column read after it (`Harbour-it-Ledgerle`). A line broken at a hyphen is continued only by a line in its own column, judged from where the broken line starts; when another column's line is read next, the paragraph ends there.
- **White rows under a header bar drawn across their columns bound their cells** — A white box was a cell only when its column of boxes reached a coloured box of its own width; a line-item table whose header is one dark bar across all its columns, or a header cell spanning two of them, left its white rows unseen and its wrapped descriptions split into rows of their own. A coloured box drawn across a white box's column and the column beside it now heads both. Where a table's rules do not cross, a row rule sets the column rules' reach only if it also runs across a column rule, and with none level only the row rules within one table height count; only the column rules within reach of the table's own row rules (a running head's rule across the page aside) say what a column rule's length is, and a rule down a page's gutter, many times as long, is no column of a small table.
- **A turned label reads whole, once, in its table cell** — A table's header row of labels turned a quarter read one label's last word onto the next label's first (`ab` + `cd` as `abcd`) in text, Markdown and HTML: the table path laid each word of a turned run along x from the run's start and turned it about its own corner, which put the second word across the next label's line. A turned run's words a word space apart are now one cell's text, placed where the run is drawn, and the label is read once.
- **Rows of a table or a right-aligned column stay apart** — Figures from adjacent rows of a right-aligned numeric column, or from rows of a table read in structure order, were fused into one token such as `13,286753`. Each row is now its own line. (#1086, #1404)

#### Tagged PDF and hidden text

- **Paragraphs under a title element are paragraphs** — A tagged document whose title element wraps its sections (grouping elements holding paragraphs) came out as one heading in HTML and a heading per paragraph in Markdown. A grouping element nested in a heading starts content of its own.
- **Lines replaced by their actual text keep their breaks** — A tagged paragraph whose lines each carry an `/ActualText` replacement, set at under 1.2 em of leading, was read as one line with each line's last word glued to the next line's first. A replacement whose glyphs wrap back to the margin starts a new line, as the glyphs themselves read.
- **Tagged reading order** — Tagged pages read in structure-tree order on every surface (text, Markdown, HTML, word lists), including `/Suspects true` documents, single extracted pages and `ReversedChars` text. Structure roles stay in their own content stream, `Private` elements are omitted, and HTML follows the structure tree for headings, lists and paragraphs like Markdown. (#994, #1299, #1415, #1642, #1644, #1855, #2180, #2302, #2305, #2317, #2476, #2489, #2826, #3045, #3069).
- **Running headers, artifacts and hidden text** — Running heads and feet are removed on odd and even pages, with Roman page numbers via `/PageLabels`, and `PageReadOptions` allows pure per-page reads. Clipped text is dropped consistently and flagged, and annotation text follows the renderer's hidden-flag rules. (#794, #795, #1118, #1123, #1463, #1790, #2264, #2285, #2320, #2415, #2697, #2807).
- **Layers declared as page chrome are chrome** — An optional-content group whose `/Usage /PageElement` marks it as a header, footer, background, foreground or logo was read as body text. It is now treated as page chrome. (#2303)
- **Tagged language and writing direction reach HTML** — `/Lang` and `/WritingMode` on structure elements were parsed but unused. HTML now writes `lang` where an element's language differs from the document's and `dir` from the declared writing mode; an invalid language tag is dropped with a warning. (#2292, #2298)
- **Tagged pages with untagged parts** — A tagged table or form whose rows cross a gutter keeps its structure order in Markdown and HTML, as in `extract_text`; unmarked columns on a tagged page read column by column, and form-field values take their place in the structure instead of moving to the end of the page. (#2808, #2809)

#### Right-to-left, CJK, rotated text and character mapping

- **A numbered glyph name past one byte is no character** — A `/Differences` glyph named by a four-digit number was read as the decimal code point and came out as a letter of an unrelated script. A decimal name is read as a character code only up to 255, the range of a simple font's codes.
- **Right-to-left text** — Right-to-left lines take their direction from the first strong character, keep embedded Latin, numbers and other scripts in order, and are not reversed twice when already logical. Right columns read first, Arabic presentation forms fold to base letters, and HTML sets `dir`. (#330, #1109, #1526, #1528, #1832, #1838, #2137, #2160, #2175, #2263, #2440, #2706, #2805, #2913, #2992).
- **CJK and vertical writing** — Ideographic two-column prose and vertical Japanese, Mongolian and Phags-pa text read column by column without spurious spaces. Korean keeps its word spaces, letter-spaced Chinese and Japanese does not, and wrapped CJK lines join without an inserted space. (#1530, #1835, #1840, #2202, #2219, #2390, #2457, #2472, #2477, #2731, #2736, #2811, #2907).
- **Indic and other complex scripts** — Word gaps never split a syllable, fixing Gujarati, Odia, Lao, Myanmar, Tibetan and Hindi words; Indic vowel signs stay in their word. Sentences, reference numbers and number separation follow any script's punctuation and digits. (#1836, #2145, #2147, #2443, #2444, #2804, #2911).
- **Rotated and mirrored text** — Rotated pages, including `/Rotate 180` and flipped pages (`Tm × CTM`), read upright with correct boxes for characters and words. Rotated margin stamps and axis labels stay separate from the body, read whole and come after it. (#806, #989, #1144, #1145, #1209, #1242, #1298, #1325, #1416, #1523, #2132, #2136, #2181, #2432, #2938, #2939, #2940, #3060). Thanks @ankursri494 (#2176, #2258, #3060).
- **Character mapping and accents** — ToUnicode-mapped Latin-1 runs are not re-decoded as UTF-8, undefined control codes produce no text, and `/ActualText` replaces the glyphs it covers, also under `'` and `"`. Separately drawn and TeX accents compose with their letter and keep it on its line. (#1406, #1407, #1473, #2183, #2220, #2242, #2254, #2458, #2932, #2948).
- **A percent or currency sign stays with its number in right-to-left text** — In a right-to-left paragraph, `50%` came back as `%50`. A sign touching the digits now stays with its number. (#1101)
- **Pages mixing vertical and horizontal writing** — The vertical-writing vote counted spans instead of characters, and a page mixing vertical and horizontal text was read in one order throughout, so folios or sidebars came out reversed or interleaved. Such pages are now split into regions, each read in its own direction. (#1833, #1834)
- **Spaceless scripts are not read as one-word fragments** — Structure decisions counted whitespace-separated words, so Chinese, Japanese, Thai and similar text was taken for fragments and tables of it were rejected. They now use Unicode word segmentation and measure lines in em. (#2437)
- **East Asian text classified alike everywhere** — Six separate checks for Chinese, Japanese and Korean characters disagreed on Hangul and full-width forms. One definition (ideographs, kana, Hangul, CJK punctuation and full-width forms) now serves every pass. (#2466)

#### Markdown and HTML output, links and form fields

- **Markdown and HTML output** — Markdown escapes literal asterisks, backslashes, tildes and block syntax, emphasis is valid CommonMark, code fences stay clean, and a line of a single `|` no longer panics. Tagged alt text, notes, quotes, ruby, underline, alignment and markup-annotation decorations reach Markdown and HTML. (#1064, #1431, #1549, #1803, #1809, #1816, #1856, #1857, #1858, #1861, #2140, #2178, #2182, #2184, #2253, #2288, #2295, #2299, #2300, #2304, #2398, #2421, #2726, #2941, #3024, #3103). Thanks @dunnkers (#1639, #3103).
- **Links** — Adjacent link annotations with one target make one Markdown link, wrapped URLs stay one link, and anchors cover only the linked glyphs, extended to whole words. HTML links internal destinations to `#page-N` anchors. (#1333, #1453, #1612, #1647, #1860, #2378, #2459).
- **Form field values** — Field values appear on their labels' lines and in their columns on every surface instead of after the page text. Radio groups mark only the selected option, unchecked boxes read `[ ]`, and HTML gives values an `aria-label`. (#1794, #1797, #2119, #2120, #2121, #2172, #2296, #2306, #2321, #2380, #2420, #2754, #2780, #2781, #2910, #2931).
- **Monospace code blocks** — Fixed-pitch text was reflowed before being fenced, losing alignment and row structure, and Markdown clean-up passes rewrote the contents of code fences. A fence now holds one printed line per line and later passes leave it alone. (#1808, #1862)
- **HTML gains footnotes, code blocks and sub/superscripts** — HTML lacked the footnotes, fenced code and raised or lowered text that Markdown already produced. It now writes them with the matching HTML elements. (#1864)
- **Markdown keeps numeric lines** — Markdown cleanup deleted any line shaped like a page number (`Page 3`, `- 3 -`, a lone one- to three-digit number) or a row of dashes, removing equations and numeric rows, and only for ASCII digits. Running page furniture is now recognised by recurrence and position, in any script's digits. (#2640)
- **Markdown footnotes** — A footnote marker after Chinese or Japanese text is linked like one after any other script; a symbol footnote gets its own label instead of reusing a numeric one; a definition that wraps keeps all its lines. (#2693, #2832)
- **Code blocks** — Monospace code keeps its indentation and blank lines, the Markdown fence is longer than any backtick run inside, a tagged `/Code` element is code, and HTML writes these blocks as `<pre><code>`. (#2834)

#### Other

- **Character and span attributes, colour** — `TextChar` gains `synthetic`, `sequence`, `stroke_color`, `render_mode` and `is_visible()`; `TextSpan` gains `render_mode` and `caps`, and synthetic `TJ` spaces have real widths and font names. Runs keep their glyph origins, scripts report their real baseline, and Python and the C ABI expose ascent, descent, advance and matrix. Text in named colour spaces reports its true colour (Separation black no longer reads as white), and `extract_spans` ends a span at fill-colour changes. (#1158, #1458, #2272, #2313, #2483, #2954, #2958, #2960, #2988, #2993, #2994, #3043, #3113, #3117, #3348). Thanks @norbusan (#2272, #2456, #2925, #2926).
- **Search** — Search matches after ligatures in composite fonts are measured correctly, so redaction no longer removes a whole line, and match boxes cover only the matched text. Whole-word regex search applies to every alternative. (#3107, #3337).
- **Path extraction** — `extract_paths` clips paths to the active clip, keeps dash patterns, miter limit and even-odd fill (two new `PathContent` fields), and handles rotated `re` and transformed stroke widths. (#2337, #2338, #2339, #2340, #2341, #2342, #2343).
- **Warnings and robustness** — Empty extractions report a reason, and skipped pages, missing text layers, overlong show strings, recursion caps and unreadable structure trees are reported as warnings. Large content streams keep text state, show strings over 32,767 bytes read whole, and negative or missing `Tf` fonts no longer lose text. (#1005, #1251, #1255, #1351, #1356, #1360, #1390, #1393, #1405, #1525, #1592, #1593, #1596, #1865, #2028, #2227, #2423, #2424, #2673, #2771). Thanks @norbusan (#1417, #2423, #2424).
- **API cleanup** — `FormulaRenderer`, `CitationDetector` and related unused types are deprecated, `execute_operator_public` and `flush_public` are removed, and duplicate `ml`-feature clusterers are gone so both builds behave alike. (#1026, #1466, #1813, #1814, #2488).
- **Text under a link annotation is kept** — A run drawn behind a link annotation, and short spans between columns, were silently dropped. They are now read in place on every surface. (#1320)
- **`extract_chars` and `extract_text` agree** — `extract_chars` returned glyphs that `extract_text` left out, including glyphs placed outside the page box. Both now report the same content for a page. (#1355)
- **No invisible or illegal characters in output** — Text scaled far below any readable size was extracted as visible content, and the noncharacter U+FFFF was emitted as text, which made the HTML unparseable as XML. Sub-resolution runs are no longer extracted and noncharacters are not emitted. (#1408, #1446)
- **Placed-page text is counted, and dropped text is reported** — Text inside a placed PDF drawn through a form XObject was undercounted, so the duplicate check misjudged it. Nested placed text is now measured, a placed caption that repeats nothing is kept, and text that is left out raises a `ContentSkipped` warning with its character count. (#2323)
- **Span colours and character widths match the characters** — `extract_spans` merged runs of different fill colours and reported the first run's colour for all of them, and a space inserted for a `TJ` gap was always given a quarter em, so positions computed from `char_widths` drifted from those of `extract_chars`. A span now ends where the fill colour changes, and an inserted space takes the width of the gap it stands for. (#2993, #2994)


### Tables

About 100 fixes to table detection and output: more real tables found, far fewer false ones, cleaner cells, and one table mode setting for Markdown and HTML.

- **Detection controls and region API** — `ConversionOptions::table_mode` picks Off, RuledOnly or Full table detection for Markdown and HTML. `extract_tables_in_rect` returns the same tables `extract_tables` finds inside the region, and detection limits scale with the page instead of a fixed 1500-path cap and a CJK character-count rule. (#2701, #2710, #2823)
- **Ruled tables** — Fully ruled grids read as tables whatever their cells hold (one-word and yes/no cells included), except paragraph boxes and chart strips; tables ruled only between rows, stroked cell by cell, open-sided register and form blocks, invoices with one box per column, and three-rule tables beside other grids are each one table. Columns come from the whole table, grids with gutter-split words are found under `TableMode::Full`, barred signal names keep their text, two-column prose pages keep their ruled tables, and faint template grids are not taken as rules. (#1316, #1466, #1606, #2252, #2426, #2690, #2699, #2716, #2725, #2817, #2819, #2908, #3115)
- **Merged and tagged cells** — Cells spanning rows or columns stay one merged cell in their own columns, appear in their first row with a rowspan in the table API and HTML, and no longer shift values in covered rows or lose text after the page footer. Tagged tables honour `/ColSpan`, `/RowSpan`, attribute classes and `/Table`-owned attributes, and their borders, padding and backgrounds become CSS on HTML cells. (#1849, #1850, #2158, #2196, #2278, #2286, #2301, #2733, #2818, #2822)
- **Headers, captions and Markdown** — A bold or larger first row of a ruled table is marked as its header, two-row headers merge into valid Markdown, full-width title bands head their section's table, and rotated column headers stay in their column. Captions sit next to their own table (side-by-side captions each read whole), continued tables keep their Markdown separator, and `to_markdown` rows agree on column count. (#1409, #1419, #1521, #1603, #1851, #1852, #2715, #2724, #2820)
- **Financial and numeric tables** — Borderless detection reads thousands separators, parenthesised negatives, currency and any script's digits as numbers, so sparse wide statements, lower-case row labels and units or subtotal rows stay tables. Numeric grids are not split at a near-noise gap, one-row tables of totals stay tables, and cleanup keeps digits, nil markers, totals and leading one-digit values instead of stripping them as line numbers. (#1543, #1842, #1843, #1844, #1845, #1846, #1848, #2441, #2833, #2915)
- **Fewer false tables** — Aligned prose, centred title-page lines, title pages, contents lists with leaders, flowchart boxes, legends, notes inside drawing frames, plot tick labels, framed plots and distant figure panel labels are no longer emitted as tables. Text on rotated pages is not repeated as a fallback table, and plot labels inside a table are not stripped as line numbers. (#1529, #1539, #1605, #1607, #2157, #2159, #2173, #2723, #2735, #2905, #2923, #2927)
- **Missed and merged tables** — Unruled tables under a caption, listing tables with dot leaders, side-by-side tables, stacked tables (including one ruled without a frame) and two unruled tables a few lines apart are each detected. Stacked tables with different columns stay separate, tables ruled right above each other keep their own columns, a wide table with ruled last columns reads as one, and a title above a text-only table is not taken as its first row. (#1498, #1604, #1847, #2255, #2276, #2279, #2709, #2719, #2816, #2821, #2917, #2922, #3006)
- **No duplicated table text** — Table cells, row-spanning cells, word-spaced rows, cells with leading spaces and tables detected twice are emitted once, not again as flow text. Two tables on a page come out top first, multi-line rows print one line at a time, a table beside other content is not inlined mid-line, and highlight boxes inside a cell are not read as rules. (#1602, #1651, #2161, #2174, #2728)
- **Rows and cell text** — Ruled rows are not re-split at wrapped lines or superscripts, and key/value blocks with an empty value and last rows without a closing rule keep their rows. Hyphenated words join cleanly, HTML cells keep detected word spaces, a trailing space glyph separates words in condensed faces, and form-cell words running past an inner box are kept. (#1476, #1540, #2162, #2171, #2268, #2727, #2929, #3090)
- **Right-to-left and rotated tables** — Right-to-left tables read from the rightmost cell, including tagged cells, and are detected in Markdown and HTML. On rotated pages cell rectangles are rotated once, ruled tables keep words in their cells without duplication, and rotated tables keep every row value with touching runs joined. (#1091, #1144, #1611, #2440, #2732)
- **A tagged cell keeps all its runs** — A table cell whose marked content held several runs kept only the first. Every run is now kept, in reading order along the cell's own writing axis. (#1062)
- **A raised marker in a cell follows its number** — Cell runs were ordered by glyph centre, so a small raised marker sorted ahead of the number it annotates and fused with it. Runs are now ordered by line. (#1291)
- **Right-aligned amount columns and wide ruled grids** — Right-aligned amount columns were clustered by their left edges and split or drifted into neighbouring columns, and ruled tables with more than 15 columns were dropped when another table was on the page. A flush-right column is now one column, and wide ruled grids are found with all their columns, up to a bounded ceiling. (#1841, #1853)
- **Tagged table headers reach HTML** — `/Scope`, `/Headers`, `/ID` and `/Summary` on tagged tables were ignored. They are now carried on the table and written to HTML as `<th scope>`, `<td headers>` and `<table summary>`. (#2290)
- **Column alignment from the drawn page** — Text output right-aligned a table column only when every cell parsed as a number after stripping a few currency signs, misaligning yen, rupee or rouble amounts and non-Latin digits. Alignment now follows where each cell's runs end. (#2645)
- **A kerned first letter stays in its cell** — `to_markdown` cut cells starting with a kerned capital after the first letter (`T`) and wrote the rest below the table; the whole word now stays in its cell. (#2686)
- **No invented decimal points** — Single-digit cells set in a row, as in register maps, were paired and joined with a decimal point (`0.1 0.1 0.1 0.0`); each digit is now its own cell. (#2694)
- **Labels and values set half a line apart share a row** — On a two-column property sheet, labels and their values came out as separate blocks; neighbouring rows whose boxes overlap and fill different columns are now one table row. (#2696)
- **Borderless tables of short cells** — A borderless specification table of symbols, figures and units was rejected as prose and its values written column by column; cells that line up row after row now read as a table. (#2914)
- **Ruled tables with wrapped cells** — A multi-row ruled table with wrapped comments was flattened into one paragraph, and header cells spanning two rows were written twice; each entry is now one row, each cell is given once, and a cell continued across a page break is a continuation row. (#2919, #2920)
- **`extract_tables` reads tagged tables like the page surfaces** — `extract_tables` ran only spatial detection and ignored a tagged table's `/ColSpan` that Markdown and HTML honour; it now uses the same pipeline. (#2815)
- **Table rows printed once in text** — On a grid whose rules sit a little off the baselines, a run spanning two columns was printed again after the table; it now belongs to the row its middle is in. (#2965)
- **A caption under a table stays out of it** — A small caption just under a ruled table was written as cells of the last row and again as a paragraph; a run outside the grid now joins it only if its own box reaches into it. (#2968)

### Rendering

About 150 rendering fixes bring fonts, transparency, colour, shadings, annotations and separation plates in line with the PDF specification.

#### Fonts and text painting

- **Embedded and substituted fonts** — Embedded Type 1 fonts render from their own charstrings instead of a system face, and symbolic fonts are no longer swapped for sans-serif, restoring serif body text. Non-embedded fonts are matched by family name before `/Flags`, CIDFonts by character collection, and Identity CIDFonts with nothing to identify their glyphs paint nothing rather than wrong letters; Type 0 codes go through the embedded `/Encoding` CMap before `/CIDToGIDMap`, and a caller-supplied font database renders with its own faces under bounded caches. (#1119, #1181, #1270, #1289, #1346, #1379, #1500, #1501, #1515, #2190, #2453, #2503)
- **Type 3 fonts** — Type 3 advances use `/FontMatrix`, so pages no longer lose most of their text ink. Type 3 glyphs honour the clip in force, `Tz`, text alpha, blend mode, soft mask, knockout, clip-only mode 7, pattern fills and the current colour for `d1` strokes, and separation plates draw them from their glyph procedures. (#1199, #1204, #1516, #1667, #2208, #2309, #2928)
- **Text painting** — Glyphs are stroked, so stroke and fill-stroke rendering modes work, and stroked text uses the dash, cap, join and miter limit. Horizontal scaling compresses TrueType, CID and substituted outlines; glyph positions apply `Tz` and TJ adjustments; glyphs are placed by PDF widths without ligature or kerning shaping; tiling patterns fill text glyphs; half-width vertical glyphs sit correctly. (#1284, #1288, #1568, #1629, #2388, #2389, #2392, #2395, #2877)
- **Every glyph with an outline is painted** — A glyph whose inferred character was whitespace was skipped even when it had an outline, and glyph 0 (`.notdef`) was never drawn, hiding mapping failures. Glyphs are now painted on the evidence of their outline, and `.notdef` is drawn. (#1093, #1374)

#### Transparency and colour

- **Transparency groups and knockout** — Groups composite with the invoking alpha and blend mode, referenced `/Group` dictionaries are honoured, and non-isolated or nested groups keep their backdrop. Knockout groups (including a page group with `/K true` and glyphs within one text object) are clipped and inherit the state at `Do`, `/AIS` is read, fill-and-stroke composites as one object, and constant alpha on a grouped form applies under the correct state. (#1287, #1382, #1615, #2228, #2374, #2431, #2865, #3027)
- **Blend modes** — Text, shadings, patterns, images and groups honour the current blend mode, including Hue, Saturation, Color and Luminosity, and blend modes inside tiling patterns apply per tile. Non-Normal modes over a bare page no longer blend with the paper, and ColorDodge and ColorBurn match across RGB and CMYK paths. (#1987, #2311, #2370, #2371, #2372, #2430)
- **Soft masks** — Soft masks are placed in the coordinate space where they were set, including on rotated pages. Luminosity masks without `/BC` use a black backdrop, empty ones are discarded with a warning (or applied under a strict option), `/Matte` is undone in the image's own colour space, and an image's `/SMask` overrides its `/Mask` and the graphics-state mask. (#1202, #1290, #1306, #2314, #2356, #2373, #2422, #2858) Thanks @norbusan (#1202, #1290, #1306, #2422).
- **ICC colour management** — ICC-based RGB and gray images draw through their profiles, CMYK-to-CMYK and sRGB-to-CMYK transforms work without Little CMS (including WebAssembly), and the `icc-lcms2` build applies each CMYK intent with black-point compensation. Images without `/Intent` use the graphics-state intent, isolated CMYK groups composite in CMYK, `/TR` and `/TR2` transfer functions apply to all paint, and overprint ignores images and shadings and treats named DeviceCMYK as DeviceCMYK. (#655, #1630, #1633, #1662, #2096, #2188, #2234, #2294, #2313, #2864)
- **Calibrated, Lab and Indexed colour** — CalRGB, CalGray and Lab colours adapt to sRGB's white point, removing yellow casts, and `/BlackPoint`, `/Gamma` and `/Matrix` apply to fills, images and palettes alike. Lab images convert to sRGB through one shared conversion, CalCMYK paints as DeviceCMYK, Indexed images over Lab, Separation or DeviceN map through their base, and Default colour spaces apply to images and stay scoped to their resources. (#1177, #1518, #1670, #1671, #1748, #2207, #2232, #2310, #2345, #2346, #2347, #2349, #2396, #2483, #2782)
- **Overprint keeps device colours, and an all-`/None` DeviceN paints nothing** — Setting `/OP true` shifted every device colour through a CMYK round trip, painting black as dark grey, and a DeviceN space whose colorants are all `/None` painted its alternate colour. Overprint no longer changes colours on a composite render, and an all-`/None` DeviceN space discards its output. (#1384, #1385)
- **Opacity, clips and deep nesting** — A constant opacity (`/ca`, `/CA`) slightly outside 0 to 1 painted opaque black and is now clamped; a clip set by `W` or `W*` takes effect after the painting operator that follows it, as §8.5.4 requires; clips nested deeper than 32 levels paint within a memory budget instead of painting nothing, and `q` nesting is bounded. (#2747, #2748, #2778)
- **CMYK black through a profile's colorimetric table** — Relative colorimetric, the default intent, reads a CMYK profile's colorimetric table with black-point compensation, so the press's black draws as black and deep inks as deep as other colour-managed renderers draw them, where covers in such profiles drew washed out (ISO 32000-1 §8.6.5.8).

#### Shadings, images and paths

- **Shading functions** — Gradients with function arrays, sampled or PostScript functions paint their own colours. Sampled functions apply `/Encode`, `/Decode`, every `/BitsPerSample` and cubic order, inputs and outputs clip to `/Domain` and `/Range` for every function type, stitched jumps are sharp at `/Bounds`, and tint transforms and backdrops share one evaluator prepared once per page. (#1118, #1179, #1262, #1657, #1658, #1702, #2165, #2237, #2322, #2333, #2334, #2480, #2857)
- **Shadings and patterns** — Axial and radial shadings are sampled finely enough to keep every feature, read indirect `/Coords`, `/Domain` and `/Extend`, and paint `/Background` only outside the shading. Mesh shadings read vertices and edge flags correctly and interpolate before the function; tiling patterns tile under rotated matrices, skip unusable steps, fill image-mask areas and paint uncoloured patterns through the full pipeline; `scn` with a pattern name works without `/Pattern cs`. (#1278, #1511, #1512, #1513, #1514, #1519, #1699, #1985, #1986, #2229, #2230, #2231, #2233, #2354, #2355, #2749, #2750, #2751, #2752, #2753, #2777, #2861)
- **Images and masks** — Stencil masks at a different resolution than their image are resampled, keeping lettering shape, and JBIG2-compressed masks are decoded before painting. Colour-key and explicit `/Mask` handling, `/Decode` arrays (including Lab), `/Matte`, `/SMaskInData`, short data, DCT images on the declared sample grid, area-averaging of rotated images and images inside bounded groups all follow the spec. (#1127, #1143, #1246, #1481, #1482, #1508, #1620, #1631, #1750, #2226, #2328)
- **Paths, strokes and graphics state** — Hollow `re` frames no longer fill solid, sub-pixel strokes render at least as dark as a hairline, zero-width fills and rectangles paint as hairlines, negative widths stroke thinnest, and stroke adjustment gives axis-aligned strokes a uniform thickness. `gs` applies every line, dash, intent, flatness and font entry, a `W` before its path still clips, and indirect or zero-area form `/Matrix` and `/BBox` are handled. (#1100, #1231, #1470, #1613, #1697, #2204, #2223, #2344, #2352, #2353, #2368, #3044)
- **Odd-length dash arrays dash** — A dash array with an odd number of entries such as `[3] 0 d` rendered solid. It is now cycled as the spec requires. (#1182)
- **Images are smoothed only when `/Interpolate` asks** — Scaled images were always smoothed, though `/Interpolate` defaults to false. Upscaled images now keep hard pixel edges unless the image asks for interpolation. (#1357)

#### Annotations and optional content

- **Annotations and symbol fonts without their own appearance** — A link border wider than its rectangle draws nothing instead of a block over the page; a note's icon keeps its size at the top-left of a large rectangle (§12.5.6.4); a non-embedded ZapfDingbats or Symbol font draws through its stand-in by the font's built-in codes, so check marks and crosses render again.
- **Annotations** — Annotations without appearance streams are drawn: highlights from `/QuadPoints`, Square, Circle, Ink, Line (with leader lines), polygon, free-text, sound and movie annotations, standard icons, stamps, link borders and pushbutton icons. Appearances clip to `/BBox` and honour `/RD`, Invisible and NoRotate; non-standard stamps and 3D annotations without a current view draw nothing. (#1307, #1319, #1472, #1509, #1624, #1685, #2215, #2375, #2376, #2384, #2731, #2862, #2863)
- **Annotation appearances fit their rectangle and select their state** — Appearance streams were drawn without fitting `/BBox` onto `/Rect`, so some painted over page content, and `/AS` state selection worked only for widgets. Appearances are now fitted per the spec, `/AS` applies to every annotation subtype on both the render and text surfaces, and hidden annotations are not drawn. (#1099, #1358)
- **Render options and optional content** — `RenderOptions.intent` selects display or print rendering, `RenderOptions::with_oc_configuration` picks an alternate optional-content configuration, and hidden content is neither drawn nor extracted while its clip still applies. `render_page_region` matches the same crop of a full render under crop box, offset media box and `/Rotate`; `render_page_fit` scales by the crop box, `/UserUnit` scales the render, JPEG renders honour `jpeg_quality`, and alternate images follow their `/OC`. (#1372, #1373, #1622, #1641, #1643, #1687, #1777, #2045, #2224, #2238, #2859, #3162, #3228)

#### Other

- **Separation plates** — Plates take images at 1, 2, 4 and 16 bits, read `/Separation` tints again, and convert RGB, CalGray, Lab and Indexed paint with black generation and undercolour removal, putting gray ink on the Black plate only. Forms are clipped (including to `/BBox`), text clip modes 4–7, `/Interpolate`, stroked-text colour and `/UCR`-only states apply, and spot inks blend on their complements. (#1465, #1614, #1623, #2357, #2358, #2393, #2860, #3334)
- **Warnings and determinism** — Unreadable colour spaces, undecodable images, malformed forms and nesting cut-offs raise structured `ContentSkipped` warnings, and output no longer depends on `HashMap` order. (#1124, #1356, #2031)
- **Ink limits for separation plates** — Total area coverage of separation plates can now be measured and limited, with a streamed per-row report and a `ContentChanged` warning. It is not applied by default. (#2097)

### Fonts and encodings

About 80 fixes make character mapping, glyph widths and font identity follow the PDF specification, so text extracts and renders with the right characters and spacing.

- **Type 1 charstrings in the clear** — An embedded Type 1 program declaring `/lenIV -1` has its charstrings read as stored, not decrypted into specks.
- **Embedded Dingbats** — An embedded ZapfDingbats subset with no `/Encoding` reads its built-in encoding through the font's own glyph names (Annex D.6): check marks, crosses, arrows and stars instead of digits and letters.
- **ToUnicode CMaps** — CMaps with many entries on one line, `bfrange` arrays across lines, large and reversed ranges, surrogate pairs and eight-digit destinations all map every glyph. Invalid entries map nothing without shifting others, missing Type 0 codes fall back to the embedded glyph name, reading a CID as Unicode raises `to_unicode_missing`, and the shared cache verifies stream bytes. (#1497, #2128, #2130, #2218, #2319, #2365, #2427, #2509, #3014) Thanks @upascal (#1497, #2427), @xugangqiang (#1381, #1497, #2427, #2684).
- **CJK text and CMaps** — Predefined CJK CMaps are bundled and decoded per spec, with `/UseCMap` inheritance and a warning for unbundled ones; non-embedded CJK fonts map through Adobe's UCS2 tables and Adobe-Japan1 half-width Latin reads as ASCII. GBK pieces in TJ arrays are all kept, GB codepages decode as Chinese, legacy mixed-width and UTF-8 CMaps decode per code, and a subset tag spelling GBK no longer switches decoding. (#1264, #1273, #1517, #1522, #1626, #1627, #1656, #2116, #2189, #2199, #2201, #2202)
- **Composite font codes** — Type 0 text is segmented by the embedded CMap's codespace, every declared code length is read, invalid codes use the best partial match, overlapping mappings resolve in program order, and a lone trailing byte is invalid rather than a space. CID 32 counts as a space only when blank, space width comes from the glyph the CMap selects, glyph ids are told from Unicode CIDs by font structure, and vertical CMaps are detected in encrypted files. (#1168, #1668, #2217, #2850, #2852, #2853, #2854, #2855, #3061)
- **Glyph names and simple encodings** — Compound names like `f_f_i`, multi-group `uni` names, bracket and integral pieces and ZapfDingbats names map to real characters, and `post` glyph names recover text in subsets without a Unicode `cmap`. `/Differences` glyph-index names resolve through the embedded font, `.notdef` codes extract nothing, and WinAnsi, Standard (0x60 is a left quote), Symbol and MacExpertEncoding tables follow Annex D. Dead duplicate CID fallback code is removed. (#1201, #1507, #1628, #1738, #1739, #2203, #2359, #2847)
- **TrueType fonts** — Symbolic subsets without `/ToUnicode` map through glyph names, and those whose codes lack Unicode are no longer read as Latin. Subsets without a `cmap` use their own program, cmap subtables are chosen in spec order, OpenType under `/FontFile3` keeps its cmap, Mac Arabic cmaps decode as Arabic, and unmapped Identity glyph ids extract as U+FFFD with the font reported. (#676, #1520, #1666, #2146, #2221, #2849)
- **CFF fonts** — A `/Type1` font with a CFF program reads codes through the CFF built-in encoding, or StandardEncoding when there is none, honouring the base and MacExpert encodings. Bare CFF programs are read under any `/FontFile*` key and painted at their own `/FontMatrix` size. (#1503, #2129, #2360, #2846)
- **Glyph widths** — Glyphs missing from `/W` or `/Widths` take the spec defaults, codes outside `FirstChar`..`LastChar` or past `/LastChar` use `/MissingWidth`, and indirect `/W`, `/W2` and `/DW2` are resolved. Standard 14 fonts without `/Widths` use AFM widths for codes above 127, follow `/Differences`, and measure straight quote and grave correctly; word spacing applies per single-byte code 32. (#994, #1271, #1664, #1665, #2206, #2222, #2250, #2363, #2987)
- **Font identity and caching** — Fonts no longer leak between documents or forms: cache keys include the embedded CMap and indirect `/Widths`, identity is verified against hash collisions and object order, Type 1 programs are cached with their own font, and direct font dictionaries sharing a name stay distinct. Form text keeps its own font whichever page was read first, form `Tf` names select the form's font, spans in forms are named and mapped from the form's fonts, and warnings go only to the document that raised them. (#1129, #1595, #2734, #2848, #2851, #2899, #3140, #3145, #3243, #3333). Thanks @Tsafaras (#3333, #3351, #3375).
- **Font style and metrics** — Weight and slant come from the font descriptor first, then the embedded program (its OS/2 weight and selection flags; `head.macStyle` only without OS/2) and the name, so a heavy `/StemV` alone or a stray `macStyle` bit no longer marks regular faces bold, and CIDFontType2 faces take weight and slant from the program. `PdfDocument::page_font_descriptors(page)` returns descriptor metrics, and `TextChar` gains `font_ascent` and `font_descent`. (#1496, #1704, #2179, #2935, #3022)
- **Type 3 fonts** — Type 3 fonts report their `/FontName` instead of `Unknown`, unnamed ones stay distinct so words do not run together, and a rotating `/FontMatrix` no longer advances a full em per glyph. (#2394, #2986) Thanks @ankursri494 (#2986).
- **Deprecations** — Unused `CharacterMapper`, `PredefinedCMapConfig` and `hybrid` module types are deprecated. (#2478, #2482)
- **CJK CIDs map to ideographs, not radicals** — Predefined Japanese and Chinese CIDFonts extracted common ideographs as CJK radical forms. Their CIDs now map to the ideograph. (#1060)
- **A font's own `/Differences` decides its characters** — A font whose name merely contained `symbol` had the Symbol encoding applied over its own `/Differences`, and glyph names that are decimal character codes (`/65`) were not resolved. `/Differences` now takes precedence over name guesses, and decimal glyph names resolve as character codes. (#1380, #1444)
- **Symbol-font characters are real Unicode** — Characters from a TrueType font's (3,0) symbol `cmap` came back as Private Use Area code points. The symbol offset is now removed, so `+` and `=` read as themselves. (#1413)
- **Bold and italic come from the font descriptor** — Weight and slant now come from the descriptor's `/FontWeight`, `ForceBold` flag, `/StemV`, `Italic` flag and `/ItalicAngle` before the font name, and from the embedded program when the descriptor is silent. The `ForceBold` bit was also read from the wrong position. (#2291)

### Images

About 30 fixes make image extraction decode more formats correctly and report failures instead of returning nothing or noise.

- **Reported failures** — `extract_images` reports images that fail to decode, image and font listings flag unreadable pages with `ContentSkipped`, partially recovered Flate streams raise warnings, stream decode functions return an error for image codestreams instead of raw bytes, and content after a text object with no `ET` is still extracted with a warning. (#2029, #2036, #2794, #2795, #2870)
- **Image extraction API** — Python and WASM return stored JPEGs as-is with `keep_original`, `page_image_handles` reads placements without decoding samples in every binding, and `PdfDocument::page_thumbnail` decodes a page thumbnail. Small form images, stencil masks, one-element `/ColorSpace` arrays, large 1-bit images, images in forms on encrypted files, mixed-key inline images and Separation or DeviceN tint transforms all extract correctly. (#1632, #1707, #1984, #2138, #2205, #3003, #3099, #3100, #3147)
- **CCITT fax** — CCITT images decode with default parameters, honour `/EndOfBlock false`, `/Rows 0` and `/DamagedRowsBeforeError`, extract `/Indexed` pixels correctly, and return an error instead of a blank bitmap when undecodable. (#1688, #2307, #2325, #2326, #2866, #3101)
- **JPEG, JPEG 2000 and filters** — JPEG 2000 images without `/ColorSpace` use the codestream's colour space, keeping CMYK black, and a DCT `/ColorTransform` decides conversion when the JPEG lacks an Adobe marker. LZW honours `/EarlyChange`, and PNG and TIFF predictors use real pixel sizes for non-8-bit data. (#1212, #1652, #2243, #2247, #2327)
- **Path extraction** — Extracted paths report colours and line styles from colour spaces and graphics states, including state set inside a text object. (#2875, #2959)

### OCR

About 18 changes give OCR a pure-Rust default engine, better page routing and model choice, and results placed in page coordinates.

- **Engines and models** — OCR runs on a pure-Rust engine by default, with ONNX Runtime as the opt-in `ocr-ort` feature that batches crops by width and returns an error instead of aborting when its library is missing. Model downloads are pinned and SHA-256 verified. (#1977, #1980, #2101, #2678)
- **Page routing** — Scans painted through Form XObjects or inline images are OCR'd, scans with visible native text are `PageKind::Mixed` and keep it, text layers whose codes map to Unicode are kept, full-bleed slides with a short headline count as having text, and the largest images are read first when limits apply. (#1817, #1821, #2643)
- **Accuracy and languages** — Automatic OCR keeps scans at native resolution to read fine print, picks Japanese, Korean, Tamil, Telugu or Kannada models from native text, uses a dedicated Traditional Chinese model, resolves languages by common names and BCP 47 tags, and reports missing models. Confidence reaches extraction results with low-confidence text flagged; the unused `OcrExtractOptions.config` is deprecated. (#1826, #1829, #1830, #2519, #3353)
- **Output and placement** — OCR spans sit where the scan is drawn, in page coordinates, with correct box sizes; `to_markdown_with_ocr` uses the `to_markdown` pipeline, and `extract_text_ocr_only` reports page and image errors as they are. (#1557, #3346) Thanks @caleb (#1557).
- **OCR page text keeps its lines and order** — Recognised text was joined into one space-separated line and ordered by a fixed pixel band, and turned or skewed scans read as garbage. Page text now keeps its lines, columns and paragraphs, lines are ordered by geometry, and scans turned by a quarter or slightly tilted are read upright. (#1818, #1827, #1828)
- **Every image on a page is read and placed** — Only the largest image on a page was recognised, recovered text was collapsed into one 12 pt span at that image, a substring match dropped genuine image text, coordinates assumed 300 dpi, and text size was clamped to 6 pt. Every image is now read within per-page limits, its text placed by the image's matrix at the recognised sizes, and duplicates dropped only when the native text matches. (#1810, #1819, #1822, #1823, #1824, #1831)
- **Scanned pages in Markdown and HTML** — Automatic Markdown and HTML returned nothing for a purely scanned page, and `extract_spans_with_ocr` trusted any 50-byte hidden text layer over the page classifier. Both now follow the classifier and carry the recognised text, and a recognition failure on a scanned page is an error. (#1820, #1825)
- **Python: `PdfDocument.extract_spans_ocr(page, engine)`** — gives the OCR lines of a scanned page as the same `TextSpan` objects as `extract_spans()`, each with its bbox, through the Rust `PdfDocument::extract_spans_with_ocr`. Before this, Python had only `extract_text_ocr`, which joins all OCR lines into one string. A page with usable native text gives its native spans (#3164). Thanks @andriusval (#3356).

### Creating, editing and converting PDFs

About 180 fixes and additions across saving, page editing, redaction, forms, HTML/Markdown conversion and PDF/A, PDF/UA and PDF/X conformance.

#### Redaction, sanitising and erasure

- **Destructive redaction** — Destructive redaction removes images and other content it can and refuses what it cannot, including form XObjects or inline images drawn into the region. It removes only the regions of multi-quad annotations, clears fields, annotations, `/ActualText`/`/Alt`/`/E` text and `/Thumb` images under them, keeps the line below and annotations it did not consume, handles every `/Contents` shape and inherited resources, measures Type 3 glyphs through `/FontMatrix`, and works on encrypted documents and after page removals; whiteout regions warn that covered text stays extractable. (#1107, #1121, #1286, #1550, #1747, #1969, #1970, #1971, #2410, #2451, #2841, #2844, #3058, #3089) Thanks @LeafWare (#1550).
- **Sanitising scripts and payloads** — Sanitise and `apply_redactions_destructive` remove embedded files, JavaScript and metadata from pages and annotations as well as the catalog, scripts from every action with `/JS` (field, outline and bounded `/Next` chains), and media payloads; PDF/A and PDF/X conversion find JavaScript in every action location. (#1972, #1973, #2062, #2112, #2114, #2737, #2738)
- **Erasures reach the saved file and the render** — `remove_headers`, `remove_footers`, `remove_artifacts` and `erase_region` hid content from the text surfaces only: saving left the file unchanged and rendering still painted it. Erased regions now carry into the editor and the renderer. (#965, #1449)

#### Saving and file structure

- **Stream lengths and re-reading a saved copy** — A saved stream's `/Length` is the number of bytes written, where a stream recovered from a damaged file kept the length its dictionary had claimed (ISO 32000-1 §7.3.8.2). A page whose resources name no font is no longer written off as image-only when its content shows text outside a text object, so a saved copy reads as its original does (#3437).
- **An object read once keeps its answer** — In a damaged file holding a second object of a number already read (an object stream found by the recovery scan), reading it no longer replaces the first, so the catalog and every reference answer the same on every call.
- **Metadata preservation** — Saving keeps the `/Info` dictionary even when metadata was not edited. Metadata edits update the XMP packet and `/ModDate`, page edits update `/PieceInfo` `/LastModified`, title edits no longer duplicate XMP properties, `/Keywords` survive, `/Producer` matches XMP, and files carry a `/ID` whose second half changes on update. (#1366, #1686, #1768, #2397, #2399, #2845)
- **Incremental and full saves** — Incremental saves after xref rebuilding or a cross-reference stream write a readable, self-contained section with a clean trailer that keeps `/Info` and names the catalog, never reuse object numbers, keep generation numbers, write a correct `/Size`, append to the original bytes (supporting `from_bytes` editors), and refuse edits they cannot write. Full saves write real objects instead of placeholders or stale copies, keep pages recovered outside the page tree, write free entries as a proper linked list, and fail loudly when the page tree or resources cannot be read. (#1740, #1741, #1742, #1743, #1769, #1771, #2027, #2111, #2214, #2609, #2746, #3201)
- **Linearized and compact output** — `SaveOptions::linearize` writes linearized "fast web view" files per ISO 32000-1 Annex F, where it previously returned `Error::Unsupported`; `SaveOptions::object_streams` packs non-stream objects into compressed object streams. (#1625, #1783, #3023)
- **Reproducible output** — Fonts, ToUnicode CMaps, resources, form fields, incremental-update objects and XMP are written in stable order, subset tags are stable across toolchains and distinct for different fonts, Base-14 text uses Adobe Core-14 AFM metrics, and names escape delimiters as `#XX`. `DocumentEditor` walks the page tree like the reader, and edge cases in layer flattening, PDF/A-1 transparency detection and the PDF/X page walk are handled. (#994, #1169, #1757, #2901)
- **XMP custom properties are namespace well formed** — A prefixed custom XMP property was written without declaring its namespace. Known prefixes are now declared, and a property whose prefix cannot be declared is left out with a warning. (#1770)
- **Full rewrites keep generations and inherited page attributes** — A full rewrite copied `N g R` references verbatim while writing every object as generation 0, and flattening a multi-level page tree left leaves pointing at dropped nodes. References now match the written objects, and each leaf inherits from its real ancestors and takes the root as `/Parent`. (#2739, #2741)
- **Valid objects in written files** — Indexed and Lab image colour spaces are written as full colour-space arrays instead of bare names; an embedded OpenType-CFF program is labelled `/OpenType`; reals are written as plain decimals (no saturation, no rounding of small values to 0) and NaN or infinity is refused; artifacts use only registered properties and background artifacts carry a `/BBox`; the header version is validated and the cross-reference table covers every allocated object. (#2755, #2756, #2757, #2785, #2787)

#### Page and content editing

- **Page operations and merging** — Merging encrypted PDFs takes a password and decrypts source pages; merged pages keep optional content layers, import only their own objects and fields, and the header records the newer PDF version. `duplicate_page`, `extract_pages_to_bytes` and `select_pages` produce separate page objects in the requested order and refuse duplicates instead of corrupting the tree. Removed pages leave no objects behind and take their outline items, destinations, labels and structure entries with them; edits after removals target the right page. Content added to pages keeps inherited resources, overlays work with any `/Contents` shape, crop margins that leave no page are refused, and page-label trees start at the first page. (#1122, #1368, #1660, #1745, #2046, #2047, #2088, #2131, #2235, #2403, #2412, #2413, #2414, #2419, #2898, #2924)
- **Page text editing** — `DocumentEditor::replace_page_text_with` and `TextEditLayout` can keep following text in place when the replacement width differs, and embedded simple fonts accept any code the font program can draw. Edits never write codes missing from a subset, refuse in fonts they cannot edit, and conflict loudly with destructive redaction on the same page; pages replaced by `set_page_content` are saved untagged. Subset-font editing remains limited to codes the page already draws. (#2449, #2881, #3003, #3047)
- **Encrypted documents and API changes** — Password-opened documents can be edited, saved and converted to PDF/A in Rust, Python and WASM. `EditableDocument`, `ContentBuilder` and `MarkdownTableFormatter` are deprecated in favour of `DocumentEditor` methods, and `ImageInfo` becomes `#[non_exhaustive]`. (#2676, #3257)
- **Replace or remove the outline** — `DocumentEditor::set_outline` and `DocumentEditor::clear_outline` replace or remove a document's bookmarks; the old outline's objects, including its actions and destinations, are no longer written. (#2685)
- **Moving, resizing and listing images** — Resizing an image wrote the new size into the placement matrix's scale entries, losing rotation and flips; the size is now applied along the placement's own axes. `get_page_images` reports the image extractor's placements, `ImageInfo` gains `bbox` and `inside_form`, and an image only a form paints is refused for edits. (#2450, #2484)
- **Edits to existing annotations are saved** — Changes and removals of annotations read from the file were lost on save; they are now written, and an edit drops a stale appearance only where that appearance draws what changed. (#2742)
- **Pages imported into tagged documents** — A page imported without its structure into a tagged document is wrapped in `/TagSuspect` marked content and reported, instead of the document still claiming to be fully marked. (#2770)

#### Form writing

- **Form fields** — Check boxes and radio groups write each widget's own on-state, choice fields update `/I`, property edits and `remove_form_field` reach the saved file, and adding a field keeps `/SigFlags`, `/CO`, `/DR`, `/DA` and `/XFA`. `PdfWriter` fields get appearance streams and refuse dotted partial names, `DocumentBuilder::text_field` writes `/V` and `/DV`, multi-select list boxes write `/I`, `SubmitFormFlags` FDF/HTML formats are no longer swapped, and builders gain quadding, XFA, seed-value, file-select and rich-text options. (#1364, #1760, #2089, #2210, #2400, #2407, #2408, #2409, #2775, #2788, #2789)
- **Form appearances and flattening** — Regenerated text-field appearances follow variable-text rules for font, alignment, comb, multiline and password fields, and unstyled notes and flattened values use the form's `/DA` font instead of Helvetica. Flattening skips hidden annotations, reader-extended forms can be flattened (their usage-rights signature is removed with a warning), and `flatten_to_images` keeps page size and yields PDF/A-1b-valid output. (#1569, #2211, #2411, #2452, #2455, #3046)
- **Written radio groups and text objects are well formed** — The radio-group writer produced a disconnected field tree, and pages built without an explicit `finish()` left a text object open. Radio groups are now connected parent and kid fields, and every text object is closed. (#1362, #1363)
- **Filling then flattening keeps the value** — Setting a field value and then flattening produced a blank page. The value is now painted into the page. (#1371)
- **Form field writing** — A push button's named-destination action is written as a same-document go-to instead of a remote `GoToR`, and `sorted()` on combo and list boxes now sorts `/Opt` (and `/I`) as well as setting the Sort flag. (#2763, #2764)

#### Conversion and the document builder

- **HTML, Markdown and text to PDF** — HTML conversion parses real HTML, converts CSS pixels to points, applies `@media`, `@supports`, `@page`, `@font-face` and `@import`, and lays out inline images, floats, multi-column boxes, `z-index`, table border models, inline blocks, sticky boxes, counters and soft hyphens, warning on invalid CSS values. Markdown links and tables become real link annotations and ruled tables found by `extract_tables`, long paragraphs wrap at the margin, built `Pdf` objects support reading and editing, and missing font resources make `PdfWriter::finish` fail. (#516, #1370, #1547, #1558, #1559, #2081, #2082, #2083, #2084, #2086, #2087, #2095, #2118, #2680, #3039, #3040, #3053, #3088)
- **Builder graphics and navigation** — Built pages can draw Data Matrix barcodes (PNG or SVG), linear and radial gradients, and optional-content layers via `DocumentBuilder::layers`. The writer supports every ISO 32000-1 action type with `/Next` chains, `PdfWriter::add_named_destination`, soft-mask `/G` and `/TR`, layer print/view/export settings, a tagged parent tree indexed by MCID, and image sharing only when soft masks match. (#1183, #1376, #1717, #1762, #1766, #2744, #2878)
- **Annotations and multimedia writing** — 3D views from `ThreeDAnnotation::add_view` are written with spec projection and camera entries, posters keep PNG alpha, default appearances name a font in `/DR`, and Redact overlays get a `/DA`. Sound, Movie, Screen and 3D builders write required objects, screen parameters, play parameters, activation dictionaries, selector renditions and every movie-time form, and `MediaPermissions` uses a `TempFileAccess` enum. (#1679, #1680, #1681, #1682, #1683, #1684, #1723, #1759, #1761, #2402, #2743, #3052)
- **Fonts and text encoding** — Font embedding honours OS/2 fsType licence flags and writes `/FontBBox` correctly. Characters that cannot be encoded or have no glyph raise `GlyphDropped` warnings instead of becoming `?`, and text strings (layer names, Info, file names, FDF, watermarks, form text) are written as PDFDocEncoding, UTF-16BE or the font's declared encoding. (#1369, #1756, #1758, #1763, #1767, #1785, #2034, #2091)
- **Office export** — DOCX, PPTX and XLSX export compresses rasterized pictures, rejoins hyphenated words consistently and reports fonts it could not embed; HTML+CSS layout, JBIG2 and PKCS#12 behaviour follow their specifications after dependency upgrades. (#2038, #2467, #3104)
- **The builder writes more of what the reader exposes** — Pages can now be written with `/Trans`, `/Dur` and `/UserUnit`, annotations with `/IRT` and `/RT`, outline items with `/SE`, any object with `/AF`, and 3D and RichMedia annotations with a normal appearance. (#2406)
- **Tagged builder puts links and widgets in the structure tree** — Links and form widgets in tagged documents were left out of the structure tree. They now get a `Link` or `Form` element with an object reference and a parent-tree entry, and PDF/UA validation reports untagged annotations. (#2417)

#### Conformance

- **PDF/A conformance** — PDF/A validation and conversion check the file version, `GTS_PDFA1` output intent and ICC profile, identification, optional content, annotation rules, tagged content for level A, every resource dictionary, and unembedded Symbol or ZapfDingbats fonts, failing with `UnreadableContent` when content cannot be read. Conversion writes PDF 1.4 for PDF/A-1, uncompressed metadata, Info mirrored into XMP, and correctly typed embedded fonts. (#1765, #2030, #2055, #2056, #2057, #2058, #2059, #2060, #2061, #2064, #2065, #2117)
- **PDF/UA and PDF/X conformance** — Writing tagged PDF/UA-1 requires a document language. PDF/UA validation checks `pdfuaid:part`, XMP `dc:title`, nested field names, heading levels, table header ties and alternate descriptions, and no invalid amendment property is written. PDF/X validation checks output intents, `/Trapped`, XMP identification, transparency in form XObjects, every colour use and every font. (#2066, #2067, #2068, #2069, #2070, #2071, #2072, #2073, #2074, #2076, #2762, #2784)
- **Validators raise the checks they declare** — PDF/UA validation passed files with unembedded fonts, and PDF/A validation missed device colour set by `sc`/`scn` and device-colour images. Both are now reported. (#1365, #2063)
- **Distinct compliance codes** — `ErrorCode::FileStructureNotAllowed` displays as `FILE-003`; it shared `FILE-002` with `MissingAfRelationship`. (#2796)

#### Other

- **Signing and certification** — Byte-signed PDFs reference the signature from an AcroForm field, signature updates keep the previous trailer and handle padding, and edits forbidden by a certification or field lock are refused, with `certification()` reporting the permissions. (#1343, #1564, #2216)
- **Certification signatures and existing signature fields** — Signing can now write a DocMDP certification signature (`SignTarget::certified`) and report its permission level (`certification_permission`), refusing a second certification. `SignTarget::into_field` signs into an existing empty field, enforcing its `/SV` constraints and turning `/Lock` into a FieldMDP transform. (#1706, #2401)
- **Embedded and associated files** — Embedding a file keeps indirect `/Names` trees, sorts names by encoded bytes, and lists `/AFRelationship` files in the catalog `/AF` for PDF/A-3. Associated files are refused on catalog and page-tree nodes even without `/Type`, and queued files survive saving twice. (#1752, #1764, #2879, #3048)

### Forms, annotations, links and document structure

About 110 fixes and additions to reading signatures, form fields, annotations, links, tagged structure, metadata and catalog-level features.

#### Form fields

- **Check boxes that draw their own text** — A check box whose appearance is one stream, with no on and off states, reads as the text it draws in Markdown and HTML instead of an empty `[ ]`.
- **Widget text and links** — Runs a widget's appearance draws edge to edge read as one word, so a label mixing CJK and Latin text gets no stray space where the runs meet; a catalog `/URI /Base` resolves URI actions only, so links to the document's own pages stay internal.
- **Form field reading** — Fields inherit type, flags, value, `/DA`, alignment and max length from ancestors and read geometry from kid widgets. Extracted values follow the appearance stream, check boxes set only by `/AS` read correctly, choice fields return `FormFieldValue::Choice` with options and selection, comb fields report `FormField::comb_cells()`, push-button captions and custom radio export values are read, and rich-text values are exposed. (#1415, #1714, #1775, #1776, #1795, #1798, #1804, #1805, #2090, #2135, #2209, #2418)
- **Form filling and data exchange** — With `/NeedAppearances` set, widget appearances are rebuilt in the form's font, filled text is encoded in the `/DA` font for non-Latin text, and `set_form_field_value_unless_read_only` refuses read-only fields while fills report stale calculated fields. Radio buttons and check boxes set by export value select the right widget, fills keep earlier edits, `DocumentEditor` imports FDF and XFDF, and data export includes unsaved edits. (#1635, #2115, #2840, #2842, #2843, #3011)
- **XFA forms** — XFA-to-AcroForm conversion places fields at their laid-out positions, data packages are found under any namespace prefix, exclusion groups become one radio group, and repeating rows keep SOM-style indices. (#1799, #1800, #1801, #1802)
- **Button and choice field values** — A button selected with the export value `/No` read as unselected, Radio and Pushbutton flags were swapped, and choice fields reported the export value instead of the displayed text. Only `/Off` now means unselected, the flags follow Table 226, and choice fields report their display text. (#1070, #1180, #1359)

#### Signatures and compliance results

- **Signature verification** — Signatures with zero-padded `/Contents` parse and verify, verification runs over each signature's own revision, uses the certificate the SignerInfo names, enforces FieldMDP locks, and handles P-256/P-384 with SHA-256/384/512. Saving a signed document keeps signatures valid or reports why, certified or locked forms refuse changes DocMDP or FieldMDP forbid, and ambiguous cases or other RSA-PSS parameters report unknown rather than tampered. (#1383, #1634, #2212, #2838, #2839, #3005, #3050)
- **Signing and signature data** — Signing and verification stop overstating results: chain validity is optional and unsupported options are refused; signing gains `with_signing_time`, `ensure_supported` and certificate validity checks. `SignatureInfo` gains certificates, changes and build properties, `signature_field_constraints()` reads lock and seed-value dictionaries, the timestamp client bounds and checks responses, and signer text entries decode correctly. (#1705, #1772, #1773, #1976, #2765, #2790, #2791, #2792, #2793)
- **Compliance validation results** — PDF/A, PDF/X and PDF/UA validators run every declared rule, list `unchecked_rules` and a status instead of claiming compliance, and report real page, image, table, font and annotation counts. PDF/A validation reports external file streams and, for PDF/A-2/3, alternate presentations, which conversion removes. (#1396, #1617, #1720, #3012, #3035)

#### Annotations, links and outlines

- **Annotations** — `Annotation::subtype_entries` reads subtype-specific entries with defaults, and annotations expose replies, review states, trigger events, border styles and dashes, link `uri_is_map`/`new_window` flags, and creation dates in Unix seconds. Text strings decode UTF-16BE, `/FixedPrint` watermarks and `/BS` defaults render correctly, and unreadable entries raise `ContentSkipped` warnings. (#1674, #1677, #1711, #1712, #1713, #1749, #2037, #2308, #2377, #3013)
- **Links, destinations and actions** — Link URIs are read along `/Next` chains and widget actions, relative URIs resolve against `/URI /Base`, and actions keep their JavaScript, Named, SubmitForm and GoToE entries, with parse failures reported as warnings. UTF-16 named destinations resolve, outline items keep views, `LinkDestination::Explicit::params` keeps `null` parameters, and `name_tree` and `document_javascript()` list name trees and scripts. (#1118, #1218, #1478, #1619, #1675, #1694, #2239, #2378, #2379, #2768)
- **Viewer settings, outlines and page properties** — Every binding reads viewer preferences, page mode, layout and open action through `viewer_settings()`, which also gains permissions, legal attestation and portable collection. Outline items carry colour, style, open state and structure element in Python, WASM and C ABI output, and pages expose `/Tabs`, transitions, viewports and measures, separation info and page-piece dictionaries. (#1695, #1708, #1709, #1710, #1715, #1731, #1735, #1778, #1779, #1780, #1784)
- **Link destinations report page indexes** — An explicit link destination reported the page's object number as its page. It now resolves to the 0-based page index. (#1072)
- **Annotation entries given by reference** — `/Rect`, `/F`, `/C`, `/Contents`, `/QuadPoints`, `/InkList`, `/Border` and other annotation entries stored as indirect references were ignored; they are now resolved, within a per-page budget. (#2783)
- **Outline items pointing at other files** — An outline item with a `GoToR` or `Thread` action to another file had its destination resolved against this document; it now has no destination here, while a `Thread` without `/F` is read as a thread in this file. (#2767)

#### Document structure, layers and metadata

- **Document metadata and XMP** — `PdfDocument::document_info()` returns all eight Info entries, `DocumentInfo` gains `trapped` and `custom`, and `effective_metadata()` merges XMP and Info by spec precedence. XMP is read from pages, images, forms, fonts and structure elements, decoded from UTF-16/UTF-32, in attribute form, with `x-default` preferred and entity text kept; `date::PdfDate` parses PDF dates and `pdf_extensions()` reads developer extensions. (#1534, #1692, #1696, #1728, #1729, #1730, #1753, #1754, #2151) Thanks @theconor (#1534).
- **Attachments and associated files** — `associated_files` reads PDF/A-3 and e-invoice attachments from any object's `/AF` array, `extract_embedded_files` includes attachment annotations, and `related_files()`, `collection_items` and spec-correct file-specification reading (`/UF`, URL specs) are added. (#1640, #1691, #1693, #1781, #2335)
- **3D, multimedia and web capture** — `three_d(page)`, `ThreeD::animation`, `rich_media(page)`, `alternate_presentations` and `web_capture()` read 3D, RichMedia, slide-show and Web Capture data; 3D default views follow `/3DV`, `/DV`, `/VA` precedence, multimedia entries use their defaults, and Web Capture keeps aliases, image sets, page IDs and zoom. (#1719, #1721, #1734, #1782, #2383, #2385, #2386, #2387)
- **Tagged structure** — `structure_element_for_parent_key`, `structure_element_for_content`, `structure_element_by_id` and `StructTreeRoot::stream_owners` resolve content and IDs to structure elements, which expose title, revision, `/Alt` and `/E`. Role-map chains reach the standard type, more types (Ruby, Warichu, PDF 2.0) are recognised, `/Pg` and `/Lang` are inherited, multi-language text picks the document language, and lists follow `/ListNumbering`. (#1678, #1724, #1725, #1726, #1727, #1732, #2213, #2287, #2766, #2930, #3025)
- **Optional content** — `optional_content()` reads groups and configurations; empty `/Intent` and indirect `/BaseState` are honoured, same-named groups toggle independently, and membership policies count only visibility groups. (#1700, #1777, #2350, #2351, #2868)
- **Structure tree references** — A marked-content id beyond 32 bits wrapped onto a real one, and object references (`OBJR`) in the structure tree were skipped, so form fields and links lost their structure position. Out-of-range ids are refused, and object references resolve to their annotation or XObject. (#1084, #2293)
- **Prepress and DeviceN attributes are read** — Box colour information, printer's marks, trap networks, OPI proxies and the DeviceN attributes dictionary (colorants and mixing hints) are now read, bounded and read-only. (#1736, #1774)
- **Optional content groups told apart by `/Type`** — A membership dictionary was mistaken for a group when it had a `/Name`, and a group without `/Name` for a membership dictionary; they are now told apart by `/Type` (or by `/OCGs` or `/VE`). (#2779)

### Security and hardening

About 80 hardening fixes: certificate encryption, stricter decryption, bounded decompression and memory, and no hangs, panics or stack overflows on hostile files.

- **Metadata stored in the clear** — An encrypted document's metadata stream that does not decrypt but stores an XMP packet in the clear is read as stored and reported as an `Encryption` warning; anything else stays an error.
- **Certificate encryption** — Certificate-encrypted (public-key) documents open with a recipient certificate and RSA private key from Rust, Python, WASM and C, and can be written with certificate encryption; stream crypt filters with their own recipients decrypt correctly. Without a key such files report `Error::Unsupported` naming the security handler they need. (#1351, #1621, #2332)
- **Encrypted saves** — Encrypted documents can be saved incrementally, new objects encrypted under the document's own key, and a save asked to encrypt fails instead of silently writing plaintext. (#1032, #1297, #1974)
- **Correct decryption** — Files the library cannot decrypt are reported as locked instead of read as clear text, every object-stream path decrypts, and strings that fail to decrypt, or that belong to a document not yet opened with its password, are refused instead of returned garbled. A wrong password through the C ABI returns an error, unknown crypt filter methods raise `Unsupported`, and per-string methods, `/Identity` filters, missing `/CFM` or `/Length`, the `/Crypt` filter, `/EncryptMetadata`, `/EFF`, R6 `/Perms` and revision 2 permissions follow the spec. (#1464, #1504, #1510, #1560, #1616, #1638, #1655, #1689, #1690, #1755, #2039, #2122, #2245, #2330, #2880, #3343)
- **Decompression bombs** — One decompression budget covers a whole filter chain and a page's concatenated content streams, and LZW, Brotli, RunLength and CCITT stop at the limit like Flate. LZW, CCITT and SASLprep run on in-tree code, and invalid `PDF_OXIDE_MAX_DECOMPRESS_MB` values are rejected with a warning. (#232, #1947, #1948, #1949, #2099, #2100, #2103, #2663)
- **Memory exhaustion** — Declared image sizes, CCITT `/DecodeParms`, predictor `/Columns` and Type 1 glyph counts are checked before allocating, and images over 256 MiB are refused before inflation. OCR widths, separation plates, clip masks, Form XObject nesting, HTML-to-PDF data-URI images and CSS lengths, and CLI or MCP page ranges are all bounded. (#1120, #1378, #1950, #1951, #1952, #1953, #1954, #1955, #1956, #1960, #1978, #2044, #2079, #2991, #3033, #3041, #3042, #3049)
- **Path traversal** — `extract_embedded_files` returns attachment names as safe file names, and OCR language codes cannot name paths outside the model cache. (#1975, #1983)
- **Cycles and deep nesting** — Cyclic outlines, form-field `/Kids`, structure trees, shared page subtrees, self-referencing colour spaces and functions, and mutually referring destinations terminate without hanging or overflowing the stack; dropped bookmarks are reported. Deep HTML and CSS nesting in `Pdf::from_html_css` cannot overflow the caller's stack. (#1946, #1963, #1964, #2035, #2078, #2123, #2155, #3208)
- **No panics on malformed input** — NaN glyph widths and span positions, unclosed `<style>` or `<script>`, hostile `/ByteRange` values, and huge or reversed CFF, ToUnicode, `cmap` format 12, signature and xref offsets no longer panic or overflow. Malformed sampled functions raise errors, and loading signing credentials reports the real error. Thanks @MattDavis00 (#3059). (#994, #1171, #1438, #1957, #1958, #1959, #1962, #2077, #3059)
- **Linear-time edge cases** — Type 4 functions, overlapping CMap `cidrange` entries, LZW CLEAR codes, xref rebuilds, deep marked content, `BT`/`ET` pairing and object-stream parsing take time proportional to their input. Self-referencing Type 3 glyphs stop at 50,000 glyphs, and JPEG 2000 tiles, name trees and squiggly-underline annotations are bounded.
- **More crafted-input hardening** — Further malformed rendering inputs, damaged object headers, deeply nested objects and damaged content streams no longer panic, abort the process or take excessive time, and two recovery paths are deterministic. (#997, #1377, #1398, #1399, #1474, #3014)
- **Revision 5 AES-256 files decrypt** — AES-256 revision 5 files authenticated but decrypted every stream to noise. They now decrypt correctly. (#1068)
- **Signature coverage is measured** — `covers_whole_document` now measures what the byte range covers instead of counting its entries. (#1375)
- **Encryption written per the specification** — AES-256 encryption dictionaries carry `/Perms`; the editor can set `/EncryptMetadata`, and RC4-40 is written as revision 3 when revision-3-only permission bits are cleared; the public owner and user password-hash functions return an error for revisions 5 and 6 instead of invalid values. (#2758, #2759, #2760)

### Parsing, repair and diagnostics

About 70 parser and repair fixes: damaged files open more often, malformed bytes no longer hide content, and recoveries are reported as warnings.

- **Hybrid files and xref streams** — An incremental update keeps its subsection numbering when a subsection opens with a free or hidden object (`0000000000 65535 f`); only a whole table headed `1 N` that proves itself misnumbered is read from object 0, so the catalog and page tree are no longer freed (a 12-page file read as 1 page). An xref stream's predictor rows follow its `/Columns`; rows that do not fit it are refused and the table is rebuilt, instead of being read as wrong offsets.
- **Concurrency and panic safety** — Pages read concurrently from one shared document no longer come back empty or wrong, and a nested object load on one thread no longer deadlocks. After a caught panic the loader, warning and font scopes recover, and poisoned locks and caches are reported and rebuilt. (#1588, #2020, #2021, #2023, #2241, #2487)
- **Content streams** — `%` comments are ignored, a comment inside an operand or a run of unreadable bytes no longer hides the rest of the page, operators take only the operands right before them, and whitespace-heavy streams parse in linear time. `BX`, `EX`, `MP` and `DP` parse, streams validate against Annex A, and inline images keep their first byte, are read by length and consume their whole `EI`. (#1003, #1618, #2126, #2225, #2485, #2697, #2700, #2776, #2876, #2903)
- **Lexer and objects** — The lexer follows ISO 32000 for hex data, null entries, NUL white space, literal-string line ends and undefined escapes; names keep 8-bit bytes and `#XX` escapes; object headers are lexed as tokens. One bad dictionary entry is dropped and reported, and text strings without a byte order mark decode as PDFDocEncoding per Annex D. Thanks @norbusan (#2425). (#1591, #1656, #1737, #2148, #2152, #2236, #2242, #2248, #2425, #2786, #2870, #2995, #3016)
- **Streams and filters** — Streams with a wrong `/Length` are recovered at `endstream`, indirect `/Filter` and `/DecodeParms` are read per filter, partial predictor rows decode, and empty or truncated deflate streams decode again. `set_external_stream_resolver` supplies bytes for external-file streams, which otherwise raise `Error::Unsupported`. (#1354, #1462, #1467, #1505, #1617, #2246, #2717)
- **Page tree** — Missing `/Type`, indirect or bare-reference `/Kids`, stale `/Count` and unresolvable kids no longer lose, shift or repeat pages, and every lookup path maps an index to the same page. Pages without a usable `/MediaBox` read consistently, and `version()` reports a later catalog `/Version` or a version above 2.0 with a warning. (#1367, #1468, #1477, #1511, #1590, #1659, #2092, #2166, #2240, #2740, #2773, #2774, #2977)
- **Cross-reference and trailer** — Trailers on the `trailer` line, after binary bytes or with nested entries like `/Encrypt` are read whole. Hybrid files read `/XRefStm`, xref streams decode through every filter and predictor stage, files with over a million objects open, and freed, unknown, out-of-range or beyond-`/Size` entries are handled without a full rebuild. (#1124, #1475, #1484, #1636, #1653, #1654, #1744, #2124, #2125, #2153, #2244, #2769, #2772)
- **Damaged-file recovery** — Recovery is deterministic, keeps trailer entries from the xref stream dictionary, reads stale-offset objects from their own header, follows `/Extends` order and keeps headers followed by comments. (#1082, #1401, #1506, #2297, #2745, #3098)
- **Diagnostics** — Empty or undecodable streams, header-recovered Flate and LZW data, bad key lengths, page-tree repairs and defaulted font or soft-mask parameters appear in `structured_warnings`, and truncation warnings name their own document. Parse errors no longer dump the rest of the file as bytes. (#1251, #2154, #2312, #2324, #2691, #2867, #2869)
- **Misnumbered xref subsections and stream end bytes** — A cross-reference subsection starting at 1 but beginning with the object-0 entry failed to open, and a stream with an indirect `/Length` lost a final CR data byte. Both now read correctly. (#1338, #2251)
- **Text strings decode UTF-8, UTF-16 and language escapes** — UTF-8 text strings with a byte order mark were read as PDFDocEncoding, a UTF-16 decode failure fell back to reading the raw bytes as UTF-8, and language escapes were left in the text. One decoder now handles all three. (#1661, #1751, #2033)

### Language bindings

About 250 additions and fixes across the C ABI and 19 language bindings: safer handles, typed errors with the core's reason, thread-safe reads, batched native calls and working packages.

#### All bindings and the C ABI

- **All bindings / C ABI: safety** — Exports catch panics and return an error code instead of aborting the host, and reset output lengths and buffers on panic. A live handle of the wrong kind is rejected with `ERR_INVALID_ARG`; `pdf_page_builder_done` and page-handle frees no longer double free or write into freed memory. Read-only calls borrow the document immutably; byte inputs and results over 2 GiB are refused instead of truncated; page-box, size, rotation and image-format getters return real values; outline, page-label and XMP JSON is valid; an encrypted save refuses a non-UTF-8 owner password; unknown compliance levels are refused; the header declares every exported function. (#994, #1570, #1571, #1574, #1578, #1715, #1961, #2014, #2015, #2150, #2631, #2632, #2634, #3032, #3244, #3259, #3262, #3341)
- **All bindings / C ABI: new API reach** — `pdf_oxide_last_error_message()`, `pdf_oxide_version()`, `pdf_pdf_a_get_warning`, check-box editing, per-image bounding box and matrix, full Markdown/HTML/text/render option sets, strict mode (`pdf_document_set_strict`, Python `strict=True`), signing into an existing signature field, named destinations in document builders, read-only page boxes, Unicode-mapping provenance and search results with per-run boxes reach every binding. Structured warnings arrive as native records instead of raw JSON, and every runtime-loading binding searches `PDF_OXIDE_LIB_PATH`, `PDF_OXIDE_LIB_DIR` and the installed copy in one order. (#1089, #1192, #1717, #2404, #2416, #2470, #2577, #2666, #3038, #3055, #3107)
- **All bindings: errors and verdicts** — Go, PHP and Objective-C errors carry the core's failure reason; Ruby, C++, Julia, Elixir, Clojure, R, Zig, Dart and Swift read the error code before trusting a signature or compliance verdict; C++, Swift, Zig, R, Julia and Dart return missing values as optional instead of raising "error code 0". Elixir and Zig float coercion is uniform and lint-enforced. (#2566, #2567, #2681, #3247)
- **All bindings: batched reads** — JS, Go, C#, Swift, Dart, Ruby, PHP, R, C++, Objective-C, Zig, Julia and Elixir read a page's words, characters, lines and tables in one native call each; rendered and extracted image bytes are copied once. (#2539, #2541, #2555)
- **C ABI: document-wide signature verification** — `pdf_document_verify_all_signatures` always returned "unsupported" although several bindings wrapped it; it now returns real verdicts (intact, modified after the latest signature, invalid, or undecided) and never reports intact when it cannot decide. (#2551)
- **C ABI: timestamp byte lifetime documented** — The header states that `pdf_timestamp_get_token` and `pdf_timestamp_get_message_imprint` return bytes borrowed from the timestamp handle, valid until it is freed. (#2633)

#### Python, Node/JS and WASM

- **Python: threads and new calls** — Extraction, conversion and rendering release the GIL, and read methods take shared borrows so threads read one document concurrently; `extract_text_pages`, `to_markdown_pages` and `render_pages` process page ranges on threads. `from_bytes` keeps one copy of the file (half the memory), `extract_chars` and line/word getters avoid copies and GIL holds, and log records are no longer forwarded only to be dropped. New `extract_text_ocr_only(page, engine)`, `is_encrypted()`, `open_with_password`, `open_with_password_from_bytes`, `extract_structured_json`, `close()`/`closed` with `with`/`async with`, and distinct `PdfOxideError` subclasses. The wheel contains its extension module again. (#1426, #1991, #1994, #2542, #2697, #3065, #3335, #3336, #3344) Thanks @andriusval (#2491, #2492, #2493, #2504, #3335, #3336).
- **Python: fixes** — `len(doc)`, indexing and reads reflect page edits, destructive redaction, erasures and PDF/A conversion; `page_count` is a plain `int`; `AsyncPdfDocument` exposes `page_count`, `metadata`, `pages` and `len()` and keeps static/instance kinds; arguments are type- and range-checked with `ValueError`; `get_element` returns the element; `BlendMode`, `LineCap` and `LineJoin` are values; spurious deprecation warnings are gone; `StreamingTable.flush()` and `batch_size` are deprecated; every public name imports from `pdf_oxide`. (#1988, #1989, #1990, #1992, #1993, #1995, #1996, #1997, #1998, #1999, #2000, #2001, #2003, #2004, #2494, #3268, #3269, #3271)
- **Node/JS: features** — Text extraction options, layers, inks, spans, page labels, XMP, page elements, fonts and annotations are readable; rendering-manager methods render and write files; the signature manager signs with PKCS#12 and PEM; `validatePdfX` and `validatePdfUA`; `WorkerExtractionStream` and the worker pool handle buffer-opened documents without recopying bytes; characters build about 5× faster. (#2508, #2513, #3028, #3105, #3106, #3166)
- **Node/JS: fixes** — Builders, managers and the worker pool work under ES modules, missing exports are defined, and the pool survives an idle event loop and replaces dead workers. Error codes map to the correct typed exceptions everywhere, including workers, and messages end with the core's reason; unbacked methods throw `UnsupportedFeatureException`; `searchContent` searches literally; compliance failures reject; signing results are V8-owned Buffers; streams yield between pages; addon declarations match the C header. (#1565, #1579, #1599, #2012, #2149, #2495, #2496, #2497, #2498, #2499, #2507, #2510, #2512, #3282, #3283)
- **WASM: results and edits** — Structured results are plain objects; every read sees every edit (rotations, boxes, form fills, redactions, metadata, merges, page deletes and moves), and consecutive edits re-parse once at the next read. Opening keeps one copy of the file (half the memory), `splitByBookmarks` returns `Uint8Array` parts, and `saveToBytes` keeps PDF/A conversion, erasures and earlier edits together. (#2005, #2006, #2010, #2011, #2127, #2611, #2614, #2615, #3285, #3286)
- **WASM: errors and packaging** — Errors are `Error` objects with `code`, `op`, message and stack, panics report their message, and documents gain an idempotent `close`, `isEncrypted`, `openWithPassword` and `extractStructuredJson`. `exportFormData` works in memory, timestamps are numbers not BigInt, class arguments are no longer consumed, and the npm package ships the optimised, size-gated build. (#1979, #2007, #2008, #2009, #2013, #2612, #2613, #3287)
- **Python: async and parallel work** — `AsyncPdfDocument.open(path, max_workers=n)` sets the pool size, calls after close fail clearly, and a call during an edit says to await the edit; `extract_all_text_parallel` and `extract_all_markdown_parallel` are bound, and the README explains threads, shared documents, one document per worker and processes. (#2505, #2506)
- **Python: logging left alone** — Importing `pdf_oxide` changed logger propagation; it now only attaches a `NullHandler`, and `pdf_oxide.quiet_logs()` silences logs on request. (#2647)

#### Go, C# and the JVM languages

- **Go** — Goroutines sharing one `PdfDocument` read in parallel; `PdfDocument` gains erase, sign, verify and region-render methods, and both backends gain FDF/XFDF import and new document calls. Handles close safely beside running calls and are freed when collected; `ExtractTables` no longer leaks; a wrong password returns `ErrInvalidPassword`; errors gain `Op`, the core's reason and new sentinels for `errors.Is`; `RenderedImage.Bytes()` replaces `Data()`. (#1588, #1589, #2520, #2521, #2522, #2523, #3254)
- **C#: features** — Per-page async streams, cancellation tokens on every async call, a lazy `Pages`, buffer overloads, `RenderImageFormat` overloads and `DocumentEditor.SaveToBytes(SaveOptions)`. (#2533, #2536)
- **C#: fixes** — Disposing documents, editors, signatures and certificates frees native objects, and `ExtractImages` no longer leaks image buffers; Office conversion and `Open` pass native-sized lengths. Save, render and string failures throw typed exceptions naming the operation and the core's reason; a wrong password throws `InvalidPassword`; editor, OCR, Office and validator calls hold the right document lock; nullable warnings fail the build; the NuGet build fails if a runtime's native library is missing. (#1572, #1580, #2016, #2017, #2528, #2529, #2530, #2531, #2532, #2887, #3297)
- **Java, Kotlin, Scala** — `CompletableFuture` reads on a bounded, injectable executor, an idiomatic data surface, strings received as UTF-16 directly, and `version()`, `isEncrypted()`, `hasStructureTree()`, `toPlainText()`, `Pdf.fromText(...)`; Java, Kotlin, Scala and Clojure read `documentInfo()`. Incremental saves, bookmark splitting, search options, PDF/X validation, `validatePdfA`/`validatePdfUa` violations and `PdfSigner.verify` work for real. (#1534, #2525, #2526, #2527, #2534, #2537, #2540, #2550)
- **Java: fixes** — `Pdf` and `DocumentEditor` close safely beside running calls and are freed by a Cleaner; dense pages no longer exhaust the JNI local-reference table; the binding compiles on Java 11 and the JNI crate builds again; zero handles raise instead of crashing; concurrent native-library loads wait instead of failing; `PdfException.op()` names the operation; the loader reports the five bundled platforms accurately. (#1598, #2018, #2019, #2524, #2895, #3170, #3303)
- **Clojure** — The facade gains page geometry, version, encryption, structure and document information functions. (#2599)

#### Other languages

- **Ruby** — Native calls release the GVL and threads read one document concurrently; documents build, convert to Office formats and read words, paths, signatures and the security store. Byte strings containing NUL open as PDFs, `Pdf.from_images` keeps every image, a wrong password raises `EncryptedError`, `PdfSigner` keeps its certificate alive, arguments are validated, errors carry `code` and `op`, and `native_version` reports the loaded library. (#2568, #2569, #2571, #2579, #3309, #3310, #3311)
- **PHP** — `composer require` installs the native library through a Composer plugin, verified against a published SHA-256 manifest. Adds `openWithPassword`, `isEncrypted`, `authenticate`, `words()`, document building and page box, line, path, table, form, font, annotation and signature reads; `PdfSigner::verify` truly verifies; validators raise typed exceptions with `getOperation()`; `openBytes()` no longer leaks a temp file. (#2544, #2545, #2546, #2547, #2549, #2578, #2616, #2617)
- **C++** — `pdf_oxide::Error` carries the core's reason, CMake configures for headers alone, tests use unique temporary files, and the vendored nlohmann/json is 3.12.0. (#2583)
- **Swift** — `SharedDocument` shares one document across tasks with `async` calls off the cooperative pool; the package resolves by URL and version through a root manifest and pkg-config; verdicts throw the error code instead of returning false. (#2554, #2557, #2683, #3031)
- **Objective-C** — `POXSharedDocument` shares a document across queues with background completion handlers; errors carry a typed `POXErrorCode`; calls after `-close` fail with an `NSError`. (#2562, #2564, #2565)
- **Dart** — The package downloads and verifies the native library matching its version (also Julia); raw-handle access is removed; signature errors raise instead of becoming verdicts; `getDss()` returns null when there is no security store. (#2576, #2618)
- **R** — The package builds offline from its source tarball as CRAN builds it; strings are marked UTF-8; handles are tagged by kind; array lengths and page indices are validated; every export has a manual page. (#2600, #2601, #2602, #3029, #3312, #3313)
- **Julia** — `Char` is renamed `TextChar` to stop shadowing `Base.Char`; handles, documents, strings and font bytes stay alive for the whole native call; the library path resolves at load time; `element_provenance` is added. (#2588, #2589, #2591, #3315, #3316)
- **Zig** — `structuredWarnings` records own their strings, `lastErrorOp()` and `lastErrorMessage()` report failures, and inputs over 2 GiB return `ERR_INVALID_ARG` instead of panicking. (#1575, #2584, #2585)
- **Elixir** — The published package includes its C header so `mix compile` succeeds; closing a handle no longer frees it under a running NIF; `!` variants exist; I/O NIFs run on dirty schedulers; annotation and security-store stubs return real values. (#972, #2592, #2594)
- **Ruby and PHP: real results instead of placeholders** — Ruby `media_box`, `crop_box`, `width`, `height` and `rotation` read the page instead of returning zeros, and `form_fields` returns the fields and raises on error instead of `[]`. PHP `AutoExtractor` returns the library's reason, confidence and regions instead of a fixed confidence of 1.0, and `extractDocumentJson()` returns extraction results instead of the classification. (#2548, #2570)
- **C++: a page cannot outlive a temporary document** — `Document::open(path).page(0)` compiled and left the page pointing at a destroyed document; `page()` is now callable only on a named document. (#2582)


### CLI and MCP server

Ten fixes making CLI options and the MCP server behave as documented.

- **Passwords and redaction** — Editing commands, including `decrypt`, use the `--password` given, and `redact --rect PAGE:` counts pages from 1. (#2040, #2041, #2042)
- **Options and output paths** — `--quiet` silences every status line, `delete` counts a repeated page once, bad `watermark --color` or `redact --fill` colours are refused, read commands honour `-o`, and default outputs land beside the input. (#2051, #2052, #2053, #2054)
- **MCP server** — `extract` gains a working `include_images` and `auto` gains `pages`; tool failures return as `isError` results, and messages without an `id` get no reply. (#2048, #2049, #2050)
- **`split` refuses out-of-range pages** — `split --pages` with a page past the end wrote a malformed PDF and exited 0. Every page-taking command now reports an out-of-range error. (#2043)

### Packaging, build and CI

About 70 build and CI changes: leaner dependency trees, verified release artifacts, and CI gates for binding parity, fuzzing and coverage.

- **Leaner builds** — The crate declares only `rlib`, office conversion sits behind the default `office` feature, and `env_logger` moves behind `dev-tools`. `chrono`, `linfa`, duplicate quick-xml versions and heavy barcode image encoders are gone; `fips` and `legacy-crypto` build together, and the `gpu` feature states it enables CPU ONNX backends only. (#1280, #2098, #2104, #2649, #2650, #2664, #2665, #2688, #3129)
- **Release packaging** — Linux manylinux2014 wheels install on glibc 2.17, install scripts verify SHA-256 digests, npm packages carry provenance, and every archive and JVM jar ships MIT and Apache-2.0 texts. The Java sources jar drops native libraries, tag source archives are complete, the Swift package is checked on Linux and macOS, and publish jobs name a missing registry setup. (#1347, #1386, #1441, #1981, #2619, #2620, #2885, #2896, #3030, #3031, #3225)
- **Dependencies** — The crate builds against every `office_oxide` 0.1.x release, the `ocr` feature compiles again, and JBIG2 and JPEG 2000 decoders are pinned. `rustls` is updated, OSV-Scanner reads every lockfile and manifest, and all manifests get update automation and weekly advisory review. (#980, #1546, #1548, #1597, #1982, #2102, #2191, #2651, #2687, #2689, #2708)
- **Binding conformance** — A per-language contract and API-parity gate hold every binding to its API surface, with Clojure arities and declared C symbols checked and coverage under per-binding Codecov flags. Every numbered example runs in CI against a 17-operation matrix, and lint tools, path filters and dead-code reports are in place. (#1573, #2511, #2514, #2599, #2603, #2627, #2630, #2635, #2637, #2638, #2639, #2652)
- **Testing and fuzzing** — Fuzzing covers image decoders, encryption R2–R6 and writer round trips; tests run under cargo-nextest with per-module coverage floors, a mutation baseline, a wasm32 tier and a pinned public PDF corpus. Written files are validated by independent readers, and tests no longer pass silently when a fixture is absent. (#1255, #1348, #2127, #2518, #2607, #2608, #2609, #2636, #2648, #2653, #2654, #2655, #2656, #2797)
- **CI hygiene** — Six outputs no longer depend on hash-map order, workflow scripts take values through `env:`, artifact transfers retry, and lock order is checked in debug builds. Names of other PDF products and real document text are kept out of code and fixtures. (#1027, #1169, #1437, #1443, #2502, #2798, #2871)
- **Benchmarks** — The timing tool reports mean and tail percentiles, the cross-language benchmark gains Python and Java runners and runs in CI, `scripts/check_speed_claim.py` re-measures README speed claims, and `corpus_sig --sketch` compares corpora without sharing text. (#1352, #2275, #2543, #3036)
- **Code organisation** — Text model types move to `pdf_oxide::model`, shared helpers to `foundation`, and the ruled-table detector to its own module, all without behaviour change. (#2471, #2668, #2671, #2682)
- **Fuzzing reaches rendering and signatures** — Fuzzing now builds with rendering and signatures, walks every page and the outline, structure tree and metadata, bounds time and memory per input, starts from committed seeds with a persisted corpus, and runs nightly and on pull requests touching any source. (#1172, #1965, #1966, #1967, #1968)
- **`table-ml` feature removed** — The `table-ml` feature gated no code and only linked a second PDF engine. It is gone, along with six dependencies. (#1555)
- **Clojure artifact version** — The Clojure binding was published under a stale version number. Its version is now synced with the release. (#1442)
- **Internal** — Dead code and misleading comments removed, duplicated thresholds documented, the crate parseable by syntax tools again for mutation testing, missing boundary and concurrency tests added (including a shared-document matrix across bindings and a save round trip of read entries), a stray crash dump removed, and stale tests fixed. (#1175, #1176, #1349, #1395, #1440, #1459, #1566, #1567, #1594, #1609, #2026, #2032, #2139, #2141, #2144, #2405)
- **Version pins checked in CI** — Binding READMEs, the C++ Conan recipe and the Java loader constant named 0.3.53 to 0.3.69; `scripts/sync_version.py` now covers them and CI fails on drift. Binding README examples call real methods (Swift `openFromBytes`, Objective-C selectors), the Zig README builds the `ocr-ort` feature CI tests, and the Dart and Elixir changelogs gain 0.3.79 entries. (#2552, #2556, #2558, #2560, #2563, #2572, #2574, #2580, #2587, #2596, #2598)
- **Typed Python wheels** — The release build fails when a wheel ships the `py.typed` marker without its `.pyi` stubs. (#2621)
- **Dependency advisories** — `lcms2` 6.3.0 (the locked versions were yanked), `rustix` 1.1.6 and `serde_json` 1.0.157 fix advisories; `tract-onnx` 0.23 drops the unmaintained `anymap2`; the Go bindings are built and scanned with Go 1.26.11. (#3017, #3018, #3019, #3020, #3127, #3141, #3144, #3373, #3374, #3377)
- **FIPS Go static libraries link** — The FIPS release's Go static libraries kept LLVM bitcode that Go 1.26 cgo rejects; they are now stripped like the standard release's. (#3143)
- **Internal: CI and repository hygiene** — Every CI job has a timeout, binding workflows use their own build caches, CI compiles rendering-gated examples, dead jobs and scripts are removed, Elixir's Credo runs its checks, binding tests assert outcomes instead of accepting any result, `corpus_sig` hashes text with a stable FNV-1a, Python and PHP CI jobs on new runner images pass again, and issue numbers and plan references are removed from tests, fuzz targets, examples and comments. (#2486, #2490, #2575, #2595, #2597, #2604, #2605, #2606, #2610, #2626, #2628, #2629, #2679, #2801, #3001, #3134, #3142)

### Documentation

About 20 documentation fixes so API docs, READMEs and contributor guides match the shipped code.

- **API reference** — docs.rs covers the OCR, rendering, signature and barcode APIs; `Rect`, `SpanMergingConfig`, `/Artifact` handling and `use_adaptive_tj_threshold` document their real behaviour, and every environment variable is listed and checked in CI. An outdated speed table leaves the crate front page. (#954, #969, #2666, #2707, #2799, #2882, #2883, #2884, #2891)
- **Binding READMEs** — Every binding README follows one template with CI-checked quick starts, and the Go, PHP, Python, Node, WASM, Kotlin and Zig docs state their real versions, backends, settings and platforms. (#2002, #2522, #2561, #2886, #2888, #2890, #2892, #2893, #2894, #2897, #2900)
- **Contributor docs and spec citations** — Contributor guides list the CI gates that run and point at existing files, every cited ISO 32000-1 clause exists and is checked, and profile-less DeviceCMYK rendering is documented as a deliberate departure from the spec formula. (#1118, #1173, #1178, #1439, #1672, #2800, #2872, #2873, #2874)
- **README benchmark claims** — The README no longer calls its benchmark corpus real-world: it states what the corpus is, gives medians with the tail disclosed, and reports speed and quality on a separate set of real-world documents, noting that the quality metric ignores reading order. (#1387, #1418, #1454, #1457, #1460, #1461)
- **Threads and async in every binding** — The binding contract has an async and concurrency section, and the Rust guide and the Scala, C++, Zig, Julia, Elixir and Dart READMEs say what may run concurrently on one handle, which calls are exclusive, that there is no cancellation, and how to offload work (`spawn_blocking`, `Isolate.run`, `std::async`). The `parallel` module's docs no longer claim `PdfDocument` is not `Send`/`Sync`. (#2501, #2535, #2538, #2559, #2573, #2581, #2586, #2590, #2593)
- **Getting-started guides that run** — The README's Rust quick start compiles and its shared-library recipe builds a cdylib; the Rust and Python getting-started guides use only real features, classes and methods; `ARCHITECTURE.md` and `DEVELOPMENT_GUIDE.md` describe the current code. (#2622, #2623, #2624, #2625)

### Deprecated

Each is removed in 0.4.0.

- **Rust:** `TextPipelineConfig::pdfplumber_compatible()` is renamed `simple_reading_order()`; the spacing settings nothing read (`geometric_spacing`, `SpacingConfig`, `TjThresholdConfig`, the `spacing` and `tj_threshold` fields) (#2468); `layout::graph_based_reading_order` (#2477).
- **Rust and Python:** five `ExtractionProfile` settings no extraction code reads, and the Python getters for two of them (#2662).
- **WASM:** the password argument of the `WasmPdfDocument` constructor; use `WasmPdfDocument.openWithPassword` (#2612).
- **C#:** `ErrorMapper` and the 41 exception types the binding never throws (#2532); the `int format` render overloads and `SaveToBytesWithOptions(bool, bool, bool)` (#2533).
- **Go:** `SearchAllVerbose` and `ErrNotImplementedInPurego` (#2522).
- **PHP:** the `oxide*` accessors (use `pdfOxide*`) and `pdfEstimateRenderTime` (#2549).
- **JS:** `wrapMethod` and `wrapAsyncMethod` (#2497).

### Known limitations

- Peak resident memory when reading a long document page after page is higher than in v0.3.78 (83–86 MB against 49 MB on a 1,100-page volume); the live heap is lower, and the difference is memory the worker threads' allocator keeps.

### Thanks

Thank you to everyone who reported issues in this release: @andriusval, @ankursri494, @aryan-79, @asarkhipov, @bbcriston, @bernd-k1337, @caleb, @cemoktra, @Chaz6, @domudev, @dunnkers, @egitmusaev-turboden, @erichevers, @gforsyth4, @huin, @ivaylopg, @LeafWare, @leoschweizer, @MattDavis00, @metalmon, @metheglin, @mwade-noetic, @nmoreaud, @norbusan, @nparola-buk, @opticsWolf, @potatochipcoconut, @rhrywnak, @rontubali, @saona-raimundo, @schelip, @sparkyandrew, @TD-Sky, @theconor, @thinkbig1979, @thomas-strafrac, @tobocop2, @Tsafaras, @TYLDA-Solutions, @ultrasaurus, @upascal, @xemwebe, @xugangqiang.

## [0.3.78] - 2026-09-09

> Correctness under audit: 144 defects across rendering, text, reading order, files and colour

The bulk of this release is an audit of contributions merged since v0.3.77,
plus what a four-engine reference panel found when the result was measured
against it. Two of the fixes are security-relevant: AES-256 encryption wrote
files nothing could decrypt, and an incremental update dropped `/Encrypt`
from the trailer while appending its objects in plaintext. Five more were
aborts on valid files, which `panic = "abort"` turns into a dead host
process rather than a catchable error.

### Added

- **Structured diagnostics are readable from every binding built on the C ABI, and from WASM** — extraction records what it could not do (an unreadable font, a page with no text layer, a dropped glyph) as `Warning` values carrying a category, a page number and a message. Until now nothing outside Rust could see them: there was no C entry point, so all eighteen bindings were blind to every diagnostic the library produced. `pdf_document_structured_warnings` and `pdf_document_take_structured_warnings` return them as JSON, and `structuredWarnings` / `takeStructuredWarnings` return them as objects from WASM. The two accessors differ in whether they drain: reading is non-destructive, taking clears (#1190).
- **A memory budget for rendering, so a page cannot demand more than the host has** — `RenderOptions::max_output_pixels` (default `DEFAULT_MAX_OUTPUT_PIXELS`, 16 megapixels) bounds the output raster, and over budget the scale is reduced to fit rather than the render failing: a caller who asked for an image of a huge page wants the image. Nothing in a PDF bounds `page_box × scale` — Table 30 defines `/MediaBox` with no ceiling — and Annex C.1 puts staying inside available memory on the reader, so the bound has to be the reader's. Because the budget also sets the footprint an image is decoded for, it bounds the decode and not merely the buffer: on the pathological page below, peak memory falls to 799 MB at 4 megapixels. Lower it on mobile and WASM, raise it for print; 16 megapixels clears a 4K display and A4 at 300 dpi, and no page in a 2007-document corpus reaches half of it (#1244).
- **A `page_bbox()` accessor on text elements, reachable from the C ABI and the bindings built on it** — for a run drawn under a rotated text matrix it reports the run's rectangle mapped into the page's displayed frame. Two limits are worth stating plainly, because the accessor is narrower than it sounds. It is the identity when the run's own `rotation_degrees` is zero, so a landscape page stored portrait with `/Rotate 90` and ordinary horizontal text — the commonest rotated-page shape — still reports pre-`/Rotate` space. And WASM cannot reach it: it is a method rather than a serialized field, and the two fields it derives from are `#[serde(skip)]`. Internal consumers such as `extract_text_in_rect` still select on the uncorrected rectangle, so feeding a reported rect back does not yet round-trip on a rotated page (#1056, #1057).

### Changed

- **Two dependencies that nothing imported were removed, taking 43 packages out of the tree** — `imageproc` and `tokenizers` were declared optional, wired into the `ocr` and `ml` features, and referenced by zero lines of Rust anywhere in the workspace. Both also sat on the `cargo-shear` ignore list, which is why the unused-dependency gate never reported them: that list exists for crates used behind a `dep:` feature gate (`cms`, `rsa`, `x509-parser` genuinely are), and these two had outlived it. Removing them drops 43 packages including the `esaxx-rs` / `onig-sys` / `spm_precompiled` C/C++ chain, `nalgebra`, and `ab_glyph`. Both are also gone from the ignore list, so the gate can police them from now on. `ocr` and `ml` build unchanged; there is no behavioural difference, because nothing was calling them.
- **`ttf-parser` is now reached only by our own font parsing** — with `imageproc` gone, the `imageproc` → `ab_glyph` → `owned_ttf_parser` → `ttf-parser` chain leaves the tree, and `fontdb` 0.24 had already dropped its own dependency on it. That leaves no third-party consumer at all, so the planned migration onto `skrifa`/`read-fonts` (both already present via `subsetter` and `harfrust`) no longer has to wait on anyone else.
- **Every dependency across every language was refreshed against its registry, and two of the bumps needed code** — the audit queried crates.io, npm, PyPI, NuGet, RubyGems, Maven Central, Clojars, Hex, pub.dev, Packagist, CRAN and the GitHub API for the current release of every declared dependency in all eighteen bindings, then applied what was safe to apply. Two Rust upgrades were breaking at the source level rather than merely at the version number: `taffy` 0.14 retyped `min_size` / `max_size` as `LengthPercentageAuto` (only `size` and `flex_basis` still take `Dimension`), and `quick-xml` 0.42 moved element names and attribute values from bytes to `str` and made `xml11_content()` return the `Cow` directly instead of a `Result`. The remaining Rust bumps — `brotli` 9, `office_oxide` 0.1.9, `ort` 2.0.0-rc.13, `regex` 1.13, `uuid` 1.26, `smallvec` 1.16, `bytes` 1.12, `crc32fast` 1.5 — are source-compatible. Four were held back deliberately, each for a reason the version number does not show: `tract` stays on 0.22 because 0.23 pulls `dyn-eq` (MPL-2.0) into the graph, which the licence policy rejects, and raises the ML features' rustc floor to 1.91; `aes` stays on 0.9.2 because 0.9.3 raised its own floor above this crate's 1.88; `simplecov` stays on 0.22 because 1.x requires Ruby 3.2 while the gem supports 3.1; and the Dart package is already at the newest versions its declared SDK floor allows. Java moves to JUnit 5.14.4, AssertJ 3.27.7, SLF4J 2.0.19 and current Maven plugins; Kotlin to 2.4.10; Scala to the 3.3.8 LTS; Clojure to cljfmt 0.16.5 and tools.build 0.10.14; .NET to Test SDK 18.9.0 and xunit.runner.visualstudio 4.0.0; Ruby, PHP and Elixir to their current lines.
- **The action pins in CI said one version and ran another** — thirty-odd `uses:` lines pinned a SHA with a `# vN` comment that had stopped matching what the SHA actually was: `actions/cache` was commented `v4` while running v6.1.0, `actions/setup-dotnet` `v5` while running v6.0.0, `actions/github-script` `v7` while running v9.0.0. Every pin now carries the exact tag its SHA resolves to, and fifteen actions advanced to their current release. Two were deliberately held back rather than advanced: `gradle/actions` stays on the v5 line because v6 moves its caching component to a proprietary licence whose use requires accepting Gradle's commercial Terms of Use, and `ebitengine/purego` stays on v0.10.2 because v0.11.0 requires Go 1.25, which would raise the Go binding's floor from 1.21.
- **Dependabot watched seven ecosystems out of the fifteen the repository actually has** — Maven, Gradle, Composer, pub, Hex, Swift and the runnable examples' own manifests had no coverage at all, which is why the Java, Kotlin, Dart and PHP toolchains had drifted years behind while the Rust and GitHub Actions ones stayed current. All of them are now watched.

### Security

- **AES-256 encryption wrote a file nothing could decrypt, including this library** — the write handler generated its own random file encryption key while `/UE` wrapped a different one, so the key recovered on open was never the key the streams were encrypted with. A round-trip extracted `""`. Reproduced by execution before being fixed; AES-128, RC4 and the wrong-password path are pinned as controls, so a future change cannot fix one arm by breaking another (#1160).
- **An incremental update dropped `/Encrypt` and `/ID` from the trailer and appended its objects unencrypted** — §7.5.6 requires an incremental update to carry the original trailer's entries forward, and §7.6.1 makes `/Encrypt` the document's declaration that its strings and streams are encrypted. Dropping it while appending plaintext objects produced a file whose new content was readable to anyone and whose old content no reader could decrypt (#1161).

### Fixed

- **A zero-length or truncated compressed stream failed to decode, dropping content the file does depend on** — flate2 1.1.10 rejects a deflate stream that stops without a final block marker, which zlib and every earlier flate2 returned as success. Two shapes of stream in the wild hit this. A truncated cross-reference stream (51 compressed bytes decoding to 70) made xref parsing fail, so the reader fell back to reconstruction, rebuilt the page tree from the wrong objects and assembled page 1 without its header. A *zero-length* stream — what a zero-area transparency group is written as, and which the partial-recovery path could not rescue because all three of its strategies require a non-empty buffer — failed as an empty form XObject, aborting the parent content stream part-way through and losing every mark painted after it, including a figure's only colour. Both now decode: a truncated stream yields the prefix it decoded, and an empty stream yields no bytes.
- **GitHub source archives of the repository contained only the PHP binding** — `.gitattributes` carried `export-ignore` rules for every other top-level directory, added in v0.3.56 and widened in v0.3.77 to slim the Packagist dist. `git archive` honours them, and so do the release "Source code" assets, "Download ZIP" and codeload tarballs: the v0.3.77 source tarball had 79 entries and no `src/`, and OpenSSF Scorecard, which reads the repository through that tarball, reported no security policy, no fuzzing and no workflows. The rules are removed; slimming the Composer package moves to a subtree split of `php/` (#1347).
- **Text inside a form XObject whose `/Resources` is an indirect reference was painted with a fallback font as Latin-1 garbage** — §7.3.10 lets any object value be written as a reference and Table 79 keeps a form's resources in its own dictionary, but the renderer seeded its font and colour-space caches only from a direct dictionary, so the form's fonts were never loaded. The reference is now resolved before seeding; images in the same form were never affected, and `extract_text` was already correct, which is what made the loss silent. Reported by @metheglin (#1309).
- **An exponential (Type 2) shading function was evaluated at its input's position within `/Domain`, not at the input** — Table 40 (`docs/spec/pdf.md`:7068) gives `yⱼ = C0ⱼ + xᴺ × (C1ⱼ − C0ⱼ)` on the input `x` itself, and `/Domain` only clips it. The shading resolver computed `(x − d0) / (d1 − d0)` first, which is invisible while a function's domain is `[0 1]` and wrong for any other: a stitching sub-function declaring `/Domain [-2 5]` and fed `[0 1]` by its `/Encode` was evaluated at `(x + 2) / 7`, so the ramp's first stop came out two sevenths of the way toward the next colour (`(180, 75, 0)` where the file's `C0` is red). Exposed by this release's move from reading `C0`/`C1` to evaluating the function; caught by the resolution-pipeline probes once the rendering tier ran them.

- **A booktabs table's first row-group was emitted as prose while the groups beside it read as tables** — the intersection grid is built from closed cells. On a results table with full-width rules between its row-groups, hairlines between a few columns and a shaded last row per group, the shaded rows' rectangles close their cells and yield a grid for two groups; the third group's unshaded rows are bounded by rules and crossed by the hairlines, but the shaded row's top edge stops at the hairline instead of crossing it, so none of those rows has a closed cell. The grid's slice of that group is its one shaded row, which the section-divider split isolates and the validity filter drops, and the group's rows fall to the prose flow as bold fragments. The horizontal-rules detector reads exactly such bands but only ran when the grid found nothing; it now runs as well when the grid did, from the rule lines only (a shaded row's rectangle contributes an edge that would split the band), keeping each band no grid table already spans — measured against the band's own height, since the grid's one-row slice overlaps the band it was cut from — and consolidating the survivors afterwards, because consolidating first fused every band into one fragment that overlapped a grid table and was thrown away with the missing group. §14.8.4.3.4 makes a row the element that holds its cells, boxed or not. A band is read only where a grid table stands within a couple of rows of it and the band covers most of *that* table's width — a row-group of the same table runs its whole measure — which keeps a form's field labels and a model summary's three lines under a layers table (a 108 pt block beside a 534 pt table, whose rows would otherwise be emitted twice) as the prose they are; measured over the 2008-document battery, 43 documents gain table rows on rule-bounded groups with no word lost from plain text. The group's columns come from text-edge clustering — twelve where the grid groups have ten — which is the rules-only detector's known shape and a separate matter. The fixture had to make its shaded rectangles abut the hairlines exactly; overlapping them by a few points closes the cells and the grid reads all three groups (#1344).

- **A JPEG 2000 image in an `/Indexed` space lost its colour: the page came out neutral grey** — §7.4.9 (`docs/spec/pdf.md`:3143) has the dictionary's `/ColorSpace` decide how a `/JPXDecode` image's samples are read: "If present, it shall determine how the image samples are interpreted, and the colour space specifications in the JPEG2000 data shall be ignored." An `/Indexed` space makes the codestream's single component a table index. The JP2 file on the page that exposed this carries a palette box of its own for those same indices, and the decoder was left to resolve it, so one declared component came back as three, and the first of them — the red channel — then stood in for the whole pixel. A page whose palette is sixteen entries, four of them distinctly blue, rendered `R = G = B` at 246.45 where v0.3.77 read `246.45 / 248.29 / 248.29` and MuPDF, pdfium and poppler all show the same `R < G < B` tint. A first attempt routed the decoded buffer through the palette expansion every other filter uses and made the page darker and still grey, because the buffer already held resolved RGB rather than indices. The decoder is now asked for the palette *indices* — its own palette is never consulted — and they come back unscaled, one byte each, so the dictionary's table is read at 8 bits per index whatever `/BitsPerComponent` says the codestream packed them at; an index component deeper than 8 bits is refused, since §8.6.6.3 bounds `hival` at 255. The fixture is generated: a 4x2 4-bit codestream of indices `0 1 2 3 / 3 2 1 0` in a JP2 whose own palette is a grey ramp, against a dictionary palette of red, green, blue and white — the render must show those four colours in that order and no neutral pixel (#1334).

- **A paragraph set in per-word runs was cut down an aligned word gap, and a hyphenated word lost its second half** — the XY-cut finds a column corridor where the density profile falls under a fraction of its peak, which is right for a gutter beside a dense column: a stray stub or a folio in the gutter must not hide it. But where one side of a region is much denser than the other, a band holding a row or two of ordinary words scores as a valley too. On a magazine page whose justified paragraph is emitted as one run per word — the word gaps exceed the merge threshold — the listing above it and the footnotes below made the left mass dense, everything right of x≈165 fell under the threshold, and the "valley" ran seventy points wide with `is`, `no` and `file` inside it on the paragraph's own rows. Its centre landed in the word gap after `no`, the full lines around it crossed the corridor, and once this release lowered the crossed-corridor guard's column-height bar the two halves (0.79 of the region) passed as columns: `pro-` was emitted with the listing's right-hand fragments, three lines from `ceeds`, and `proceeds` left the page. What tells that corridor from a gutter is the rows it divides: every row with runs on both sides of the split held letters inside the corridor, where the page's real gutter, measured the same way, holds letters on two of sixteen such rows (a line end in the valley's fringe, a listing fragment) and a two-column paper's per-word title puts `to` and `GeV` in its gutter on one row of thirty. The cut is now refused when at least two of the divided rows, and at least half of them, hold letters inside the corridor that continue the row's own text — a word space or less after the run to their left; digits alone are not counted, so a folio or a verse number centred between columns stays furniture, and a chart's axis title beside a paragraph, three ems from its line end, does not count either. A row is divided only when both its sides carry letters, so a column of tick numerals is not the other half of a paragraph's lines. Two intermediate rules were measured on the 2008-document battery and rejected — one refused the real gutter through the column's ragged line ends, one refused every abstract set between a paper's header and its columns. §9.4.4 has a horizontal run occupy one unbroken interval on the writing axis, so a run of letters inside the corridor is proof there is text there and no column boundary on that row. Sourced by bisecting the release range; v0.3.77's own chopping of the page's letter-spaced listing is unchanged (#1340).

- **A book's cropped-off margin numbers stayed in the text and broke the words beside them** — a book set from a print master carries the proof's marginal line numbers in its content stream and crops them away: `MediaBox [0 0 480 678]`, `CropBox [41.76 41.76 438.24 636.24]`, numbers at x≈456. Table 30 (`docs/spec/pdf.md`:5761) makes the CropBox "the region to which the contents of the page shall be clipped (cropped) when displayed or printed"; the renderer honoured it and text extraction clipped to the MediaBox only, so the numbers stayed on the page. Once the leaf sort banded on the baseline — itself correct — a number landed between a wrap hyphen and its line break, `prove a theo- 18` / `rem`, and the dehyphenation rule, which needs `<lower>-\n<lower>`, could not fire: `theorem` and `Compliance` fell out of the page's words. Text is now clipped to CropBox ∩ MediaBox, falling back to the MediaBox when the CropBox is absent, malformed or misses the medium, and a run straddling the crop edge is kept so bleed and trim marks are never lost (#1340).

- **A two-column regulation page was read straight across the gutter where a table crossed it** — since the table filter began judging by the public predicate, the page's full-measure resistance table is detected, correctly, and that detection reached the dispatch's tabular override: `is_multi_column_page` is true, a table exists, and `multicol_signal_is_tabular` reports the multi-column signal as coming from the table alone. It cannot do otherwise — it keeps the *minimum* left edge of each row band, which on a two-column page is the left margin on every band, so the right column is never seen. The page was sorted row-aware and every wrapped word at the seam was cut: `Warning devices must be config-` / `ured` never rejoined. The column branches decline the page for a good reason (the table's rows and caption straddle the gutter, so there is no clean corridor), and what the dispatch keeps when it declines is the content stream's own order, which §14.8.2.3 (`docs/spec/pdf.md`:37221) asks writers to set "from column to column". The override is now withheld whenever the prose outside the tables starts at exactly two column positions; a single-column page carrying the same table keeps its row-aware order (#1340).

- **A two-column journal page lost its gutter when a float crossed the channel** — the gate that stops a data grid's inter-column gap being taken for a page gutter asks whether the content outside the tables is single-column, and answered by taking the minimum left edge in each Y band. A band crosses the whole page, so wherever both columns print on one line it records only the left margin; a balanced two-column page cannot produce two clusters under that measurement. On the page that exposed it, 42 of 55 bands shared one cluster, the classifier's gutter at x=303.48 was thrown away, and the columns were read straight across — splicing the left column between `Septem-` and `ber`. A separate predicate now walks each band left to right, opens a column start wherever the gap since the last ink exceeds 10 pt, and is true only when exactly two clusters carry a sixth of the starts each; on that page, 107 starts in two clusters of 42 and 37. The old predicate is left where it decides the row-aware sort, because rewriting it there moved eight documents in a sweep, at least three for the worse. `September 1977` returns whole and the document's long-word deficit against poppler falls 60 → 49, losing nothing.

- **A numeric grid's own column gap was taken for a page gutter, and every row was cut at it** — a grid has real empty corridors between its columns, and the fallback gutter detector sweeps the middle of the page for the widest one, so each row's right-hand cells surfaced as a column-run eleven lines below the label they belong to. The class gate does not stop this: a column of short numerals reads as a reference list and the labelled half as mixed content. The page's own signal was already computed one branch later — one dominant left-edge cluster outside the tables means single-column prose with a grid on it — and is now consulted before the corridor sweep as well. Only the fallback is gated; `prose_two_column_gutter` keeps deciding genuine two-column bodies, pinned by a two-column body with a table beside it. §14.8.4.3.4 (`docs/spec/pdf.md`:37805) makes a row the element that holds its cells, so a grid row is one reading unit. Sourced by a 254-revision bisect to the change that began keeping words the grid does not re-emit; that change stands — over the document the token multiset is identical with and without this fix, only grouping and order move.

- **A contents page was emitted as a rail of bare section numbers followed by titles with no numbers** — the guard that refuses a column cut through a table counts the runs on the left that blanket the right column, and counted a run as a row only when some span in the right partition shared its band. A data row satisfies that; a labelled row drawn as one run does not, and on a contents page the candidate split falls between the section number and the title so both land on the left and nothing on the right vouches for the row. The guard counted zero rows on a page made entirely of them: `10.3.1 300 Multiple Choices......` became `10.3.1` and, sixty lines later, `300 Multiple Choices......`. A blanketing run is furniture only when it is alone on its row — nothing in the right partition shares its band and nothing on that band is printed to its left — so a full-measure title or caption is still furniture and a labelled row is counted again. §9.4.4 (`docs/spec/pdf.md`:17396) has a horizontal show-string occupy one unbroken interval on the writing axis, so a run reaching across a corridor is proof the corridor is not empty there. The document's numeric-only line count returns to v0.3.77's 2.

- **Three full-measure lines were enough to refuse a column cut, and a share too low to refuse one at all** — the veto that refuses a column cut through a table's rows counted the left rows whose ink blankets the right column and refused at three. A two-column page with a heading, a footnote and a caption has exactly three among a hundred and lost its columns for them, every line spliced to the one printed beside it. The count is now read as a share of the side, since a table's header and every data row run the whole measure; the absolute floor of three stays so a short region cannot veto on a fraction alone. The share was then set from both bounds the corpus gives rather than one: a quarter cleared the 3-of-100 page and cleared two real tables with it — a contents page whose shallower entries put 6 of 49 rows across the right column (0.122) came out as a rail of numbers, and a ruled table in a rotated frame lost its cells. A tenth sits between 0.03 and 0.122 and nothing observed falls in the gap. Measured in `.text` lines against v0.3.77: a headers/footers page 122 → 65 → 147, an arXiv paper 1516 → 1431 → 1541.

- **A column that ends early was refused as a column, and the page read straight across** — the crossed-corridor guard added for the newspaper masthead above asked that the two sides of a cut end within a fifth of the region's height of each other. Columns of running text are only that coextensive when nothing interrupts them: a photograph, an advertisement or the end of a story stops one column above its neighbour, and the corpus pairs sit at 0.48, 0.746 and 0.79. Refusing there splices two unrelated sentences — `knitted together Aristotelian brother in The Fishermen could` — and tears any word hyphenated at the seam (`post-in-` / `dependence`). The shapes the guard exists to refuse are far shorter than a column: a masthead's side covers 28% of its region, a page-number column is a band nested inside the titles beside it. The threshold is now what separates a column from a band — a column covers at least half the region it is a column of. And a single crossing run is left out of each side's height measurement: a banner bucketed by its left edge into one column had been stretching that column to 152 pt of a 159 pt region, scoring two identical 112 pt columns at 70% of each other and refusing the cut, after which the recursion peeled the banner off and read the first two rows row-major and the rest column-major. Two or more crossings keep the raw measurement, because there they are the page's content. The masthead page is unaffected: its nameplate side stays a ~78 pt band against a ~279 pt region.

- **Three glyphs of a display equation were promoted as table stub labels and reordered the paragraph around them** — the stub-label promotion looks for a sparse column of labels beside a dense column of data, clustering spans on their left edge. A mathematics page whose lines are cut into many runs by inline symbols offers three single glyphs of an equation as its sparse column; hoisting them to the head of their block put a trailing line ahead of the line it continues — `criterionThe ridge regression`. Gating the promotion on a detected table was tried first and was too blunt: it also stopped the promotion on prose pages where it was ordering correctly (`Department of Legal ...`). What goes wrong is the shape of the candidates. §14.8.4.3.4 makes a stub cell carry the row's name — text, not a lone glyph — so most candidates must now be more than one character. Over the 2008-document corpus, words torn apart against v0.3.77 fall from 12 documents / 15 words to 11 / 13 with zero newly-damaged words on any surface; un-gating without the guard brings the fusion back, measured.

- **Markdown and HTML spliced two-column pages that plain text read correctly** — `reorder_two_column_prose` is shared by all three surfaces "so every flow agrees on the reading order of a two-column body", but the converters asked only the geometric gutter detector, which demands a corridor wider than a dense journal page gives it, and never the classifier the text path falls back to. Over a multi-column corpus the text path took a column branch on 91 of 149 pages where the converters could take one on 5. Returning `false` also told the pipeline the caller had no opinion, so a row-major order was re-derived and consecutive same-baseline spans were joined into one line: `is a less toxic properties against several RNA viruses`. §14.8.2.3.1 leaves an untagged page with no reading order, and the layout model in §14.8.3 reads a multi-column body one column at a time; the converters now run the same fallback the text path does. This is the largest single share of the converter-stage cost recorded under #1339 — the cost is the fix.

- **Two footers stamped on top of each other were shuffled into one line** — row membership was decided from vertical evidence alone, and a footer stamped 0.145 pt above an earlier one passes every vertical test, so both were assigned one row and ordered by left edge: `The Molecular Probes The Molecular Probes(R) Handbook: (TM) Handbook: A Guide to Fluorescent...`. §9.4.4 advances the text position along the writing axis by each glyph's displacement, so a run occupies one unbroken interval there, and two runs whose intervals overlap by more than a quarter of the shorter (and two points) cannot both be reading matter on one line. The stamped footers overlap by 95%. The test is against every span already on a row, not only its seed, because the second footer collides with the first's continuation. A blank run is exempt — one drawn a fifth of a point under a heading belongs to that heading's row, which an existing test pins. Introduced when row keys began coming from an explicit assignment; before that the two footers landed in different bands by grid phase, so the correct output was luck. v0.3.77, MuPDF and pdfium all emit two lines.

- **A blank rotated run stranded a table label on a line of its own** — a run with no glyphs displaces nothing on any axis (§9.4.4), so its rotation records the text matrix that happened to be in force, not evidence about the page. A rotated watermark scatters blank runs across every row it crosses; two of them landed between a journal table's row label and its first cell, and the axis-change line break fired twice, once entering them and once leaving. An axis change now breaks a line only between two runs that both carry ink. Making blank cross-axis runs transparent altogether was tried and rejected: it let the page's rotated stamp join the body text after it (`Downloaded from ... 2019` acquired `<! f (2 %d/t %d/d`), which is the second symptom reported alongside this one, made worse.

- **A tagged form's callout labels were emitted fifteen lines late** — a marked-content id is unique within its content stream, so the lookup that places tagged runs keys on `(scope, id)`, which is right where a page and a form both number from zero. A form may instead share one continuous numbering with the page that draws it, and a structure element may reference those ids as bare integers with no `/Stm`, which §14.7.4.3 resolves against the page; the glyphs carry the form's scope, the element asks for the page's, and the element emits nothing. The unreferenced-id tail then appends those runs after the whole structure-ordered page, so on a tax form both `TIP` labels were lifted out of the paragraphs they interrupt. A cross-scope match is now allowed only for a bare id that exactly one stream numbers; where a page and a form both number 0 the scoped key stands alone, and the collision fixture passes unaltered. Swept over 497 documents, exactly one file differs — the reporting one — and every hunk moves a label back between its paragraphs.

- **A rotated page's table cells were emitted twice, once by the table and once as prose** — a span is claimed by a table by measuring it against the runs a cell actually renders, and mapping a rotated page into the reading frame moved the table's box and each cell's box but left `TableCell::spans` in page space. The two sides never met, so no cell claimed the runs it draws and `Alpha`, `Beta`, `Gamma` and `Delta` each appeared twice on a page whose grid rendered correctly. The runs now travel with the cell through the same mapping the page's own spans get.

- **A heading drawn twice for fake bold came out as doubled words** — a page that fakes a bold face draws every glyph in a grey pass and a black pass a fraction of a point apart, and nothing deduplicated the pair: `SICHERHEITSSICHERHEITS CHECKLISTECHECKLISTE`, with no correct copy anywhere. Dedup runs before adjacent spans are merged, so every span is a single glyph, and all three filters declined single glyphs; the geometric one compares only against the immediately preceding span, which cannot work when the row sort emits the whole first pass before the second begins. The content filter now accepts short runs, recording every position a string has been kept at (one slot sees `SICHERHEITS`'s closing `S` overwrite its opening `S`) and matching a short run on the per-glyph advance rather than five points — which is what separates an overprint from the two `l`s of a doubled letter. Plain text is repaired too, from `SICHERHEITS--CHECKLISTE` to `SICHERHEITS-CHECKLISTE`. Positions tracked per string are bounded. Ablated for #1339 and measured 2.7% *faster* with the widening, not slower.

- **A `Tm` repositioning jump was read as the previous glyph's advance, fusing two words** — taking a glyph's width from the distance to the next origin is right while the two are consecutive; a `Tm` inside the text object puts the next origin an arbitrary distance away, and reading that as an advance made the glyph as wide as the jump, closing the gap the word clusterer splits on. A footer setting `(page)` at x=100 and `(312)` at x=140 became `page312`, and the rotation those words carry went with them. §9.4.4 makes the advance the glyph's own displacement, bounded by its design width: beyond one and a half em the distance is not an advance and the nominal width stands. Three rotated-text fixtures that were red on the branch are green again.

- **Per-glyph advances were recorded per byte, not per character** — `TextSpan::char_widths` carries one advance per character of `text`, but was filled by asking how much the accumulating `String` had grown, which answers in bytes. An em dash is one character and three bytes, so it contributed three entries of a third of its advance and every glyph after it carried a neighbour's width: `AB—CD` at 10 pt gave `[6.67, 6.67, 1.83, 1.83, 1.83, 7.22, 7.22]`, seven entries for five characters, and now `[6.67, 6.67, 5.50, 7.22, 7.22]`. This is the drift an earlier fix recorded from the other side — "on a table-of-contents line containing an em dash the widths ran two entries out of step" — and fixed there by preferring measured offsets. §9.4.4 gives each glyph one displacement, and the array has exactly as many entries as the text has characters. The fixture includes an all-ASCII control that passes either way, because an ASCII-only fixture would not exercise the defect.

- **A Standard-14 font's em dash and en dash advanced 550 units, and the run beside it acquired a space** — the built-in width tables ran from code 32 to 126, so every glyph above printable ASCII fell to the generic 550/1000 em default. Helvetica advances an em dash by a full em, so a regulation caption's `TABLE 66.01–11(5)—C` at 8 pt ended 3.65 pt short of its own ink, the small-capitals run beside it appeared to sit across a gap the page does not have, and the space heuristic — which widens its bar at a font-size change — wrote the gap out: `TABLE 66.01–11(5)—C OORDINATES OF CHROMATICITY`. Five captions across three CFR volumes came apart this way and one lost its last word. Which code carries which glyph depends on the named encoding, and Annex D.2 lists both: StandardEncoding puts the em dash at 208 and the en dash at 177, WinAnsiEncoding at 151 and 150; the caption declares StandardEncoding, which is why covering only the WinAnsi block left it unchanged. MacRomanEncoding names different glyphs in that range and keeps the previous behaviour, as does any font with `/Differences` or its own `/Widths`. §9.6.2.2 (`docs/spec/pdf.md`:17706) has the reader supply the metrics when a Standard-14 dictionary omits `/Widths` (#1345).

- **Small capitals after a full-size initial were separated from it by a space** — a regulatory table titles itself with a full-size `C` followed by `OORDINATES` in small capitals: two show operators in one font at two sizes on one baseline, the second beginning at the first's advance edge. `small_caps_glue` recognised the shape and admitted the merge, but only into `should_merge`, whose branch then asks the space heuristic whether to separate the runs — and the heuristic widens its bar 30% at a font-size change, and answered yes, handed 8.977 against a 0.778 threshold for a measured gap of −0.002 pt. The single-character case had its own direct-concatenation branch; the multi-character case now has one too. §9.3.1 makes the font size a graphics-state parameter that may change between show operators, and nothing in §9.4 makes such a change a word boundary. `COORDINATES`, `WHERE`, `APPROPRIATE`, `DEADLINES` and `MAXIMUM` are whole again; a genuine word space still separates.

- **A shading with a non-monotonic ramp rendered blank** — §8.7.4.5.3 gives the colour at parametric distance t as the shading's function at t. Resolving only `/Domain`'s two ends and handing the rasteriser a two-stop gradient is faithful for a monotonic ramp and discards any other: one axial shading in the corpus ramps white to near-black and back to white across 5120 samples, both ends resolved to white, and the page rendered blank (mean RGB 255, coverage 0) where poppler and PyMuPDF paint it at 193.2 and 192.9. v0.3.77 had painted it as a near-black slab, so this release first turned a wrong answer into no answer. The resolver now samples the ramp at 33 points across `/Domain` and both the axial and radial backends build their gradient from that list; the page lands at 193.57. Where the ramp cannot be resolved at all the black-to-white safety net still applies, so an unreadable shading paints something rather than nothing.

- **Converting a 725-page book went from 42.8 s to 74.8 s, past the corpus harness's budget** — the space test introduced with the stamped-footer fix above was evaluated for every candidate row, scanning that row's members, for every span on the page: quadratic in the spans a page carries. A run is only ever placed on its nearest row, so the test now runs once, on the row that won on distance. The one behavioural difference is stated: a vetoed run now opens a row of its own rather than falling to the second-nearest row, which is the better answer for a footer stamped over another footer. Timings on that book, all three surfaces: 74.8 s before, 44.2 s after, against 42.8 s with the test removed entirely (#1339).

- **The converter stage's remaining slowdown against v0.3.77 was recovered where it could be without moving output** — `snap_baselines_to_rows` compared each span against every row seeded so far; rows are now indexed by baseline and only a window is searched, since a row outside `3 + h_i + h_max` can only lose. `classifier_column_gutter` swept the corridor by rescanning every run at each half-point step; two sorted endpoint lists and a binary search answer the same question. On the 725-page book: `snap_baselines_to_rows` 0.565 s → 0.250 s, the corridor scan 0.121 s → 0.074 s, and end to end 39.95 s → 37.82 s, about 1.15x v0.3.77 from 1.22x. Every surface was hashed per page across 208 documents and 2088 pages and is byte-identical. What remains is a constant per-span cost spread across changes that each do more work than v0.3.77 did — table word-span clustering, spatial table passes, and the column classifier the converters had been skipping (#1339).

- **A right-to-left page's diacritics were read as table columns, and its content emitted twice** — the spatial detector has a guard against reading Arabic and Hebrew alignment as columns, but it sat downstream of the detection it was written to prevent: it gated only the text-only *retry*, and by the time it was consulted the main call had produced a table which `return tables` handed straight back. An Urdu verse page with no rects, one path and 25 words — eleven of them zero-width diacritics at aligned x positions — became a 6x4 table on that route, and its runs were then emitted a second time as a trailing paragraph. The duplication has its own cause underneath: the orphan-recovery pass compares a flow span's glyphs against the row text, but flow spans have been through the visual-to-logical bidi reversal and the detector's cell spans have not, so every right-to-left span reads as unclaimed. The decision now happens before detection and is gated on the ruling available: bounding one cell takes two rules on each axis, so fewer than four path primitives cannot describe a grid however they are arranged, and on a page that sparse with more than a third of its spans right-to-left there is no evidence for a table. A genuinely ruled right-to-left table clears the threshold untouched — an appendix table still emits 259 markdown rows, a Persian table 9, a Farsi form 24 (#1328).

- **Dates, percentages and section numbers in right-to-left text gained spurious breaks** — the converters treat a span ending before the previous one begins as a reading discontinuity, a premise that is left-to-right and was already scoped to decline when either side carries a right-to-left character. Absence of such a character does not establish that a run *is* left-to-right. Unicode Standard Annex #9 sorts characters into strong, weak and neutral types, and digits along with `/`, `%`, `-` and `#` are weak or neutral: they take direction from context and assert none of their own. Table 344 defers to that annex by name, making a writing mode's inline-progression direction "subject to local override within the text being laid out, as described in Unicode Standard Annex #9, The Bidirectional Algorithm". A Persian form draws its issue date left-to-right as `1403` `/` `09` `/` `19` at ascending x; the bidi pass reverses it into reading order, and every consecutive pair then steps leftward with no Arabic character anywhere for the guard to catch, so `19/09/1403` came out `19 / 09 /1403` and `50%` came out `50 %`. The asymmetry was the diagnosis: the final pair ends at 160.32 against a previous start of 160.22 and misses the backward-step test by a tenth of a point where the other three met it. The rule now needs positive evidence — a strong left-to-right character present and no right-to-left one (#1318).

- **A sentence fragment was promoted to a heading on a garbled page** — heading promotion reads typography: font size, weight, word count, capitalisation. On a page whose text layer is scrambled those signals survive intact while the words stop forming titles, so a body fragment carrying a large font is promoted. A 1919 broadsheet produced `## Furthermore, one reads in the` and `### palaces league.`, both of which clear every existing test — the first leads with a capital and runs to five words, and the second is two words, under the five-word floor the lowercase-initial rule uses. Two properties of the text settle it without appealing to layout. A title does not end on a function word, because `in`, `the`, `of` and their kin exist to attach what follows them, so a run ending in one has had its continuation cut away; three words are required before that applies, and no auxiliaries or pronouns are listed, since `Let It Be`, `Yes We Can` and `Doctor Who` end exactly so. And a run that opens lowercase and closes on a full stop is a sentence with its head removed. Both tests only ever reject and both are English-shaped, so a heading in another language passes untouched: its words match no entry, and scripts without case report `is_lowercase() == false`. Shared between the markdown and HTML predicates, which gate promotion separately and must agree (#1324).

- **A tall centred title was ordered by its top edge and split the phrase beside it** — rows are assigned by taking whichever of two edges agrees better, baseline or top, which is what lets a superscript, a drop capital or a box carrying a descender join the line it belongs to: between runs of similar height, agreement on either edge implies agreement on the other. That implication fails once one run is much taller. On a government form a 19 pt centred title spans all three lines of an 8 pt stamp printed beside it, so its top edge falls 0.4 pt from the stamp's first line while its baseline sits 11.5 pt away; the better-agreeing edge put the title on that row, between the two halves of one phrase, and pushed the second half onto the line below — `Prescribed by Treasury` / title / `Department Treasury Dept. Cir. 1076` where the file reads `Prescribed by Treasury Department` and then the title. Four of six reference engines emit the whole stamp first. Sharing a row means sharing a baseline, and above twice the height the top edge stops being evidence of that, so only the baseline counts there. §9.4.4 sets the cross-axis displacement component to 0, so a horizontal run's two edges are both fixed by its font — which is why either may be the one the producer aligned on, and why neither can be trusted between runs whose fonts differ this far in size (#1326).

- **A two-line section heading was reduced to its last word** — spans are ordered on the row they belong to rather than on their own baselines, so a row mixing font sizes holds together. Two spans in one row therefore carry the same row key, and a tiebreak read back from that key compares them equal and leaves their order to the sequence they were drawn in. Producers emit space-only runs freely; one drawn a fifth of a point under a heading joins the heading's row, and where it was drawn first it sorted ahead of the heading's own text. The markdown converter saw the first line interrupted, closed it as body text and promoted only the second line, turning `### International Students---Less than Full-Time  Status` into a paragraph plus `### Status`. Every site ordering on a row key now takes the band and `x` from the key and gives the last word to the baseline the page draws — the same rule as the promoted-label fix above, applied wherever a key stands in for a position.

- **A two-column schedule row was split apart and its halves reordered** — reading order breaks a row-band tie on the baseline, which is correct when the values being compared are baselines. One caller does not pass baselines: the pass that lifts a row-spanning label to the head of its block re-keys it to `anchor + 1.0`, an offset chosen to land inside the anchor's band. That is bookkeeping, not a position on the page. A wrapped table cell's continuation line, misread as a label and promoted, shares its column's left edge exactly with the line above it, so the synthetic key outranked a real baseline and the continuation sorted ahead of the line it continues — `Specimen must be received IN LAB no later than` / `12h00 on Tuesday, August 9th` came out as `12h00 on Tuesday, August 9` / `Specimen must be received…` / `th`. All four reference engines agree on the original order. The comparator is split rather than weakened: one form is band-and-x only, the other adds the baseline and is unchanged for every caller passing real geometry, so the OCR fragment injection the tiebreak was added for stays fixed. This change had been landed and reverted twice on conflicting single-document measurements, so both directions are now pinned by tests (#1308).

- **A newspaper nameplate was read after the whole body column** — the column detector leaves runs wider than 55% of the region out of its density profile, so that a banner headline cannot hide the columns beneath it. A run left out of the profile still occupies the page, though: on a front page whose masthead sits to the right of a single body column, the gap between them read as an empty gutter and the cut was taken straight through the full-measure headline, emitting the nameplate and the dateline after the entire column instead of at the top of the page where they are printed. The valley was an artefact of the exclusion rather than a corridor. §9.4.4 computes the glyph displacement along the writing axis and sets the component for the other axis to 0, so a horizontal run occupies one unbroken interval in X; when that interval covers the candidate corridor on both sides there is no column boundary there, and the cut is now refused so the recursion takes a row split first — which is what peels a banner off the columns underneath it. The refusal is deliberately narrow, because a banner above two *ordinary* columns crosses every corridor between them too, and refusing there cost the column split on two-column prose — which then read row-major and glued hyphenated words to the facing column's text (`Caliline`, `secthe`, `conand`). The second condition is the one that separates them: two columns of running text each cover most of the region's height, and the bands this guard exists for do not (the exact bar and the treatment of the crossing run itself were refined later in this release; see the entry on a column that ends early) — a newspaper masthead's side is 28% of the region and a contents page's page-number column 69%, against 99.7% for a prose page's two halves. Counting the crossings instead was measured and rejected: a body page carrying two full-measure headings crosses twice and is still two columns. On the regulation volume the fusions came from, tokens no engine reports go from 621 at v0.3.77 to 598, with no fusions. The crossing is measured with the same core-width estimate the projection uses, because extractor boxes overreach to the right on trailing whitespace and stretched advances (#1303).

- **A timetable read its stage labels one row late** — row membership was decided by quantizing each baseline onto a fixed 3pt grid, which makes it depend on which side of an arbitrary boundary a baseline happens to fall. The grid is sized for 10-12pt body text; at the 5.31pt row pitch of a festival timetable one band spans two rows, so a label drawn between rows banded with the row *below* it and was emitted after a row it is plainly drawn above. Seven labels moved this way. Rows now come from an explicit assignment: the page's dominant text size lays down the grid and every other span joins the row it aligns with best. Producers align mixed sizes sometimes on the baseline and sometimes on the cap top — this page does both — so two runs count as aligned when either edge agrees, whichever agrees better, and taking the *best* row rather than the first within tolerance is what settles a label centred between two rows, which is close to both. §9.4.4 sets the cross-axis displacement component to 0, so a horizontal run's two edges are both fixed by its font and either may be the one the producer aligned on. Applied at every site that orders spans into rows, including the re-sort that lifts row-spanning labels, which otherwise undid the grouping it was handed (#1304).

- **A shading ignored its own `/BBox` and flooded whatever shape used it** — Table 78 says the entry gives "the shading's bounding box … interpreted in the shading's target coordinate space. If present, this bounding box shall be applied as a temporary clipping boundary when the shading is painted, in addition to the current clipping path". It was not applied at all, so a pattern fill covering more area than the shading declares painted the whole fill: a page filling 595 x 842 with a pattern whose shading is bounded to `[72 72 540 720]` covered 74.3% of the page where four engines cover 51.9%. With the box honoured, coverage lands on 0.5190 against MuPDF's 0.5189 and every channel agrees to 0.4 of a level. The mask is only ever narrowed, never widened, and a box that cannot be rasterised is dropped rather than applied — failing to allocate must not paint less than the file asked for (#1256).

- **A shading pattern painted through an image mask came out a flat colour** — §8.7.4.1 lists what a shading pattern set as the current colour may be used with: "painting operators such as **f** (fill), **S** (stroke), **Tj** (show text), or **Do** (paint external object) **with an image mask**". Only `f` was handled. The image-mask path painted its stencil in `gs.fill_color_rgb`, which a *coloured* pattern never sets — it is selected by `/P scn` with no operands — so a page whose whole content is one CCITT stencil filled with an axial gradient rendered in whatever flat colour happened to be current, at mean tone 180.75 against a panel agreeing on 230.01–230.18. The stencil now becomes the coverage the gradient is painted through, sharing one helper with the fill path, and the page moves to 230.30. Its per-channel colour is still wrong — ours reads `[216.7, 219.2, 255.0]` where MuPDF reads `[239.7, 242.4, 208.0]` — so the gradient is painted but not yet evaluated correctly; that residual is tracked separately (#1260).

- **A form's `/BBox` clip dimmed the geometry it was sized around** — Table 95 makes the `/BBox` a clip on the form, and this release began applying it. Producers routinely size the box to *exactly* the content inside it, so the boundary pixels are already partially covered by the content's own antialiasing; multiplying that by the clip's partial coverage attenuates a one-pixel ring no other renderer touches. On a luminosity soft mask whose box maps to precisely the outer extent of the stroke it bounds, we sat 0.54 grey levels off MuPDF where without any clip we sit 0.06. Rasterising the clip non-antialiased makes it *worse* (0.68), because a box edge landing on a half-pixel then loses the whole column rather than half of it. The clip is now grown by half a device pixel, which changes nothing about its real job — excluding content that lies outside the box — and the test pins both directions: a box sized to its content must not dim it, and a box genuinely smaller must still cut the rest away (#1276).

- **`/CalRGB` was treated as if it were `/DeviceRGB`, rendering everything too dark** — the two shared a dispatch arm, so the components were passed straight through as sRGB. They are CIE values: §8.6.5.3 says "the transformation defined by the **Gamma** and **Matrix** entries … shall be `X = X_A × A^G_R + X_B × B^G_G + X_C × C^G_B`", after which XYZ is projected to the device. With the common `/Gamma [1 1 1]` the components are *linear*, and a linear value read as sRGB is far too dark — linear 0.5 is about sRGB 0.735, not 0.5. On the corpus file for this case we sat 31.5 grey levels below two engines that agreed with each other while coverage matched to 0.0003, which is the signature of a colour-conversion error rather than a geometric one. Gamma and matrix are now applied and the result projected through the existing XYZ-to-sRGB path: mean tone goes from 85.27 to 117.12, against pdfium's 117.12 and MuPDF's 116.83 (#1259).

- **An `/Indexed` fill colour never looked at its palette** — the colour resolver returned `index / 255` as a grey level, so index 3 of a palette of saturated colours painted near-black. §8.6.6.3 makes the palette the definition of the colour, and the same clause governs the operand: the index "should be an integer in the range 0 to *hival*. If the value is a real number, it shall be rounded to the nearest integer; if it is outside the range 0 to *hival*, it shall be adjusted to the nearest value within that range." None of that was happening — no lookup, no rounding, no clamping. The resolver now reads the lookup (string or stream), rounds and clamps the index, and evaluates the entry in the base space, recursing so an `/ICCBased` or `/CalRGB` base is honoured. On the corpus file named for this case, mean tone goes from 222.34 to 233.77 against MuPDF's 233.79 — inside a panel band of 231.72–235.49 it previously sat well below. The image path's out-of-range handling is aligned with the same clause: it painted black, which is a colour the file never named and which darkens the page (#1258).

- **A regression test had outlived the decision it pinned, and passed silently everywhere it could not run** — `fix_535_cmap_miss_recovers_text` asserted that a Type0 font whose `/ToUnicode` misses the drawn codes has its text recovered by treating each CID as a Unicode codepoint, which v0.3.54 introduced. v0.3.71 removed that guess deliberately (#773, #775) because it emitted plausible-but-wrong characters — a `ti` ligature decoding as `:`, so `notificacao` read `no:ficacao` — and the test was never revisited. It went unnoticed for six releases because it read its fixture from an absolute path outside the repository and returned `Ok` when the file was absent, so it executed on one developer machine and nowhere else. Verified to fail identically at the `v0.3.77` tag, so this was never a regression in this release. The test now asserts the current contract — the one code the CMap genuinely covers still decodes, and the uncovered ones are not invented into letters — and builds its own fixture in-code. The wider pattern, 41 such sites across 11 files, is tracked separately (#1249).

- **Everything a page set before invoking a form XObject was thrown away** — §8.10.1 lists what `Do` does to a form (save the state, concatenate `/Matrix`, clip to `/BBox`, paint, restore) and then closes: "Except as described above, the initial graphics state for the form shall be inherited from the graphics state that is in effect at the time **Do** is invoked". The renderer began every form with a fresh state reset to DeviceGray black, so constant alpha, blend mode, colour and colour space set by the caller all vanished at the boundary. A highlight annotation drawn under a multiply blend at `/ca 0.5` painted flat opaque over the words it should have tinted, hiding them; a fill in a `Separation` or `DeviceN` space, whose colour the caller had established, came out as the default black. The form now starts from the invoking state, with only the CTM, the `/BBox` clip and the `q`/`Q` bracket its own. Two cases deliberately keep a fresh state, because they are not invoked by a `Do` in a content stream at all: a soft-mask group, which §11.6.5.2 evaluates in its own initial state, and an annotation appearance, which §12.5.5 renders in its own (#1232, #1233).
- **Labels on a perspective diagram ran together into one token** — the shared text assembly decided whether two runs needed a separator from an axis-aligned gap, `span.bbox.x - (prev.bbox.x + prev.bbox.width)`. For a run on a diagonal baseline `bbox.width` is the width of a box drawn *around* that diagonal rather than an advance along it, so on a figure whose labels sit at 20.3, 25.3, 30.4 and 35.5 degrees the boxes overlap, the gap comes out negative, and consecutive labels concatenated with nothing between them: `Opt_Decoder` and `Opt_Heads` became `Opt_DecoderOpt_Heads`. §9.4.4 puts a glyph's displacement along the writing direction the text matrix establishes, so runs whose matrices differ in rotation are on different axes and cannot be one line — they now break, as they already did in the converter path, which had been taught this for a rotated marginal stamp but shared none of it with the assembly behind `extract_text` (#1243).
- **A shape filled with a gradient was painted a flat colour, usually black** — §8.7.4.1 says that by setting a shading pattern as the current colour "a PDF content stream may use it with painting operators such as **f** (fill), **S** (stroke), **Tj** (show text) … to paint a path, character glyph, or mask with a smooth colour transition", so the gradient is required rather than a nicety. The renderer implemented tiling patterns (PatternType 1) and left shading patterns (PatternType 2) to a solid-colour fallback that painted `fill_color_components` — components a *coloured* pattern never supplies, because it is selected by `/P0 scn` with no operands at all. The fallback therefore painted whatever fill colour happened to be current, and in a stream whose first colour operator is that `scn` that is the initial black. On one approval stamp, a pale green gradient came out as a black rectangle: mean RGB 94, 102, 87 where MuPDF, pdfium and poppler all agree on about 200, 212, 189. Type 2 patterns now reach the same painter the `sh` operator uses, with the filled shape as the clip and the pattern's own matrix for the coordinates — Table 77 is explicit that "when a shading dictionary is used in a type 2 pattern, the coordinates are expressed in pattern space", unlike `sh`, which reads them in current user space (#1247).
- **A CID-keyed CFF font rendered no glyphs at all** — a page whose entire content was a single `Tj` came out blank. The font resolved and its 11396-byte `/FontFile3` parsed; what failed was the dispatch. The renderer asked "does this font have a Unicode cmap?" and let the answer win, but Table 126 *requires* an OpenType `CIDFontType0` to include a `cmap` table, so its presence says nothing about how the codes should be resolved. §9.7.4.2 is explicit that for a CFF-based CIDFont "the CIDs shall be used to determine the GID value ... using the charset table in the CFF program", or where the Top DICT has no CIDFont operators, "used directly as GID values" — the `cmap` belongs to the Type 2 mechanism, which the same clause describes separately as TrueType's way of mapping character codes to glyph indices. Sent through a Unicode lookup instead, every CID resolved to glyph 0 and nothing was painted; the file in question drew its CIDs from an embedded CMap with a private `GrpOne` ordering, for which no predefined table exists either. `CIDFontType0` now takes the CFF route regardless of whether a `cmap` happens to be present (#1224).
- **A soft mask that masks nothing blanked the page it was applied to** — a page whose whole content was a 918 x 427 photograph rendered pure white, because the `/ExtGState` above it set a `/S /Luminosity` soft mask whose transparency group contained, in full, the two bytes `q Q`. Read literally §11.6.5.2 does produce a mask from that: the group paints nothing, so it leaves the backdrop untouched, and Table 144 defaults `/BC` to "the colour space's initial value, representing black", whose luminosity is zero — mask zero everywhere, content erased. Every reference engine disagrees, and not by computing a different value: they discard the mask. Deleting the `/SMask` entry and re-rendering gives MuPDF byte-identical output, and pdfium, poppler and Ghostscript all paint the picture too. It is also the only reading that fits the file, since a producer wanting the photograph invisible would not have embedded it. A luminosity group that paints nothing is now treated as no mask, tested behaviourally rather than by inspecting its operators so that a group drawing only invisible things is caught as well — and only where the file gave no `/BC`, since an explicit backdrop is a deliberate statement about what the mask should be and a producer that wrote one meant it. The rule stays narrow: a group that paints something genuinely dark still masks, which is the feature working (#1252, #1224).
- **A JPEG 2000 image with an opacity channel rendered as a blank page** — a JPX codestream may carry alpha beside its colour, so a greyscale image decodes to two components rather than one, and the decoder rejected any component count it did not recognise. The extraction failed, the `Do` was skipped, and a page whose entire content was one such image came out pure white: total content loss, where MuPDF, pdfium, poppler and Ghostscript all paint it. Table 89's `/SMaskInData` entry settles what to do with that channel, and its default is 0 — "If present, encoded soft-mask image information shall be ignored" — while the same table's `/ColorSpace` entry settles how many of the decoded components are colour, since "if **ColorSpace** is present, any colour space specifications in the JPEG2000 data shall be ignored". The opacity channel is now dropped and the image painted from its colour channels: the page in question goes from blank to ink 0.20461 at mean tone 209.01, against MuPDF's 0.20307 at 208.74. `/SMaskInData` 1 and 2, which ask a reader to *build* a soft mask from that channel, are still ignored (#1224).
- **A 6 MB file could take the host process down with an 11.6 GB allocation** — one page declares a 12608 × 16806 pt medium carrying a JPEG 2000 image of the same 211.9 megapixel size, and nothing anywhere bounded what that cost. The output pixmap was allocated straight from the page box times the scale with no cap, but that was the smaller half of the problem: instrumenting the stages showed peak memory going from 274 MB to 11.3 GB inside a single call, the JPEG 2000 decode, which materialises every resolution level at roughly 70 bytes of working set per decoded pixel. The failure mode made it worse than a slow render — an OOM kill is a signal, not a `Result`, so a thumbnailer or a service rendering untrusted input got a dead process with nothing to catch, and the WASM and mobile targets have far less headroom than the machine that died. Both halves are now bounded. The raster obeys the new budget above, and the decode is told how large the image will actually be painted: images "shall be mapped to the unit square in user space (as are all images)" and are painted by mapping that square "to a region of the page by temporarily altering the CTM", explicitly "regardless of the number of samples in the image" (§8.3.2.4, and §11.6.5.3 for the mask images that share that square), so the stored sample count never determines the painted size and detail finer than the device footprint cannot reach the output. JPEG 2000 stores successive resolution levels, so the decoder stops at the one that covers that footprint instead of decoding samples the sampler would discard; `/Mask` and `/SMask` share the base image's unit square and so share its footprint. Peak memory on that page falls from 11.0 GB to 2.8 GB at the default budget. Formats without a reduced-resolution decode path still decode in full, which is tracked separately (#1244).
- **An ordinary `0.5 g` fill could abort the renderer on a valid file** — ISO 32000-1:2008 §8.6.5.6 makes a bare `g`/`rg`/`k` behave as if it had named the page's `/DefaultGray`, `/DefaultRGB` or `/DefaultCMYK` override, so the colour space's declared family and the operand count the content stream supplies are independent: a one-operand `0.5 g` under `/DefaultGray [/DeviceCMYK]` reached the four-component projection with a single component and indexed out of bounds. With `panic = "abort"` in the release profile that terminated the calling process. The arity precondition now belongs to the projection helpers themselves — two of the three dispatch sites had guarded for it and the third had not — so no caller can omit it (#1146).
- **A zero-dimension `/SMask` aborted the host process** — the soft-mask resample loop computed `sw - 1` on a zero width, which underflows to `u32::MAX` in release and then indexes out of bounds. The sibling `/Mask` loop had been widened to `u64` and given a zero guard for exactly this hazard; the two are the same operation — resample a single-channel mask onto the base grid and fold it into alpha — written out twice, and only one copy was hardened. Both now share one helper that owns the guards. Image `/Width` and `/Height` are also validated rather than cast: Table 89 requires positive integers and §8.9.5.1's image-to-user matrix is undefined at zero, so `-1` no longer becomes 4294967295 nor `2^32` zero (#1147).
- **A `/PageLabels` number tree that referenced an ancestor overflowed the stack** — §7.9.7 describes a number tree as a tree, but nothing in the file format stops a `/Kids` array from naming a node already on the path, and a stack overflow is not a catchable panic. The walk now carries the visited set and depth cap this crate's two other tree walkers already use, degrading to the ranges recovered before the cycle with a warning (#1163).
- **A page box written on the opposite diagonal did not render** — §7.9.5 says a rectangle may be given by "any two diagonally opposite corners" and that readers "should be prepared to normalize" them, but `Rect::from_points` built the struct literally while `Rect::new` — the same type's other constructor — normalised. So `/MediaBox [612 792 0 0]` produced negative extents, and pixmap allocation failed: the page rendered not at all. Both constructors now agree, and the page-box reader normalises at the point it reads the file, so no consumer has to know which diagonal was used (#1164).
- **Two words positioned separately on the same line ran together** — the extractor batches a run of `Tm`-positioned show operations into one span, which keeps a producer that positions every glyph individually from yielding thousands of one-character spans. That continuation test required the same line, the same transform and forward progression, but bounded only the *direction* of the jump and never its *distance*, so a reposition into the next column was accepted and two show operations separated by empty page were glued into one span carrying no separator and a width spanning the void between them. ISO 32000-1:2008 Table 108 gives `Tm` and `Td` the same effect on the text and text line matrices, and `Td`, `TD` and `T*` all end the run outright: continuity is a property of the resulting pen position, not of the operator that moved the pen. The bound is an em rather than a word space deliberately — a producer can leave an intra-word repositioning seam wider than the same font's declared space advance, so no word-space constant separates a seam from a space, and everything below an em is left to the span merger, which reads the source-order evidence that does. The cost was never only a missing space: anything reasoning about a span's extent — table-cell ownership, column detection, reading order — saw one span straddling the gap (#1138).
- **Links, form values, table cells and `preserve_layout` all broke together on a page with a rotated table** — a landscape table typeset on an upright page carries a dominant text-matrix rotation, and the row-major assembler only reads it correctly once the spans are rotated upright. That map was applied inside the converters and left as an unwritten convention of whichever local variable held the mapped spans, so every other page-space value a converter compared them against stayed in the frame the file wrote it in. Four failures followed from the one mismatch: hyperlinks vanished (§12.5.2 puts an annotation's `/Rect` in default user space, and intersecting it against a mapped span matches nothing); form values detached from their fields and collected at the end of the page (widget spans are built from page-space `/Rect` values and were appended to the mapped page spans, so one vector held two frames); every table cell was emitted twice, once by the grid and once as flow text beside it (the table geometry comes from page-space words and paths, so no cell could claim the spans it renders); and `preserve_layout` placed every span wrong, since it writes each bbox straight out as absolute CSS and so needs the frame the page *displays* in. The frame is now a value rather than a convention — link rectangles, widget spans and table geometry follow the spans into it, and layout mode, which consumes no reading order, does not take the map at all. The emitted grid still keeps its page-space row and column orientation; only the cell contents are corrected (#1136).
- **Two columns of sideways text ran together into single lines** — in two independent places. Runs are merged into a rotated line by their offset *across* the writing axis, with nothing said about their separation *along* it, so two columns fused however wide the gutter; a rotated line is the same line with its axes exchanged (ISO 32000-1:2008 §9.4.4 puts the glyph displacement along the text matrix's writing direction) and now takes the same `max(3 × font size, 30 pt)` split the upright path uses, measured along its own axis. Upstream, the `Tm` run-continuation test compared the matrix translation components directly, which assumes a run advancing along `+x` and separating along `y`; under a quarter turn the perpendicular tolerance collapsed to its 0.5 pt floor, so every consecutive glyph of a rotated run became its own span — ten glyphs that batch into one span upright produced ten spans rotated. A frame-correct helper existed but was ANDed onto the raw comparison rather than replacing it, so it could only veto and never admit. The three questions — on the line, forward along it, near enough to the run's end — are now asked once in the run's own frame. Vertical writing mode keeps the raw comparison, since §9.7.4.3 gives it an axis convention the `(a, b)` row does not describe (#1139).
- **A form XObject painted outside its own bounding box** — ISO 32000-1:2008 §8.10.2 step (c) intersects the form's `/BBox`, mapped through `/Matrix`, with the current clipping path before the content stream runs, and Table 78 makes `/BBox` required for exactly that reason; it was never applied, so a form's content bled onto the page. The clip is installed at depth 0 of the nested stream's own clip stack rather than by wrapping the stream's operators in an injected save/restore: a nested stream already gets a fresh stack and `Q` never pops below depth 0, so the clip holds however unbalanced the form's own `q`/`Q` pairs are — which real content streams frequently are. Verified against PyMuPDF and poppler on the pages it changes: the clipped output lands within 0.004 coverage of both references where the unclipped output was off by 0.05–0.08. Annotation appearance streams were exempt at first, because they were positioned by a plain translation to the annotation's lower-left corner rather than by §12.5.5's fit of the mapped box onto `/Rect`, and clipping under that approximation trims real content; with that fit now in place (below) the clip applies to them too (#1167).
- **A JBIG2 stencil `/Mask` was silently ignored, so scanned pages rendered as the raw grey scan** — the stream decoder passes `JBIG2Decode` through untouched, because the pixel decode lives on the image path rather than in the filter chain, so the compressed bitstream reached the stencil loop unchanged. Every sample index then fell past the end of the buffer and took the "no sample to test, leave the base image visible" fallback, which disables the mask completely rather than partially. On a scanned book, where the stencil carries the text and the base image is the grey scan behind it, that left the scan with nothing knocked out: three pages of one such book rendered at mean tone 129–134 where MuPDF and poppler both report 246–251; after the fix they read 246.4 / 251.1 / 248.8 against MuPDF's 245.9 / 251.1 / 248.8 and poppler's 245.8 / 251.1 / 248.8. Polarity follows Table 12's own example, which writes a JBIG2 image as `/DeviceGray /BitsPerComponent 1` — 0 is black there, and ISO 32000-1:2008 §8.9.6.2 makes sample 0 the one that marks the page, which for an explicit `/Mask` means the base image shows through. The decode is now selected on the filter name rather than on the old "is the data smaller than it should be" heuristic, which a small stencil defeats: its compressed form can be the larger of the two (#1197).

- **Extraction wrote library diagnostics into the extracted content** — a page with no text layer had `> [OCR REQUIRED — page N]` and a sentence of English prose inserted into its markdown, and the same notice reached `.text` and `.html`. That is the library's message about the document, not the document's content: it poisons search indexes and RAG corpora, cannot be localised by the application, and on a 60-page scan was the entire output. A scanned page is now reported out of band as a `NoTextLayer` structured warning that the application can render however it likes, and `annotate_skipped_pages` is deprecated with its default flipped to `false`. The corpus shows the size of it plainly: on documents whose pages carry no text, the markdown surface loses several thousand injected tokens and gains nothing (#1189, #933).
- **Two parallel warning systems, and a diagnostic sink that leaked between documents** — the library carried both a free-text `Vec<String>` and the structured `Warning` type, so which of the two a defect was reported through depended on which code path found it, and a caller reading one saw an arbitrary half. The free-text sites are converted and `warnings()` / `take_warnings()` are deprecated. The sink behind the structured half was a process-global `Mutex<Vec<Warning>>` that nothing ever drained: a long-lived process ingesting documents accumulated every warning from every document it had ever opened, and a caller asking about document N received the history of 1..N. It is now thread-local, bounded at 1000 entries, de-duplicated against the last 16, and reports its own truncation rather than silently dropping (#1191).
- **A ruled table's cell text reached the page twice** — three separate ownership rules disagreed about which side renders a span, and each disagreement was a case of two sides comparing spacing they do not have to agree on. Fixed with the repositioning-jump bound and the retention-budget widening above; the reporter's exact reproducer is pinned as its own fixture (#1184).
- **A clipping path whose device bounds miss the pixmap was discarded, painting everything it was meant to hide** — resolving past an arithmetic limit must not resolve in the direction that paints *more* than the file asked for. The same asymmetry now governs both the clip path and the form `/BBox` clip (#1137).
- **A glyph-drop warning fired once per page on every OCR'd PDF** — a glyphless font is how an OCR text layer is *supposed* to be built, so reporting each of its pages as a defect buried real diagnostics under thousands of lines on an ordinary scan (#1140).
- **A damaged or truncated CCITT stencil painted the rows it could not decode as solid ink** — a decoder that stops early left the remaining rows at their initialised value, which under the stencil rule marks the page. An undecodable region now paints nothing rather than a black rectangle over the content beneath it (#1141).
- **`set_excluded_layers` was silently ignored on content streams over 256 KB** — the optional-content filter ran only on the prescan path, which is skipped above that size, so a caller excluding a layer on any substantial document got the layer anyway with no error and no warning (#1142).
- **A colour-key `/Mask` was skipped when the image also carried `/Decode`, and a 1-bpc `/Decode [1 0]` scan rendered as a negative** — §8.9.6.4 puts the colour-key ranges in the image's *pre-`/Decode`* component space, so the two entries compose rather than conflict. A large scanned page came out white-on-black (#1143).
- **Two release notes claimed more than the code does** — the rotated-run bbox correction reaches no internal consumer, and `page_bbox` is unreachable from WASM and is the identity on `/Rotate 90` pages carrying ordinary horizontal text, which is the commonest rotated-page shape. Both notes now say what is true, because a note that overstates is worse than no note: it stops the reader checking (#1144, #1145).
- **Explicit `/Mask` transparency was inverted — the mask painted its complement** — and the pixmap was blitted without premultiplying, which had to be fixed first before the inversion could be measured at all. §8.9.6.2 gives sample 0 the meaning "mark the page", which for an explicit mask means the base image shows through; the code took bit 1 as opaque under a comment citing the very clause that refutes it (#1148).
- **Every AcroForm checkbox and radio button rendered blank, and Hidden annotations were drawn** — `/AS` selects which of an appearance subdictionary's states to draw (§12.5.5) and was not consulted, so a checked box rendered as an empty one; and the `/F` Hidden and NoView flags (Table 165) were ignored, so annotations the file marks as not-for-display appeared (#1149).
- **Every ink plate of a `/Rotate 270` or `/Rotate -90` page was mirrored** — the two renderers built the page transform independently and disagreed about the sign of the determinant, so the same page rendered one way in RGB and mirrored on the separation plates. They now share one transform, which documents the invariant that made them disagree (#1151).
- **Inherited page attributes resolved to the most distant ancestor, and the answer changed past the lazy-load threshold** — §7.7.3.4 makes an inheritable attribute resolve to the *nearest* ancestor that supplies it, and the walk took the furthest; separately, the lazily-loaded path and the eager path disagreed, so the same document gave different `/Resources` depending on its size (#1152).
- **A scope-ignoring marked-content fallback swapped Form XObject text into table cells** — an MCID is unique only within its content-stream scope, so a form XObject's MCID 3 and the page's MCID 3 are different marks. The key is now `(scope, id)` in the four places that needed it, not the one the issue named (#1153).
- **Objects recovered from a truncated file were evicted from the cache and became permanently unreachable** — recovery reconstructs objects the xref cannot reach, so an eviction that assumes it can re-read them from the file is assuming the thing recovery exists to work around. Recovered objects are now pinned (#1154).
- **Unchecked object-number arithmetic on the xref-reconstruction path, and a nondeterministic object-stream walk** — a crafted or corrupt file could overflow the object number, and the objstm walk iterated a `HashMap`, so the same file could reconstruct differently across runs of the same binary (#1155).
- **The `/PlacedPDF` keep-gate tokenised encoded bytes, so an Identity-H page extracted every word twice** — the gate decided whether a placed page duplicates the host by comparing raw string bytes, which for a two-byte CID encoding are not words in any sense. It now decodes before comparing and fails closed (#1156).
- **A sampled tint transform was refused when `/Encode` or `/Decode` held the Table 39 defaults** — the check tested for the *presence* of the entries where it meant to test their *value*, so a file that writes out the defaults explicitly — which is legal and common — had its Separation or DeviceN colour dropped (#1157).
- **CMYK black no longer converted to (0, 0, 0), so five converters stamped grey instead of inheriting the theme** — `0 0 0 1 k` through the process-ink model is a dark grey rather than pure black, and three of the office converters wrote that grey into DOCX, PPTX and XLSX as a hard-coded colour instead of leaving the run unstyled for the theme to supply black. A word-level corpus diff cannot see this at all: the text is identical and only the colour attribute changed (#1158).
- **The CMYK-JPEG inversion gate keyed on the Adobe marker** — Table 13 equates the marker with `ColorTransform 0`, so a CMYK JPEG without the marker took the wrong branch and inverted (#1159).
- **A self-referential form XObject or tiling pattern recursed without a depth guard** — nothing in the file format stops a form's `/Resources /XObject` from naming the form itself, and with `panic = "abort"` a stack overflow is not catchable. Both now carry the depth cap Type 3 glyphs and soft-mask chains already had (#1162).
- **`/CropBox` was parsed and then never used by the renderer** — Table 30 makes the crop box the region to display, and every viewer honours it, so pages rendered at media size and showed the margins the file asked to crop. Verified page for page against `pdftoppm -cropbox` and PyMuPDF, and against the file itself: all 55 pages whose extent changes now render at exactly the size their `/CropBox` declares, accounting for `/Rotate` (#1166).
- **The separation renderer had no inline-image, `sh` or marked-content arms, so optional-content exclusion never reached the ink plates** — two renderers of one page gave contradictory answers about the same ink: content excluded from the RGB render still appeared on the separations (#1165).

- **An annotation's appearance was painted at its own scale instead of being fitted to its rectangle** — ISO 32000-1:2008 §12.5.5 places an appearance stream by mapping the four corners of its `/BBox` through `/Matrix`, taking the smallest upright rectangle enclosing them, and computing the matrix that puts that rectangle onto the annotation's `/Rect`. The renderer translated to the rectangle's lower-left corner and drew the form at whatever size it declared, so a stamp whose `/BBox` was `[0 0 512 543]` inside a 93 × 98 pt `/Rect` covered a fifth of the page. The arithmetic settles it without consulting anything: `512 × 543` is 57% of a 612 × 792 page and the rectangle is 1.9% of it. Four renderers with separate lineages agree to within 0.0002 on the two pages this was found on, and after the fix our coverage lands on their median (0.21936 → 0.01503 against a median of 0.01512; 0.35857 → 0.03843 against 0.03905). A third page moves from 1.8× the panel to its median. With the appearance in the right coordinate system the form's own `/BBox` clip is meaningful again, so the exemption noted above is lifted (#1196).
- **A CCITT image whose `/DecodeParms` is an indirect reference rendered almost blank** — §7.3.10 lets any object be written as an indirect reference and `/DecodeParms` routinely is, but the parameter reader accepted only a dictionary or an array and returned nothing for a reference. Without those parameters the CCITT decode step is skipped altogether, and the *still-compressed* codestream is then unpacked as though it were packed 1-bit pixels: a 221-byte stream standing in for 12,341 bytes of a 344 × 287 image meant everything past the first ~1.8% fell out of bounds and defaulted to white. The file settles the expected value without any renderer — decoding the strip independently gives 13,355 black pixels of 98,728 (0.13527), the image occupies 0.58991 of the page, so the ink is `0.13527 × 0.58991 = 0.07980`, and the four references report 0.08004–0.08297. Coverage moves from 0.00988 to 0.08322 and mean tone to 234.68 against a panel of 234.59–234.64 (#1216).

- **Overprint erased a Separation paint on a composite render, blanking whole pages** — ISO 32000-1:2008 §11.7.3 lets a Separation or DeviceN source address the device's process colorants "as if they were spot colours" only when the group inherits the output device's native colour space; otherwise "the Separation or DeviceN colour space **shall be converted to its alternate colour space**", and §11.7.4.3 NOTE 2 then reads that alternate as the current colour space for Table 149 — its "any process colour space" row, `B = c_s`. Table 149 NOTE 1 says it from the other side: the group's process components "cannot be treated as if they were spot colours in a Separation or DeviceN colour space". With no CMYK sidecar the composite pixmap *is* the group colour space and it is RGB, so the rasteriser has already written the right colour and there is nothing to compose — but Table 149 row 3 was applied anyway, preserving the backdrop on all four process lanes with no spot lane in existence to receive `c_s`. Two scholarly documents painting their body text in `[/Separation /Black …]` under `/OP true /op true /OPM 1` therefore rendered **blank**, at coverage 0.00009 and 0.00286, where MuPDF, pdfium, poppler and Ghostscript all paint them; they now render at 0.17851 and 0.06280, both inside the panel's 0.10070–0.23289 and 0.03743–0.07583. The guard is scoped to the Separation/DeviceN source class: DeviceCMYK-direct and the other process spaces keep their composite behaviour, which 85 existing overprint tests pin and which all still pass (#1215).

- **A Pattern colour space reached through a resource name was not recognised as one, and the fill came out solid black** — the renderer compared `gs.fill_color_space` against the literal string `Pattern`, but that field holds the *resource name* the content stream used. It therefore matched only a stream writing `/Pattern cs` verbatim; a file doing it the ordinary way, `/CS0 cs` where `/CS0` resolves to `/Pattern` or `[/Pattern /DeviceRGB]`, was not treated as a pattern at all. `scn` never recorded the pattern name (§8.7.3.2 makes its operands name a pattern in that space), the tiling rasteriser was never invoked, and the fill fell through to the solid-colour path with `fill_color_rgb` at its untouched default — black. A whole-page pattern fill produced a solid black page. The space is now resolved through the resource dictionary. A TikZ tiling-pattern page moves from mean tone 107.91 to 228.05, inside the panel's 191.41–230.30, and its coverage from 0.63154 to 0.37548, inside the panel's 0.29013–0.46646. A page whose fill is a *shading* pattern (PatternType 2) still renders as a solid slab of the `scn` components, because shading patterns are not implemented; that half of the issue stays open. Making an unpaintable pattern paint *nothing* instead was tried and reverted — it reads as correct, since the operands of an `scn` in a Pattern space name a pattern rather than a colour, but the corpus disagreed: it blanked eleven shading-pattern pages that four renderers agree on, several of which the solid fallback had been matching to five decimal places. In a `[/Pattern <base>]` space `scn` carries base-space components alongside the name, and painting those approximates the gradient far better than painting nothing (#1210).

- **A JPEG 2000 image with no declared colour space rendered as a blank page** — ISO 32000-1:2008 Table 89 makes `/ColorSpace` "Required for images, except those that use the **JPXDecode** filter", and states that when it is absent "the colour space specifications in the JPEG2000 data shall be used". The extractor required it unconditionally and returned `Image missing /ColorSpace`, so a legal file was rejected outright and a page whose only content was such an image came out empty — where MuPDF, pdfium, poppler and Ghostscript all paint it and agree on its tone to within 0.81 of a grey level. The JPX decoder already ignores the entry and derives the pixel format from the codestream's own component count, so nothing downstream needed changing. The page now renders at mean tone 105.73 against MuPDF's 105.73. Found by adjudicating pages that are *identical in both release arms* against the panel — a check no regression sweep runs, because unchanged is precisely what hides a defect of this kind (#1211).

- **Dehyphenation ate a compound's own hyphen, fusing it into a word that exists in no language** — a typesetter breaking `Cross-sectional` across a line writes the real hyphen and then U+00AD, the discretionary-break marker. ISO 32000-1:2008 §14.8.2.2.3 makes that marker invisible content, so it is stripped — but stripping it *before* the wrap decision leaves a bare `Cross-`, which the rejoiner downstream then reads as the wrap marker and removes in turn. `Cross-sectional` came out as `Crosssectional` and `Receiver-operating` as `Receiveroperating`, and three token types that MuPDF, pdfminer.six, pypdf and poppler all report fell to zero. The marker now survives the strip when it directly follows a hyphen-minus at the end of a fragment — the only shape where the two characters mean different things — so the rejoiner can tell the wrap point from the word. A plain wrapped word (`modali-` / `ties`) still rejoins without its marker (#1207).

- **A table cell ran its vertically stacked members together** — all three cell renderers decided whether to separate two consecutive spans by asking `has_horizontal_gap`, which compares x. A cell whose members are stacked, at nearly the same x and different y, therefore had no gap by that test and the two were concatenated: on an architectural site plan whose contour lines carry stacked elevation labels, `128` above `126` came out as `128126`, `124` above `122` as `124122`, and `LOCATION` above its address as `LOCATION123`. §9.4.3 makes those separate tokens — a cell that stacks its members renders them on separate lines — and the paragraph path has always separated lines while the cell path had no equivalent. Found by scoring `.md` against `pymupdf4llm` and `.html` against poppler `pdftohtml`, the first external references either surface has had (#1206).

- **`to_html`'s table-orphan recovery emitted spans the table was about to render anyway** — the recovery, which exists because a span claimed by a table can appear in no cell and was otherwise lost outright, decided "the table did not render this" by looking the span up in `cell.text`. That is not the string the table shows: `render_cell_html` walks `cell.spans` whenever the cell has any, inserting a space where `has_horizontal_gap` finds one and routing each span through `push_span_text`, which can itself split a column-spanning decimal. And for a multi-word span the lookup compared whitespace-normalised text, where the two sides disagree about *where* the spaces go rather than about the glyphs — a table of contents renders `Chapter I— Federal Trade Commission ....` from four cells while the flow span reads `Chapter I—Federal Trade Commission ....`, one file split `Department` across cells as `D epartm ent` and another joined `National Park` into `NationalPark`. The comparison now runs on glyph sequences produced by the same span walk the renderer uses, bounded to a single row: cells of one row are adjacent on the page, so matching across them is right, while matching across the whole table is the looseness that duplicated whole paragraphs on an earlier attempt. Measured over 2008 documents on paragraphs of 25 glyphs or more, duplicates fall from 45 to 5 — below v0.3.77's own 7 — while the surface drops 4,016 fewer token types than v0.3.77 does (#1150).

- **A line whose words sat on jittered baselines came out backwards in `to_markdown` and `to_html`** — `XYCutStrategy`'s leaf sort, which is what the default strategy falls back to whenever a file carries no structure tree, ordered spans by `bbox.top()` and fell back to `x` only when the two tops were *exactly* equal. Exact equality is not a row test: any sub-point difference put two words of one line into different "rows", the `x` tiebreak never ran, and the order degenerated into a pure descending sort. On a scanned book's OCR layer, whose per-word baselines jitter by a couple of points, whole lines were emitted right to left. `top()` is also the wrong edge to band on, because it moves with the font size — a line mixing 2 pt punctuation with 8 pt words has tops further apart than the line spacing while the baselines agree to a fraction of a point — and ISO 32000-1:2008 §9.4.4, which puts the glyph displacement along the writing axis, makes the baseline what identifies a line. Both now use the banded-baseline comparator the single-column geometric path already used; the multi-column branch of `GeometricStrategy`, which had no `x` tiebreak at all, takes the same one. This does not finish the page in the report — the two columns of that dictionary page still interleave, because the running header straddles the gutter and defeats the column split — but the HTML surface now reproduces `extract_text` token for token on it (#1195).

- **`to_html` glued words together wherever a run stepped backwards** — the inline-flow separator measured the gap from the previous span's right edge to the current span's left edge and treated anything at or below 0.15 em as inter-glyph kerning. A span positioned to the *left* of the previous one yields a negative gap, which that test read as kerning and concatenated: on a scanned book's OCR layer, whose per-word baselines jitter enough that the reading-order sort can emit a line right to left, `It is the` came out as `theisIt`. A span that ends before the previous one begins cannot be a continuation of it — it is separated by a reading discontinuity, whether a new line, a new column, or a re-ordered run — so a complete backward step now requires a separator, while a small negative gap (accent composition, an over-wide advance estimate) stays joined as before. Measured over 2008 documents, this recovers 190,381 word tokens that the HTML surface had fused into compounds no consumer could split. The reversal itself has a separate root cause in the XY-cut leaf sort and is tracked as its own issue (#1194).

- **A table cell's text was emitted twice, once by the table and once as flow text beside it** — both halves of the suppression compared spacing that the two sides do not have to agree on. A span leaves the flow only by consuming its tokens from a covering cell's retention budget; the budget could already consume a span token that is a substring of one budget token, but not the mirror case, a span token that is the concatenation of several. Word clustering and the flow assembler break words at different distances, so a cell offering `abc` and `def` faced a flow span of `abcdef` and could not absorb it. Markdown's orphan recovery had the same blind spot from the other side: it decided whether the table had already rendered a span with a literal substring test, and the cell builder joins its member spans with a space where the flow assembler joins the same glyphs with none. Whitespace is a rendering choice of each side and the glyphs are the content, so the comparison is now on the squashed glyph sequence — the row's `|` delimiters are not whitespace, so they survive the squash and still stop a span that straddles two cells from matching the concatenation of their texts (#1138).

- **`extract_chars` and `extract_spans` disagreed because they used different parsers** — the two APIs walked the content stream through separate code paths, so a page could report characters that no span contained (and vice versa), leaving callers unable to correlate the two. Both now parse through the same parser, so their output describes the same glyphs (#1006, #1010).
- **Sideways (rotated) runs can now report a bounding box in the displayed frame** — a run drawn under a ±90° text matrix has its bbox described in unrotated page space, and the new `page_bbox()` accessor maps it into the frame the run displays in. The rotation and mirror geometry is correct in all eight combinations. Note what this does *not* yet change: `extract_spans`/`extract_words` still return the raw rectangle, and `extract_text_in_rect`/`extract_spans_in_rect` still select on it, because `LayoutObjectSpatial` has not been pointed at the corrected value. A caller feeding a reported rect back therefore still selects the wrong region on a rotated page; the accessor is available for callers that want the corrected rectangle themselves (#806, #989).
- **`extract_text_lines` split one rotated line into many** — lines were grouped by banding words on `y`, which only identifies a line for horizontal text; under a ±90° text matrix a single line advances along `y`, so every word of one sideways line landed in its own band. Rotated runs are now grouped along their own writing axis, and merged rotated lines are ordered along that axis too (#983, #987).
- **Sideways (rotated) text fused across line breaks** — the extractor judged `Tm` run continuation in unrotated page axes, so consecutive runs of one sideways line ran together (`"the quick brown foxjumps over the lazydog"`). Per ISO 32000-1:2008 §9.4.4 the glyph displacement lies along the text matrix's `(a, b)` row: under a ±90° matrix a run advances along `f` while successive lines separate along `e`. Continuation is now judged along the run's own writing axis (#806, #982).
- **`render_page()` panicked on a page carrying a zero-dimension image** — a `/Width 0` or `/Height 0` image XObject blit unwrapped past the existing "skip quietly" path into a panic instead of being skipped. The zero-dimension blit is now skipped cleanly, matching the pre-existing handling for other degenerate-geometry cases (#1019).
- **Inline-image extraction was non-deterministic on dictionaries carrying both abbreviated and full forms of the same key** (`/F` and `/Filter`, `/CS` and `/ColorSpace`, `/DP` and `/DecodeParms`) — the surviving value depended on `HashMap` iteration order, which varies by the per-process hash seed, so the same file could extract a different number of images (and apply or skip a predictor) across identical runs. The abbreviated form now always wins deterministically, matching how pdf.js resolves these keys (#1017).
- **Table cell text could gain spurious spaces inside words** — `extract_tables` decided word boundaries from a fixed gap threshold independent of the span merger's own per-glyph advance evidence, so a word drawn as several show operations could split (`Crédit` → `Cré d it`) even though `extract_spans` reconstructed it correctly on the same page. The table path now reuses the span merger's word-boundary verdict instead of re-deriving it from a separate, disagreeing heuristic (#1018).
- **`extract_paths` dropped or merged geometry painted with the combined fill+stroke operators `B`, `B*`, and `b*`** — only the plain fill/stroke/close operators were recognized as path-painting operators, so a path closed with one of the three combined forms fell through unrecognized, either vanishing entirely or getting merged into a neighboring path's geometry. All six PDF path-painting operators are now recognized uniformly (#1028).
- **`extract_text()` could hang indefinitely at 100% CPU (holding the GIL in Python) on a page with a degenerate content transform matrix** — the two-column gutter-detection heuristics derive a fine-resolution scan step from the page's content width but never bounded that width itself, so a degenerate CTM inflating span x-coordinates by orders of magnitude drove the scan into an effectively unbounded loop. Content width is now capped at 100,000pt, matching the same bound already used elsewhere in the codebase for this identical hazard (#977).
- **Image XObjects with indirect `/Width` or `/Height` references were silently dropped** — the image dimension lookup only handled inline integer values, so a `/Width 5 0 R`-style indirect reference resolved to nothing and the image was skipped entirely instead of being extracted. Both dimensions are now resolved through the document's indirect-object table before use (#1031).
- **Document `/Info` dictionary fields (`/Title`, `/Author`, etc.) decoded UTF-16BE text strings as raw UTF-8, mangling them into replacement characters** — `DocumentInfo::from_object` called `String::from_utf8_lossy` directly on each field's raw bytes instead of the existing PDF text-string decoder every other call site already uses, so a UTF-16BE-with-BOM value (per ISO 32000-1:2008 §7.9.2.2) was corrupted since almost no UTF-16BE byte pair also forms valid UTF-8. All 8 Info fields now route through the shared decoder (#978).
- **Word spacing (`Tw`) was incorrectly applied to multi-byte CID codes whose low byte happened to be 32, corrupting glyph spacing for embedded CID subset fonts** — per ISO 32000-1:2008 §9.3.3, `Tw` applies only to the single-byte character code 32, never to byte value 32 inside a multi-byte code (e.g. a 2-byte Identity-H CID). This gate already existed at two call sites but was missing at six others across the text extractor and rasterizer, all of which discarded the byte-width signal already available and gated on the character code alone — dropping word breaks or injecting spaces mid-word (#1016).
- **Redaction's opaque overlay could be drawn in the wrong place when the pruned content stream left its CTM non-identity** — `redact_content_stream` serialized the pruned operators and then drew each region's overlay right after, with no CTM reset in between; a content stream carrying a trailing unmatched `cm` (e.g. a Y-flip, which is legal at end-of-stream) left that transform active, so the overlay — drawn in absolute page-space coordinates — inherited it and landed off-position. The pruned body is now wrapped in its own outer `q`/`Q` so the overlay always draws against the stream's original CTM, matching the fix shape qpdf uses for the same hazard (#1015).
- **Strict table extraction merged adjacent columns in tables with a dense column pitch** (e.g. a 24-column numeric table) — `detect_columns` merged adjacent column clusters using a fixed absolute-point threshold regardless of how narrow the table's actual column pitch was, so a modest fixed threshold fused every adjacent column pair in a dense table into one. The merge threshold is now capped at 0.6× the table's own median inter-column gap once at least 3 columns are present, reusing the same on-pitch ratio the table's numeric-lattice detector already relies on; sparse tables with fewer than 3 columns keep the original fixed threshold (#975).
- **CCITTFaxDecode images with no explicit `/K` rendered blank** — per ISO 32000-1:2008 Table 11, an absent `/K` defaults to `0` (pure 1-D Group 3), but the parameter extractor and its default both defaulted to `-1` (Group 4) instead, decoding Group 3 scans with the wrong algorithm. The correct Group 3 decoder already existed; only the default value was wrong (#1030).
- **180°-rotated text runs reported `rotation_degrees=0` and could merge into the wrong span** — the rotation-detection fast path only checked the matrix's off-diagonal terms to spot horizontal text, but those terms are also ~0 for a 180°-rotated matrix (`sin 0°` and `sin 180°` are both 0), so upside-down runs were indistinguishable from ordinary horizontal text. Separately, the span-merge rotation gate only rejected the ±90° vertical case, so a 180°/180° pair could still merge under the portrait same-line test even though 180° text advances in the opposite X direction. Fixed both: the fast path now also checks the matrix's diagonal sign, and the merge gate now rejects any non-zero rotation on either side (#1029).
- **`extract_spans` returned pre-CTM coordinates on large (>256KB) CAD-style content streams** — the fast-path prescan located each region's starting graphics state by scanning backward for the nearest unmatched `q`, but only ever tracked `q`/`Q`, never `cm`. A common CAD-exporter pattern issues a single top-level `cm` with no enclosing `q` at all, right at the start of the stream; that transform's bytes sit before the region the backward scan carved out, so it was silently excluded with no fallback ever triggered to recover it — text was then parsed under an identity CTM instead of the real scale, while `extract_chars` (which doesn't use this fast path) reported the same glyphs correctly. The prescan now also tracks whether it saw a top-level `cm` and forces the existing forward-CTM-recovery fallback when it did (#974).
- **`strip_running_headers_footers` could delete body text in multi-column documents** — the running-header/footer detector collected repetition signatures from individual spans rather than assembled lines, so a span that was only a fragment of a visual line (common where font/emphasis changes split one line into several spans, e.g. italicized terms in academic body text) could coincidentally recur across pages while the rest of its line differed every time, and got deleted everywhere as a false-positive header/footer — including mid-sentence in unrelated paragraphs. Signatures are now collected from whole assembled lines instead, with per-span stripping still applied by bbox intersection against the matched lines (#1022).
- **A `/PlacedPDF` marked-content scope left open across a >256KB prescan region boundary suppressed every later region on the page** — the fast-path prescan wraps each text region in fresh graphics state but never tracked the marked-content stack, so a `/PlacedPDF` `BDC` landing inside one prescanned region whose matching `EMC` fell outside it (e.g. InDesign wrapping a placed figure's label and artwork, where the artwork itself is too large to become its own text region) left the suppression flag stuck on forever — every subsequent region's text was silently discarded. The prescan now tracks its own BDC/BMC-vs-EMC balance per region and synthesizes the missing `EndMarkedContent` at the region boundary, closing only what that region itself opened (#1033).
- **Invisible text (render mode `Tr 3`/`7`) under a `FixedPitch`-flagged or `GlyphLessFont`-named font could be misclassified as monospace** — `is_monospace` derivation trusted the FontDescriptor's `FixedPitch` flag and name heuristic unconditionally, but invisible text has no visual "monospace" meaning at all: it's an OCR text-sandwich layer sitting under a scanned page image, and OCR tools (ocrmypdf, Tesseract, etc.) conventionally emit a synthetic font — literally named `GlyphLessFont` — whose FontDescriptor sets `FixedPitch` purely for positioning simplicity, since the glyphs are never rendered. Markdown conversion uses `is_monospace` to fence a paragraph as a code block, so a scanned novel's OCR'd dialogue tripped `FixedPitch` and got served as a code block. `is_monospace` is now gated off for invisible render modes and the `GlyphLessFont` naming convention, alongside the existing detection (#1024).
- **Write paths that copy objects out of an already-open, encrypted source document re-serialized the source's raw ciphertext verbatim** — `save()`/`save_to_bytes()`, `extract_pages()`, and `remove_page()` followed by a save all inherited the source document's stream bytes as-is when copying them into an output with no `/Encrypt` dictionary of its own. The output was a structurally valid PDF that opened without a password, but every copied content stream was still ciphertext behind `/Filter /FlateDecode`, so a conforming reader failed to inflate it and rendered a blank page — silently, with no error or warning. Every such write path now decrypts stream data from an authenticated encrypted source before re-emitting it (#1032).
- **Sparse two-column pages (as few as 2 spans per column) had their columns interleaved into reading order instead of read column-by-column** — `ReadingOrder::ColumnAware`'s recursive partitioner falls back to a flat top-to-bottom, left-to-right sort below a minimum-span floor, and that floor sat above the span count a genuinely sparse two-column page can produce; no other classifier in this module can reliably distinguish sparse column-major prose from a small row-major table at this scale either, so simply lowering the floor wasn't safe. The base case now uses the existing clean-gutter check as a yes/no signal only: when a clean gutter exists, spans are ordered by their original content-stream emission order (matching PDFium's behavior here) instead of a geometric Y-then-X sort, since table generators and column generators reliably differ in stream-emission order even when their geometry looks identical. Falls back to the prior flat sort when no clean gutter exists at all (#979).
- **Table cell extraction from a tagged PDF's structure tree hardcoded `rotation_degrees` to `0.0`, dropping rotated cell text's angle** — `extract_cell` re-synthesized each cell's `TextSpan` and copied every other style field (`bbox`, `font_name`, `font_size`, `font_weight`, `is_italic`, `mcid`) from the source `TextBlock`, but hardcoded rotation to zero instead — the span-based table path already threaded this field correctly, so the two paths disagreed on the same field. Downstream consumers that key off `rotation_degrees` (e.g. `grid_to_table`'s advance-axis ordering) silently lost rotation on structure-tree-derived cells. `extract_cell` now carries `block.rotation_degrees` through like every other field (#1034).
- **Ruby's `render`/`render_with_layers` always returned an empty byte string** — two stacked bugs in the rendered-image byte-buffer path: the Ruby wrapper probed a C-ABI symbol name the cdylib never actually exported and silently fell back to empty bytes when it was absent, and the real accessor was declared under an auto-generated placeholder signature shared by many unrelated FFI functions instead of its actual 3-argument C ABI. The Ruby binding now points at the accessor that actually exists with the correct signature, matching the working pattern already used by the Go binding (#1048).
- **PHP's `render`/`renderWithLayers` had the same empty-byte-string bug as the Ruby binding, plus a missing accessor** — the PHP wrapper had never wired `render()`/`renderWithLayers()` to a rendered-image byte accessor at all. Both methods are now wired to the existing `pdfRenderPageZoom()`/`pdfRenderPageWithOptionsEx()` C ABI calls, matching the working pattern used by the Go and (now-fixed) Ruby bindings (#1053).
- **Soft hyphens (U+00AD) leaked verbatim into `extract_text()`, `to_markdown()`, and `to_html()` output** — the existing soft-hyphen stripper only ran on the deprecated `MarkdownConverter` path and the opt-in intelligent-text-processing path, and even there it only stripped U+00AD when it sat at the very end of a line immediately before a line break; by the time text reaches the three main prose surfaces, a soft-hyphenated word has already been reflowed onto one line, stranding the character mid-word with no adjacent break to key off. `push_span_text` — the function shared by all three surfaces — now filters U+00AD out of appended text regardless of position, fixing all three at once with no new `ConversionOptions` flag; `extract_chars`/`extract_words`/`extract_spans` are untouched since those are meant to stay glyph-position-faithful (#1023).
- **`extract_chars` still applied word spacing to a 2-byte CID whose value was 32, shifting every later glyph on the line** — per ISO 32000-1:2008 §9.3.3 `Tw` applies only to the single-byte character code 32, never to byte value 32 inside a multi-byte code. That gate was added at the span-accumulation arms and the render paths, but one site was missed: the per-character loop in `show_text` that positions every glyph `extract_chars` reports. A Type0/Identity-H CID `0x0020` is a real glyph, so it took word spacing anyway and every character after it landed `Tw` too far right — while `extract_spans`, already gated, described the same glyphs correctly. The remaining site now carries the byte-width guard, so the two APIs agree (#1058, #1059).
- **The same binary produced different text, different redacted bytes, and different XMP packets for the same input across runs** — four output paths iterated `HashMap`s and let per-process-random order reach the result. The dominant-font-size calculation used `max_by_key`, which returns the *last* maximal element, so a font-size tie made `dominant_em` a coin flip that in turn flipped the multi-column reading-order gate: measured on a page whose tie histogram was exactly 8pt:32 / 41pt:32, 6 of 12 runs disagreed on the extracted text. Redaction serialized `Object::Dictionary` unsorted (`writer::ObjectSerializer` already sorts; redaction was a second copy that missed it), `XmpWriter::build` wrote custom properties in map order so redaction and export packets differed between runs, ExtGState validation emitted its SMask/CA/ca/BM errors in hash order whenever two or more entries were invalid, and spatial table detection ordered rule families by hash iteration (latent — no corpus page reaches it). All five now use the same collect/sort/get idiom, with the rule-family grouping moved verbatim into a private helper so the ordering invariant is unit-testable (#1004, #1008).
- **A glyph that failed to paint vanished silently while the cursor still advanced, leaving a gap with no diagnostic** — four rasterizer sites swallowed the drop: a `None` outline from ttf-parser painted nothing, an unmapped non-whitespace character never painted even `.notdef`, characters resolving to U+FFFD left the shaping input entirely, and total loss was reported at `debug` only. Every paint path now records its drops and emits a `GlyphDropped` warning naming the font, the first character code and glyph id, and the count. Reporting is deduplicated per font, but the previous process-lifetime latch went silent for the rest of the process in exactly the bulk-ingestion case this affects, so the latch now lives on the rasterizer and clears at the start of every page — the same scope as the page renderer's existing `k_zero_warning_emitted` latch, with no entry cap to exhaust. Painting itself is untouched and raster output is byte-identical across the corpus; this is reporting only. `WarningCategory` gains a `GlyphDropped` variant and becomes `#[non_exhaustive]`, so downstream exhaustive matches keep compiling (#991, #1013).
- **A rotated page read one way through `extract_text` and another way through every other text surface** — the rotated reading frame was applied only inside `extract_text`, so `to_markdown`, `to_html`, `to_plain_text` and the filtered surfaces assembled in raw page space and produced a different reading order for the same page; `extract_text_in_rect` compounded it by mapping before filtering, so its rect selected in mapped coordinates while every other rect surface used page space. Every surface now enters the reading frame through one choke point placed after the region filters, making the ordering structural rather than per-caller discipline (#984, #1012).
- **Gradients backed by a sampled (Type 0) function decompressed their whole colour lookup table at every grid point** — painting a shading evaluates its colour function at up to 16,641 points, and each evaluation inflated the compressed lookup table from scratch, so decompression cost multiplied by the entire grid and larger tables made every gradient proportionally slower. The table is now decoded once where the function is resolved and the decoded bytes handed to the evaluator. Rendered output is byte-for-byte identical. A top-level array of functions and the children of a Type 3 stitching function deliberately keep the per-call path; #999 tracks that work (#999, #1000).
- **Every clippy tier began failing on unmodified code after Rust 1.98** — the 1.98.0 toolchain (released 2026-08-18) added `clippy::chunks_exact_to_as_chunks`, which fires on 35 pre-existing `chunks_exact(N)` call sites across 15 files. Since CI runs clippy with `-D warnings`, the workspace, Python-feature, WASM and FIPS clippy jobs all failed at once on code nobody had touched, and `Clippy` is a required check, so `main` and every open pull request were blocked. The call sites now use `as_chunks::<N>()`, clippy's own machine-applicable rewrite — behaviour is identical (the same split, the same discarded remainder) and it is MSRV-safe, since `slice::as_chunks` stabilised in Rust 1.88.0 and this crate requires 1.88 (#1105).
- **A Type0 font with a UTF-8 CMap extracted correctly but rendered garbage** — extraction and rendering each carried their own glyph decoder with different feature sets, so the two paths disagreed about the same bytes. One decoder now serves both. The two genuine policy differences remain, carried by a `DecodePolicy` rather than a forked decoder: extraction prints `'?'` for an invalid scalar value, rendering routes it to the drop tally. The rasterizer also now builds its parallel CID/width arrays from the decode's own segmentation, so variable-width UTF-8 codes paint against the widths they were decoded with (#1007, #1011).
- **`render_page` panicked, and could hard-abort the process, on a damaged content stream carrying enormous path coordinates** — coordinates as large as ~4.5×10¹⁸ are beyond what f32 pixel math represents precisely, and tiny-skia's antialiased run accounting loses sync and panics on them; catching the panic is not a safe recovery either, since it can escalate to an abort that takes down a long-running process. tiny-skia 0.12.0 is current and the failing code is unchanged upstream since 2023, so the guard belongs on this side of the boundary: before a path is handed over, its bounding-box corners are run through the transform (twelve multiply-adds, no path copy) and the draw is skipped if any corner is non-finite or beyond the bound. Strokes are checked on outline reach and have an over-reaching width narrowed rather than being dropped, and clip paths drop the clip rather than materializing an empty mask that would erase every subsequent draw. The bound is measured against tiny-skia 0.12 at 72 dpi — fills and cubics still rasterize correctly at 5×10⁸ device units and produce nothing at 7×10⁸ — rather than assumed from f32's 2²⁴ integer-separation limit, which tiny-skia rasterizes well past; one corpus page legitimately fills to 1.3×10⁸ (#1001, #1002).
- **Images with 1, 2 or 4 bits per component were returned still packed but labelled as 8-bit grayscale** — a 1-bit 8×8 image came back as 8 bytes, far too short for a valid 8×8 plane, so consumers read whatever the short buffer aliased onto. Samples now unpack to one byte per component per ISO 32000-1:2008 §8.9.5.2, with the unpacked result capped at 256 MiB so a malformed header cannot request gigabytes. In the same unpacking path: `/Decode` previously applied only at 1 bpc and for CCITT and now applies at 1, 2, 4, 8 and 16 bpc, and `PdfImage` now states whether its samples are still in the space the dictionary entries describe — colour-key `/Mask` and separation plates read that fact to route correctly, and both indexed expansion and 16-bpc reduction clear the flag (#1066, #1067).
- **A Type 3 stitching function with an empty `/Domain` panicked `render_page` on a file that parses cleanly** — `eval_type3` read `domain[0]` unguarded while already reading `domain[1]` through `get(1)?`. The first element now uses `first()?` to match the guard the second already had; the function contributes no colour and the page still renders (#1074, #1075).
- **A sampled function declaring an enormous `/Size` overflowed its sample-index arithmetic** — `eval_type0` multiplied `/Size` entries into a stride and a flat index with no bound, so `/Size [4294967296 4294967296]` panicked in debug and, in release, wrapped to a silently wrong sample offset. The declared grid is now bounded once, up front, by what the sample stream can actually hold (`product(Size) × outputs × BitsPerSample` bits), so every product downstream is structurally unable to overflow rather than relying on each site to keep checking (#1076, #1077).
- **Image-mask geometry that no stream could back was taken into arithmetic that cannot represent it, at three sites reachable from `render_page`/`render_separations`** — the separation plate painter cast `/Width` and `/Height` with `as usize`, so `-1` became a near-`usize::MAX` pixel count and a positive-but-unbacked size sized an allocation from the declaration alone. That painter now uses `PageRenderer::image_mask_layout`, which narrows to `u32`, rejects zero, checks the pixel count, and computes the packed length a 1-bpc stencil requires (§8.9.6.2) — the length check running *before* expansion, because `expand_1bpc_to_8bpc` zero-pads and a padded 0-bit means "paint". Separately, a zero-width `/Mask` sub-image underflowed `mw - 1` before sampling; a zero-size mask carries no sample to test, so the mask is skipped and the base image paints opaque (#1078, #1079).
- **An annotation whose `/AP` had `/D` and `/R` but no `/N` rendered one of two images depending on per-process hash order** — the appearance stream was resolved as `get("N").or_else(|| values().next())` over a `HashMap`, so the same file could paint differently between runs. The fallback is dropped rather than made deterministic: per ISO 32000-1:2008 §12.5.5, `/D` and `/R` appear only under pointer press or hover, so drawing either on a static page was wrong in every ordering and sorting would only have frozen one specific wrong answer. Annotations carrying `/N` — which is every annotation that renders today — are unaffected (#1080, #1081).

- **`extract_chars` returned Form XObject text that no conformant renderer paints, disagreeing with `extract_spans` about the page's content** — a form's marks are clipped to its `/BBox` (ISO 32000-1:2008 §8.10.1), and the span layer applied that clip while the character layer did not. On the pdfTeX pattern, where a whole page is embedded as a figure-sized form and the embedded file still carries a full draft galley, `extract_chars` returned a second, invisible copy of the article interleaved with the real one — roughly twice the characters `extract_spans` reported for the same page. Beyond the API inconsistency this corrupted assembled text, because word-boundary detection reads the character layer: a statistics table came out as `Test 8 0.71 3 … 0.0 676` and `PD Me ds` where the clipped glyphs split the tokens. Forms covering ≥60% of the page are still treated as content frames rather than figures and are not clipped, so wrapper bodies are unaffected. Across the 419-PDF regression corpus, pages where the two layers disagreed by more than half went from 7 to 0 (#970).
- **Large-format CAD/construction drawing sheets lost most of their text from every text-level API** — `extract_text()`, `extract_spans()`, `extract_words()` and `extract_text_lines()` returned a small fraction of what `extract_chars()` reported for the same page, so schedules, general notes and title blocks silently vanished while the character layer proved the text was there. Content streams above 256 KB are pre-scanned for text regions instead of parsed front to back, and the graphics state reconstructed for each region was wrong in two ways: it was sampled at the `BT`/`Do` rather than at the region start, so `q`/`cm` operators inside a marked-content block were applied twice (an AutoCAD sheet drawn at `0.12` scale inside an `8.3333333` block landed its text ~69× off, outside the MediaBox, where the off-page filter deleted it); and a stream whose `Do` invocations outnumbered its `BT` blocks by more than 10:1 had every `Do` position discarded, reporting a page that draws through re-used blocks as having no text at all. On a 59-page public construction drawing set, 13 pages lost 86–98% of their characters; all now extract in full (#966).
- **A scanned page whose text layer is a JBIG2 soft mask rendered inverted, and any soft-masked artwork washed out as it shrank** — two independent defects on the image `/SMask` path. The JBIG2 decoder expands straight to 8-bit gray, taking a branch that skips the packed-sample block where `/Decode` is otherwise applied, so the array was honoured for every other filter and silently dropped for this one; ISO 32000-1:2008 §8.9.5.2 Table 90 applies to a JBIG2 image like any other, and Table 145 explicitly permits `/Decode` on a soft-mask image — it constrains only the default to `[0 1]`, unlike the entries it marks "Ignored" — while §11.6.5.3 requires the alpha be derived with the Decode transformation already performed. Scanners write `/Decode [1 0]` to normalise whichever polarity their encoder emitted, so dropping it inverted the mask exactly: the page painted its background through the glyphs and hid everything else. Separately, the SIMD downscale un-premultiplied its input. The blit premultiplies before resampling, which is the correct order, but `fast_image_resize`'s `use_alpha` defaults to "premultiply, resize, un-premultiply", and over an already-premultiplied buffer that divides the alpha back out — handing the compositor straight-alpha RGB in a buffer it reads as premultiplied, so `dst = src + dst×(1−a)` adds the colour at full strength over a backdrop it should only have tinted. A uniform alpha round-trips through that unharmed, which is why it stayed hidden until a soft mask appeared; a masked image drifted lighter the more it shrank, by 4.5 grey levels at 0.75 scale and 12.7 at 0.267, against reference renderers that are scale-invariant (#1200, #1217).
- **Two labels stacked one line apart ran together into a single word** — `same_line_threshold` allows 1.2x the *smaller* of two font sizes so that ordinary leading does not manufacture line breaks, which for two spans of the same size admits everything below 1.2 em, a plain single-spaced advance included. A wrapped body line is still separated further down by the large negative `delta_x` it gets from restarting at the left margin, but a stacked table-header label starts at or to the right of the line above, so its horizontal gap is near zero and no arm on that branch separated the pair: the forward-gap guard wants more than 1.25 em, the font-transition arm more than 0.5 pt, and the generic space threshold sees nothing. A results-table header reading `Latency` above `Efficiency` extracted as `LatencyEfficiency`. Spans whose baselines differ by at least 0.8 em of the larger font now break the line when the gap is too small for the existing guard — 0.8 em sits below any real line advance and well above a superscript or subscript shift of about 0.3 em, which must stay attached to the token it decorates (ISO 32000-1:2008 §9.4.3: the show operators paint the glyphs they are given, so two words drawn on different baselines are two words) (#1220).
- **A chart legend that draws its labels over one another extracted them as one word** — two runs painted at the same place have baselines a fraction of a thousandth of a point apart. The leaf sort used to compare baselines with an exact float equality, which dropped the two labels into separate groups and left each in draw order; the row-aware comparator that replaced it — so that jittered OCR baselines keep their reading order — collapses that difference into one band and interleaves the labels by x. The assembler then met a pair restarting within half an em of the previous run's origin while overlapping its ink by four em, and every arm of its negative-gap chain declined: the full-line-back arm wants 20 em, the column-return arm wants a delta of −3 em, the baseline-drop arm wants half an em of drop against the 8.6×10⁻⁴ pt actually present, the wrap arm wants 1.0, the fonts are equal, and the inflated-width arm wants 1.5 em. Nothing separated them and a results legend reading `maximum` over `minimum` extracted as `maximumminimum`. A span restarting within half an em of its predecessor's origin while overlapping by more than three em is now a second line (ISO 32000-1:2008 §9.4.3 — the show operators paint the glyphs they are given, so two runs painted over one another are two runs). The rule is strictly additive, reached only where every existing arm already declined: a superscript always advances forward, the widest overlap treated as reliable kerning is one em, and a fraction denominator sits about two em back (#1220).
- **A clipping path made of a single move-to was discarded, letting an unbounded shading flood the page** — §8.5.3.3.1: "A single-point open subpath (specified by a trailing m operator) shall produce no output", and §8.5.4 sets the clip to the *intersection* of the current clip with the new path, which for an empty region is empty. The rasteriser's path builder rejects a lone move-to, and reading that as "no clip was asked for" left the previous, page-sized clip in force; a following `sh` with `/Extend [true true]` then painted DeviceN black across the whole sheet (Table 77). A scanned colour TV schedule rendered as a near-black rectangle. Deleting the page's image changed not one pixel — the artwork was being painted over. Across the corpus 66 documents carry such a clip; honouring it leaves 64 byte-identical and moves two toward the reference renderers (#1223).
- **A run routed to the per-glyph fallback rendered vertically mirrored** — §9.4.4 makes the text-state/text-matrix/CTM product the whole glyph-space-to-device transform, and the page's single y-flip already lives in the page base transform. The fallback branch negated the y scale on top of that; it was the only negative scale in the text pipeline, so anything reaching it came out upside-down (#1227).
- **An uncoloured tiling pattern painted grey instead of its colour** — §8.7.3.3 and Table 74: for a `PaintType 2` pattern the cell carries no colour and the operands preceding the pattern name in `scn` supply it, in the underlying space named as the second element of the `[/Pattern base]` array. With no arm for `Pattern`, the array fell through to a grey fallback reading the first operand as a grey level, so `0 0 1 /P scn` — pure blue — became black and the stencil poured grey (#1228).
- **A graphics state leaked between regions of a large content stream** — above 256 KB the text extractor replays only the `BT..ET` regions, injecting each region's absolute CTM and bracketing it so that one region's state cannot reach the next. A stream may open a `q` it closes only at the end of the page, and CAD exporters routinely do; when that `q` fell inside a replayed region, the region's own `Q` popped it instead of the injected save and the CTM stayed on the stack. On a 621 KB drawing 0.12 became 0.12², so 52 pt type was reported at 0.75 pt, and the assembler's absolute font-size clamps then disabled every word separator. §8.4.2: `Q` restores the state saved by the matching `q`, and a `Q` whose `q` was never replayed has none. Wrong text-rendering matrices on that page went from 137 of 208 show operations before this release, and 201 of 208 during it, to zero (#1226).
- **A widget's border stroked pale where the file asks for solid** — the appearance-to-`/Rect` fit also enabled the `/BBox` clip. Table 95 does say those boundaries "shall be used to clip the form XObject", but §12.5.5 scales the BBox to fill `/Rect`, so anything stroked *on* the boundary is half outside by construction. Widget appearances routinely are: a date field's `1 w 0 G 0 0 149.9998 22 re S` inside a `/BBox [0 0 150 22]` lost half its stroke. The fit stays; the clip is off again for appearance streams (#1235).
- **A right-to-left word was split into single letters** — the converters treat a span ending before the previous one begins as a reading discontinuity, which stops a re-ordered OCR layer emitting `theisIt`. That premise is left-to-right: in Arabic and Hebrew a continuation steps leftward by definition, so every glyph pair inside a word satisfied it and a heading reading القهوة came out as ال ق هو ة. §14.8.2.3.3 describes right-to-left show-text runs, whose glyphs advance the other way. The rule now applies only where neither side carries a right-to-left character (#1236).
- **A superscript footnote marker was pushed onto its own line** — the stacked-lines rule broke the line at 0.8 em of baseline separation. Measured, the pair that reaches the assembler is a 7.04 pt comma and a 7.04 pt marker 5.78 pt apart, which is 0.82 em: the marker's own run is small, so the same physical shift is a far larger fraction of it than the ~0.3 em a superscript costs against body text. Raised to one em, which is below any real line advance (normal leading is ~1.2) and above this shift (#1237).
- **A rotated marginal stamp was emitted inside a body sentence** — the row-band sort compares baselines along page-y and orders within a band along page-x, and both keys assume a shared writing axis. §9.4.4: a glyph's displacement is interpreted in text space, so a run at 90° advances along a different page axis. An arXiv sidebar stamp whose baseline fell 0.43 pt from a body line's banded with it and, its origin being near the page edge, sorted to the front — with no separator, because the gap test subtracted its along-axis advance from a horizontal x. The sort now keys on the writing-axis quadrant first (#1238).
- **A soft hyphen was stripped even where it renders as a visible hyphen** — Annex D note 5: the hyphen "is also encoded as 255 in WinAnsiEncoding … the meaning of this duplicate code shall be 'soft hyphen,' but it shall be typographically the same as hyphen". Removing it unconditionally deleted characters the reader sees: a part number `SS<shy>2541<shy>03<shy>M` became `SS254103M` and a date `2023<shy>06<shy>15` became `20230615`, both of which poppler and MuPDF keep. It also fired on a 0xAD byte that was half a GBK sequence, and on a maths font mapping U+00AD to a large parenthesis. §14.8.2.2.3 licenses removing an incidental artifact of layout, but only where the soft hyphen is one — a letter on both sides. Deciding that per span turned out to be impossible: the span writer sees `wonder<shy>` and `ful` as separate fragments and cannot tell a word wrapped across two lines from a marker it must keep, and the space that stands in for the line break is added later still. The wrap is therefore closed on assembled text, where both sides are finally visible, so a word broken across a line rejoins with no space while a 0xAD that is not surrounded by letters is left exactly where the file put it. Whether the halves belong together depends on what separates them, and the seam can only answer that for fragments with **nothing** between them — contiguous glyphs, which are one word whatever follows. Whitespace means the assembler already decided from the span rectangles that these were separate runs, and a function that sees only characters has no standing to overrule it: `prin<shy>` + `from` at a column break is textually identical to `wonder<shy>` + `ful` at a line wrap. Guessing cost 464 words against poppler on one OCR'd newspaper, where a wrap ending one column swallowed the start of the next. The genuine wrap is still closed a level up, on assembled text, where the line structure is visible (#1239, #1250, #1253).
- **The `s` operator was not mapped, so close-and-stroke paths were never painted** — Table 60: "s — Close and stroke the path. This operator shall have the same effect as the sequence h S." The paths-only parser decomposed it, but the main operator table, which the streaming parser and therefore every annotation appearance stream goes through, had no entry at all. AcroForm field borders are drawn exactly this way, so they vanished across seven documents while a sibling button drawn with `f` rendered fine (#1229).
- **A column-merge cap moved borderline pages between table and prose in both directions** — the cap scaling the merge threshold to a table's own pitch was applied unconditionally, so once it split a page's columns that set was the only one tried: it either survived the emission gates or the page became prose. Across the corpus that moved 255 table pages to prose and 59 the other way, the same mechanism in both directions. It is now probed like the neighbouring refinement — adopted only when the grid it produces still passes every gate — and its pitch is measured on the columns that recur down the page rather than on greedy per-word clusters, which on an indented index numbered 13 where the table has 4 (#1241).

## [0.3.77] - 2026-07-27

> Search-index control lands in every first-party binding: `prepare_search()`/`clear_search_index()` (added to the Rust core in 0.3.76 alongside the new per-page search-index cache) can now be called from Python, JavaScript/WASM, Java/Kotlin/Scala/Clojure, Go, Ruby, PHP, Dart, R, Julia, Zig, C#, C++, Swift, Objective-C, and Elixir — not just Rust. `extract_text()`/`to_markdown()`/`to_plain_text()` no longer silently drop `/Artifact`-tagged content (running headers/footers, section identifiers) with no way to opt back in.

### Added

- **`prepare_search()`/`clear_search_index()` exposed across every language binding** — callers can now build the search-index cache at a controlled point instead of paying for it on the first `search()` call, and free it before heavy extraction on the same document object, from any binding, not just Rust. Also fills in a pre-existing gap in the PHP binding, which had no public `search()` method at all (#952).
- **`include_artifacts` option on `extract_text()`/`to_markdown()`/`to_markdown_all()`/`to_plain_text()`/`to_plain_text_all()`** (Python; `ConversionOptions.include_artifacts` in Rust) — matches the `include_artifacts` parameter `extract_words()`/`extract_text_lines()` already had, default `true`.

### Fixed

- **`extract_text()`, `to_markdown()`/`to_markdown_all()`, and `to_plain_text()` unconditionally dropped content tagged `/Artifact`** (ISO 32000-1:2008 §14.8.2.2.1 — running headers/footers, page numbers, watermarks), with no override, unlike `extract_words()`/`extract_text_lines()` which already defaulted to including artifact-tagged content for backward compatibility. On documents that tag a repeated footer carrying real information (e.g. a section identifier on every page of an engineering spec) as an artifact, this silently dropped that content from the vast majority of pages. All five methods now default to including artifact-tagged content, with `include_artifacts=False` available for the spec-correct exclusion behavior (#954).

### Contributors

Issues reported by:
- **@ankursri494** — #952 (`prepare_search()`/`clear_search_index()` missing from every binding but Rust)
- **@tealtonyplanhub** — #954 (`extract_text()` silently drops `/Artifact`-tagged content with no override)

Thank you!

## [0.3.76] - 2026-07-26

> Redaction/editor persistence and rendering-accuracy release: DOM edits and `add_text()` overlays on source-loaded pages now survive `save()` without leaving dangling `/Contents` references; multi-input (DeviceN) Type 0 tint transforms, non-CCITT 1-bit images, and inline images render correctly; CCITT `/ImageMask` XObjects decode instead of misreading compressed data as raw stencil rows; spatial table-cell ownership is corrected at singleton-span and boundary cases; and repeated `search()` calls on the same document are no longer `O(searches × full extraction)`. The Java binding gains PDF/A conversion, completing coverage across every first-party language binding.

### Added

- **PDF/A conversion exposed in the Java binding**, with idiomatic Kotlin/Scala/Clojure facades (`PdfAConverter`, `ConversionResult`/`ConversionAction`/`ActionType`/`ConversionError` in `fyi.oxide.pdf.compliance`) — completes PDF/A conversion coverage across every first-party binding (#948).

### Fixed

**Editor / redaction persistence**

- **`PdfDocument.save()` silently discarded DOM edits (`set_text()`, `remove_element()`, `erase_header()`/`erase_footer()`/`erase_artifacts()`) made to a page loaded from an existing PDF** — the overlay-merge path that reconciles DOM edits back into a page's `/Contents` on save had a defect that dropped the edit entirely; edits made via the DOM API now persist through `save()`/`save_page()` (#940).
- **A page whose original `/Contents` was already a multi-entry array (ISO 32000-1 §7.7.3.3) kept a dangling reference to its other original streams after destructive redaction** — the merge step that replaces `/Contents` with the redacted stream assumed a single original stream at array position 0; it now replaces every original content reference, keeping only genuine overlay/addition streams. The same defect class was independently hit through two different triggers: `set_text()`/`remove_element()` on a page whose `/Contents` was already an array, and `add_text()` combined with `apply_redactions_destructive()` on the same page (#940, #941, #799).
- **`add_text()` overlay font registered under the raw font name while the content stream emitted the `map_font_name()`-transformed name**, leaving a dangling `/Tf` resource for bold/italic overlays, generic family names (`Arial`, `sans-serif`), and Symbol/ZapfDingbats — registration now keys off the exact name the `Tf` operator emits, and `/Resources`/`/Resources/Font` are resolved through indirect references (common for pages loaded from existing documents) (#941).
- **`save_page()` discarded overlay text staged by a prior `save_page()` call on the same page** — `overlay_additions` now accumulates across calls instead of being overwritten (#941).

**Rendering**

- **CCITT Group 3/4 `/ImageMask` XObjects were treated as raw stencil rows instead of decoded** — compressed fax data is now actually decompressed; `DecodeParms`/filter-chain handling, `K < 0` Group 4 semantics, and allocation on oversized/malformed input are also corrected (#935, #939).
- **Separation/DeviceN colour spaces with a genuinely multi-channel (N>1) Type 0 (sampled) tint transform rendered black or dropped shapes entirely** — the sampled-function evaluator only ever handled a single input dimension, forwarding just the first `scn` operand and silently falling back to `gray = 1 − components[0]`; it now performs full N-dimensional multilinear interpolation across the sample grid (ISO 32000-1 §7.10.2's general algorithm, of which the prior 1-D case is the N=1 special case), gated by a `MAX_SAMPLED_FUNCTION_DIMS = 8` bound against a pathological `/Size` array (#849, #859).
- **Non-CCITT 1-bit `/DeviceGray` images (uncompressed or `FlateDecode`) were force-fed through the CCITT decompressor and silently dropped when decompression failed** — the CCITT path is now gated on the XObject's filter actually being `CCITTFaxDecode`; the non-CCITT case is unpacked directly, folding `/Decode [1 0]` inversion the same way the CCITT path already does (#860).
- **Inline images (`BI…ID…EI`) were parsed and classified as a paint operator but never actually painted** — the renderer's operator dispatch had no match arm for `Operator::InlineImage`; it now expands the abbreviated dictionary keys and routes through the same `render_image`/`render_image_mask` path used for `Do`-invoked image XObjects (#860).
- **Spatial table-cell ownership misattributed text near cell boundaries** — stale per-glyph offsets outside a text span's bounding box are now rejected for singleton spans, and exact half-open internal grid intervals keep superscripts and boundary-adjacent text in their correct geometric cell; outer-edge tolerance near the table boundary is unchanged (#937, #938).

### Performance

- **Repeated `search()`/`search_page()` calls on the same document re-extracted and re-postprocessed every page's full spans on every call** — a multi-pattern scan over one document cost `O(searches × full extraction)` with no benefit from repetition, since the existing span cache is bounded to 8 entries. An unbounded, lighter-weight per-page search index (page text + span bounding boxes only, no font/glyph data) is now built lazily on first use and reused across calls; `prepare_search()`/`clear_search_index()` give callers control over eager population and memory reclamation. Measured: repeat `search()` calls on a 60-page document dropped from ~30ms to ~20-50µs per call after the first (#936).

### Changed / Dependencies

- Test/CI stability: two `ocr`-feature-gated CCITT diagnostic test files still called `fax` 0.2's `u16` `decode_g4` signature after the crate's 0.3 API bump (`u32`), breaking `cargo clippy --all-targets --features rendering,barcodes,signatures,ocr` — exactly the combo CONTRIBUTING.md's recommended pre-commit hook uses (#945).

### Contributors

Rendering fixes from **@Goldziher** — CCITT `/ImageMask` decoding (#935, #939) and spatial table-cell ownership (#937, #938). Redaction/overlay persistence from **@thomnico** — the `add_text()`/destructive-redaction interaction (#941, #799, superseding an earlier iteration). Thank you!

Issues reported by:

- **@lightedlogic** — #940 (`save()` doesn't persist DOM edits made via `set_text()`/`remove_element()`)
- **@ankursri494** — #936 (repeated `search()` calls on the same document don't get faster)
- **@ultrasaurus** — #945 (recommended pre-commit hook fails on `main`)
- **@bfchiheb** — #947 (PDF/A conversion missing from the Java binding)

## [0.3.75] - 2026-07-23

> Rendering-accuracy and extraction-fidelity release. DeviceCMYK now renders through measured process inks; page rotation (including `/Rotate 270` and negative values) and Separation/DeviceN tint transforms are honoured; inline images and CMYK/CCITT image decoding are corrected; Form-XObject text no longer goes missing; Tagged PDFs can be read in structure order; and a large text-extraction performance pass lands, alongside a dependency modernization (rustybuzz→harfrust, office_oxide 0.1.8).

### Added

- **`ReadingOrder::Structure`** — order a Tagged PDF by a pre-order traversal of its `/StructTreeRoot` (ISO 32000-1 §14.8.2.3), fixing table and complex-layout order where a geometric XY-cut guesses; falls back to `ColumnAware` when the structure tree is absent or not trustworthy (#877).
- **Mapping provenance** — `extract_spans` reports which ISO 32000-1 §9.10.2 tier (ToUnicode / encoding / heuristic) produced each span's text, surfaced across all bindings (#893).
- **`extract_spans_filtered_with_reading_order`** — reading-order extraction combined with optional-content (OCG) and ink-coverage filtering (#883).
- **Type 0 (sampled) and Type 3 (stitching) tint-transform evaluation** in the renderer for Separation/DeviceN colours (#849).
- **CJK vertical-writing running header/footer detection** — recognizes folios in the left/right side bands on tategaki pages (#889).
- `resolve_named_destination` is now public (#881); a `remove_artifacts` markdown-conversion example (#845).

### Fixed

**Rendering**

- **DeviceCMYK rendered via the naive `1−(C+K)` additive clamp** — now converts through measured SWOP-style process inks across every composite / vector / text / image path, so `0 0 0 1 k` black renders `#231F20` and process cyan renders `#00ADEF` instead of over-saturated additive values (#861).
- **`/Rotate 270` rendered MIRRORED rather than rotated**; negative `/Rotate` values were mishandled (`%` instead of `rem_euclid`); real `/Rotate` and indirect Separation alternates are now resolved correctly (#862, #848, #854).

**Text extraction**

- **Form-XObject (`Do`) text went missing when stray operands preceded the name** — a dropped/malformed `cm` left dangling numeric operands, so `Do` read `operands[0]` (a stray number) and resolved to an empty name; it now reads the operand *immediately preceding* the operator per ISO 32000-1 §7.8.2 (#914).
- **Pages were lost when `/Count`-based page counting returned 0** — now recovered by walking the page tree (#909).
- **Inline images (`BI`/`ID`/`EI`) were parsed but never decoded** — `/Subtype` is now supplied and the Table 92 abbreviated keys/values expanded (#863).
- Unique `/PlacedPDF` bodies are kept instead of suppressed (#896); spans entirely outside the MediaBox are dropped from `extract_spans_with_reading_order` (#894); the top-level fill colour set before `BT` is preserved (`scn`/`cs`/`rg` no longer dropped) (#857).
- Running-header/footer detection now requires position-consistency before removing repeated text as chrome, and recognizes non-Latin folio digits (#888, #887).

**Images**

- `/Decode [1 0]` is honoured for 1-bit CCITT/DeviceGray images (#856); the jpeg-decoder Adobe inversion is undone for CMYK JPEGs (#855).

**Recovery / parsing**

- A truncated file that lost its own Catalog is recovered by rebuilding one from the surviving pages (#890); a file padded after `%%EOF` is no longer rejected outright as 0 pages (#875).

**Fonts**

- The referenced `/Encoding /Differences` is folded into the font identity hash, and subset choice in `extract_embedded_fonts` is made deterministic (#878, #853).

**Writer**

- **Coloured text on a registered embedded font rendered black — `FluentPageBuilder::inline_color` (and any `TextStyle.color`) was silently dropped for embedded fonts** — `PdfWriter::add_element` routed embedded-font text through the deliberately colour-agnostic `add_embedded_text` (the HTML painter sets and resets the fill colour around its own calls) without ever emitting the element's fill colour, so no `rg` operator reached the content stream and the glyphs painted in whatever fill colour was last set (default black). The base-14 path (`add_text_content`) always emits `rg` from `style.color`; the embedded path now matches it by emitting `fill_color` before the glyph run. No restore is needed — every text element sets its own colour, mirroring the base-14 branch's "always set explicitly" contract.

### Performance

- **`extract_words` / `extract_text` spent most of their time re-deriving per-glyph facts that cannot change (#882)** — text extraction asked each font for its weight and slant once per *glyph*, inside the show-text loop. Both answers are name-derived: the weight lowercases the base font name (allocating) and runs up to a dozen substring searches, and the slant lowercases it again for two more — so a 13,234-page document repeated ~14 substring scans and 2 allocations 48.7M times for a value fixed at font-load. A sampling profile put `str::contains` and friends at ~38% of all samples. The Standard-14 width lookup had the same shape, re-stripping the subset prefix and re-scanning the 15-name table per glyph purely to choose a width table. Both are now resolved once per font and memoized, mirroring the existing byte-width-table memo. Alongside: `postprocess_spans` rescanned every glyph on the page per span to find its baseline (O(spans × chars) — now a bracketed y-sorted index); the page's characters were re-parsed for span post-processing and re-copied on every access (now cached and shared); the word and line paths materialized every glyph twice; article threads — a document-wide parse that walks the whole page tree — were re-parsed *per page*; the glyph dedup rebuilt the whole array to drop a handful; and the word-merge loop re-derived RTL-ness from an accumulating buffer, costing O(k²) characters per merge chain (the exact blow-up the backtrack guard above it exists to prevent). Measured on the reporter's PDFs: `extract_words` 156.9s → ~121s and `extract_spans` 88.7s → ~54s on a 13,234-page document; `extract_text` 6.03s → 3.94s on a 2,124-page one. Output is byte-identical — verified across a 419-PDF corpus for `extract_spans`/`extract_chars`/`extract_words`/`extract_text_lines` (including geometry and per-glyph x-offsets) and for text/markdown/HTML.

### Changed / Dependencies

- **Text shaping migrated from `rustybuzz` to `harfrust`** (#899); `fax` 0.2 → 0.3 (#873); the `ttf-parser` migration decision for RUSTSEC-2026-0192 is documented (#900).
- `office_oxide` bumped to 0.1.8 (#904, #932). A combined dependency roundup (crates + CI actions + Go), plus routine crate and CI-action bumps (#931, #907, #898, #872, #869, #870, #871, #864, #865, #866, #867, #868, #874, #891).
- Test/CI stability: the flaky `structured_warnings` round-trip test is fixed (#912); misc test guards and binding-format fixes (#846, #897, #880).

### Contributors

The majority of this release was contributed by **@ajbufort** — rendering (`/Rotate` handling and Separation/DeviceN tint transforms #848, #849, #854, #862; DeviceCMYK process inks #861), image decode (#855, #856), text extraction (#857, #863, #894, #896, #909), fonts (#853, #878), recovery/parsing (#875, #890), and reading-order / span filtering (#877, #881, #883). Additional fixes from **@norbusan** (#911) and **@ultrasaurus** (#845, #846). Thank you!

Issues reported by:

- **@ankursri494** — #882 (`extract_words`/`extract_text` far slower than `extract_spans` on large PDFs)
- **@tobocop2** — #876 (signal to callers when a page's text cannot be extracted)
- **@ultrasaurus** — #879 (`remove_footers` removed real content on IRS forms)
- **@norbusan** — #913 (text inside a Form XObject missing from extraction)

## [0.3.74] - 2026-07-13

> Scientific and print-era PDF extraction fixes — per-glyph advance now folds `TJ` kerning per the spec so it matches the renderer (poppler/PDFium/pymupdf), fixing word spacing on justified and kerned text; displayed-math tokens no longer fuse into single words, dense LaTeX pages stop being misrouted to OCR, subscript indices stay subscripts, condensed headings and running footers recover their word gaps, stroke-drawn table rules and 90°-rotated pages read correctly, and scanned Hebrew/Arabic OCR layers extract in logical order.

### Fixed

- **Displayed-math tokens fused into one word — `dx/dt =` extracted as `=dt`, and whole equations could collapse into a single token (#830, #836)** — the word-gap merge's backtrack check (`gap ≤ font_size × 0.15`) had no lower bound, so a run backtracking far behind the previous word's *origin* (a fraction bar returning to typeset the denominator, a relation sign closing an equation) still satisfied "a large negative gap ≤ a small positive threshold" and merged; because the merge is incremental, a chain of such backtracks could collapse an entire displayed equation — and in the worst corpus case, the start of the following sentence — into one word. The fix landed in two stages: the composed-text emitter (`extract_text`/`to_markdown`/`to_html`) was guarded first, then the identical guard (real baseline offset, origin-or-left backtrack, multi-em overlap, gated off for RTL) was applied to `extract_words_inner`'s post-clustering merge so word *geometry* is correct too. Because table detection consumes word geometry, the detector was hardened in the same change so the corrected words no longer fabricate phantom tables out of ordinary wrapped captions.
- **Subscript index numbers extracted as decimals — `P₁,₀` became `P1.0` (#816)** — the decimal-merge rule joins two adjacent pure-digit runs with a `.` (a heuristic for split-box dollar amounts where the whole part and cents print in separate fixed-width boxes, `123456` + `72` → `123456.72`). Its upper gap bound was too permissive: real split-box amounts sit ~0.8–1.0× the font size apart, but subscript index digits are a smaller font spaced ~1.5–1.7× apart, so the old 2.0× ceiling let the rule invent decimals the document never contained. The ceiling is tightened to 1.3× the font size, separating genuine integer/cents boxes from widely spaced subscripts.
- **Born-digital pages were classified as `Scanned` and routed to `pages_needing_ocr` — 13.7% of a 6,269-page corpus (#840)** — OCR-ing a page that already carries good native text replaces it with worse output, so a wrong `Scanned` verdict is actively harmful. The dominant cause: `gather_page_signals` and a second `text_quality_gate` call site both built their word-fragmentation input by joining raw content-stream spans with a forced space after each one. Math typesetting draws each atom — a parenthesis, an operator, a subscript — as its own span, so `(∞)` became three one-character "words"; on a dense LaTeX page this inflated the fragmented-word ratio and collapsed average word length until the quality gate mistook it for a scan and overrode an otherwise-correct `TextLayer` verdict. Both call sites now build their word list from `extract_words` — the same glyph/span clustering `extract_text` relies on, including the new math-backtrack guard — instead of one token per span.
- **`extract_words` split single string literals into fragments (`module` → `m|odu|le`) via phantom glyph gaps (#811)** — TJ-offset space spans (ISO 32000-1 §9.4.4) were created with one char but an empty `char_widths`, and the span merge kept the widths in lockstep by tail-append + tail-resize. Whenever a width-less span contributed chars anywhere but the tail, every subsequent width shifted one slot, so per-glyph decomposition paired each glyph's accurate x-origin with its *neighbor's* nominal width — phantom ~0.3 em intra-word gaps that the word-gap clusterer split on. Space spans now carry their advance from creation, and the merge normalizes every contribution at its own position — inserted separators get the real geometric gap they stand in for.
- **`PathContent` geometry ignored `stroke_width`, so stroke-width-encoded table rules extracted as 1×0 pt specks (#812)** — print-era generators draw a table's vertical rule as a ~1 pt segment stroked as wide as the table is tall (`430 w … 0 0 m .998 0 l S`). The geometric bbox of that path bears no resemblance to the rendered bar, so `is_table_primitive()` and the line-based table detector missed the whole grid and its text extracted column-major. `stroke_width` is now CTM-scaled at extraction (§8.4.3.2 — the line width transforms like all other geometry), the new `PathContent::rendered_bbox()` exposes the stroke-inflated extents (exact perpendicular + cap inflation for straight segments, conservative half-width outset otherwise), and line classification, clustering, and the per-row/column separator checks all judge rendered extents. The geometric `bbox` is unchanged for every other consumer. Also exposed as `pdf_oxide_path_get_rendered_bbox` (C FFI) and `rendered_bbox` in the Python/WASM path dicts, and threaded through the go, ruby, php, swift, csharp, dart, elixir, zig, julia, r, objc, cpp, and node bindings.
- **90°-rotated pages extracted in portrait order and words carried no rotation metadata (#813)** — landscape tables typeset on portrait pages (text-matrix rotation, no `/Rotate` key) came out as interleaved word salad: the reading-order pipeline re-sorted spans with portrait-frame comparators, the plain-text assembler grouped lines in the portrait frame, and `rotation_degrees` was dropped at both `TextSpan::to_chars` and word assembly. A dominant-rotation vote (half-or-more of the page's non-whitespace spans sharing one quadrant rotation, mirroring the tategaki vote) now orders the whole page in its rotated reading frame — coordinates are restored afterwards, so callers keep true page space — and minority rotated runs (margin stamps, figure labels) are ordered upright per rotation group and appended after the horizontal flow, matching the span path's existing firewall. Runs sharing a ±90° rotation no longer span-merge across rotated lines. `rotation_degrees` now flows span → char → `Word` and is exposed on `Word` (Rust/serde), `PyWord`, the WASM word JSON, and `pdf_oxide_word_get_rotation` (C FFI), and surfaced on the word type of the go, ruby, php, swift, csharp, dart, elixir, zig, julia, r, objc, cpp, and node bindings, plus the JVM `TextWord` (Java, inherited by the Kotlin/Scala/Clojure wrappers).
- **Scanned Hebrew/Arabic OCR text layers extracted reversed — every word both letter- and word-order-reversed (#826)** — scanned RTL PDFs whose invisible OCR text layer emits one TJ array per recognized word (the standard OCR-sandwich shape, e.g. Tesseract-style producers) had two compounding bugs in the Tj/TJ buffer-flush path. `flush_tj_buffer` (the default `WordBoundaryMode::Tiebreaker` path) never received the confidence-gated geometric direction detector, so it still used the old `accumulated_width > 0.0` heuristic — true for nearly every non-empty RTL buffer — and reversed unconditionally instead of detecting direction; all three flush sites now route through one shared decision point (`bidi::apply_rtl_verdict`). And because already-logical invisible-OCR text and genuinely visual-order text have identical geometric signatures, text render mode is now threaded through so invisible runs (`Tr` 3/7) skip the geometric heuristics entirely and trust extraction order as-is.
- **`FluentPageBuilder::rich_paragraph` drew consecutive `TextRun`s flush together — `TextRun::bold("Text Run 1") + TextRun::normal("Text Run 2")` extracted as `Text Run 1Text Run 2` (#837)** — each run word-wraps and emits its own text, then advances `cursor_x` by exactly the emitted width, with nothing separating one run's end from the next's start, so a run boundary falling mid-line drew the next run against the previous one. Consecutive runs on the same line are now separated.
- **Stacked two-line column/table-header cells fused into one token — `Comparison` over `rate` extracted as `Comparisonrate` (#847)** — when the structure-tree (tagged-content) assembler linearizes a header cell drawn as two stacked rows, the rows arrive as consecutive spans that horizontally *overlap* (negative gap) at a baseline drop sitting just under the same-line threshold, so the assembler treats them as one line and defers to the space decision — which, seeing a negative gap, returned no space and glued them. A negative gap combined with a genuine baseline shift is two stacked tokens, never intra-word kerning (which shares a baseline), so a separator is now inserted. Scoped to the tagged/structure-tree path so main-flow inputs (e.g. LaTeX math fraction stacks, already handled by dedicated line-break branches) stay byte-identical; a 419-PDF sweep confirmed the change is isolated to tagged tables/forms with only glyph-preserving spacing gains.
- **Per-glyph advance drifted behind the true rendered position on kerned/justified text, manufacturing phantom inter-glyph gaps (#847)** — a sub-threshold `TJ` positioning number (ISO 32000-1 §9.4.4) advanced the text matrix but was dropped from the run's stored per-glyph advance (`char_widths`/accumulated width), so on a line drawn as one continuous buffer the many small post-space kerning offsets accumulated into a multi-point undershoot: the reconstructed glyph positions fell behind where the glyphs actually render. Poppler/PDFium/pymupdf all agree on the true position because they fold the offset into the advance; pdf_oxide was the sole outlier (−2.3 pt over one measured line, concentrated at word gaps). The stored advance now folds the exact §9.4.4 displacement — `−Tj/1000 × Tfs × Th` — into the run, so per-glyph geometry equals the text-matrix position by construction (closing ~72% of the drift on the worst case; the residual is the `/Widths`-vs-substitute-font-metric difference, a separate axis). This is a generic positioning fix, not a heuristic — it is the same advance the renderer uses — and it is what lets the narrow-word-gap rescue below operate on *true* gaps instead of phantom ones (a phantom ~0.15 em gap is what previously over-split `matched` → `match ed`, forcing this rescue to be held back). A companion guard tightens the cross-font single-letter *glue* ceiling from 0.25 em to 0.12 em: 0.25 em is a full word space, so a word followed by a single-letter variable set in a different font run (roman `solution` → math-italic `U`) was wrongly glued into `solutionU`; drop-caps and small-caps initials — the glue's real target — sit tight against their word at ~0 em, so 0.12 em keeps them while releasing genuine word→variable boundaries (poppler and PDFium keep the space).
- **Condensed headings and tracked runs typeset with no space glyph fused adjacent words — `conformance test plans` → `conformancetestplans` (#847)** — a bold heading or a running header whose word separation is pure `Td`/`TJ` positioning (no `0x20` glyph) opens inter-word gaps of only ~0.18 em, below the intra-word kerning guard (0.75× the space-glyph advance), so the words glued. Because it now runs on the accurate per-glyph advance above, the gap distribution reflects the real render rather than the old undershoot. A fixed magnitude can't separate a 0.18 em word gap from ~0.15 em kerning — but within one line the intra-word glyph gaps cluster near zero while the inter-word gaps form a distinct larger cluster. A per-line **multi-level** bimodal split of the gap distribution now pins the word boundary *regardless of absolute magnitude* — splitting at every gap level above the intra-word cluster, so a condensed running footer (`© ISO 2021 – All rights reserved`) recovers its ~0.10 em word gaps too, matching the advance-aware extractors (pdfminer, poppler, Adobe Acrobat) that pymupdf/pdfplumber miss. It only ever adds a space, only when the suppression came from the geometric kerning guard (a new `SpaceSource::IntraWordKerning` marker) — never the semantic no-space rules, so complex-script text (Devanagari, Bengali, …), CJK, ligatures, and RTL are untouched. Two guards keep it off dense math, whose sub/superscript gaps are the same ~0.10 em magnitude: it never fires across a super/subscript baseline shift, nor when another glyph's ink occupies the gap (a subscript drawn between a variable and the next symbol, `λᵢr` → keeps `λᵢr`, never `λ i r`). 419-PDF sweep: glyph-preserving spacing gains on headings/footers/condensed runs, zero fusions, zero over-segmentation of math or complex scripts. (A word boundary whose two glyphs *overlap* — negative advance, e.g. the `rights reserved` seam — carries no geometric signal and is recovered by no extractor, Adobe included.)

### Security

- **Bumped `crossbeam-epoch` to 0.9.20 (RUSTSEC-2026-0204) (#827).**

### Internal

- Pinned the Go toolchain to 1.26.5 in CI (GO-2026-5856) (#834).
- Consolidated the July 2026 Dependabot cargo + github-actions updates (#835).
- Added tests that `remove_footers` preserves body content (#800).
- Fixed the broken `--all-features` test commands in the PR template and dev guide (#838).
- Bumped `office_oxide` to 0.1.6.

### Contributors

Community fixes merged this release:

- **@tobocop2** — reported **and** submitted the fixes for the fragmented-word, stroke-encoded table-rule, and rotated-page bugs (#811, #812, #813 → #814), the subscript-decimal bug (#816 → #817), and the displayed-math relation-sign fusion (#830 → #831); also reported the word-layer math fusion (#836) and the born-digital misclassification (#840). A standout contribution across the whole release.
- **@ultrasaurus** (Sarah Allen) — contributed the `remove_footers` content-preservation tests (#800).

Issues reported by:

- **@tobocop2** — #811, #812, #813, #816, #830, #836, #840
- **@RubberDuckShobe** — #837 (`rich_paragraph` run spacing)
- **@palmoni5** — #826 (Hebrew OCR-sandwich reversal)
- **@Goldziher** (Na'aman Hirschfeld) — #847 (word fusion on positioned runs)

Thank you all — reporters and fixers alike.

## [0.3.73] - 2026-07-06

> Two independent reading-order sort panics fixed — a non-transitive vertical-CJK (tategaki) column comparator and an oversized-literal lexer overflow — so malformed and scanned PDFs no longer crash extraction instead of returning text.

### Fixed

- **Reading-order sort could panic on malformed or scanned PDFs instead of returning text (#807)** — Rust's `sort_by`/`sort_unstable_by` (1.81+) detects a comparator that violates total order and panics with `does not correctly implement a total order` — uncatchable across the FFI boundary, aborting the host process across every binding. Two independent causes were fixed:
  - **Tategaki (vertical-writing) column grouping (ISO 32000-1 §9.7.4.3, `WMode` 1).** `sort_spans_vertical_tategaki` and its two duplicated call sites (`postprocess_spans`'s tategaki intercept, `TategakiStrategy`) decided "same column" with a pairwise `|a - b| <= tol` check on each span's X-center. That check is not transitive: a chain of spans each within `tol` of its neighbor can span far more than `tol` end to end, so the comparator can claim `A<B`, `B<C`, and `C<A` all at once. This is exactly what a scanned vertical-CJK OCR layer produces — hundreds of single-glyph, sub-point-wide spans whose X-centers step by a fraction of the column pitch. Columns are now found by single-linkage clustering of X-centers (order right-to-left, start a new column when the gap to the previous center exceeds the tolerance), then sorted by `(column, Y)` — a genuine total order, and more accurate than quantizing each center into a fixed-size band independently, which can split two spans only a couple points apart into different columns if they straddle a band boundary.
  - **Oversized real-number literals silently overflowing to `Infinity`.** PDF 32000-1:2008 Annex C.2 bounds real values to approximately ±3.403×10^38, but the lexer parsed real literals via `f64::from_str`, which *saturates* an all-digit literal past that limit to `f64::INFINITY` rather than erroring. Combined with a degenerate content-stream matrix (a zero CTM/`Tm` component), `0.0 × Infinity` produced a NaN glyph coordinate that could panic the same class of sort elsewhere in the pipeline. Oversized literals are now clamped to the spec's implementation limit at parse time, so an out-of-range literal can no longer poison downstream arithmetic into NaN.

  @tobocop2 reported this, root-caused it, and submitted a working fix (#808) using single-linkage column clustering, along with a minimal repro and three real-world vertical-Japanese novels to stress-test against. We folded that clustering approach directly into this fix (verified byte-identical output against #808 on all three novels) alongside the separate lexer fix below, so #808 was closed in favor of this PR.

_Thanks to @tobocop2 (#807, #808) for finding, root-causing, and fixing this._

## [0.3.72] - 2026-07-05

> Rotated-page text extraction & a transitive-dependency security patch — the spatial extractors no longer garble text on rotated pages, and the optional Office-export path clears an untrusted-XML denial-of-service advisory.

### Security

- **`office_oxide` 0.1.2 → 0.1.3 (clears RUSTSEC-2026-0194 / RUSTSEC-2026-0195)** — the optional Office-document export path depended on `office_oxide` 0.1.2, whose transitive `quick-xml` 0.40 has an unbounded per-`xmlns` heap allocation in `NsReader::push` that a crafted DOCX/XLSX/PPTX could use to exhaust memory (a denial-of-service on untrusted input). `office_oxide` 0.1.3 upgrades to `quick-xml` 0.41, which bounds the allocation. pdf_oxide's own `quick-xml` was already 0.41; this bump closes the remaining transitive path so the dependency tree is advisory-clean.

### Fixed

- **`extract_words` / `extract_spans` / `extract_text_lines` garbled text on rotated pages (#804)** — on rotated pages the spatial extractors clustered along the wrong axis and fused unrelated cells into giant tokens (a whole column returned as a single 1000+ character "word", separate rows fused into one line). Two independent root causes were fixed:
  - **Page `/Rotate` 90/270 (§7.7.3.3).** Span bounding boxes were mapped into the page's *displayed* frame before word/line clustering, but a span decomposes into characters by laying glyphs horizontally along its bbox with their raw advance widths — a representation that cannot express a run whose visual direction has become vertical. Every raw text row therefore collapsed onto one displayed band and perpendicular columns fused. Because the horizontal clustering is already correct in raw user space (and `extract_chars` already reports raw coordinates), 90°/270° pages now keep their span geometry in raw space; all four spatial APIs agree. (180° pages, where text stays horizontal, keep their existing mirror.)
  - **Rotated text matrices (`rotation_degrees = ±90` — vertical column headers, chart-axis labels).** A run drawn with a rotated text matrix advances along a rotated axis, but the extractor stores a span bbox flattened onto the x-axis (width = Σ advances, height = font), so adjacent rotated columns overlap and the reading-order word merge and y-band line grouping fused them. Rotated runs are now excluded from both the cross-span word merge and the line grouping — each stays its own word(s) and its own line.

  Thanks @ankursri494 for the report and the public, PII-free reproducers.

_Thanks to @ankursri494 (#804) for reporting the issue that drove this release._

## [0.3.71] - 2026-07-04

> Spec-alignment & extraction-leadership release — the renderer gains tiling patterns, Type 3 fonts, and mesh shadings; the markdown converter gains first-class tables, images, links, headings, nested lists, running header/footer removal, and footnotes; plus accurate per-glyph coordinates on the word/span APIs, correct PDF/X ICC validation, and a structure-tree parser that no longer drops large trees.

### Added

- **Renderer spec alignment (ISO 32000-1)** — the CPU rasteriser now paints several previously-unsupported constructs: **tiling patterns** (PatternType 1, §8.7.3), **Type 3 font glyphs** (CharProcs executed under the font matrix with `d0`/`d1`, §9.6.5), **mesh shadings** (free-form and lattice-form Gouraud triangle meshes and Coons/tensor patches — types 4/5/6/7 — plus function-based type 1, §8.7.4.5), **text rendering modes 4–7** (glyph-outline clip accumulation across `BT`/`ET`, §9.3.6), and **colour-key masking** (`/Mask [ranges]`, §8.9.6.4). JPEG 2000 images with chroma-subsampled components are now upsampled and decoded rather than skipped.
- **First-class tables in the markdown/HTML converters** — the pipeline converter renders detected tables directly (pipe tables with header rows and colspan handling), replacing the fragile text-post-processing path.
- **Images, links, and document structure in markdown** — figures are emitted as `![](…)`, `/Link` annotations become `[text](uri)` / `<a href>` (with a safe-scheme gate), heading hierarchy is inferred as `#`–`######`, indentation-based nested lists are preserved, cross-page running headers/footers are detected and filtered, and superscript-marker + page-bottom footnotes become `[^n]` references.
- **Hybrid-reference files (`/XRefStm`, §7.5.8.4)** — a classic trailer's cross-reference-stream supplement is now parsed and merged, so hybrid PDFs resolve all objects.

### Fixed

- **Per-glyph coordinates in `extract_words` / `extract_spans` / `extract_text_lines` drifted on CID/Type 0 fonts (#780, part 2)** — these APIs reconstructed each glyph's x-position by summing nominal advance widths, which omits the ISO 32000-1 §9.4.3 `TJ`-array kerning, so positions drifted cumulatively along a line (up to tens of points) versus `extract_chars`. Each glyph's x now comes from the accurate content-stream position (matching `extract_chars` and Poppler's `pdftotext -bbox`); on the reporter's repro, glyphs within 0.5 pt of the reference went from 15 % to 97 %. Word segmentation is unchanged (the char-width array is untouched), so complex-script extraction does not regress. Thanks @ankursri494 for the report and reproducer.
- **Valid ICC profiles reported as `[XCOLOR-005] … not a valid stream` in `validate_pdf_x` (#797)** — an ICCBased colour space embeds its profile as a *stream* (§8.6.5.5, `[ /ICCBased stream ]`), but the validator only accepted a bare dictionary and flagged every conforming profile (including the Ghent Workgroup PDF/X-4 suite). It now reads `/N` from the stream dictionary. Thanks @takoportal for the detailed report and repro.
- **Structure-tree parsing dropped large trees under a hard-coded budget (#801)** — `parse_structure_tree` imposed a 200 ms wall-clock budget and a 10 000-element cap and returned *no* structure tree at all when either was exceeded (e.g. the 756-page ISO 32000-1 specification), which is non-deterministic across machines and silently loses data. The default now parses the complete tree; callers that need to bound the work can opt in via the new `parse_structure_tree_with_budget(&doc, Option<Duration>)` (and `doc.structure_tree_with_budget(…)`). The redundant post-parse size check is removed. Thanks @bjorn3 for the report and proposed API.
- **Inter-word spaces dropped on justified `TJ`-positioned text (#803)** — on documents whose words are positioned with `TJ`/`Td` offsets in embedded **Type 0 / Identity-H** subset fonts (e.g. the 214-page ISO 21111-10 standard), whole runs extracted glued together — `All rights reserved` came out as `Allrightsreserved`. The word-gap detector derives its threshold from the font's space-glyph advance, but under Identity-H character code `0x20` maps to CID 32 — an arbitrary glyph, not the space (ISO 32000-2 §9.7.5.2, §9.10.2: the space is reached through the font's CMap/`ToUnicode`, never code `0x20`). Reading that ~0.56 em glyph advance as the space width inflated the threshold so far that genuine ~0.25 em word gaps fell below it and were suppressed. Identity-encoded Type 0 fonts now fall back to the 0.25 em typographic default; non-Identity CMaps that legitimately place a space at `0x20` still use their explicit `/W` entry. Thanks @Goldziher for the precise report and geometry.
- **Numeric median selection** — heading/base-font-size statistics now use `select_nth_unstable_by` (exact O(n)) instead of a full sort.

_Thanks to @ankursri494 (#780), @takoportal (#797), @bjorn3 (#801), and @Goldziher (#803) for reporting the issues that drove this release._

## [0.3.70] - 2026-07-02

> Extraction-fidelity release — kerning-split words rejoined in plain text, table/form line cells split consistently regardless of word width, resolved `/BaseFont` names on the span/word APIs, and content-stream order exposed on extracted spans and words.

### Added

- **Content-stream order exposed on extracted spans and words (#779)** — `extract_words` and `extract_text_lines` now carry the originating span's `sequence` (the content-stream emission order). It is surfaced idiomatically on the word/span types of every language binding — Python, Node.js and WASM, Go, the JVM (Java/Kotlin/Scala/Clojure), C#, Ruby, PHP, C and C++, Objective-C, Swift, Dart, R, Julia, Zig, and Elixir — via the new C-ABI accessor `pdf_oxide_word_get_sequence`. This lets consumers tell genuinely-consecutive draw calls apart from spatially-close-but-stream-distant ones (e.g. table cells vs. overlays), independent of the final reading order. Thanks @ankursri494 for the request.

### Fixed

- **A word split by a spurious space when its glyph runs overlap slightly (#791)** — a single word drawn as two adjacent same-font runs whose glyphs overlap by a fraction of a point (ordinary tight kerning, e.g. `(PLANAL)` then `(TINA)` positioned just inside `PLANAL`'s right edge) was extracted as `PLANAL TINA`. The plain-text assembler now recognises this case — a negative inter-run gap, same font/weight/style, word characters on both sides, real (varying) per-glyph metrics, and *not* a lowercase→uppercase word boundary — and joins the runs with no inserted space, reconstructing `PLANALTINA`, matching pdftotext / PyMuPDF / lopdf on the same file. The spans are left unmerged, so page layout, reading order, and table detection are unaffected. Thanks @schelip for the report and minimal repro.
- **`extract_text --format lines` merged table/form cells across column gaps inconsistently (#792)** — a flat 50 pt column-gap threshold made cell splitting depend on how wide each row's words happened to be, so a header row of short values (`CEP`/`Cidade`/`UF`) split into one line per cell while the value row directly below it (`73751-452`/`PLANALTINA`/`GO`, wider words, same gutters) merged into a single line. The threshold in line clustering is now font-relative (`(font_size × 3).max(30 pt)`), so rows sharing the same columns split the same way. Thanks @schelip for the report.
- **Span-derived APIs reported unresolved (alias) font names (#780, part 1)** — `extract_spans`, `extract_words`, and `extract_text_lines` reported the page's `/Resources/Font` alias (e.g. `F1`) rather than the resolved `/BaseFont` (e.g. `Helvetica`, `CIDFont+F1`). They now resolve to the base font, matching `extract_chars` and pdfminer.six / pdfplumber. (The second part of #780 — per-glyph coordinate drift on CID/Type0 fonts in `extract_words` — is tracked for a follow-up release.) Thanks @ankursri494 for the report.
- **Cased and caseless non-Latin prose no longer mis-detected as spatial tables** — the no-rulings table detector's prose-paragraph guard now recognises sentence boundaries in cased non-Latin scripts and treats the Bengali/Devanagari danda (`।`, `॥`) as a sentence terminator, so complex-script running prose that happens to align into columns is not extracted as a table grid.

_Thanks to @schelip (#791, #792) and @ankursri494 (#779, #780) for reporting the issues that drove this release._

## [0.3.69] - 2026-06-27

> Language-bindings release — idiomatic bindings for **C++, Swift, Kotlin, Dart, R, Julia, Zig, Scala, Clojure, Objective-C, and Elixir**, each over the stable C ABI, with per-language CI, package-registry publishing, cross-language regression examples, and single-source version management.

### Added

- **Eleven new language bindings**, each with an idiomatic wrapper, an api-coverage test (one assertion per public method), runnable CI-asserted examples, a README with install coordinates, and a dedicated CI workflow (Linux+macOS) running the same verification set:
  - **C++** (`cpp/`) — header-only C++17 RAII wrapper; CMake with `install`/`export` targets and a Conan recipe.
  - **Swift** (`swift/`) — SwiftPM package + C module map.
  - **Kotlin** (`kotlin/`) — thin facade over the Java JNI binding.
  - **Dart/Flutter** (`dart/`) — `dart:ffi`.
  - **R** (`r/`) — `.Call` C shim, external-pointer handles.
  - **Julia** (`julia/`) — `ccall`.
  - **Zig** (`zig/`) — `@cImport`.
  - **Scala** (`scala/`) — thin facade over the Java JNI binding (Scala 3).
  - **Clojure** (`clojure/`) — direct Java interop over the JNI binding.
  - **Objective-C** (`objc/`) — NSObject wrappers over the C ABI.
  - **Elixir** (`elixir/`) — dirty-scheduler NIF (CPU-bound work never blocks the BEAM).
- **Package-registry publishing** wired into the release pipeline for the new bindings: Maven Central (Kotlin, Scala), Clojars (Clojure), Hex.pm (Elixir), and pub.dev (Dart, via GitHub OIDC). Objective-C ships as a Trunk-free CocoaPods binary pod — an `xcframework` + podspec uploaded as release assets and installed via a `:podspec` URL — since CocoaPods Trunk goes read-only on 2026-12-02. C++ (vcpkg/Conan), R (CRAN), Julia (General registry), and Swift/Zig (git tag) are documented in `docs/RELEASING-bindings.md`.
- **Cross-language regression examples** — alongside each binding's basic example, three shared-scenario examples (HTML extraction, word geometry, table extraction) run with output assertions in every binding's CI workflow.
- **Single-source version management** — `scripts/sync_version.py` propagates the canonical `Cargo.toml` version into every binding manifest and version/parity assert (`--check` verifies, `--set X.Y.Z` bumps everything). A `Version Consistency` CI workflow fails if any binding drifts.

### Fixed

- **Non-Identity-ordered Type0 fonts no longer emit a wrong character for CIDs missing from `/ToUnicode` (#773, #775)** — for an embedded Type0 font whose `/ToUnicode` CMap omits some drawn CIDs (e.g. a ligature glyph with no single Unicode codepoint), the decode path fell back to a numeric guess — the GID via the standard glyph-name table → AGL, or the CID itself as a code point (`char::from_u32`) — emitting a plausible-but-wrong, content-like character that varied per subset (e.g. a `ti` ligature → `:` / `D`, so `notificacao` → `no:ficacao`). The glyph has no Unicode anywhere in the file (no `/ToUnicode` entry, no `post` name, no GSUB), so the letters are unrecoverable, but substituting a wrong character is silent corruption. When a usable `/ToUnicode` is present, the GID→AGL guess is now suppressed for all Type0 fonts, and the CID-as-Unicode guess is suppressed for fonts whose `CIDSystemInfo` ordering is **not** `Identity`, so an uncovered CID there decodes to `U+FFFD` instead. For Identity-ordered (Adobe-Identity-0) fonts the CID-as-Unicode guess is restricted to whitespace (`U+0020` → space, which producers routinely omit and is reliably CID == codepoint); any other uncovered CID likewise decodes to `U+FFFD`. A font with no `/ToUnicode` still uses the CID-as-Unicode heuristic exactly as before, and the authoritative embedded-`cmap`/`post` lookups are unchanged. This also resolves the opt-in-flag request (#775) by making the detectable-gap behaviour the default rather than a configuration flag. Thanks @schelip for reporting both issues and contributing the fix.

## [0.3.68] - 2026-06-24

> Extraction fidelity release — symbolic TrueType character mis-decoding corrected via the `(3,0)`/`(1,0)` cmap, same-row span ordering preserved in plain-text output, JPEG 2000 (`JPXDecode`) image XObjects decoded via OpenJPEG, and RTL Farsi body text recovered from tagged Type0/CID PDFs.

### Added

- **JPEG 2000 (`JPXDecode`) image XObjects decoded via OpenJPEG** — `render_page` previously skipped image XObjects whose stream was compressed with `/JPXDecode`, silently dropping page content. The OpenJPEG library (via `jpeg2k`) now decodes them at render time; multi-component images are colour-managed and alpha-composited exactly as other image types. Thanks @potatochipcoconut for the report.

### Fixed

- **RTL Farsi body text recovered from tagged Type0/CID PDFs (#758)** — Type0/CID composite fonts with a valid `/ToUnicode` CMap had ~92% of their body text silently dropped in v0.3.66 on RTL (Farsi) documents. The tagged-structure traversal now correctly assembles CID-encoded spans before the RTL reconstruction pass, recovering the full body. Thanks @Goldziher for the report.
- **Symbolic TrueType fonts no longer mis-decode characters (#760)** — a simple symbolic TrueType font (FontDescriptor `Flags` bit 3, no `/Encoding`, no `/ToUnicode`) decoded its content bytes by treating each byte directly as a glyph ID, producing wrong-but-plausible characters (e.g. `Ç` → `Ê`, `SOLUÇÃO` → `SOLUÊÃO`). The fix parses the embedded font's `(3,0)` symbol (or `(1,0)` Macintosh) `cmap` subtable into a byte→GID map so the correct byte→GID→Unicode hop is applied; fonts without such a subtable still use the byte as the GID. Thanks @schelip for the report and fix.
- **Same-row spans no longer reordered or split in plain-text output (#752)** — when one logical line was emitted as spans at the same Y in different reading-order groups whose boxes overlapped by a fraction of a point, `to_plain_text` interleaved the overlapping group as a vertical column (hoisting a fragment to the front) and forced a space between the overlapping fragments (splitting a word). A group whose spans share a Y row is now excluded from columnar detection, and the cross-group same-Y space rule is replaced by the standard `has_horizontal_gap` threshold used by the other converters. Thanks @schelip for the report and fix.

### Documentation

- **macOS/Rust OCR setup guide corrected** — `ORT_LIB_LOCATION` is inert with the `load-dynamic` ONNX Runtime feature; the guide now documents `ORT_DYLIB_PATH`, the variable actually read at runtime.

### Dependencies

- **pyo3 0.28 → 0.29** — fixes two security vulnerabilities: a missing `Sync` bound on `PyCFunction::new_closure` closures, and a possible out-of-bounds read in `BoundTupleIterator::nth_back` / `BoundListIterator::nth_back`.
- **phf 0.13 → 0.14**, **bytes 1.11 → 1.12**, **log 0.4.32 → 0.4.33**, **p12-keystore 0.3.0 → 0.3.1**.
- GitHub Actions: `actions/checkout` v7.0.0, `actions/setup-java` v5.3.0, `softprops/action-gh-release` v3.0.1, `ruby/setup-ruby` v1.314.0, `taiki-e/install-action` v2.82.2.
- Patch/minor updates for `rustls`, `time`, `zerocopy`, `zeroize`, `wasm-bindgen`, `wide`, and ~35 other transitive crates.

## [0.3.67] - 2026-06-20

> Reading-order quality release for untagged scientific papers — manuscript-line-number rails lifted out of the body, dense two-column bodies kept apart at a measured gutter, comma-bearing statistic subscripts rejoined, repeated journal pagination footers suppressed, whole-page placed-PDF article bodies recovered, and single-column pages protected from false column detection.

### Fixed

- **Whole-page placed-PDF article bodies are no longer dropped** — when a publisher places an entire typeset article body inside one Adobe InDesign `/PlacedPDF` marked-content region (e.g. MATEC Web of Conferences), its text is now extracted instead of suppressed. The placed-figure suppression — which removes a decorative draft-galley overlay whose glyphs duplicate logical text living *outside* the region — is now coverage-aware: a cheap content-stream pre-scan keeps the placed text when it dominates the page and the non-placed text is negligible (the placed region *is* the content), and suppresses it only when it is a minority overlay. This matches pymupdf/pdftotext, recovers the full body on whole-body-placed pages, and preserves the de-duplication win on decorative-overlay pages.
- **Single-column pages are no longer scrambled by false column detection** — the topological block-reordering pass now requires each side-by-side column to span at least four text rows. A single-column page whose few body lines happen to have a wide mid-line word gap (a sentence space after a period) was previously split into two phantom columns and read out of order; it now stays on the row-aware path and reads correctly.
- **Marginalia line-number rails no longer interleave into the body** — a narrow, sparse, body-aligned left-margin rail of numerals (manuscript line numbers `118 119 120 …`, a folio rail) is now lifted out before geometric column ordering and re-appended at the end of the reading order, instead of being woven into the prose by a flat row-aware sort. Tightly gated (narrow outer band, sparse, ≥3 lines, predominantly numeric, a clear detached gutter, running alongside the body) so genuine narrow first columns, table label columns, and ordinary pages are unaffected.
- **Dense two-column bodies are kept apart at a measured gutter** — the multi-region block builder now refuses to join two spans that straddle the page's measured central gutter, even when a tight-leading over-wide advance makes the cross-gutter gap look like a normal word space. This stops the two columns from fusing into one block (which previously left the page on a row-major interleave) on dense, tightly-led academic two-column pages. Purely subtractive — single-column, grid, and off-centre pages are unchanged.
- **Comma-bearing statistic subscripts rejoin to their base** — an F-statistic's degrees of freedom (`4,176` in `F4,176`) or a multi-affiliation marker (`1,2`), which the producer set as a single comma-joined subscript, is now merged back into its base instead of being stranded as separate `F` / `4` / `176` tokens.
- **Repeated journal pagination footers are suppressed** — a constant-text running citation/pagination line (a DOI, a journal `Volume … | Article …` reference, or a journal URL host with a digit) that recurs in the top/bottom margin on a strong majority of pages is now treated as furniture and excluded from the body, matching how reference extractors handle running heads and folios (ISO 32000-1 §14.8.2.2). The shape gate is deliberately narrow — government-form control numbers such as `OMB No. 1545-0115` are kept.

## [0.3.66] - 2026-06-18

> Extraction-quality release — multi-region and two-column reading order, right-to-left Arabic/Hebrew reconstruction in Markdown and HTML, soft-wrap de-gluing and de-hyphenation, and a subset-font cipher-encoding fix — plus destructive redaction of Identity-H (composite) text, CCITT Group 3 fax decoding, and a 16-bit-per-component image fix.

### Added

- **Destructive redaction of Identity-H composite (Type 0) text (#748)** — destructive redaction previously refused all Type 0 fonts. It now supports the common Identity-H case (`Type0` + `Encoding /Identity-H`, horizontal writing mode): 2-byte big-endian CIDs are decoded and widths read from `/W` (ISO 32000-1 §9.7.4.3 / §9.7.5.2), target glyphs are removed, and the engine stays fail-closed — refusing Identity-V, legacy embedded CMaps, and odd-length strings it cannot safely rewrite. Thanks @shota-sh.
- **CCITT Group 3 (T.4) fax decoding (#738)** — extends the in-house CCITT decoder (Group 4 landed in v0.3.65) to Group 3: pure 1-D Modified Huffman (`K = 0`) and mixed 1-D/2-D (`K > 0`), with end-of-line handling and the same partial-row recovery contract as the Group 4 path. Group-3-encoded fax images that previously rendered blank now decode to their real content. Thanks @potatochipcoconut.

### Fixed

- **16-bit-per-component images no longer panic on extraction (#750)** — extracting an image with `/BitsPerComponent 16` hit an internal assertion (an uncatchable panic across the FFI boundary) because 16-bit big-endian samples were stored verbatim into a double-sized buffer. 16-bit samples are now down-converted to 8-bit at parse time, and the PNG encoder rejects a mismatched buffer with a recoverable error instead of asserting. Thanks @shtyker.
- **Multi-region and two-column reading order** — pages with genuine side-by-side regions (two-column bodies, a publisher sidebar beside the body, multi-column newsletters and forms) are now linearised with a topological block order — a precede relation over text blocks — instead of a flat row-aware sort that interleaved columns line by line. Two stacked text lines merged by the same-line Y tolerance are de-interleaved by baseline rather than X-sorted into each other. Self-gating: pages without horizontally-disjoint, vertically-overlapping regions are unchanged.
- **Right-to-left Markdown and HTML reconstruction** — Arabic and Hebrew now read correctly in Markdown and HTML, not only in plain text. RTL lines are reconstructed at glyph fidelity from the raw spans before the converter orders them; an inter-word punctuation span between two RTL words is kept (instead of being dropped as decoration and gluing the words); a line-final word that sits just below its baseline band is rejoined to its line; and the producer's authoritative inter-word space after a dual-joining letter is preserved.
- **Soft-wrap de-gluing and de-hyphenation** — generator PDFs that emit one show-string per visual line with no trailing separator no longer glue the last word of a wrapped line to the first word of the next line; a line-break separator is synthesised, since text positioning is purely geometric and a line break encodes no space character (ISO 32000-1 §9.4). The spurious space left after a line-final hyphen on a wrapped line is suppressed so hyphenated words rejoin cleanly.
- **Markdown/HTML gutter-crossing word rejoin** — a word the producer split into two show-strings across the column gutter (a lone name initial, the two digits of a split number) is rejoined for Markdown and HTML, while genuinely separate adjacent column lines are kept apart and an interior emphasis (bold/italic) span inside a rejoined run is no longer dropped.
- **Subset-font cipher encoding no longer overrides the named encoding** — a Type1/CFF subset font whose re-indexed built-in encoding disagrees with the producer-declared named `/Encoding` (e.g. WinAnsi / MacRoman) on most overlapping codes is detected as a subset cipher and the named encoding is kept, fixing whole-page mojibake on affected documents.

### Dependencies

- Bumped `taffy` 0.10.1 → 0.11.0 (#741), `pdfium-render` 0.9.1 → 0.9.2 (#743), `regex` 1.12.3 → 1.12.4 (#746), `brotli` 8.0.3 → 8.0.4 (#744), and `pyo3-log` 0.13.3 → 0.13.4 (#745); CI bumps for `ruby/setup-ruby` (#742) and `taiki-e/install-action` (#740).

## [0.3.65] - 2026-06-16

> Multilingual and layout extraction quality — right-to-left bidi reconstruction for Arabic and Hebrew, multi-region reading order for publisher sidebars and two-column academic pages, and CJK/Indic word segmentation — plus an in-house CCITT Group 4 fax decoder that honours `EncodedByteAlign`, structured two-column surfacing, and a batch of O(n²) hot-path removals.

### Added

- **Two-column structured extraction and tagged-structure surfacing (#734)** — `extract_structured` now reports a per-line `column_index` for multi-column pages and, on tagged PDFs, surfaces marginal labels (`Lbl` → marginal label) and the nearest enclosing section (`Sect`/`Art`/`Part` → a document-stable `section_id` with cross-page continuity), per ISO 32000-1 §14.8.4. Additive and zero-risk for untagged input. Thanks @lggcs.
- **Reading-order threads for linked content (#458)** — article-thread (`/Threads` → `/B` bead) ordering is surfaced so content that flows across columns and pages can be read in author-intended order.
- **In-house CCITT Group 4 (T.6) fax decoder (#738)** — a from-scratch decoder for `CCITTFaxDecode` images that correctly honours `EncodedByteAlign` (ITU-T T.6 2D mode codes, Modified-Huffman run tables, reference-line changing-element walk), with partial-row recovery on truncated streams. Replaces a path that could silently fall back to an all-white image; bilevel fax images now decode to their real content. Thanks @potatochipcoconut.

### Fixed

- **Right-to-left Arabic/Hebrew text reconstructed in logical order** — several classes of RTL extraction defect are corrected so Arabic and Hebrew read correctly instead of scrambled:
  - **Cross-span cluster reversal (SEG-AR)** — producers that draw an Arabic word as interleaved base-glyph and zero-width mark spans (the mark's x falling *inside* a neighbouring word) had their letters atom-sorted to word edges, scrambling e.g. `الثدييات` → `ثالدييات`. Pure-RTL lines with such zero-width-inside-a-span runs are now collapsed into a single visual-order span — glyphs ordered by x, combining marks bound to their base, word boundaries taken from the producer's own standalone space spans — then reversed to logical order (UAX #9 L2). A representative Arabic page improved from a heavily garbled paragraph to fully correct text.
  - **RTL number preservation (SEG-AR / SEG-HE)** — Arabic-Indic and Latin digit runs embedded in RTL text are no longer reversed: `٤٣٤١` now reads `١٤٣٤` (1434) and a Hebrew `ל ,2009-` now reads `ל-2009,`, matching a conformant bidi reorder.
  - **Glyph-advance preservation when merging scrambled-RTL spans** — merging adjacent RTL spans no longer corrupts true glyph positions, and a real word break bordering non-cursive punctuation is kept (rather than suppressed as a cursive-shatter space) on `/ReversedChars` producers.
- **Multi-region reading order for publisher sidebars and two-column pages** — narrow publisher-metadata sidebars are now segregated from the body and emitted after it (title and body merged top-to-bottom, sidebar last) instead of being interleaved, across text, Markdown, and HTML. Bottom-spanning blocks that follow a multi-column region are peeled correctly, numbered-list markers are skipped in rowspan-label reordering, and two-column prose is linearised column-major. A figure Form XObject's `/BBox` clip (ISO 32000-1 §8.10.1) now drops a draft-galley underlay a conformant renderer would clip — gated to figure-sized forms so a full-page content-frame wrapper keeps its body.
- **CJK and Indic word segmentation** — Korean number/counter spacing and line-break rejoining (`1 만년` → `1만년`), and stray spaces before Bengali/Devanagari/Latin punctuation (`प्राणी ।` → `प्राणी।`), are corrected. Adobe predefined CIDFont collections decode through the documented CID → Unicode path (ISO 32000-1 §9.3.3).

### Changed

- **Performance — O(n²) and O(n·m) hot-path removals** — drop-cap initial pairing uses a windowed binary search; the rotated-character filter is skipped entirely on unrotated pages; and table filtering, XY-cut, hyphen merging, and word extraction lose their quadratic hot paths. Text/Markdown/HTML output is unchanged by these changes.
- **Redundant clip-mask clone dropped in `apply_pending_clip` (#654)** — the render path no longer clones the clip mask when it is about to be replaced, trimming an allocation per clipped paint. Pixel output is sub-perceptually unchanged. Thanks @RayVR.

## [0.3.64] - 2026-06-12

> Composite-CJK page rendering — a bundled Droid Sans fallback now paints embed-less Type 0 fonts and the Adobe predefined CIDFont collections — plus a §11 transparency compositing surface with optional lcms2 colour management, cross-document font-cache correctness, valid annotation appearance streams, and math/CJK text-extraction polish (prime-notation spacing, signed unit exponents, CJK bracket spacing, table-header Markdown).

### Added

- **Substitute Adobe predefined CIDFonts with a bundled CJK fallback when rendering (#730)** — a composite (Type 0) font that references an Adobe predefined character collection (Adobe-Japan1, Adobe-GB1, Adobe-CNS1, Adobe-KR — e.g. `Ryumin-Light`, `GothicBBB-Medium`, `STSong-Light`, `HYSMyeongJo-Medium`) without embedding glyph outlines previously painted nothing. ISO 32000-2 §9.7.5.2 requires a conforming reader to ship those collections; the page renderer now maps CID → Unicode (via the bundled `cid_mappings` tables) → a Droid Sans Fallback glyph, producing a real sans-serif rendering even when the document asked for Mincho / Gothic. Gated behind the opt-in `cjk-render-fallback` feature (~3.4 MB), independent of `cjk-form-fonts`.
- **Bundled CJK fallback for embed-less composite fonts on CJK-fontless hosts** — the same `cjk-render-fallback` feature loads Droid Sans Fallback into the page renderer's font database so composite fonts that reference a glyph collection but embed no outlines still paint real glyphs instead of blank on machines with no system CJK font installed.
- **§11 transparency compositing surface and a pluggable `IccBackend` trait (#674)** — adds an ISO 32000-1 §11 transparency surface to the rendering pipeline and an `IccBackend` colour-management abstraction with an optional `lcms2`-backed implementation, alongside the default `qcms` path.

### Fixed

- **Cross-document font cache now keys Type0/Identity-H fonts by `/ToUnicode` content (#733, extends #595, #597, #598)** — the cross-document cache hardening in #595/#597/#598 folds the `/ToUnicode` *reference* (object id/gen) into the font identity hash and keeps *canonical* subset fonts (`AAAAAA+`) out of the shared cache. This extends that coverage to two cases the reference-based key doesn't reach: a non-canonical subset tag such as `/CIDFont+F1` (emitted by some generators) stays eligible for cross-document sharing, and PDFs produced from a common template reuse the same `/ToUnicode` object number — so two genuinely different fonts that merely share a `/BaseFont` name produced an identical key. Processed in one long-lived process, a later document was then served an earlier font's parsed `FontInfo` and its glyphs decoded through the wrong `/ToUnicode` — a constant-offset cipher (`SUMMARY` → `6800$5<`) or control/PUA characters — though each document extracted correctly in isolation. The identity hash now folds the `/ToUnicode` stream *bytes*, the embedded `/FontFile{,2,3}` bytes, the descendant `/Subtype`, and a stream-form descendant `/CIDToGIDMap`, so same-named-but-different fonts get distinct keys regardless of subset-tag form or object reuse, while genuinely identical fonts still deduplicate across documents (the cache's purpose is preserved). Same bug class as the `/Widths` poisoning fixed in #598.
- **Watermark annotations rendered as nothing in compliant viewers (#713)** — a watermark's `/AP` appearance was serialized as a stream nested *directly* inside the annotation dictionary (`/AP <</N <<…>> stream … endstream>>`). A PDF stream must be an indirect object (ISO 32000-1:2008 §7.3.8); the inline form is invalid, so spec-compliant readers (e.g. MuPDF/PyMuPDF) rejected the annotation with "invalid key in dict" and the watermark never appeared — even though the bytes were present in the file. A shared `hoist_appearance_streams` helper now lifts nested `/N`, `/D`, and `/R` appearance streams (including named-state sub-dictionaries) into freshly allocated indirect objects and replaces the slot with a reference, applied on both the `DocumentBuilder` writer and the existing-page `DocumentEditor::save_page` paths. Verified end-to-end with MuPDF: the watermark now parses and renders on both paths.
- **Fixed Python type stubs leaking the pyo3 `Py<Self>` receiver as a positional parameter (#728)** — methods implemented in Rust with a by-value receiver (`fn page(slf_handle: Py<Self>, …)` — the idiom pyo3 uses to hand a method an owned handle to its own instance) were emitted by the rylai stub generator with that receiver re-exposed *alongside* the injected `self`.
- **Bookmark titles encoded in UTF-16BE/LE decoded incorrectly (#729)** — PDF outline `/Title` strings may be UTF-16BE/LE with a leading BOM or PDFDocEncoding; decoding now routes through `optional_content::decode_pdf_text_string` so non-Latin bookmark labels read correctly.
- **A damaged ICC profile no longer aborts the OutputIntents scan (#712, #731)** — a single broken entry in `/OutputIntents` previously stopped the whole colour-profile scan; the scan now skips the damaged profile, logs it, and continues so the remaining intents are still read.
- **Spurious space inside prime-notation numbers (math/astronomy)** — a prime's narrow metric advance (`w₀`, ISO 32000-1 §9.4.4) is small relative to its inked form, so the geometric word-break heuristic injected a space before a following decimal or period: `0′′.28` → `0′′. 28`, `Y′.` → `Y ′ .`. Arc-second values and prime-suffixed tokens (`0′′.28`, `1′′.47`, `δnn′.`) now stay intact, while genuine feet-and-inches like `5′ 6″` are preserved. Surfaced by the py-pdf/benchmarks text-extraction corpus.
- **Signed unit exponents wrongly rewritten to Unicode subscripts** — the super/subscript pass synthesized Unicode sub/superscript glyphs from glyph geometry, overriding the authoritative ToUnicode decode (§9.10) and firing inconsistently on identical occurrences; a scientific unit exponent such as `s−1` could become `s₋₁`. A run that opens with a minus/hyphen sign and contains a digit is now left as ASCII, matching the plaintext convention every reference extractor follows.
- **Markdown table header cells no longer force-bolded** — emitted table headers (`| **CRN** | **Type** |`) dropped the `**` wrappers so header text matches the source weight (`| CRN | Type |`).
- **Spurious spaces between CJK/Hangul text and brackets** — a stray space a producer inserted between an ideograph/Hangul syllable and an adjacent bracket (`(Xa, Za) 的` → `(Xa, Za)的`, `消灯 (0%)` → `消灯(0%)`, `관찰되었다 (Fig. 3)` → `관찰되었다(Fig. 3)`) is dropped; full-width CJK brackets are left alone.
- **Line-end hyphen joins kept space-free** — a word split across a line break by a hyphen no longer gains a stray space at the join.

### Changed

- **Dependencies / CI** — `taiki-e/install-action` 2.81.8 → 2.81.9 (#717); CI hardening for single-OS flake isolation and network-setup retries (macOS Homebrew, crates.io publish-check). The page renderer is now exercised by a dedicated CI tier (`rendering,test-support,cjk-render-fallback`), which previously compiled to zero tests under the default feature set.

### Thanks

- **RayVR (Ray V. Roberts)** — contributed bundled-fallback substitution of Adobe predefined CIDFonts and the §11 transparency compositing surface with the optional `lcms2` ICC backend (#730, #674).
- **@regularkevvv (Kevin Castro)** — reported and fixed the cross-document font-cache `/ToUnicode` key collision that could serve one document's font to another in a long-lived process (#733).
- **Norbert Preining** — fixed invalid inline annotation `/AP` appearance streams, the leaked pyo3 `Py<Self>` receiver parameter in the generated `.pyi`, and UTF-16BE/LE bookmark-title decoding (#713, #728, #729).
- **Mike Beschastnov** — hardened the OutputIntents scan to skip a damaged ICC profile instead of aborting (#712, #731).

## [0.3.63] - 2026-06-09

> CJK extraction-quality fixes — vertical-CJK (tategaki) reading order no longer mis-fires on horizontal Japanese text, CJK glyphs no longer surface as Kangxi-radical codepoints, and Korean number spacing is preserved — plus recovery of dropped inter-word spaces on tightly-typeset PDFs, and routine dependency updates.

### Fixed

- **Dropped inter-word spaces on tightly-typeset PDFs (#724, #725)** — text drawn one glyph per `Tj` with incremental `Td` offsets and **no space glyph** (inter-word gaps are just slightly larger `Td` moves, ~0.3–0.8 × the glyph advance — common in résumé generators) was concatenated: `"JOHN DOE"` → `"JOHNDOE"`, `"Master of Science"` → `"MasterofScience"`. The characters were correct; only the word boundaries were lost, which breaks search/indexing (`"science"` can't be matched inside `"masterofscience"`). PyMuPDF and poppler `pdftotext` both infer these spaces, so oxide was the outlier against its own calibration reference. Two root causes, both fixed: (1) `FontInfo::get_space_glyph_width` returned a CID (Type0) font's `/DW` *default* width (often ≥ 0.5 em) as the "space advance" when code `0x20` has no explicit `/W` entry — the norm for Identity-H subsets, where the space glyph is rarely at `0x20` — inflating the geometric word-gap threshold above real word gaps; it now falls back to the 0.25 em typographic default unless `0x20` carries an explicit `/W` width (preserving the #656 Arabic-subset fallback). (2) the intra-word kerning guard in `should_insert_space` suppressed lowercase→lowercase boundaries up to 2.4 × the geometric threshold (≈ 0.33 em for Helvetica) — far wider than any real inter-letter kerning — swallowing genuine tight word gaps; the ceiling is lowered to 1.5 × (≈ 0.2 em), which still clears worst-case ~0.19 em intra-word kerning while admitting 0.2-em-and-wider word gaps, the same ~0.18–0.2 em word-break point PyMuPDF / poppler use.
- **Vertical-CJK reading order mis-fired on horizontal Japanese text** — the v0.3.62 tategaki assembler counted vertical-vs-horizontal glyph adjacencies over all pairs, which false-positived on grid-aligned *horizontal* CJK (genkō-yōshi regulatory/academic layouts align glyphs in both rows and columns), scrambling the reading order and collapsing line breaks. Detection now requires single-glyph CJK spans to dominate the page — genuine tategaki positions each glyph on its own origin, while horizontal CJK is emitted as multi-character runs — and discriminates by each glyph's nearest-neighbour direction with a clear vertical majority. Ambiguous or horizontal pages fall back to the normal horizontal assembler (the pre-vertical-CJK behaviour), so a missed detection can never regress against that baseline.
- **CJK glyphs surfaced as Kangxi/CJK *radical* codepoints** — a glyph shared between a radical and its unified ideograph could reverse-resolve to the radical form (e.g. 欠→⽋, 立→⽴, 言→⾔, 金→⾦). The CID decode path now NFKC-normalizes the CJK Radicals Supplement (U+2E80–2EFF) and Kangxi Radicals (U+2F00–2FDF) blocks — which never appear in running text — to their unified ideograph; ordinary text and fullwidth forms are untouched.
- **Korean number spacing was wrongly stripped** — the CJK number-boundary cleanup that correctly removes stray spaces between Chinese/Japanese ideographs and embedded digits (`公元前 1000 年` → `公元前1000年`) over-fired on Korean. Korean is written with inter-word spaces, so a space between a Hangul syllable and a number is a real word boundary (`14 예` = "14 cases"); Hangul is now excluded from the cleanup.

### Changed

- **Dependencies** — `p12-keystore` 0.2.1 → 0.3.0 (`from_pkcs12` adapted to its new `Pkcs12ImportPolicy` API), `uuid` 1.23.2 → 1.23.3, `chrono` 0.4.44 → 0.4.45; CI actions: `actions/checkout` → 6.0.3, `astral-sh/setup-uv` → 8.2.0, `ruby/setup-ruby` → 1.312.0, `codecov/codecov-action` → 7.0.0, `taiki-e/install-action` → 2.81.8.

### Thanks

- **@regularkevvv (Kevin Castro)** — reported the tightly-typeset inter-word spacing bug and contributed the fix (#724, #725).

## [0.3.62] - 2026-06-09

> Best-in-class text, Markdown and HTML extraction: right-to-left (Arabic/Hebrew) and vertical-CJK (tategaki) reading order across every format, untagged multi-column reading order, table / list / heading / hyperlink structure fidelity, paragraph reflow and fenced code blocks, correct display of flattened form fields (incl. CJK/emoji), hyperlink-URI XSS hardening, and an OCR-augmented `auto` extraction mode that is a strict superset of native output on text, Markdown and HTML.

### Added

- **`auto` extraction mode is now a true superset of native on every format — text, Markdown, and HTML (#661)** — `extract_text_auto` / `AutoExtractor::extract_text` / `extract_markdown` / `extract_html` keep the native text layer verbatim and **add** text recovered from image regions (a chart with rasterized data labels, a figure caption baked into a bitmap), never replacing good native text with a worse full-page OCR pass. The recovered text is positioned at the figure's reading-order slot, not appended after the page: it is wrapped in a synthetic span anchored to the image's page-space bounding box, borrowing the marked-content id (MCID) of the native line immediately above the figure so a tagged page (assembled in marked-content order, §14.7.4.3) drops it into the right place; an untagged page positions it geometrically by its y-centre. Recovered lines already present natively are de-duplicated. New reusable building blocks back this: `PdfDocument::extract_text_with_extra_spans`, `to_markdown_with_extra_spans`, and `to_html_with_extra_spans` (the converters were refactored to share an `*_inner` core). On the `figure-image-text` golden case this lifts `auto` from worse-than-native to best in class (text 0.508 → 0.074, Markdown 0.376 → 0.167, HTML 0.444 → 0.264 CER); across the golden corpus `auto` is never worse than native on any document.
- **Hyperlinks in Markdown and HTML output (#670)** — `/Link` annotation URIs are now emitted as `[anchor](uri)` / `<a href>` instead of dropping the destination and keeping only the anchor text. URIs are tagged onto the covered spans in the converter pipeline and survive reading-order reassembly.

### Changed

- **Untagged multi-column reading order — short pages (#658)** — the multi-column detector gained a clean-gutter test (`has_clean_column_gutter`): a vertical channel that no text span crosses, with multi-line content of overlapping vertical extent on both sides, is the unambiguous geometric signature of side-by-side columns even on a short article the span-count histogram cannot classify. Such pages now route through the existing XY-Cut column ordering (recovered from layout because untagged pages carry no logical-structure reading-order hint, §14.8) instead of reading row-by-row across the gutter. `twocol-untagged` text CER 0.442 → 0.007, with zero change to single-column or already-detected layouts.

### Fixed

- **Right-to-left (Arabic / Hebrew) reading order across text, Markdown, and HTML (#656, #657, #669, #667)** — RTL runs are now reassembled in logical order on every surface: the tagged-extraction path, the plain-text assembler, and the Markdown/HTML converter pipeline (which previously emitted spans in visual order). Display headings and prose drawn right-to-left reconstruct as a single heading/paragraph rather than fragmenting; producer-inserted interior spaces inside cursive Arabic runs are stripped (§14.8.2.3.3 — a show string "shall not contain interior SPACEs"); neutral punctuation (the Hebrew comma case, #669) attaches to the correct word; and the word-gap heuristic no longer injects spurious spaces inside complex-script (Hangul/Indic) clusters (#667).
- **Vertical CJK writing mode (tategaki) across all formats (#659)** — pages whose majority of spans are vertical (WMode 1, `-V` encodings) are read top-to-bottom, right-to-left in `extract_text` and now equally in `to_markdown` / `to_html` (the converter pipeline mirrors the plain-text column-major path instead of shredding columns). Vertical CJK prose is no longer mis-detected as a spatial table.
- **Spurious spaces between CJK glyphs and embedded numbers (#665)** — a literal space glyph some producers emit at a CJK↔number script transition ("公元前 1000 年") is dropped at end of assembly, so the number attaches directly to the surrounding ideographs ("公元前1000年") as the script requires.
- **Tagged two-column assembler — duplication and block reorder (#660)** — wrapped lines no longer split into one paragraph per visual line; a column line-wrap reflows into one paragraph, hyphenated words split across lines are rejoined, and a leading number is treated as a sentence continuation rather than a list marker.
- **Table, list, and heading structure in Markdown / HTML (#668, #664, #671, #672)** — tagged table rows linearize with a single newline between cells (one row per line) instead of a newline per cell (#668); Markdown lists emit tight (no blank line between items) and with correct block boundaries for the structure score (#664); HTML list items render as `<ul>/<ol>/<li>` instead of `<p>` (#671); and HTML headings keep their level (no H1→H2 shift) without wrapping the heading text in a stray inline element (#672). Bulleted lists and monospace code are no longer mis-detected as spatial tables; monospace line runs render as fenced Markdown code blocks.
- **Flattened form fields now display their filled values, including CJK and emoji (#647, #675)** — flattening a filled form regenerates each field's appearance from `/DA` + `/DR` so the value is actually painted (Latin), and an opt-in `cjk-form-fonts` feature embeds CJK + emoji fonts so non-Latin values (やまだたろう🍺) render too, instead of appearing blank. Thanks **@mitslabo**.
- **`extract_structured` column routing now activates for reference-edition layouts (#673)** — `column_index` was always `null` on every region for documents such as two-column Bibles, so the body of both columns coalesced into a single interleaved text string. The gutter detector was center-of-mass based with a 12 %-of-page-width gate, which collapses exactly where column routing matters most — short ragged verse lines, word-level spans, and a narrow gutter leave no wide centre-gap. It now detects the gutter by edge-based empty-corridor analysis (the valley in the horizontal projection of span extents that no span crosses) with an absolute minimum-width gate, so narrow real gutters are found and inter-word gaps are still rejected. Columns now receive `column_index` `0` / `1`, and body spans split into per-column regions instead of merging. Thanks **@lggcs**.

### Security

- **Hyperlink-URI allowlist in Markdown / HTML output** — the hyperlink emission added for #670 now passes destination URIs through a shared `is_safe_link_uri` scheme allowlist (http, https, mailto, tel, ftp, …), so a malicious `/Link` action such as `javascript:alert(1)` cannot reach a consumer-facing `<a href>` / `[text](uri)` as an XSS vector.

### Maintenance

- **Pre-commit hooks and pre-existing lint errors fixed (#677)** — Thanks **@norbusan**.
- **Documentation for the page-oriented Python API (#678)** — Thanks **@SeanPedersen**.

## [0.3.61] - 2026-06-07

> Press-accurate CMYK→RGB rendering via document `/OutputIntents` ICC profiles, vertical writing mode (WMode 1 / tategaki) support, RTL (Hebrew/Arabic) and Indic text-extraction fixes, separation-plate image rendering and ActualText extraction, path flattening (`PathContent::to_points`), Node.js quickstart and form-display fixes, macOS OCR detection, faster table-heavy extraction, and cross-OS + cross-language CI verification

### Added

- **Vertical writing mode (WMode 1 / tategaki) support across extraction, rendering, and reading-order pipelines (#645)** — Japanese tategaki, Traditional Chinese vertical packaging, and similar `-V`-suffixed encodings (Identity-V, UniJIS-UTF16-V, UniGB-UTF16-V, UniCNS-UTF16-V, UniKS-UTF16-V) plus CMap streams with `/WMode 1 def` now drive vertical glyph advance along the y-axis instead of being silently rendered as horizontal. The §9.4.4 axis-swap math lives in a single helper (`GraphicsState::advance_text_matrix`) consumed by the extractor, page renderer, separation renderer, and text rasterizer — horizontal text pays one predicted-not-taken branch per advance. Per-CID `/W2` (§9.7.4.3) and `/DW2` arrays are parsed for vertical metrics; ToUnicode `/WMode` is intentionally ignored per §9.10.2 so a stale tooling leftover can't flip the document. Vertical-majority pages (≥50% of spans tagged `wmode == 1`) bypass the configured `ReadingOrderStrategyType` and route through a dedicated right-to-left column-ordering path, since none of the horizontal strategies can produce correct vertical reading order. Thanks @RayVR.
- **`PathContent::to_points(tolerance)` path flattening (#147)** — flattens an extracted vector path into polylines (`Vec<Vec<(f32, f32)>>`, one inner vec per subpath) for consumers that need sampled coordinates rather than drawing operators (chart/ECG/CAD digitisation). `MoveTo`/`LineTo` pass through unchanged; cubic Béziers are adaptively subdivided to stay within `tolerance` of the true curve. Subpath handling follows ISO 32000-1:2008 §8.5.2 (Table 59). Thanks @mbeschastn0v, and @joelparkerhenderson for the use case.
- **Separation-plate image rendering (#631)** — raster Image XObjects are now routed to the matching ink plates in the separation renderer (previously only Form XObjects were handled, so photo content, gradients, and sample-based artwork were absent from per-ink output). Per-pixel routing dispatches by image colour space (ISO 32000-1:2008 §8.9). Thanks @RayVR.
- **`/ActualText` extraction for structure-tree spans (#646)** — `/ActualText` on a `StructElem` (the form InDesign emits for drop caps, ligature spans, and stylized text in tagged PDFs, §14.9.4) is now applied correctly in `extract_text` / `to_markdown` / `to_html` — emitting the replacement text once, at the right position, instead of duplicating it with the raw descendant glyphs. Marked-content-scope `/ActualText` already worked. Thanks @RayVR.
- **Article-thread (`/Threads`) parsing (#458)** — a new parser reads a document's article threads (ISO 32000-1:2008 §12.4.3) into per-page bead rectangles, with an accompanying reading-order strategy, shipped as tested public building blocks. The default reading order is unchanged; auto-wiring threads into it is tracked for a future release.
- **Cross-language test-parity suite** — one shared functional spec (open, extract, convert, search, structured extraction, create, encrypt, version) is now implemented idiomatically in all nine bindings (Rust, Python, Node, Go, Java, Ruby, PHP, C#, WASM), so every binding is verified to expose the same core behavior.
- **Press-accurate CMYK→RGB via document `/OutputIntents` ICC profile (#652)** — the composite render path now consumes the document's `/OutputIntents` CMYK `DestOutputProfile` and routes `/DeviceCMYK` paint, `/Separation` / `/DeviceN` colourants resolving to a `/DeviceCMYK` alternate, and `/ICCBased N=4` spaces lacking a usable embedded profile through `qcms` (ISO 32000-1:2008 §14.11.5, §10). The conversion is built as `qcms::Transform::new_to(src = OutputIntent, dst = sRGB)`, so it uses the OutputIntent profile's AToB ("device-to-PCS") direction into the CIE PCS and then the sRGB profile's PCS-to-device direction out — composite direction CMYK → CIE PCS → sRGB. Closes the press-vs-screen colour divergence on heavy-yellow / saturated-mid-tone branding artwork that previously rendered through the §10.3.5 additive-clamp fallback. When no `/OutputIntents` is declared, §10.3.5 is preserved byte-for-byte. Thanks @RayVR.
- **Page-level `/DefaultGray` / `/DefaultRGB` / `/DefaultCMYK` overrides (§8.6.5.6)** — when a page or Form XObject's `/Resources /ColorSpace` declares these defaults, the canonical `g` / `rg` / `k` / `K` operators (and their stroking siblings) are routed through the override colour space before any document-level `/OutputIntents` lookup. A `/DefaultCMYK [/ICCBased <N=4 stream>]` override drives the conversion through its embedded profile; the override takes precedence over the document `/OutputIntents` for bare device-family paint. Form XObject overrides take precedence inside the form's scope (§7.8.3).
- **Rendering-intent operator (`/RI`) honoured in the render path (§10.7.3)** — the `/RI` operator was being parsed but its value never reached the colour conversion. The graphics-state intent (`/AbsoluteColorimetric` / `/RelativeColorimetric` / `/Saturation` / `/Perceptual`, defaulting to `/RelativeColorimetric`) now flows into every qcms `Transform::new_srgb_target` build. Two `/RI` settings on the same page now compile two distinct transforms instead of silently sharing one.
- **ICC v2 and ICC v4 `DestOutputProfile` profiles both supported** through qcms 0.3.0's unconditional header-version check. A v4 LUT8-tag-form profile compiles through the same code path as the v2 equivalent and produces byte-identical RGB.
- **Per-page compiled-transform cache** (`IccTransformCache`, lives on `PageRenderer`) keyed on `(profile.content_hash, intent)`. Amortises the 17⁴ CLUT precomputation `qcms::Transform::new_to` runs for CMYK input across paint operators that share a profile and intent: a page emitting 1 000 identical CMYK paints builds one transform, not one thousand. The cache is dropped per page so memory stays bounded across renders.

### Changed

- **Faster extraction on table-heavy pages** — an output-preserving optimization to the table detector cuts ~30% off extraction time for large, dense documents (e.g. regulatory volumes) with byte-identical results.
- **Cross-OS + FIPS example verification in CI** — the core example scenarios for every language binding now run **and assert their output** on Linux, macOS, and Windows (previously Linux-only — the gap that let #648 reach users), including a FIPS-safe run. This is the guard that prevents another platform-specific quickstart regression.
- **Renderer resolution pipeline refactor (#649)** — the copy-pasted paint-resolution arms in `page_renderer` and `separation_renderer` are unified into a single layered `rendering/resolution` module (colour resolution, overprint, blend-mode, clip, per-plate routing), removing quiet divergence between the two renderers. This also fixes PostScript Type 4 calculator tint transforms for `/Separation` and `/DeviceN` spot colours over `DeviceCMYK`/`ICCBased` alternates, which previously fell through to a flat fallback. Thanks @RayVR.
- **CI reliability hardening (#544)** — SHA-pinned the remaining floating GitHub Action and added network retries to reduce transient CI failures.
- **Dependency & CI-action updates** — `imageproc` 0.27, `subsetter` 0.2.6, `log` 0.4.32, and the `actions/checkout`, `taiki-e/install-action`, and `astral-sh/setup-uv` actions were bumped (dependabot, #639/#637/#636/#643/#641/#640).
- **`FontInfo` gains three new `pub` fields (`wmode: u8`, `cid_vertical_metrics: Option<HashMap<u16, VerticalMetrics>>`, `cid_default_vertical_metrics: VerticalMetrics`) (#645)** — source-breaking for downstream code that constructs `FontInfo` with struct-literal syntax; add the three new fields to fix. Horizontal-only fonts pay no allocation cost (`cid_vertical_metrics: None`, `cid_default_vertical_metrics` is `Copy`). `FontInfo` continues to NOT be `#[non_exhaustive]`, consistent with the 0.3.60 `ascent`/`descent` addition. The natural construction values for the new fields are `wmode: 0`, `cid_vertical_metrics: None`, `cid_default_vertical_metrics: VerticalMetrics::SPEC_DEFAULT`.
- **`ReadingOrderConfig::strategy` is now overridden on vertical-majority pages (#645)** — the configured horizontal strategy (Simple, Geometric, XYCut, StructureTreeFirst) is bypassed when a page has ≥50% vertical-writing spans, and the page is ordered through the tategaki path instead. Per-span `wmode` is preserved on every output span so consumers can still distinguish the two modes. See `ReadingOrderConfig::strategy` rustdoc for the rule.
- **`ResolvedColor` gains an `IccCmyk { rgba, cmyk }` dual-payload variant (#652)** — `/ICCBased N=4` paint with a parseable embedded profile (and `/DefaultCMYK [/ICCBased N=4]` overrides) emits both the pre-converted RGBA (consumed by the composite backend) and the original CMYK quadruple (consumed by the per-plate separation router). Source-breaking for downstream code that exhaustively matches on `ResolvedColor`; add the new arm to fix. The type is not `#[non_exhaustive]`.
- **`/ICCBased N=4` with an embedded profile now wins over document `/OutputIntents`** (§8.6.5.5). Pre-this-change, an embedded `/ICCBased N=4` colour space with a parseable qcms profile emitted `ResolvedColor::Cmyk` and was projected through the document `/OutputIntents` ICC profile by the composite pipeline — inverting the spec's "embedded ICC trumps OutputIntent". The four components are now routed through the embedded profile directly and the OutputIntent is consulted only when the embedded profile fails to parse or qcms refuses to build a CMM.

### Fixed

- **Node.js quickstart (#648)** — the documented Quick Start used CommonJS `require` (the package is ESM-only) and `new PdfDocument(path)` (not a public constructor), so the first example threw. Samples now use `import` + `PdfDocument.open(path)`, and the constructor gives an actionable error if handed a path. Thanks @abeq for the report and @lihouwenbin for the docs fix (#651).
- **Form fields filled but not displayed (#647)** — for PDFs with an inline AcroForm, a filled field's value was written but the `/NeedAppearances` flag was dropped on full-rewrite save, so viewers showed the field blank (ISO 32000-1:2008 §12.7.3.3). The flag now survives, and viewers render the filled value. Thanks @mitslabo.
- **macOS OCR engine detection (#632)** — `onnxruntime` auto-discovery missed the versioned `libonnxruntime.<version>.dylib` macOS actually ships, so OCR was silently skipped; detection is now version-tolerant across Linux/macOS/Windows. Thanks @paliwalvimal.
- **Deterministic table detection** — several table-detection steps could order results by per-process hash iteration, yielding run-to-run differences on table-heavy pages; these are now deterministic.
- **Decimal points in `CMSY`/Symbol math fonts** — numbers whose decimal point is drawn from a math font's `logicalnot` glyph (e.g. `1¬00`, and the spaced `1¬ 00`) now extract as `1.00`.
- **Consistent empty output for unreadable encrypted PDFs** — all text surfaces (`extract_text`, markdown, HTML, plain text) now uniformly return empty for an encrypted PDF that can't be decrypted, instead of one surface diverging (ISO 32000-1:2008 §7.6).
- **RTL (Hebrew/Arabic) word order in tagged PDFs (#656, #657)** — `extract_text` on a tagged PDF assembles text from the structure tree and never reached the untagged `reverse_rtl_visual_order_runs` pass, so a pure-RTL run's word-spans were emitted in visual (left-to-right) order — the whole line reversed. A new geometric pass (`order_mcid_spans` → `row_aware_span_cmp_rtl`) now emits each pure-RTL row right-to-left (rightmost word first), reconstructing logical reading order from page geometry independent of how the producer stored the run (ISO 32000-1:2008 §14.8, UAX #9 §3.3.4). Hebrew text-extraction error rate on the multilingual benchmark drops from worst-tier to parity with poppler/pdfium. Two companion fixes improve Arabic: a **grapheme-cluster reversal** keeps combining marks (kasra/shadda) attached to their base letter instead of floating off, and a **space-gap threshold fallback** (0.25 em) when a CID subset font omits a space glyph stops the geometric word-gap threshold from collapsing to zero and shattering cursive words into single letters (§9.3.3 — `Tw` does not apply to composite-font Arabic). Remaining Arabic intra-word phantom gaps (glyph ink-width vs advance-width) and the markdown/HTML converter paths are tracked in #656/#657. Mixed RTL+Latin runs are left untouched pending full bidi.
- **Node.js binding missing barrel exports (#653)** — the package's ESM entry re-exports `ContentType`, `ImageFormat`, `ThumbnailManager`/`ThumbnailSize`, and the `OCRDetectionMode`/`OCRLanguage` aliases through `managers/index.js`, but that barrel never re-exported the hybrid-ml and thumbnail modules (the CJS `require` path tolerated the gap silently). Strict ESM consumers — including the new cross-language core-parity test — failed at import with "does not provide an export named 'ContentType'". The managers barrel now re-exports all of them.
- **Java binding native-library load on macOS/Windows (#653)** — `NativeLoader` loaded the explicit `fyi.oxide.pdf.lib.path` override unconditionally, but the Maven build defaults that property to a Linux `.so` path. On macOS (`.dylib`) and Windows (`.dll`) the override file is absent, so `System.load` hard-failed with `UnsatisfiedLinkError` even though the correct platform native is bundled in the JAR. The loader now checks the override exists and otherwise falls through to the bundled resource. Surfaced by v0.3.61's new cross-OS Java JNI test runs.
- **Number corruption in plain-text table cells** — per-glyph table cells (`Td <hex> Tj`, e.g. `0.99`, `Q1`) were merged into one span without keeping the `char_widths` array in sync, so the width-based column-spanning-decimal and letter→digit splitters misfired and **dropped the decimal point** (`0.99` → `0 99`) or inserted a spurious space (`Q1` → `Q 1`). `char_widths` is now re-synced on merge (benchmark table CER 0.117→0.067, 0.091→0.061).
- **Spurious word spaces in Indic scripts (Tamil/Bengali/Devanagari)** — Brahmic text extracted the right codepoints but inserted a space after nearly every dependent vowel sign (matra), because a matra carries its own advance and the geometric gap test read matra→consonant as a word break. Tamil/Bengali/Telugu/Kannada/Malayalam are now recognised by the complex-script word-boundary path, the matra→base-consonant boundary is suppressed, and `should_insert_space` gained a combining-mark guard (benchmark text CER: Tamil 0.095→0.035, Bengali 0.175→0.032, Devanagari 0.066→0.016; real word breaks carry an explicit space glyph, §9.3.3).

### Known limitations

These are limitations of the upstream `qcms` 0.3.0 colour engine (items 1–2) and one test-coverage gap (item 3), tracked in #655. The test suite documents each with a `HONEST_GAP_*` marker wired as an upgrade gate, so a future engineer (or a qcms upgrade) flips the gated test RED on landing:

- **qcms 0.3.0 ignores the CMYK rendering intent**. The end-to-end intent chain inside pdf_oxide is correct — `gs.rendering_intent` → `ResolutionContext::rendering_intent` → `Transform::new_srgb_target`'s `intent` parameter → qcms — but qcms 0.3.0 declares the intent as `_intent` for CLUT-based CMYK conversion (`transform.rs:1283-1289`) and dispatches the same CLUT for every PDF intent. A qcms upgrade that honours the parameter, or a CMM swap, will surface intent-sensitive behaviour without further code changes; the test `qa_round3_qcms_030_treats_cmyk_intent_as_informational` is the upgrade gate.
- **qcms 0.3.0 has no Black-Point Compensation** (`lib.rs:29-36` — upstream documents the choice as intentional). `qa_round4_bpc_paper_white_preservation_under_relative_colorimetric` is `#[ignore]`-marked with `HONEST_GAP_QCMS_030_NO_BPC`.
- **No real-corpus branding-logo regression fixture** (`HONEST_GAP_NO_REAL_BRANDING_FIXTURE`). The synthetic green-mark probe (`qa_round4_branding_green_mark_routes_through_output_intent`) pins the press-target direction-of-shift through saturation collapse; a vendor-issued press profile plus a CIEDE2000 ΔE assertion against a commercial-viewer baseline would tighten the bound.

## [0.3.60] - 2026-06-03

> Converter performance sweep (no double per-page extraction, cached structure-tree traversal) + Arabic/Persian CIDFont extraction, ZapfDingbats coverage, graceful encrypted-PDF text extraction, and an `extract_tables` opt-out for speed-first text extraction

### Added

- **`PathContent::to_points(tolerance)`** — flattens an extracted vector path into polylines (`Vec<Vec<(f32, f32)>>`, one inner vec per subpath) for consumers that need sampled coordinates rather than drawing operators (chart/ECG/CAD digitisation). `MoveTo`/`LineTo` pass through unchanged; cubic Béziers (`CurveTo`) are adaptively subdivided so the polyline stays within `tolerance` of the true curve. Subpath handling follows ISO 32000-1:2008 §8.5.2 (Table 59): `re` is a complete closed 5-point subpath, `h` closes and terminates the subpath (a following segment starts a new one), and a lone or overridden `m` leaves no vestige. `tolerance` is in the path's coordinate units (PDF points for paths from `extract_paths`); non-positive/non-finite values are floored so subdivision always terminates. Purely additive. (#147) Thanks @joelparkerhenderson for the use case.
- **`TextChar::ascent` and `TextChar::descent`** — glyph ascent and descent in device space (pre-multiplied by effective font size, matching the units of `advance_width` and `rendered_advance`). Sourced from the font's `FontDescriptor` (`/Ascent` / `/Descent`), with fallbacks to built-in metrics for the 14 standard PDF fonts and then Poppler-compatible defaults (0.95em / −0.35em). For Type0/CID fonts the values are now read from the CIDFont descendant's descriptor (§9.7.4) rather than silently falling back to 0.95em / −0.35em. Use `origin_y + ascent` / `origin_y + descent` directly to get glyph bounding-box edges. Thanks @haberman.

- **Arabic/Persian CIDFont text extraction (Adobe-Arabic-1 / Adobe-Persian-1)** — Type0 CIDFonts that declare `/CIDSystemInfo /Ordering (Arabic)` or `(Persian)` and ship without an embedded `/ToUnicode` (Nazanin, Yagut, Mitra, Lotus and similar) now decode through the existing Arabic-block CID→Unicode mapping instead of falling through to Latin-Extended-B garbage. Both predefined-CMap dispatch sites (`character_mapper.rs`, `font_dict.rs`) gained `"Arabic"`/`"Persian"` ordering arms (ISO 32000-1:2008 §9.7.3 / §9.7.5 / §9.10.3 step-3 identity fallback).
- **ZapfDingbats circled-digit and arrow glyphs (①–➓, ➔ ➾, → ↔ ↕)** — the standard-14 ZapfDingbats built-in encoding now maps the circled-digit ranges (`①–⑩`, `❶–❿`, `➀–➉`, `➊–➓`) and the arrow ranges (ISO 32000-1:2008 Annex D.6, octal codes 254–376) that were previously dropped, recovering this content from ZapfDingbats showcase documents.
- **Symbol-font math operators ≤ ≥ ∞** — the Adobe Symbol built-in encoding now maps `lessequal`/`greaterequal`/`infinity` (Annex D.5, octal 243/263/245), previously unmapped.
- **CLI `text --format structured` and MCP `extract` `format: "structured"`** (#626) — both surfaces now expose the library's `extract_structured` API, emitting `StructuredPage` JSON: typed regions (`kind` = RegionRole — body, heading, marginal label, header/footer, page number, artifact) with per-region `column_index`, so two-column PDFs (Bibles, dictionaries, papers with side notes) come out as separate column blocks instead of line-interleaved. Previously this was reachable only from the Rust library and Python binding. Thanks @lggcs.
- **`extract_tables` keyword on the Python `extract_text`** — `doc.extract_text(page, extract_tables=False)` skips the table-detection sweep for speed-first raw-text extraction (the dense-academic-page hot spot). Default `True` reproduces previous behaviour byte-for-byte.

### Changed

- **`TextChar` and `FontInfo` gain two new `pub` fields (`ascent: f32`, `descent: f32`)** — source-breaking for downstream code that constructs these structs with struct-literal syntax; add the two new fields to fix. Both structs are not `#[non_exhaustive]`.
- **Encrypted PDFs that cannot be decrypted with the empty password now extract empty text instead of erroring** — `extract_text`/`extract_spans`/`to_markdown`/`to_html` and their whole-document variants warn and return empty output, matching `pdftotext`/PyMuPDF (ISO 32000-1:2008 §7.6). `page_count` still returns `Err(EncryptedPdf)` so callers that query document structure are not silently handed zero pages; image extraction still fails closed.

### Fixed

- **Decimal points in Computer-Modern math subsets no longer decode as `¬`** — when a CM/Symbol subset draws its decimal from the `logicalnot` slot, a `¬` directly between two digits (e.g. `1¬00`) is recovered as `.` (`1.00`); spaced logic/set `¬` is left untouched.
- **Oversized drop-cap / table-title initials re-attach to their word** — a lone uppercase initial set in a larger font (so it became its own span) is merged with the body run to its right before reading-order sorting, fixing `TABLE` → `T … ABLE` stranding on regulatory tables. Gated to genuine initials (oversized vs the page's median body text, touching its continuation, on the same baseline) so inline math (`A_st`), word-spaced capitals (`A Perspective`), and tall initials reaching the line above are left alone.
- **Rotated text runs are read as their own blocks instead of scrambling the page** — a run drawn with a rotated text matrix (`atan2(b,a)` of `T_m × CTM`, ISO 32000-1 §9.4.4) — the vertical `arXiv:…` margin stamp, rotated plot axis labels, rotated table column headers — was interleaved into the horizontal row-band / XY-cut sort, whose axis-aligned assumptions it violates. Such runs now carry a `rotation_degrees` and are stably lifted out of the horizontal flow (which keeps its exact prior order — pages with no rotated text are byte-identical) and re-emitted as their own blocks ordered in an upright frame. Recovers e.g. the rotated `Array`/`Boolean`/… headers of a PDF-syntax matrix and stops a chart's axis labels from fusing into its data (`0CardSort` → `0` + `CardSort`).
- **Borderless numeric results tables keep one value per column** — a dense ML/benchmark grid laid out on a tight, regular numeric pitch (no ruling lines) had adjacent columns fused by greedy clustering (`0.69 0.76` sharing one cell). When the spans are predominantly numeric and a finer text-edge column set recurs across ≥3 rows on a regular pitch — and still forms a valid grid — each value now lands in its own column. The validity probe guarantees the refinement never demotes an otherwise-valid table to prose.
- **`to_markdown` / `to_html` now honour `exclude_regions` and `include_region`** (#609) — these `ConversionOptions` region filters were applied only by the plain-text path (`extract_text` / `to_plain_text`), so markdown and HTML emitted the whole page regardless of the requested exclusions. The filter now runs up front for all three surfaces (shared `apply_region_filters`), before table/heading/reading-order processing, so excluded content is gone everywhere; tables in excluded regions drop too. No-op when neither field is set (default output unchanged). Thanks @alexanderameye.
- **Dense numeric tables are no longer flattened into bold-label + run-on numbers** — the spatial-table quality gate rejected any ≥5-column table whose cells are >70% single-word, to suppress prose accidentally split into one-word columns. A genuine numeric data table (financial/metrics slides, benchmark grids) is legitimately almost all single tokens — every cell is a number — so it was wrongly rejected and emitted as flattened text. The gate now bypasses that rule when a table is numeric-dominated (≥50% of cells are data values like `5,012` / `+2%` / `240`); number-heavy prose stays below the threshold and is still rejected. Recovers e.g. the tracemonkey SunSpider benchmark table and arXiv result/count matrices that were previously flattened.
- **A stray superscript ordinal is no longer promoted to a heading** — when a superscript ordinal (`st`/`nd`/`rd`/`th`) is split from its number ("May 5th" → "May 5" + superscript "th"), the lone suffix was emitted as its own `#### th` heading under `detect_headings`, fragmenting the document outline. Heading detection now rejects a bare ordinal suffix.
- **Scanned/image pages are marked instead of rendering silently blank** — a page with no extractable text that classifies as scanned/image now emits a `> [OCR REQUIRED — page N]` block-quote in `to_markdown`/`to_markdown_all`, so a reader of a scanned document sees where content was lost and OCR is needed rather than half the document silently missing. Gated to genuinely scanned/image pages (legitimately-blank pages are untouched) and suppressible via the new `ConversionOptions::annotate_skipped_pages` (default `true`).
- **OCR reading-order sort no longer panics the host process** — the detection-box reading-order comparator (`ocr::engine`) used a non-transitive rule ("compare X when the Y gap is < 10 px, else compare Y"), which Rust's sort detects on image-text pages with a few near-aligned labels and turns into a `comparison function does not correctly implement a total order` panic — aborting the host across every binding (C#/Go/Node/Rust). It is now a genuine total order: group by a fixed 10 px Y band, then X, then Y.
- **Text extraction no longer panics on spans with out-of-range coordinates** — a span whose centre maps to the `i32` limits could overflow the dedup-grid neighbour scan in an overflow-checked build; the cell-index arithmetic now saturates.
- **Line-end hyphen rejoin is more conservative** — a hard `-` wrap only rejoins when both fragments are lowercase-alpha (keeps `COVID-19` / `well-Known`); soft hyphens (U+00AD) still rejoin per §14.8.2.2.3.
- **Bogus `U+FFFF`/`U+FFFE` ToUnicode placeholders fall back instead of being emitted** — some producers stuff the BMP noncharacters into a `/ToUnicode` CMap as a "no glyph" marker (e.g. an Identity-H subset mapping every CID to `<ffff>`). Noncharacters are never valid interchange text, so for Identity-encoded fonts these are now treated as a CMap miss and routed through the CID→GID→embedded-`cmap` / CID-as-Unicode fallback (recovering real text when the embedded font carries a usable `cmap`), consistent with the existing notdefrange-`U+FFFD` handling.
- **Filling a merged field+widget form field no longer blanks the widget** — when an AcroForm text field's dictionary is also its widget annotation (the common single-widget case, ISO 32000-1:2008 §12.7.4.1), `DocumentEditor::set_form_field_value` followed by `save_to_bytes` wrote the value onto a freshly-allocated bare field object (no `/T`, `/Subtype`, `/Rect`, `/AP`) appended to the page `/Annots`, and left the real widget the reader displays with an empty `/V`. Readers (PyMuPDF, Acrobat) then showed an empty field and could not build an appearance stream. The value (and `/AS` for buttons) is now written **in place** on the existing field/widget object, preserving its full dictionary and its `/Fields` / `/Annots` membership, with `/NeedAppearances` set so viewers regenerate; CJK values round-trip (`山田太郎` → `/V <FEFF…>`). Thanks @mitslabo.
- **Subset CFF (Type 1C) fonts resolve glyphs through the PDF `/Encoding` (#629)** — for a simple CFF font the byte→glyph-name mapping is now taken from the font dictionary's `/Encoding` (its `/BaseEncoding` — WinAnsi / MacRoman / StandardEncoding per Annex D — plus `/Differences`) and resolved to a GID through the CFF Charset (parsed over the full `nGlyphs`), per ISO 32000-1:2008 §9.6.6 — instead of the font program's own, frequently sparse, built-in Encoding table. Aggressively-subset CFF fonts (common in prepress/packaging artwork) whose internal Encoding mapped only a handful of bytes previously dropped every other byte to `.notdef`, painting a single fallback glyph; they now render the full subset. Thanks @RayVR.

### Performance

All performance changes preserve output (byte-identical for inputs that previously decoded correctly), except where noted; a small number carry a floating-point/tie-break corpus note in the release notes.

- **Converters no longer extract every page twice** — `to_markdown`/`to_html` extracted a page's spans once for their own use and again inside the table-detection path (`extract_page_tables` → `extract_words` → `page_reading_order`). Postprocessed spans are now memoized per page (invalidated by redaction), removing the second full glyph-decode + postprocess pass.
- **`to_html` structure-tree traversal is now cached (O(pages²) → O(pages))** — `to_html`'s reading-order context used the un-cached per-page `traverse_structure_tree` walk; on a tagged N-page document that is O(N × tree) ≈ O(N²). It now uses the document-level all-pages traversal cache (the pattern `to_markdown` already used, #608).
- **`find_table_elements` is computed once per document** — the converter table path walked the whole structure tree per page (another O(pages²) on tagged docs); a single all-pages walk now buckets `Table` elements by page for O(1) per-page lookup.
- **XY-cut depth bound + clustering memoization** — `partition_indexed` gained a recursion depth cap (bounds the O(n)-deep singleton-peel pathology on header/footer-heavy pages); and `classify_region_kind` is now computed once per node instead of being re-run by each prose detector.
- **Type0/CID `char_to_unicode` is memoized per font** — composite-font glyphs re-ran the full decode cascade (and re-allocated) on every occurrence; a per-font cache makes repeat decodes O(1), also removing the redundant CJK-fallback rescan and TJ/RTL double-decodes.
- **Superscript/subscript band detection is O(n)** — `apply_super_sub_script_substitutions` replaced its per-span Y-window walk (O(n²) on wide rows) with a sliding-window maximum.
- **TJ-distribution analysis is O(1) per query** — `analyze_tj_distribution` maintains running mean/variance accumulators instead of re-scanning the offset history (was O(n²)/page on justified text).
- **Table detection fail-fast gate** — a page with thousands of line/rectangle paths (an engineering drawing/chart, not a ruled table) skips the O(E²) cell-reconstruction sweep.
- **Large contiguous ToUnicode `bfrange`s are stored compressed** — a `<0000><FFFF>`-style range no longer persists ~65 536 individual `String`s in the cached CMap; long contiguous runs are collapsed to range entries resolved by binary search. Document-order overrides (§9.10.3, #619) are preserved — the compression runs over the final mapping state.
- **Global font cache uses a concurrent read lock** — the cross-document font cache moved from `Mutex<LRU>` to `RwLock<FIFO>`, so concurrent readers don't serialize (single-threaded behaviour unchanged; cache is correctness-neutral, #408/#595 isolation preserved).
- **Superscript/subscript neighbour scan is spatially indexed** — `span_is_token_internal`'s same-line scan (O(n) per candidate) now queries a Y-band index, byte-identically.
- **Misc** — span-sort caches its row-band key once per span (`sort_by_row_band`); stroke/fill dedup uses a grid index (exact IoU preserved); the Layer-4 font-set cache guard memoizes each font's identity hash per object (no per-page re-load + re-hash); whole-document converters pre-reserve output buffers and write page wrappers without per-page `format!` temporaries; detector binning/cloning micro-optimised.

## [0.3.59] - 2026-06-01

> Community contributions — Type 4 PostScript calculator functions, optional-content (OCG/OCMD) render + extraction filtering, document-order ToUnicode parsing, per-variant standard-font width tables, subset-font cache isolation, and inline-image NUL-whitespace handling

### Added

- **Type 4 (PostScript calculator) function evaluator** — a complete, standalone evaluator for PDF Type 4 functions (ISO 32000-1:2008 §7.10.5). All Table 42 operators are implemented with spec-faithful semantics: the trigonometric operators (`sin`/`cos`/`atan`) operate in **degrees** with `atan` mapped to `[0, 360)`, `round`/`truncate`/`floor`/`ceiling` tie behaviour, strict int-vs-real typing, and `i64`-overflow handling for `idiv`/`mod`/`mul`/`add`/`sub`/`bitshift`. A dedicated `Error::Type4Runtime` distinguishes stack underflow, typecheck, sqrt-of-negative, and divide-by-zero from invalid input. *Note: this lands as a tested capability not yet wired into the Separation/DeviceN tint-transform colour path — that integration is a tracked follow-up, so rendering behaviour is unchanged for now.* (#603) Thanks @RayVR.
- **Optional-content (OCG / OCMD) filtering for rendering and extraction** — `render_page` and the text extractors now resolve optional-content visibility through a shared `optional_content` resolver, honouring OCMD `/P` policy (`AnyOn`/`AllOn`/`AnyOff`/`AllOff`) and `/VE` visibility expressions (§8.11.2.2), the default configuration `/OCProperties/D` with `/BaseState`/`ON`/`OFF` (§8.11.4), and the hidden-content text-advance rule (§8.11.3). Marked-content (`BDC /OC … EMC`) on both the extraction and rendering paths is filtered consistently, fixing a prior duplication where the renderer mis-decoded UTF-16LE/PDFDocEncoding layer names. PDFs without optional content are byte-for-byte unchanged. By design, `render_page` honours the PDF's own default configuration while `extract_text` filters only caller-supplied layers (§8.11.3 NOTE 4). (#604) Thanks @RayVR.

### Fixed

- **ToUnicode CMaps process `bfchar` and `bfrange` sections in document order (#619)** — a ToUnicode CMap is a single combined mapping space where a later definition overrides an earlier one for the same code (ISO 32000-1:2008 §9.10.3); sections are now applied in the order they appear so the last definition wins, matching Adobe/pdf.js/MuPDF/Poppler. Thanks @haberman.
- **Null byte (`0x00`) is treated as PDF white-space when locating the inline-image `EI` operator (#618)** — `NUL` is one of the six PDF white-space characters (ISO 32000-1:2008 §7.2, Table 1) but was previously omitted, so an `EI` delimited by a null byte in inline-image (`BI`/`ID`/`EI`) binary data could be missed. Thanks @haberman.
- **Bold/italic variants of the standard Times and Helvetica fonts use correct per-variant width tables (#615)** — the Bold and Italic variants of Times and the Bold variant of Helvetica were falling back to the Regular-weight width table, drifting character positions and word-break detection in documents using these common standard-14 fonts without a `/Widths` array (ISO 32000-1:2008 §9.6.2.2). Per-variant widths are now sourced from the Adobe Core 14 AFM metrics. Thanks @haberman.
- **Subset fonts with colliding BaseFont names no longer poison the cross-document font cache (#595)** — two PDFs that reuse the same subset BaseFont name (a six-uppercase-letter `+` tag such as `AAAAAA+TestFont`, ISO 32000-1:2008 §9.6.4) but embed *different* document-specific ToUnicode CMaps could be served the first document's cached `FontInfo`, decoding the second document's text to the wrong characters. Subset fonts — whose glyph subset and ToUnicode are inherently document-specific — are now excluded from the cross-document global font cache (the per-document caches are unaffected), so each document decodes with its own mapping. Thanks @RayVR for the root-cause analysis and the fix.

### Dependencies

- **CI actions**: `taiki-e/install-action` 2.79.12 → 2.81.0 (#580).

## [0.3.58] - 2026-05-31

> Structure-tree reading order with /Suspects handling, structured page extraction, two-column reference/verse routing, math-font punctuation + emoji spacing, mixed bidirectional text, /Rotate 90°/270°, image colour-space resolution, and a dependency refresh

### Added

- **`PdfDocument::extract_structured(page) -> StructuredPage`** — additive typed page surface (#536). Returns the page's text grouped into reading-order `StructuredRegion`s with a `RegionRole` (`BodyBlock`, `StructuralHeading { level }`, `MarginalLabel`, `Header`, `Footer`, `PageNumber`, `Artifact`) and a best-effort `column_index` for two-column bodies. Roles reuse signals already on each span — `/Artifact` marked content (ISO 32000-1:2008 §14.8.2.2), structure-tree heading levels (§14.7.2), and geometry (§14.8.2.3.1) — so a trustworthy tagged PDF yields tree-driven roles for free. New public types `StructuredPage` / `StructuredRegion` / `RegionRole` in `pdf_oxide::structured` (serde-serializable). Available across all bindings with idiomatic names — Python `extract_structured`, JS/WASM `extractStructured`, Go `ExtractStructured`, Ruby `extract_structured`, PHP `extractStructured`, Java `extractStructured`, C# `ExtractStructured`, and the C ABI `pdf_document_extract_structured_to_json` (all returning the serialized `StructuredPage`). Thanks @lggcs.
- **`PdfDocument::prefers_structure_reading_order() -> bool`** — read-only introspection accessor reporting whether text extraction will use the Tagged-PDF *logical structure order* (a depth-first traversal of `/StructTreeRoot`, ISO 32000-1:2008 §14.8.2.3.1 / §14.7.1) rather than geometric page-content order for this document. (#608)
- **`PdfImageHandle::indexed_base() -> Option<ColorSpace>`** — for an Indexed image (`[/Indexed base hival lookup]`, ISO 32000-1:2008 §8.6.6.3) the de-indexed base colour space; `None` for non-Indexed images. (#588)

### Fixed

- **AcroForm fill: non-ASCII (CJK/Japanese) field values no longer mojibake (#616)** — `DocumentEditor::set_form_field_value` wrote field values (and field names `/T`, tooltips `/TU`) as raw UTF-8 bytes, which a conformant reader (Acrobat, Stirling-PDF, Preview, pdf.js) interprets as PDFDocEncoding, so `山田太郎` rendered as `å±±ç"°…`. Values are now encoded as proper PDF text strings per ISO 32000-1:2008 §7.9.2.2 — a PDFDocEncoding-compatible literal for ASCII/Latin-1, and UTF-16BE with a `U+FEFF` BOM for anything above U+00FF (`/V <FEFF5C71753059 2A90CE>`). ASCII values stay plain literals.
- **AcroForm fill: a filled field no longer disappears on save (#617)** — after `set_form_field_value` + `save_to_bytes`, re-reading the document returned **0 form fields**, because a standalone terminal field lost its `/FT` (field type) on rewrite, leaving an untyped widget annotation `FormExtractor` could not classify (`/FT` is an inheritable, required key — §12.7.4.1). Parentless terminal fields now re-emit `/FT` (and `/Ff`), so fill → save → re-read round-trips correctly. (Both #616 and #617 surfaced building the issue #611 Japanese form-fill round-trip; they fix the published crate, so every binding's form-fill benefits.)
- **Two-column reference lists and short-verse bodies read column-by-column (#536)** — pages whose left/right columns share line baselines but have *short* lines (bibliographies, Bible/lexicon verse editions) were read straight across, because the table-safety guard rejected anything with a low per-line character count. A length-independent admission path now routes them down the left column then the right when a single persistent central gutter is present, gated by concentration, coverage, column char-balance, and a grid-row signal so multi-cell numeric tables stay off the column path. Display-equation rows are excluded from the gutter-coverage measurement so dense-math pages still route. Validated table-safe: `google_doc_document.pdf` markdown is byte-identical.
- **Punctuation glyphs parked at non-standard codes in symbolic fonts decode correctly (#536)** — when a font's `/Differences` names a code `period` / `comma` / `hyphen` / `minus` (ISO 32000-1:2008 §9.6.6.1) but its program / base encoding resolves that code to a non-sensible symbol, the Adobe Glyph List value (§9.10.2) is now preferred, recovering the intended punctuation. Tightly gated: correctly-mapped fonts and genuine `logicalnot` (`¬`) / math-symbol glyphs are untouched. (A figure axis that draws a symbol-font glyph whose encoding genuinely *is* `¬` where a decimal point belongs — the font itself is wrong — remains out of scope, since recovering it would require unsafe context guessing that corrupts legitimate `5×3` / `2±1`.)
- **Mixed Arabic/Latin/numeral lines settle in logical order** — a right-to-left line embedding European/Arabic-Indic numerals or Latin words (e.g. a date `14 april 1434 ٤٣٤١`) now gives each embedded left-to-right sub-run its own LTR level per the Unicode Bidirectional Algorithm (UAX #9 §3.3.4), instead of only reversing pure-RTL runs. The pass is gated to confidently-RTL mixed lines; pure-RTL, pure-LTR, and all ASCII/Latin extraction are byte-for-byte unchanged.
- **Image `decode()` resolves resource-name colour spaces (#588)** — `page_image_handles()` `decode()` previously failed on an image whose `/ColorSpace` is a resource name (e.g. `/CS0` resolved via `/Resources/ColorSpace`, ISO 32000-1:2008 §8.6.6 / §8.9.7), returning `Unsupported color space`. The active resource colour-space map is now threaded into the handle (page, Form-XObject, and inline scopes) so such images decode. Indexed image handles now report `ColorSpace::Indexed` (1-component sample layout, §8.6.6.3) with the de-indexed base available via the new `indexed_base()` accessor — an API refinement of the v0.3.57-only handle surface; decoded pixels are unchanged.
- **Suspect tagged PDFs now extract in geometric reading order (#608)** — a document advertising `/MarkInfo /Suspects true` (the `/TagSuspect /Ordering` signal that the producer could not guarantee page content order matches logical structure order, §14.8.2.3.1) was previously read through its structure tree by `extract_text`, which could emit content out of visual order. Such documents now fall back to geometric order, while trustworthy tagged PDFs — `/Marked`, or a catalog `/StructTreeRoot` on PDF-1.4 files that predate `/MarkInfo` — read in logical structure order across **all four text accessors** (`extract_text`, `to_plain_text`, `to_markdown`, `to_html`). A single shared trustworthiness predicate gates every reading-order path so they cannot drift apart, and a marked-content element whose spans cross multiple visual lines is now emitted in reading order. Non-suspect and untagged documents are byte-for-byte unchanged.

- **`/Rotate 90` and `/Rotate 270` pages now read in display orientation** — pages with a 90°- or 270°-clockwise `/Rotate` (ISO 32000-1:2008 §7.7.3.3) were previously extracted in raw user-space coordinates and came out sideways, with lines and words in the wrong order. Every span is now mapped into the displayed coordinate frame — including the page width/height swap for 90°/270° (§8.3.3) — before reading-order assembly, so all four rotation angles read upright. Annotation text on rotated pages is mapped into the same displayed frame. Unrotated and 180° pages are byte-for-byte unchanged (verified on the issue14415 180° contract, which now reads in correct order).
- **Space after an emoji is no longer dropped** — a pictographic glyph (e.g. 📄) immediately followed by a word (`📄 README.md`) previously merged into `📄README.md`, because the residual gap after the wide glyph fell below the proportional-font space threshold. An emoji→letter boundary with a positive gap now keeps the inter-token space. Word segmentation is reader latitude (ISO 32000-1:2008 §9.10); the rule is gated on pictographic codepoints (arrows and math-operator blocks excluded), so technical text is unaffected.

### Changed

- **`PdfImageHandle::decode()` / `raw_compressed_bytes()` now borrow `&self`** and `PdfImageHandle` is `Clone` (refining the v0.3.57 two-phase image API, #588). A single handle now supports an inspect → raw-bytes → decode flow without re-enumerating the page. Borrowing is a strict superset of the previous by-value signatures, so existing callers still compile.
- **Indexed image handles now report `ColorSpace::Indexed`** instead of the de-indexed base (refining the v0.3.57-only handle metadata, #588). The base remains available via the new `indexed_base()` accessor; this makes the handle's `color_space` reflect the 1-component sample layout per ISO 32000-1:2008 §8.6.6.3 and is consistent across the direct-array, indirect-reference, and inline-image forms. Decoded pixels are unchanged (`decode()` re-resolves the palette independently).

### Dependencies

- **Rust**: `serde_json` 1.0.149 → 1.0.150 (#578), `log` 0.4.29 → 0.4.30 (#592), `quick-xml` 0.40.0 → 0.40.1 (#579), `cbc` 0.2.0 → 0.2.1 (pulls `cipher` 0.5.2 / `crypto-common` 0.2.2, #577). **Go**: `ebitengine/purego` 0.10.0 → 0.10.1 (#593). **Ruby**: `rubocop-rspec` 2.20 → 3.9 (#581). **CI actions**: `actions/setup-java` v4 → v5.2.0 (#585), `github/codeql-action` v3 4.35.5 → 4.36.0 (#582), `taiki-e/install-action` 2.79.2 → 2.79.12 (#580), `EmbarkStudios/cargo-deny-action` 2.0.18 → 2.0.20 (#584), `golangci/golangci-lint-action` 9.2.0 → 9.2.1 (#583).

## [0.3.57] - 2026-05-30

> Community contributions + extraction-quality sweep — separation plates, OCG ink filtering, two-phase images, rendered-advance metrics, plus multi-column reading order, page-rotation, CJK/UTF-8 CMap decoding, RTL logical order, indirect-ref page boxes, and font-cache correctness

### Added

- **`TextChar::rendered_advance`** — per-glyph cursor advance to the next character's origin, including character spacing (Tc) and word spacing (Tw) per the PDF Tx formula, distinct from the shape-only `advance_width`. Enables accurate word-boundary detection and cursor reconstruction. Thanks @haberman. (#602)
- **Separation plate rendering** — `render_separations(page, dpi)` / `render_separation(page, ink_name, dpi)` (Rust + Python) emit one grayscale image per ink, pixel value = ink coverage (0 = none, 255 = full tint). Routes DeviceCMYK / Separation / DeviceN content per ISO 32000-1 §8.6 and honours the reserved colorant names `/All` and `/None` per §8.6.6.4 so registration / crop marks land on every plate. New `SeparationPlate` namedtuple in Python. Thanks @RayVR. (#605)
- **OCG (Optional Content Group) ink filtering for text extraction** — `extract_text_filtered(page, excluded_layers, excluded_inks)` and the Python equivalent route through the full text-assembly pipeline (structure-tree ordering, table detection) while filtering by PDF layer and DeviceN/Separation ink. Handles OCMD membership dictionaries and DeviceN all-or-nothing ink semantics. Thanks @RayVR. (#600)
- **`page_image_handles()` two-phase image API** — enumerate image handles on a page first, then materialize pixels on demand, including images nested inside Form XObjects via recursion. Avoids decoding every image up front. Thanks @kh3rld. (#588)
- **Optional Content Group (PDF "layer") name on extracted paths** — `PathContent` gains a `layer: Option<String>` carrying the human-readable OCG name from the surrounding `BDC /OC … EMC` markers (e.g. `A-GRID`, `S-COLS` from Revit/AutoCAD exports), surfaced in the Python path dict too. Resolves OCMD membership dictionaries via `/OCGs` (§8.11.3.2, depth-bounded), decodes names through PDFDocEncoding/UTF-16, and honours Form-XObject-scoped `/Resources/Properties` with leak-isolation across XObject boundaries (§14.6.2, §8.10.1). Thanks @willywg. (#587)
- **olmOCR-bench regression harness** — `tools/benchmark-harness/olmocr/` runs the public `allenai/olmOCR-bench` corpus (999 single-page PDFs, checkable substring/order/absent assertions) for CI regression tracking. Corpus fetched on demand (gitignored, not vendored). (#567)
- **Configurable non-text drop heuristics** — `NonTextDetector` thresholds (`non_ascii_drop_threshold`, `drop_suspicious_unicode`) are now configurable so callers can tune the markdown garbage-glyph filter rather than relying on hard-coded constants. (PDX-7)

### Changed

- **`TextChar` gained a required `rendered_advance` field** — external callers constructing `TextChar { .. }` literals must add `rendered_advance` (set it equal to `advance_width` to preserve prior behaviour). (#602)
- **Documented the three plain-text APIs** — `extract_text`, `to_plain_text`, and markdown-strip now carry guidance on when each is the right choice and why their output differs, so callers stop picking the wrong mode per-PDF. (#554)

### Fixed

- **Hebrew and Arabic text now extracts in correct reading order (#557)** — right-to-left runs were emitted in visual (reversed) order; they now read in logical order in plain-text, Markdown/HTML, and tagged (structure-tree) extraction alike. Previously a tagged Hebrew document such as `אבג דהו` came out reversed. Latin text is never reordered.
- **Two-column references and bibliographies are read column-by-column (#549, #536, #607)** — pages whose left and right columns share the same line baselines were read straight across, interleaving the two columns line by line (`…genetic exchange Kashtan, N., … divergence in prokaryotes reveals…`). They now read down the left column, then the right. Validated across the corpus: 15 academic pages jumped to ~0.98–0.99 similarity vs pdftotext + PyMuPDF, with no regression to tables.
- **Chinese / Japanese / Korean text in UTF-8 CMap fonts is now extracted (#610)** — Type0 fonts encoded with a UTF-8 CMap (`Uni-Utf8-H` and the Adobe `UniGB-/UniCNS-/UniJIS-/UniKS-UTF8-H` family) previously returned **no text at all**; their 1–4-byte codes are now decoded correctly, recovering Latin and CJK including rare 4-byte ideographs.
- **Non-embedded Japanese (JIS) fonts no longer produce garbled Latin** — text using the bare predefined `H`/`V` CMaps with an Adobe-Japan1 collection (e.g. `あいうえお`) was emitted as nonsense ASCII; it now decodes to the correct kana/kanji.
- **Pages with indirect-reference page boxes no longer come back empty** — when a page's `/MediaBox` or `/CropBox` stored its coordinates as indirect references (`/MediaBox [4 0 R 5 0 R 6 0 R 7 0 R]`, ISO 32000-1 §7.3.10) the page collapsed to zero area and dropped **all** text; the references are now resolved per element.
- **180°-rotated pages read in the right order** — a page with `/Rotate 180` was extracted in unrotated coordinates, so its lines and words came out fully reversed (a rotated English agreement read bottom-up, words backwards). The page geometry is now corrected before reading-order assembly. (90°/270° remain a follow-up.)
- **Signature and form-field text stored only in the widget appearance is recovered** — signed-signature fields and form widgets whose value lives in the `/AP` appearance stream (not a `/V` entry) were dropped from extraction; their visible text is now included.
- **Unchecked checkboxes no longer inject `[ ]` noise** — an unchecked checkbox widget previously emitted a stray `[ ]` marker into the surrounding text; it now contributes nothing.
- **Page numbers and running headers no longer leak into body text (#553)** — a standalone page number or running-header line isolated on its own baseline is no longer spliced into the adjacent paragraph.
- **Glyph corruption between documents that reuse a font name (#597, #598)** — Type 3 fonts (whose glyphs are document-scoped content streams) are no longer shared via the cross-document font cache, and the cache key now includes glyph-width metrics, so two fonts that share a BaseFont name but differ in `/Widths` no longer alias to one another.
- **Type 3 font spacing now honours the font's `FontMatrix` (#606)** — glyph advances for Type 3 fonts were scaled by a hard-coded 1/1000 em; they now apply the font's own `FontMatrix[0]`, so Type 3 fonts with a non-standard (e.g. identity `[1 0 0 1 0 0]`) matrix get correct character and word spacing. Thanks @haberman.
- **Faster, no double rescan on damaged PDFs (#572)** — a reconstructed cross-reference table now seeds the object-scan cache, removing a redundant second full-file sweep on corrupt/polyglot PDFs.
- **Form XObject image cache poisoning when fonts/XObjects collide on basename** — the OCG ink-filtering work also fixed three latent bugs in OCG/ink handling: a parser edge case, a Form XObject cache keyed too coarsely, and ink-state restore on graphics-state pop. Thanks @RayVR. (#600)

### Performance

- **`extract_text` no longer hangs on heavily OCR-layered scans (#575)** — superscript-baseline snapping was quadratic in the number of text spans; it is now windowed, so pages with tens of thousands of OCR spans extract promptly instead of stalling.
- **Regression guards added** for previously-fixed word-spacing, character-clustering scaling, `to_html` table handling, and multi-column detection, so they cannot silently regress.

## [0.3.56] - 2026-05-28

> Text-extraction fidelity sweep — XY-cut routing, typed extraction status, OCR API repair, Persian font support, encryption authentication enforcement

### Added

- **`ExtractionSignal` enum + `Warning` / `WarningSink` types** (`src/extractors/status.rs`, `src/extractors/warnings.rs`) — typed signal surface so callers can distinguish "no text" from "extraction failure" (`Ok` / `Truncated{at_op}` / `NoTextLayer` / `UnmappedGlyphs{count}` / `OcrUnavailable{reason}` / `PasswordRequired` / `Multiple`). Foundation for `flatten_warnings()` and per-call status accessors.
- **`PdfPermissions` accessor** (`src/encryption/permissions.rs`) — decodes `/P` flags per PDF spec §7.6.3.2 Table 22; surfaces `print`, `modify`, `copy`, `annotate`, `form_fill`, `extract_for_accessibility`, `assemble`, `print_high_quality`. Closes #562 API gap.
- **`PdfDocument::has_text_layer(page) -> Result<bool>`** — predicate wrapping `page_cannot_have_text` + `may_contain_text` so callers know whether to fall back to OCR. Closes #563.
- **`PdfDocument::extract_text_ocr_only(page, engine, options)`** — additive companion that always invokes OCR (no text-layer peek). Closes #574.
- **`set_max_ops_per_stream(Option<usize>)`** (`src/content/parser.rs`) — global `AtomicUsize` override for the 1,000,000-operator cap; all 6 runtime check-sites gated through `effective_max_operators()`. Closes #559.
- **`set_preserve_unmapped_glyphs(bool)`** (`src/extractors/text.rs`) — global atomic + 8 filter-site gating so U+FFFD glyphs from glyph-name-only fonts (MSAM10, dingbats) can be preserved for downstream repair. Closes #571.
- **`assemble_text_via_reading_order(spans)`** helper + Python wrappers + 4 per-class detector predicates (`DenseSingleLine`, `SubSuperBaselineReattach`, `NarrowTrackedJustified`, `DramaticScript`) in `src/pipeline/reading_order/detectors.rs`. The detectors return a `ReadingOrderClass` callers can route on. Bench-visible improvements on the same issue cluster (#549/#556/#561/#565/#568/#576) come from the parallel `XYCutStrategy` work documented under **Changed** — full detector-driven assembly is a follow-up.
- **`ExtractionProfile::TJ_HEAVY`** (`src/config/extraction_profiles.rs`) — opt-in profile for TJ-kerned word-boundary recovery (threshold -100 vs CONSERVATIVE -120). Closes #564.
- **Adobe-Persian-1 / Adobe-Arabic-1 stub CMaps** (`src/fonts/cid_mappings/adobe_arabic.rs`) + DescendantFonts inline-dict parse path in `src/fonts/font_dict.rs`. Closes #566.
- **`PyPageCount` dual-shape** — Python `doc.page_count` works as both attribute and method (`__call__` + `__index__`) so `range(doc.page_count)` works again post-v0.3.54 regression. Closes #550.
- **`PdfDocument::structured_warnings()` accessor** + `WarningSink` wired as the per-document field type, with 5 `log::warn!` migration sites pushing into the global sink. Per-document and global drains merge on each call. Closes #558 (second half).

### Changed

- **`extract_text` / `extract_text_auto` / `extract_page_auto` no longer panic** when ONNX Runtime fails to dlopen — `std::panic::catch_unwind` around the full `ort::Session::builder()` chain converts the dylib-load panic to a typed `OcrError::ModelLoadError`. Closes #569, #573.
- **`extract_text_ocr` honours its contract** — was previously a passthrough that returned the empty text layer of scanned PDFs; now invokes the supplied engine when `text_layer_empty` is true. Closes #574.
- **`get_form_fields` walks parent fields with `/T` even without `/FT`** — matches pypdf's traversal of IRS AcroForm logical-group dictionaries (~15-30% of checkbox `/Off` values were silently dropped). Closes #570.
- **Default Python logger no longer captures `pdf_oxide.{parser,content,fonts,document}` WARN records** — at import, `_setup_default_log_levels` attaches a `NullHandler` and sets `propagate = False` on those four high-frequency targets (standard library convention per PEP 282); records stop at the pdf_oxide logger boundary instead of bubbling to root's default stderr handler. Callers re-enable bubbling via `logger.propagate = True` or read the typed feed via `doc.structured_warnings()`. Closes #558 (first half).
- **Span-boundary spacing tightened** — bucket-1/2/3/4 fixes: span `bbox.x` matches first char after TJ word boundary; font-transition with small positive gap inserts a space; super/sub digit runs substituted to U+2070–2089/U+00B2/B3/B9; spacing diacritics (U+00B4, U+0060) folded into following base letter via NFC.
- **`merge_adjacent_spans` joins same-font multi-char small-caps / drop-cap runs** so "SUBTITLE A—OFFICE OF THE" is no longer split mid-word; bench small-caps clusters now read cleanly. Closes #555 root-cause path; complements #560.
- **Super/subscript glyphs snap onto base baseline pre-sort** so arxiv affiliation markers ("name¹,²") stay inline with the author run instead of being lifted into a stray top-of-page band. Improves bench by lifting 6 papers in the py-pdf 14-PDF set.
- **AcroForm widget text-capacity bound** — `truncate_to_widget_capacity` caps `/V` to `0.0175 * w * h + 64` chars so scrollable fields with embedded Lorem-ipsum (pdfbox AcroFormsBasicFields) no longer dump 90 KB of phantom text per widget.
- **Forward-scan CTM tracker skips inline image data (BI…EI)** so the marker bytes inside JPX/JBIG2 streams stop being parsed as text operators (2201.00151 p2: 758 of 789 garbage spans → 0).
- **XY-cut `find_horizontal_split_indexed` rejects sliver sub-splits** (`MIN_RESULT_WIDTH_PT = 60.0 pt`) so 8 pt monospaced columns no longer fragment into 48 pt strips.
- **Narrow-gutter prose detector** (`detect_narrow_gutter_prose`) uses gap-position clustering to recover 2-column body text where the legacy detector saw outlier singleton clusters and bailed — fixes arXiv 2201.00151-class column interleave. Bench: py-pdf 14-PDF mean 89.4% → **90.2%**.

### Fixed

- **#549** — `extract_text` and `to_plain_text` now route through XY-cut on multi-column / dramatic-script layouts (parity with `to_markdown_all`). Largest single bench improvement of the cycle.
- **#551** — Latin ligatures (fi/fl/ff/ffi) preserved at `should_insert_space` threshold + post-processing repair pass for the merged-cluster cases not visible at extractor time.
- **#552** — Combining diacritics (`´`, `` ` ``, `^`, etc.) NFC-composed into the following base letter at `apply_combining_mark_composition` instead of being emitted as a separate token before the letter.
- **#555** — Missing space at run/font boundary repaired at `should_insert_space` (root-cause) + `repair_run_boundary_space` (post-processing for case-change boundaries like `theEditor`).
- **#556** — Figure-region math glyphs (subscripts/superscripts) no longer interleave captions; same reading-order plumbing as #549.
- **#558** — `SPEC VIOLATION` / xref-reconstruction / font-warn log noise gated behind opt-in `setup_logging()`; structured `flatten_warnings()` accessor available for programmatic consumers.
- **#560** — Monospace code blocks no longer emit intra-token whitespace at every glyph boundary; `is_monospace_font` helper bumps the space-insertion threshold from 0.5× to 1.2× space-width.
- **#561** — Subscript/superscript glyphs no longer reordered into wrong inline position; `SubSuperBaselineReattach` detector + pre-sort baseline snap.
- **#562** — `password_protected.pdf` and `copy_protected.pdf` no longer extract text without authentication; `permissions()` accessor + existing `require_authenticated()` guard verified end-to-end.
- **#563** — Image-only / rasterized PDFs surface `has_text_layer() == false` so callers can dispatch to OCR instead of receiving silent empty strings.
- **#564** — Word boundaries no longer lost on TJ-kerned text; opt-in `ExtractionProfile::TJ_HEAVY` calibration.
- **#565** — Narrow-tracked / justified column intra-word spaces eliminated via per-line median-gap normalisation in `NarrowTrackedJustified` detector.
- **#566** — Persian/Farsi Type0 fonts (NazaninNormal, YagutBold) without bundled CMap now resolve via Adobe-Persian-1 / Adobe-Arabic-1 stub lookup; DescendantFonts inline-dict parse path accepted.
- **#568** — Dense 8 pt body lines no longer split into two interleaved character streams; `DenseSingleLine` detector + min-result-width filter.
- **#576** — Dramatic-script layouts (centered speaker tags + indented dialogue) read in performance order; `DramaticScript` detector.

### Security

- **#562** — Verified no text extraction path bypasses authentication on encrypted PDFs. `EncryptionHandler::raw_permissions()` accessor for cross-binding `/P` consumption; spec-aligned audit at `docs/releases/issues/password-bypass-audit.md`.

### Deprecated

- `PdfDocument.page_count()` method-call form (Python binding) — supported but deprecated; use `doc.page_count` attribute form instead. Removal scheduled for v0.4.0 (#414). Closes #550.

## [0.3.55] - 2026-05-25

> Ruby + PHP language bindings + multi-line heading reading-order fix

### Added
- **Ruby binding (9th language)** — full PDF toolkit for Ruby. Install
  with `gem install pdf_oxide`. Prebuilt native gems for linux-x86_64,
  linux-aarch64, darwin-x86_64, darwin-arm64, windows-x64 plus a
  source gem. API mirrors the Java binding's 9-class shape
  (`PdfDocument`, `Pdf`, `PdfPage`, `PdfPolicy`, `PdfSigner`,
  `PdfValidator`, `DocumentEditor`, `AutoExtractor`,
  `MarkdownConverter`) so docs and examples are uniform across
  languages. Full feature parity with Python / Java including
  auto-extraction, PAdES B/T/LT signing, destructive redaction,
  office round-trip, and split-by-bookmarks. (#545)
- **PHP binding (10th language)** — full PDF toolkit for PHP. Install
  with `composer require oxide/pdf-oxide`. PHP 8.2 / 8.3 / 8.4 / 8.5
  on Linux / macOS / Windows. Same 9-class API shape as Ruby and
  Java. Composer post-install hook fetches the matching prebuilt
  `libpdf_oxide` per platform with SHA-256 verification. Full feature
  parity with Python / Java. Requires `ext-ffi`. (#546)

### Fixed
- **#543** — Long subsection titles in multi-column academic papers
  no longer split when they wrap across column boundaries.
  Discovered while regression-testing v0.3.54 on a 75-PDF corpus.
- **#537** *(follow-up)* — Markdown output now emits Unicode
  bidi-isolation markers around RTL runs detected by the v0.3.54
  Hebrew / RTL detector, so extracted Hebrew / Arabic text renders
  correctly inside mixed-direction paragraphs. Original report by
  **alexagr**; this completes the markdown emission half deferred
  from v0.3.54.
- **#535** *(follow-up)* — Type 1 built-in encodings, CFF charset,
  and `/Differences`-array glyph lookups now go through the same
  Adobe Glyph List fallback chain as v0.3.54's main extractor, with
  variant-suffix stripping (`A.sc` → `A`, `bullet.alt` → `•`,
  `fi.001` → `ﬁ`). Resolves replacement-character (`�`) leakage on
  PDFs using simple-font encodings without a ToUnicode CMap.

## [0.3.54] - 2026-05-23

> Text-extraction fidelity pass. Hebrew / RTL reads in correct
> reading order thanks to a new geometric visual-vs-logical
> detector that finally fires on Hebrew (Pass 0's
> Arabic-Presentation-Forms gate never matched Hebrew because
> Hebrew has no presentation forms in Unicode). Bullets and
> `fi` / `fl` ligatures decode to their canonical codepoints
> via a new ISO 32000-1 §9.10.2 fallback level — Type0
> Identity-H fonts without a `CIDToGIDMap` now consult the
> embedded TrueType `cmap` + `post` tables before the
> CID-as-Unicode last resort. Tight two-column prose bodies
> read column-by-column instead of row-by-row interleave (the
> known v0.3.53 issue), gated by a new table-vs-prose
> classifier so the v0.3.53 corpus-revert lesson holds —
> tables stay byte-identical. Two-column reference PDFs
> (Bibles / dictionaries / encyclopedias) inherit the same
> reading-order fix. Four fixes; zero new public surface.

### Fixed

- **Hebrew / RTL visual-vs-logical detection
  ([#537](https://github.com/yfedoseev/pdf_oxide/issues/537))**
  — Hebrew PDFs that store text in visual order (the PDF
  content stream draws glyphs left-to-right even though the
  script reads right-to-left) now extract in correct logical
  order. New per-RTL-run X-coordinate-monotonicity detector
  gates the existing UAX #9 `bidi::reorder_visual_to_logical`
  pass; logical-order PDFs (the pdfium `hebrew_mirrored.pdf`
  test fixture and Arabic CID-TrueType samples) stay
  byte-identical. Pass 0's Arabic-Presentation-Forms trigger
  was the only Arabic-specific gate; Hebrew has no
  presentation forms in Unicode, so the geometric gate is
  what unblocks it. Reported by **alexagr** with the Magic
  Palace Eilat hotel PDF as the canonical case; reproduced
  empirically before the fix landed.

- **ToUnicode CMap miss: extended ISO 32000-1 §9.10.2
  fallback chain
  ([#535](https://github.com/yfedoseev/pdf_oxide/issues/535))**
  — Type0 Identity-H fonts without a `CIDToGIDMap` (the
  PowerPoint / Acrobat-exported subset-font shape that
  produced ~25,350 "ToUnicode CMap MISS" warnings on the
  PowerPoint corpus) now consult the embedded TrueType
  font's `cmap` + `post` tables to recover glyph names,
  then look up the Adobe Glyph List (including the AGL §6
  `uniXXXX` / `uXXXXX` synthetic-name patterns). Resolves
  the bullet → `❍` substitution and the `fi` / `fl`
  ligature corruption. The post-extraction band-aid
  `normalize_bullet_glyphs` stays retired (it was wrong for
  documents that legitimately use `❍`); the fix is in the
  decoder, where it belongs. Same shape pdf.js / MuPDF /
  PDFBox 3.x use.

- **Multi-column prose reading order
  ([#534](https://github.com/yfedoseev/pdf_oxide/issues/534))**
  — tight two-column PROSE bodies (~12pt gutters) now read
  column-by-column instead of row-by-row interleave. The
  v0.3.53 known issue, explicitly documented in that
  release's notes. New table-vs-prose classifier (region
  is "prose" when lines are tall stacks of wide content,
  "table" when lines are short cells; the v0.3.53 revert
  comment in `xycut.rs:73-101` is the spec) gates a
  tight-gutter column cut so the same XY-cut recursion no
  longer corrupts table cells — the v0.3.53 lesson where two
  prior attempts were reverted by the 70-PDF corpus sweep
  after the `google_doc_document.pdf` population table
  ("273.879.7501" → "1273.879.750") regressed. Adds
  recursive band-separation of full-width header / footer
  rows BEFORE column detection so the multi-column body
  gets analyzed as its own region. Same 70-PDF sweep is the
  acceptance gate.

- **Two-column reference PDFs: column-aware reading order
  ([#536](https://github.com/yfedoseev/pdf_oxide/issues/536))**
  — reference-style two-column PDFs (Bibles, dictionaries,
  encyclopedias, academic editions with marginal section
  numbers) now extract column-by-column thanks to the #534
  classifier. The cascade where the spatial-table-detector
  latched onto the interleaved structure and rendered the
  whole multi-column body as a Markdown table-with-
  one-word-per-cell is resolved: clean column reading order
  produces clean prose, not a degenerate table. Concerns
  about marginal-label classification, structural heading
  isolation, cross-page section continuity, and
  header / footer separation that the reporter usefully
  called out are captured for the v0.4.0
  structured-extraction track and acknowledged on the
  issue. Reported by **lggcs (Luke)** with a 1256-page
  French Louis Segond Bible as the canonical case;
  reproduced empirically before the fix landed.

## [0.3.53] - 2026-05-22

> Java is the 8th binding, plus a markdown-extraction quality pass
> and OCR parity across every prebuilt. Native Maven-Central
> artifact on jni-rs 0.22 (JDK 11+, five-arch fat JAR), full v0.3.52
> surface parity across text / markdown / AutoExtractor / forms /
> render / PAdES B-B+B-T+B-LT / destructive redaction /
> split-by-bookmarks / compliance / crypto-policy. Free Kotlin
> interop via the same JAR. Published Python wheels and the Java JAR
> now ship OCR (parity with Node / Go / C#). Markdown extraction
> fixes: table-cell bold/italic preserved, CamelCase brand names no
> longer split, spatial cell words no longer fragment into columns,
> centered titles read in order. The May-2026 language promise
> ([README:3](README.md)) lands.

### Added

- **Java binding (`fyi.oxide:pdf-oxide:0.3.53`, [#NNN](https://github.com/yfedoseev/pdf_oxide/issues/NNN))**
  — native JNI binding to pdf_oxide via jni-rs 0.22 with the same
  Rust core the existing seven bindings sit on. Maven Central
  publish via `central-publishing-maven-plugin` 0.9.0 under groupId
  `fyi.oxide` (matching the `pdf.oxide.fyi` brand), Java package
  `fyi.oxide.pdf.*`. **JDK 11 LTS floor** — broadest enterprise
  reach, Polars/Lance/RocksDB precedent (not kreuzberg-style
  FFM+Java 25 which excludes the JDK 17/21 majority). Five native
  arches embedded in the published fat JAR (linux x86_64, linux
  aarch64, macOS x86_64, macOS aarch64, windows x86_64). 52 JNI
  symbols across 9 wired classes; 82 JUnit tests green.

- **`PdfDocument`** — `open(Path/byte[]/InputStream/String)`,
  `open(Path, String password)` + bytes variant, `authenticate`,
  `pageCount`, `extractText(int)`, `extractTextAuto(int)` (v0.3.51
  graceful auto-routing), `render(int)` + DPI overload (PNG bytes),
  `producer`/`creator` Info dict, `formFields()`,
  `search(query, caseInsensitive, regex, maxResults)`,
  `toMarkdown`/`toHtml` convenience, `page(int)` /
  `pages()` / `pagesStream()`. `AutoCloseable` with idempotent
  `close()` (shared `AtomicLong` + Cleaner backstop — multi-class-
  loader safe).

- **`PdfPage`** — `mediaBox` / `cropBox`, `width` / `height`,
  `rotation`, `text()`, `text(BBox region)`, `words()`, `lines()`
  (nested `List<TextWord>` per line), `chars()`, `images()`
  (`ExtractedImage` with bytes + format enum + bbox + dimensions),
  `tables()` (flat `List<TableCell>` with row/col indices + spans),
  `annotations()` (13-subtype enum + URI extraction for Link).

- **`MarkdownConverter`** — `toMarkdown(doc)` /
  `toMarkdown(doc, page)` / `toHtml(doc)` / `toHtml(doc, page)`.

- **`Pdf`** — `fromMarkdown(String)` / `fromHtml(String)` /
  `fromImages(List<byte[]>)` (auto-detects JPEG/PNG), `save()` /
  `saveTo(Path)`, `planSplitByBookmarksCount(byte[], int)`,
  `splitByBookmarksFromBytes(byte[], int) -> byte[][]` (v0.3.50
  #482 — round-trip proven: outlined PDF → segments → each
  reopenable).

- **`DocumentEditor`** — `open(Path/byte[]/String)`,
  `setFormField(name, String/boolean)`, `addRedaction(page, BBox)`,
  `redactionCount(page)`, `applyRedactionsDestructive()` (v0.3.50
  #231 — full Phase 3 T11 pipeline; default `RedactionOptions`
  scrub metadata + strip JS + remove embedded files + hide OCG;
  fail-closed on composite/Type0/unknown fonts), `scrubMetadata()`,
  `save()` / `saveTo(Path)`.

- **`AutoExtractor`** (v0.3.51 #517) — `of(doc)` /
  `fast(doc)` / `balanced(doc)` / `highFidelity(doc)` presets,
  `classifyPageKind(int)` / `classifyDocumentKinds()` (returns
  per-page `PageClass` enum), `extractText()` /
  `extractTextForPage(int)` (graceful OCR fallback), `extractAutoPage(int)`
  / `extractAutoDocument()` (simplified `AutoResult`), and the
  rich-shape escape hatch **`extractPageJson(int)` /
  `extractDocumentJson()`** returning serde-JSON of the full
  v0.3.51 `PageExtraction` / `DocumentExtraction` (typed reasons +
  per-region bboxes + confidence + ocr_used + pages_needing_ocr).

- **`PdfSigner`** (v0.3.50 #235) — `fromPkcs12(Path/byte[], String)`,
  `sign(byte[] pdf, SignOptions opts)` supporting PAdES **B-B**
  (no TSA needed), **B-T** and **B-LT** (RFC 3161 TSA HTTP via the
  `tsa-client` Cargo feature; `opts.tsaUrl()` required for B-T/B-LT),
  `verify(byte[])`, `classifyLevel(byte[])` (static — returns highest
  PAdES level present in a signed PDF without needing key material).

- **`PdfValidator`** — `isPdfA(doc, PdfALevel)` /
  `isPdfUa(doc, PdfUaLevel)` (simplified boolean verdict);
  `validatePdfA` / `validatePdfUa` return `ValidationResult`. PDF/A
  levels 1a/1b/2a/2b/2u/3a/3b/3u supported; PDF/A-4 + PDF/UA-2
  surface as `PdfUnsupportedException` (pdf_oxide core gaps).

- **`PdfPolicy`** (v0.3.50 #230) — `current()` / `set(PolicyMode)`
  + `compat/strict/fipsStrict` presets. **Set-once enforced** at
  process startup per the v0.3.50 design (second `set` throws with
  a clear `"already set"` message).

- **Exception taxonomy** — `PdfException extends RuntimeException`
  (unchecked, modern Java consensus per Effective Java Item 71) +
  8 typed subclasses (`PdfParseException`, `PdfEncryptedException`,
  `PdfPermissionException`, `PdfIoException`,
  `PdfOcrUnavailableException`, `PdfSignatureException`,
  `PdfInvalidStateException`, `PdfUnsupportedException`) +
  `PdfErrorKind` enum for switch-on-enum dispatch. Rust `Error::*`
  variants mapped 1:1 in `pdf_oxide_jni/src/error.rs`.

- **Value types** — `geometry.{BBox, Point, Rect, Color}`,
  `text.{TextStyle, TextWord, TextLine, TextChar, TextSpan}`,
  `table.{Table, TableCell}`, `image.{ImageFormat, ExtractedImage}`,
  `form.{FormField, FormFieldType}`,
  `auto.{ExtractMode, ExtractReason, PageClass, RegionResult,
  AutoResult, ClassifyResult, AutoExtractConfig + Builder}`,
  `compliance.{PdfALevel, PdfXLevel, PdfUaLevel, ValidationResult,
  ValidationViolation}`,
  `signature.{SignatureLevel, SignOptions + Builder}`,
  `policy.{PolicyMode, SecurityPolicy + Builder}`,
  `render.PixelFormat`, `redaction.RedactResult`,
  `split.{SplitByBookmarksOptions + Builder, BookmarkSegment}`,
  `metadata.{DocumentInfo, XmpMetadata}`,
  `search.{SearchOptions + Builder, SearchMatch, SearchResult}`,
  `annotation.{Annotation, AnnotationType}`. JDK 11 floor → final
  classes with manual `equals`/`hashCode`/`toString` and
  record-shaped accessor names (drop-in `record` migration when
  floor moves to 17+). JSpecify `@Nullable` annotations throughout.

- **`NativeLoader`** — multi-classloader-safe UUID-suffixed temp
  extraction (snappy-java pattern, avoids the Tomcat/OSGi
  `UnsatisfiedLinkError` trap from FLINK-5408). Honors
  `-Dfyi.oxide.pdf.lib.path` / `-Dfyi.oxide.pdf.use.systemlib` /
  `-Dfyi.oxide.pdf.tempdir` overrides for FIPS / locked-down
  `/tmp` / read-only-rootfs deployments.

### Fixed

- **OCR now ships in the published Python wheels and Java JAR** — CI
  test builds compiled OCR (`--features python,ocr,barcodes`) but the
  released wheels used `--features python`, so PyPI users got a wheel
  without OCR even though CI exercised it. Both glibc and musl Python
  wheels, and the Java JNI fat JAR, now build with OCR for parity with
  the Node / Go / C# prebuilts. FIPS variants deliberately exclude OCR
  (no ONNX in FIPS deployments).

- **Markdown table cells preserve bold/italic** — the tagged-PDF table
  extractor built `TableCell`s from joined text only, discarding the
  per-span font weight/style, so `**bold**` / `*italic*` inside table
  cells was lost on the way out. Cells now carry their span styles
  end-to-end (`table_extractor` populates `cell.spans`).

- **Words no longer split mid-word by phantom spacing** — words whose
  glyph runs are positioned edge-to-edge (common in presentation
  exports) could be emitted with a spurious internal space when the
  source font lacked a `/Widths` array. Per ISO 32000-1 §9.4.4,
  inter-glyph spacing is the displacement between glyph origins; the
  fallback-width correction that compensates for missing width metrics
  now applies only when glyph boxes actually overlap, never to
  cleanly-adjacent glyphs. Legitimate word spacing — including after a
  token that ends in a capital letter — is preserved.

- **Spatially-positioned cell words no longer fragment into columns** —
  a single table cell whose words are laid out with wide gaps was split
  into one column per word. A row-coverage filter drops phantom columns
  present in too few rows, gated so it only refines an already-detected
  table and never fabricates one from prose.

- **Prose pages no longer mis-detected as tables** — a single-column
  page whose wrapped paragraph lines' inter-word gaps coincidentally
  aligned could be emitted as a fragmented table. A prose gate rejects a
  spatially-detected (no-rulings) table when a row crosses a sentence
  boundary, a structure genuine data tables do not exhibit. Ruled and
  tagged tables are unaffected.

- **Centered titles read in document order** — a centered multi-word
  title plus subtitle/byline was misread as multiple columns,
  scrambling the heading. A centered-block guard (scattered leftmost
  edges, small block) keeps such blocks as a single column.

- **Fewer fragmented headings** — runs of same-level heading fragments
  (PowerPoint word-per-heading exports, wrapped headings) are merged
  when the run is unambiguous; KPI numeric-only heading runs collapse
  to a list.

- **Stray pipe characters escaped** — a `|` outside a markdown table
  block is escaped so downstream renderers do not misread it as a
  malformed table row.

- **Content-preservation policy for markdown post-processing** — the
  post-process pass never drops or rewrites legitimate text. Earlier
  band-aids that filtered "Page N" lines, rewrote bullet-glyph
  codepoints, flattened sparse-but-real tables, or deduped repeated
  content were removed after a 70-PDF baseline-vs-HEAD regression sweep
  proved they damaged real documents; the correct upstream fixes are
  tracked as follow-ups.

### Known issues

- Tight two-column **prose** bodies can still interleave row-by-row in
  reading order
  ([#534](https://github.com/yfedoseev/pdf_oxide/issues/534)). A safe
  fix needs a table-vs-prose classifier so it does not regress
  table-cell ordering; two threshold/structural attempts were reverted
  after the regression sweep caught table-data corruption.

- Bullet and ligature glyphs in fonts with no usable `/ToUnicode` CMap
  can decode to an incorrect code point or be dropped
  ([#535](https://github.com/yfedoseev/pdf_oxide/issues/535)). The fix
  is a §9.10 decode fallback (glyph-name / encoding) in the font layer,
  not a markdown-layer code-point rewrite (which was removed as content
  corruption — see the content-preservation note above).

### CI / Release

- **`.github/workflows/ci.yml`** — new `build-lib` variant
  `java-jni` builds the JNI cdylib with `--features rendering,
  signatures,tsa-client`. New `java` job (matrix: ubuntu × JDK
  {11, 17, 21}) downloads the native, stages into the Maven
  resource path, runs `mvn compile/test/package`, validates JAR
  contents + manifest, uploads the JAR artifact. New `java-lint`
  job runs the Java code-quality gates — Spotless
  (palantir-java-format) formatting check and SpotBugs static
  analysis — bringing the Java binding to parity with the
  format+lint gates the other bindings already enforce (rustfmt +
  clippy / gofmt + golangci-lint / Biome / dotnet-format / ruff).

- **`.github/workflows/ci-fips.yml`** — new `fips-java` job
  (ubuntu + macOS) builds `pdf_oxide_jni` with `--no-default-features
  --features fips,signatures` and runs the full JUnit suite against
  the FIPS-compiled cdylib. Validates the `legacy-crypto` exclusion
  holds end-to-end.

- **`.github/workflows/release.yml`** — new `build-java-native`
  matrix (5 arches: linux x86_64/aarch64, macOS x86_64/aarch64,
  windows x86_64) cross-compiles the JNI cdylib per target with
  `ocr,rendering,signatures,barcodes,tsa-client` (OCR-enabled parity
  with the Node/Go/C# native cdylib; `system-fonts` arrives
  transitively via `rendering`). New
  `package-java-jar` job assembles the fat JAR (all 5 natives
  embedded). New `publish-maven` job uploads to Maven Central via
  `central-publishing-maven-plugin` with `autoPublish=false` per
  `feedback_release_gate` — the upload reaches `VALIDATED` state and
  the maintainer flips Publish from the Central Portal UI. Python
  wheel jobs (glibc + musl) build `--features python,ocr,barcodes`
  so the published wheels ship OCR. `validate` job extended to
  enforce `java/pom.xml` version matches Cargo workspace.

- **`pdf_oxide_jni`** — new workspace member crate (`crate-type =
  ["cdylib", "rlib"]`; jni 0.22; feature-mirrored `ocr` /
  `signatures` / `tsa-client` / `rendering` / `barcodes` / `full`
  / `fips` / `legacy-crypto`; not published to crates.io — the
  consumable artifact is the Maven Central jar).

### Thanks

<!-- TBD on issue close + Suleman-Elahi / other reporters -->

## [0.3.52] - 2026-05-18

> Out-of-the-box OCR for the Node.js, Go and C# prebuilts, a Node
> worker-teardown fix that silenced a spurious exit warning, an OCR
> detection-unclip fix that restores recognition on wide text lines
> (native and WASM bindings alike), a Markdown→PDF styling fix that
> restores headings, bold/italic and monospace, strict CI
> toolchain-drift gating, and a dependency-maintenance batch.

### Added

- **OCR in the prebuilt native library for Node.js, Go and C#
  ([#520](https://github.com/yfedoseev/pdf_oxide/issues/520))** — the
  `build-native-libs` release job now compiles the shared library with
  the `ocr` feature (alongside
  `rendering,signatures,barcodes,tsa-client,system-fonts`), so auto-mode
  OCR / `extractTextAuto` works straight from the published Node, Go and
  C# packages with **no `--build-from-source`**. `docs/OCR_GUIDE.md`
  gains an "OCR Support by Binding" matrix and a pure-npm Node recipe
  (`npm install pdf-oxide onnxruntime-node`, `ORT_DYLIB_PATH` via
  `require.resolve(...)`, `prefetchModels` + `extractTextAuto`). The
  default `pdf-oxide-wasm` still ships without OCR; see the opt-in
  `wasm-ocr` build below for the experimental WASM OCR path.

- **WASM OCR backend (#524, experimental, opt-in)** — pure-Rust
  `tract` inference under a new `wasm-ocr` build feature
  ([`ocr-tract`](https://github.com/yfedoseev/pdf_oxide/issues/524) is
  the bare backend; `wasm-ml` is retained as a thin back-compat
  alias). The default `pdf-oxide-wasm` package is **unchanged** and
  still ships without OCR; only `wasm-ocr` builds include it. The
  pure-Rust path is **output-equivalent to the native `ort`
  backend** — verified at the inference-engine level (max abs diff
  ≤ 3e-6 on the real PaddleOCR det/rec graphs) and end-to-end
  (byte-identical recognized text on a shared fixture). Cross-target
  (browser / Deno / edge) integration tests and a release `.wasm`
  size gate are pending and will land in #524's own dedicated release
  cycle. See `docs/OCR_GUIDE.md` for the JS fetch+Cache recipe and the
  build command.

### Fixed

- **OCR: wide text lines were misread (detection unclip bug)
  ([#524](https://github.com/yfedoseev/pdf_oxide/issues/524))** — the
  DBNet box-unclip step scaled each corner by a *percent of its own
  dimension* from the centre instead of PaddleOCR's uniform
  `area·ratio/perimeter` polygon offset. On a long, short text line
  that is badly anisotropic: it over-grew the long axis (pushing the
  box's x origin off-image, negative) and barely grew the short axis
  (the box stayed ~one glyph-band tall), so the recognizer received a
  horizontally-shifted, vertically-clipped sliver. A clean single
  line "OCR fidelity test hello world 2024" came out
  "OcR tdenfy test neno woridZoZ4 s" (confidence 0.66). Replaced with
  the standard uniform offset: the same line now reads exactly, at
  0.98 confidence. Affects the **native** OCR path (all bindings), not
  just WASM — the two backends are bit-equivalent. Pinned by new
  postprocessor unit tests and an end-to-end regression guard.

- **Node `prefetchModels()` no longer emits a spurious
  `Worker N exited with code 1`
  ([#521](https://github.com/yfedoseev/pdf_oxide/issues/521))** — the
  `worker_threads` pool is now spawned **lazily** on the first real task
  (importing the library, or calling the synchronous native APIs such as
  `extractText*` / `classifyPage` / `prefetchModels`, spawns zero
  workers); pooled workers are `unref()`'d so an idle pool never keeps
  the event loop alive; and teardown does an async graceful
  `terminate()` on `beforeExit` (deliberately **no** `SIGINT`/`SIGTERM`
  listeners — a library must not change the host's default signal
  semantics) with a synchronous `terminated` flag flipped on the hard
  `exit` so a normal process exit killing an unref'd worker is no longer
  reported as an abnormal exit.

- **Markdown → PDF now renders styling instead of flat body text
  ([#525](https://github.com/yfedoseev/pdf_oxide/issues/525))** —
  `Pdf::from_markdown` (and `from_html`, which funnels through it)
  computed heading sizes but only used them for line spacing, then drew
  every line in a single regular font, and *stripped* `**bold**` /
  `*italic*` markers to plain text. Headings (`#`–`####`) now render in
  the bold face at 2.0/1.5/1.25/1.1× scale; inline `**bold**`,
  `*italic*` and `` `code` `` produce real per-run font switches
  (Helvetica-Bold/-Oblique, Courier) measured and positioned so a line
  stays visually contiguous; fenced code blocks and GFM tables render
  monospace. Two writer-layer bugs that masked this are also fixed:
  `map_font_name` discarded explicit Standard-14 weight/oblique names
  (`Helvetica-Bold` → `Helvetica`) and had no italic path, and the page
  `/Font` resource set registered only 6 of the 12 Latin Standard-14
  faces, so any `Tf` to an oblique/bold-serif face resolved to a missing
  resource and silently fell back to regular. Underscores are no longer
  treated as emphasis, so `snake_case` identifiers survive intact.
  Reported by @Jethril.

### CI / Release

- **Strict toolchain-drift gating
  ([#522](https://github.com/yfedoseev/pdf_oxide/issues/522))** —
  `RUSTFLAGS=-D warnings` and `RUSTDOCFLAGS=-D warnings` are enforced on
  the **stable** matrix leg only, and `continue-on-error` has been
  removed from the beta/nightly legs so upstream-rustc drift surfaces as
  a real signal instead of being silently swallowed. Residual nightly
  `rust-lld` SIGBUS risk is mitigated with `CARGO_BUILD_JOBS=2` and
  documented inline in the workflow.
- **Dependency maintenance** — quick-xml `0.39 → 0.40`
  ([#494](https://github.com/yfedoseev/pdf_oxide/issues/494)) with all
  seven `BytesText::xml_content()` call sites migrated to the
  behaviour-identical zero-arg `xml11_content()` (0.40 added a
  `version: XmlVersion` parameter; 0.39's `xml_content()` was literally
  `self.xml11_content()`, so this is a byte-for-byte no-op);
  tokenizers `0.22 → 0.23`
  ([#498](https://github.com/yfedoseev/pdf_oxide/issues/498));
  weezl `0.1 → 0.2`
  ([#527](https://github.com/yfedoseev/pdf_oxide/pull/527)) — picks
  up the upstream LZW-decoder fix for streams that overwrote initial
  table entries (benefits **pdf_oxide's direct PDF `LZWDecode` filter**
  in `src/decoders/lzw.rs`; the `image` crate's TIFF reader still pins
  weezl 0.1 transitively and is unaffected by this bump); aws-lc-rs
  `1.16.3 → 1.17.0`
  ([#526](https://github.com/yfedoseev/pdf_oxide/pull/526)) — build-
  hygiene only (jitterentropy `CFLAGS` filtering for FreeBSD, MinGW
  Win7 fixes, nightly clippy); and
  SHA-pinned action bumps `actions/upload-artifact → v7.0.1`
  ([#495](https://github.com/yfedoseev/pdf_oxide/issues/495)) with
  `actions/download-artifact → v8.0.1` for compat and
  `astral-sh/setup-uv → v8.1.0`
  ([#502](https://github.com/yfedoseev/pdf_oxide/issues/502)), unified
  across all nine workflows. Additional pinned-action bumps in this
  release: `pypa/gh-action-pypi-publish → v1.14.0`
  ([#530](https://github.com/yfedoseev/pdf_oxide/pull/530)) which
  carries a security fix
  ([GHSA-vxmw-7h4f-hqxh](https://github.com/pypa/gh-action-pypi-publish/security/advisories/GHSA-vxmw-7h4f-hqxh))
  for the action that publishes our Python wheel;
  `github/codeql-action → v4.35.5`
  ([#528](https://github.com/yfedoseev/pdf_oxide/pull/528));
  `taiki-e/install-action → v2.79.2`
  ([#529](https://github.com/yfedoseev/pdf_oxide/pull/529)) — the
  upstream deprecations (`mdbook-alerts`, `iai-callgrind-runner`) do
  not affect us (our tool list is `cargo-cyclonedx`, `wasm-tools`,
  `taplo-cli`, `cargo-shear`); and `codecov/codecov-action → v6.0.1`
  ([#531](https://github.com/yfedoseev/pdf_oxide/pull/531)).
  The Dependabot `ort 2.0.0-rc.11 → rc.12`
  bump ([#496](https://github.com/yfedoseev/pdf_oxide/issues/496)) was
  **declined** — rc.12 is an upstream regression (missing
  `SessionOptionsAppendExecutionProvider_VitisAI` on `OrtApi`); the pin
  is held at `=2.0.0-rc.11`.

### Thanks

- **@Jethril** for reporting
  [#525](https://github.com/yfedoseev/pdf_oxide/issues/525) — the
  PDF-from-markdown-has-no-styling bug — with a minimal repro that led
  directly to the renderer fix.

## [0.3.51] - 2026-05-17

> Comprehensive auto extraction — per-page text-vs-OCR with typed
> reason codes, graceful native fallback, and image-table recovery —
> across all seven bindings plus the CLI and MCP server; a pre-merge
> release-pipeline dry-run; and five bundled fixes.

### Added

- **Comprehensive auto extraction
  ([#517](https://github.com/yfedoseev/pdf_oxide/issues/517))** — a
  new, **strictly additive** surface that returns recoverable text
  decided **per page/region** with a machine-readable reason for every
  degraded result, and a **graceful warn-and-fall-back-to-native**
  policy (never a crash, never a silent empty). The classifier consumes
  pdf_oxide *internals* (Tr render-mode-3, GlyphlessFont/no-embedded
  ratio, notdef/U+FFFD, union of CTM-transformed image boxes, image
  codec, structure tree, producer/XMP) — strictly more accurate than a
  post-hoc heuristic on the flattened text. New: a configured-once
  `AutoExtractor` (`new`/`text_only`/`with` + `fast`/`balanced`/
  `high_fidelity` presets + builder), `extract_text`/`extract_markdown`/
  `extract_html`/`extract_page`/`extract_document`, the cheap
  `classify_page`/`classify_document` preflight (+ `pages_needing_ocr`),
  a one-shot `PdfDocument::extract_text_auto`, an enriched T0.5
  text-quality gate (U+FFFD ratio + critical-fragmentation hard-trigger
  + a column-scramble/consecutive-repeat detector), an optional
  `force_ocr_pages` per-page OCR override, and build-time
  `AutoExtractor::prefetch_models()` / `model_manifest()` (the
  `pdf-oxide models prefetch`/`manifest` Dockerfile contract). Exposed
  across all seven bindings (Rust, C-ABI, Python, WASM, Node, C#,
  Go cgo+purego — Go via idiomatic functional options) as a frozen
  JSON envelope, plus CLI subcommands `classify`/`auto`/`models` and
  MCP tools `classify`/`auto`. Existing `extract_text`/CLI/MCP
  behaviour is byte-identical.
- AutoExtractor semantics are precisely specified: `TextOnly` returns
  native text **without** classifying (the cheapest path); each
  per-page result reports its **actual** source/reason, so a native
  fallback after a failed/empty/absent OCR is `Fallback` +
  `OcrRequestedButUnavailable` — never mislabelled `Ocr`;
  `classify_page`/`classify_document` **fail closed** on
  encrypted-unauthenticated PDFs (a security op) while non-security
  per-page errors degrade gracefully; the "OCR unavailable" warning
  is emitted only when the `ocr` feature is absent; and
  `model_cache_dir()` resolves cross-platform (Windows
  `%LOCALAPPDATA%`/`%USERPROFILE%`, else `$XDG_CACHE_HOME` or
  `$HOME/.cache`; dependency-free).
- The local-CPU tier ships via the existing ONNX OCR engine + spatial
  table detector; the SLANet + PP-DocLayout-S ONNX *models* are a
  documented **zero-API-change point-release follow-up**
  (`tier-model-strategy.md` §5) — the API, prefetch and manifest
  contracts are stable now.

### Fixed

- **CSS `background-color` ignored in HTML/CSS→PDF
  ([#516](https://github.com/yfedoseev/pdf_oxide/issues/516))** — a
  v0.3.50 regression where output was byte-identical with/without a
  page/`body` `background-color`. Implemented CSS 2.1 §14.2 / CSS
  Backgrounds 3 §3.11.2 **canvas background propagation** (root → else
  `body`, painted over the whole page under content); guarded by a
  core-level Rust test plus the existing Python/Go oracles.
- **OCR-only reading-order parity
  ([#460](https://github.com/yfedoseev/pdf_oxide/issues/460))** —
  `detect_page_type`/`needs_ocr` now route through the unified
  classifier so OCR detection matches `extract_page_auto` exactly;
  `extract_text_ocr` is retained as the documented forced-OCR escape
  hatch; `extract_text` is unchanged.
- **Opaque OCR error on Windows
  ([#513](https://github.com/yfedoseev/pdf_oxide/issues/513))** — the
  bare `RuntimeError("OCR feature not enabled.")` is replaced with an
  actionable message (which wheel/extra, how to supply models, and the
  graceful `extract_text_auto` path); plus a cross-platform Python
  feature-guard test (runs on `windows-latest`).
- **Stale PAdES module rustdoc
  ([#514](https://github.com/yfedoseev/pdf_oxide/issues/514))** —
  `src/signatures/pades/mod.rs` no longer claims the B-T/B-LT/B-LTA
  pieces are "deferred / must not be shipped" (they shipped in
  v0.3.50).
- **Per-glyph `Tm`+`Tj` jitter scrambled reading order
  ([#518](https://github.com/yfedoseev/pdf_oxide/issues/518))** —
  Microsoft Word emits broken-image placeholder text as one
  `BT Tm Tj ET` block per glyph with ±2.5–5pt sinusoidal Y-jitter;
  the `Tm`-run merge tolerated only ±0.5pt, splitting jittered
  glyphs into separate Y-banded spans that the reading-order sort
  then emitted top-to-bottom (e.g. `"Hello"` → `"elH l o"`). The
  same-line tolerance is now scale-relative (0.5× the text-space
  glyph height, ≥0.5pt floor) so typographic jitter merges while
  genuine line breaks (leading ≳ 1.0× font size) still split.
  Pinned by an end-to-end regression suite (the reported repro plus
  a max-amplitude case and an anti-over-merge two-line case).
- **Go `purego` backend panicked at runtime on the first call** — the
  `CGO_ENABLED=0` backend registers every FFI symbol in one
  `sync.Once`; `pdf_sign_bytes_pades` has 18 scalar parameters, which
  exceeds `purego`'s SysV/AMD64 argument limit, so
  `purego.RegisterLibFunc` panicked (`too many stack arguments`) and
  the entire pure-Go backend was unusable (any first call aborted).
  A pre-existing v0.3.50 defect — `cgo` is unaffected and CI only
  *built* (never *ran*) the `purego` backend, so it went unnoticed.
  Fixed additively: a new C-ABI `pdf_sign_bytes_pades_opts` collapses
  the parameters into one `#[repr(C)]` options struct (5-argument
  call surface; delegates to `pdf_sign_bytes_pades`, byte-identical
  behaviour — the 18-argument function is unchanged for existing
  C/C++/C#/Node callers). The `purego` binding now uses it; a Go
  regression test exercises the registration path (closing the
  build-only CI gap). Surfaced by a cross-binding smoke pass of the
  full v0.3.51 + v0.3.50 API.
- **Auto-extract reported a complete native result as
  `partial_success` / `ocr_requested_but_unavailable`** — when the
  classifier routed a page to OCR but OCR was unavailable, the native
  fallback was *unconditionally* labelled degraded, even when that
  native text was itself high quality. A downstream consumer trusting
  `status` / `reason` / `pages_needing_ocr` would run needless OCR and
  treat a perfect extraction as incomplete. Now `route` re-checks the
  T0.5 quality gate on the fallback text: high-quality native text is
  reported `Complete` / `NativeText` / `NativeTextHighConfidence`
  (only genuinely poor fallback stays `partial`). Also: a short,
  clean, image-free text page is classified `TextLayer` (not
  `Scanned`) so it is no longer wrongly listed in
  `pages_needing_ocr`; only *garbled* glyphs route to OCR. Pinned by
  a semantic regression suite that additionally asserts
  `AutoExtractor::extract_text` is byte-identical to the canonical
  `extract_text` per page, plus a default-running **fidelity** suite
  (known prose extracts verbatim, in reading order, ungarbled, and
  `extract_markdown`/`extract_html` delegate faithfully and carry the
  content). Surfaced by the cross-binding smoke pass.
- **AutoExtractor never actually ran OCR** — `route()` invoked
  `extract_text_with_ocr(.., None, ..)` with a `None` engine and there
  was no default engine loader, so the function returned native text
  *without OCR*. The Auto surface silently fell back to native for
  *every* image page even with the `ocr` feature and models present —
  text-from-images was non-functional, not merely untested (#519).
  Fixed: `route()` now builds an `OcrEngine` from the documented
  `model_cache_dir()` (`$PDF_OXIDE_MODEL_DIR` / the `prefetch_models`
  layout: `det.onnx` / `rec.onnx` / `en_dict.txt`) and passes
  `Some(&engine)`; unprovisioned → graceful native fallback (never
  fail-loud — only security ops fail-closed). Pinned by a model-gated
  `#[cfg(feature = "ocr")]` end-to-end test (real image-only PDF →
  AutoExtractor recovers the text, `source = Ocr`) **plus a new CI
  `ocr` lane** that provisions the models + ONNX Runtime and runs it,
  so the path is genuinely exercised. Multi-script note: native
  CJK/Arabic/Hebrew/Cyrillic extraction via the auto surface is
  guaranteed by the byte-identical-to-canonical invariant over the
  repo's running script suites (a direct CJK auto test is included);
  OCR *recognition* of non-Latin images is bounded by which
  PaddleOCR language models are provisioned (provisioning, not a code
  defect).
- **Multi-language OCR + a real model-provisioning API**: the engine
  loader honors `AutoExtractOptions.ocr_languages` and, when unset, a
  cheap script heuristic (`detect_ocr_language`) reads the document's
  own native text so a scanned Chinese/Arabic/Cyrillic/Devanagari PDF
  is not OCR'd with the English model; it selects the per-language
  recognition model + dictionary from the model cache dir (shared
  script-agnostic detector), falling back English → native (never
  fail-loud). `AutoExtractor::prefetch_models(&[OcrLanguage])` is **no
  longer a stub — it actually downloads** (idempotent, atomic) the
  detector + requested language packs into `model_cache_dir()`; new
  `prefetch_models_default()`, instance `AutoExtractor::prefetch()`
  (uses the configured `ocr_languages`), `prefetch_available()`,
  `OcrLanguage` enum + `OcrLanguage::ALL`, and a real
  `model_manifest()` (det + every language's files/URLs). The
  provisioning trio (`prefetch_models` / `model_manifest` /
  `prefetch_available`) is exposed **across all bindings** — C-ABI
  (`pdf_oxide_prefetch_models`/`_model_manifest`/`_prefetch_available`),
  Python, Node, Go (cgo+purego), C# — so the Docker/CI build-time
  predownload story works from any consumer language, not just Rust;
  WASM exposes `modelManifest()` only (browser has no
  filesystem/network-to-disk — host-side provisioning, stated
  honestly). CLI: `pdf-oxide models prefetch [-l <lang>… | --all]`,
  and (real fix) the CLI now **warns instead of silently lying** when
  built without the `ocr` feature (the downloader is `ocr`-gated;
  `pdf_oxide_cli` gained an `ocr` feature forwarding `pdf_oxide/ocr`).
  Honest scope (empirically verified end-to-end through the auto
  surface, **10/12**): english · chinese (Simplified) · **cyrillic** ·
  arabic · korean · latin · devanagari · tamil · telugu · kannada.
  **japanese & chinese-traditional**: the loader/prefetch/detect
  pipeline is correct and their packs download fine, but the specific
  deepghs `japan_PP-OCRv3_rec` / `chinese_cht_PP-OCRv3_rec` models do
  not produce output through the current recognizer (model/engine
  compat — `source=Fallback`; the same pipeline works for the other
  10 incl. Simplified Chinese); their tests are `#[ignore]` with that
  reason — a tracked follow-up, not a code defect, not hidden.
  **Hebrew**: a genuine hard limit — PaddleOCR publishes a Hebrew
  *dict* but no recognition model anywhere, so it cannot be fetched
  (the loader is ready the instant a pair is provided — upstream
  limit, not our code). Pinned by a network-gated `prefetch_models`
  download test (proves real fetch-to-disk), the model-gated
  per-language auto-OCR matrix, the cross-binding manifest-parity
  tests (C-ABI/Python/Node/Go/C#), and the new CI `ocr` lane
  (provisions models + ONNX Runtime and runs them).

### CI / Release

- **Release pipeline unverifiable pre-merge
  ([#515](https://github.com/yfedoseev/pdf_oxide/issues/515))** —
  `release.yml` now runs a no-publish **dry-run on `release/*`
  pull requests** (parity with `release-fips.yml`) plus
  `workflow_dispatch{publish}`; every mutating publish job is
  hard-gated so a `pull_request` can **never** publish, while the
  full build/validate/package matrix runs on the release PR. Scoped
  to `release/*` PRs so ordinary feature PRs are unaffected.

### Thanks

- [@Suleman-Elahi](https://github.com/Suleman-Elahi) for reporting
  [#513](https://github.com/yfedoseev/pdf_oxide/issues/513).
- [@kh3rld](https://github.com/kh3rld) for reporting
  [#518](https://github.com/yfedoseev/pdf_oxide/issues/518).

## [0.3.50] - 2026-05-16

> True destructive PDF redaction, PAdES-B-T/B-LT long-term-validation
> signatures, a runtime cryptographic algorithm-governance policy, and
> split-PDF-by-bookmarks across all seven bindings, plus a
> signature-date correctness fix.

### Added

- **True destructive redaction
  ([#231](https://github.com/yfedoseev/pdf_oxide/issues/231))** — the
  prior "redaction" only drew a filled rectangle over content whose
  bytes survived (recoverable by copy-paste / `pdftotext` / a hex
  editor). Redaction is now **destructive**: the text under each region
  is physically removed from the content stream — every glyph whose
  ISO 32000-1:2008 §9.4.4 text-rendering box intersects the
  (edge-padded) region is deleted, survivors are re-emitted with a
  fresh absolute `Tm` and **no** `TJ` deltas so neither the glyphs nor
  a width/shift side channel (Bland et al., PETS 2023) remain; the page
  is rewritten so the original content object is dropped by the
  garbage-collected full rewrite (no residual recoverable bytes); an
  opaque overlay marks the area (ISO 32000-1:2008 §12.5.6.23, "remove
  all traces … clipping shall not be used"). Composite/Type0/unknown
  fonts are **refused** rather than risk a silent under-redaction
  (fail-closed). New `DocumentEditor::add_redaction` /
  `redaction_count` / `apply_redactions_destructive` plus the
  `pdf_redaction_add/count/apply/scrub_metadata` C ABI and Python,
  WASM, Node, C#, Go bindings and a `pdf-oxide redact INPUT --rect
  PAGE:x0,y0,x1,y1 [--from-annotations] [--fill R,G,B]
  [--no-scrub-metadata]` CLI. The legacy
  `apply_page_redactions`/`apply_all_redactions` keep their signatures.
  Standalone document sanitization (`DocumentEditor::sanitize_document`,
  the live `pdf_redaction_scrub_metadata` C ABI, Python
  `sanitize_document`, WASM `sanitizeDocument`, and the already-wired
  Node/C#/Go scrub paths) strips the `/Info` dictionary, the catalog
  XMP `/Metadata` stream, document JavaScript (`/OpenAction`, `/AA`,
  `/Names/JavaScript`) and `/Names/EmbeddedFiles`; the removed object
  subtrees are hard-excluded from the rewritten file so a secret cannot
  survive even as a GC-missed orphan (G6). Geometric image/path/XObject
  pruning remains roadmap; composite-font text and encrypted documents
  are refused (not under-redacted).
- **PAdES long-term-validation signatures
  ([#235](https://github.com/yfedoseev/pdf_oxide/issues/235))** —
  signing now produces ETSI EN 319 142-1 PAdES baseline signatures, not
  just bare `adbe.pkcs7.detached`: **B-B** embeds the RFC 5035 ESS
  `signing-certificate-v2` signed attribute; **B-T** adds an RFC 3161
  `signature-time-stamp` unsigned attribute over the signature value;
  **B-LT** appends a Document Security Store (ISO 32000-2:2020
  §12.8.4.3 — certs/CRLs/OCSPs + a per-signature `/VRI` keyed by the
  uppercase-hex SHA-1 of the signature's `/Contents`) as an
  **append-only second incremental update**, so the original
  signature's byte range is untouched and stays `Valid`. Read side:
  `read_dss` parses a `/DSS` and `classify_pades_level` reports a
  signature's level (B-B/B-T/B-LT). New
  `sign_pdf_bytes_pades` / `PadesLevel` / `RevocationMaterial` /
  `DocumentSecurityStore` in core, the `pdf_sign_bytes_pades` /
  `pdf_signature_get_pades_level` / `pdf_document_get_dss` /
  `pdf_dss_*` C ABI, and Python, WASM, Node, C#, Go bindings. **B-LTA**
  is also produced: a `/Type /DocTimeStamp` (`/SubFilter
  /ETSI.RFC3161`) RFC 3161 timestamp over the whole file *including*
  the DSS, appended as a third incremental update so the archival
  timestamp covers the signature and its validation material;
  `has_document_timestamp` is the document-scoped reader signal
  (`classify_pades_level` stays signature-scoped and tops out at B-LT
  by design — the frozen `pdf_signature_get_pades_level` C ABI has no
  document handle). The legacy `sign_pdf_bytes` `adbe.pkcs7.detached`
  path is byte-for-byte unchanged. Final ETSI conformance is gated on
  the EU DSS demonstration-validator release check (online TSA fetch is
  CGo/native-only — WASM takes a pre-fetched RFC 3161 token).
- **Runtime crypto-governance policy
  ([#230](https://github.com/yfedoseev/pdf_oxide/issues/230))** — a
  process-wide `crypto::SecurityPolicy` (modes `compat` / `strict` /
  `fips-strict`, plus an `allow:`/`deny:<alg>@<read|write>` override
  grammar) layered as an orthogonal, set-once decorator over the
  existing `CryptoProvider`. Read/write asymmetry lets a deployment
  *read* legacy RC4/MD5 PDFs while *forbidding* weak crypto on write or
  new signatures; fail-closed throughout (unknown algorithm /
  unparseable spec ⇒ deny). Includes a content-keyed `inventory()`
  governance report and a pluggable `AuditSink`. Exposed across all
  seven surfaces (Rust, Python, C ABI, Go, C#, WASM, Node) as
  `set_crypto_policy` / `crypto_policy` / `crypto_inventory`. Default
  (`compat`) behaviour is byte-for-byte unchanged. The residual
  password-key-derivation MD5 (ISO 32000-1 §7.6.3 Algorithm 1/2/3/5/7)
  is now also routed through the governed provider, so a
  `strict`/`fips-strict` policy denies legacy R≤4 at the **primitive**
  level, not only the operation gate — closing the gap noted in the
  v0.3.50 slice. The hashing is byte-identical under `compat`
  (existing encrypted PDFs still decrypt; newly written ones are
  bit-for-bit unchanged). Non-security opaque MD5 (file identifier,
  embedded-file `/CheckSum`) is deliberately left direct so a strict
  policy still permits AES-256 writes. A machine-readable **CycloneDX
  1.6 Cryptographic Bill of Materials** of the algorithms a run
  actually exercised is exported via `crypto_cbom` (core `cbom_json` +
  C ABI / Python / WASM / Go / Node / C# bindings) — the structured
  complement to `crypto_inventory` for CBOM/SPDX-crypto governance.
  The policy now also **recognises and governs post-quantum
  algorithms**: `PolicyMode::Cnsa2` (CNSA 2.0 — new crypto must be
  FIPS-approved *and* 192-bit-class or stronger; 128-bit classical and
  L1/L2 PQC denied for write) and `PolicyMode::PqcReady` (Strict
  semantics that additionally recognise/permit ML-DSA/ML-KEM for
  classical+PQC dual-stacking during migration), plus ML-DSA-44/65/87
  (FIPS 204)
  and ML-KEM-512/768/1024 (FIPS 203) `AlgorithmId`s in
  `inventory()`/CBOM/the policy grammar. This is governance vocabulary
  (the policy decides; the actual ML-DSA/ML-KEM primitives are a
  separate provider concern — a sign attempt fails closed until they
  land). Set via the string grammar (`crypto_policy("cnsa2")`), so all
  seven bindings get it with no API change; frozen `AlgorithmId` bit
  indices are preserved (PQC ids appended). A governed **RSA
  modulus-size floor** is also enforced for *signing*:
  `SecurityPolicy::min_rsa_modulus_bits` (per-mode default — Compat 0,
  Strict/PqcReady 2048, FipsStrict/Cnsa2 3072 per NIST SP 800-131A /
  CNSA 2.0) makes `sign_pdf_bytes`/`sign_pdf_bytes_pades` fail closed
  with a weak RSA key — the key-strength gate the algorithm-level
  `min_security_bits` cannot see. Default `compat` keeps no floor
  (byte-for-byte unchanged). (Finer X.509 cert-policy governance —
  keyUsage / extendedKeyUsage / validity-window enforcement for the
  signing certificate — is the remaining #230 roadmap item, tracked as
  a focused follow-up. Per-document policy override (Phase G) was
  design-assessed and deliberately deferred: the active policy is
  set-once specifically because a mid-flight downgrade is an attack
  vector, so a runtime *widening* override (e.g. relax-for-one-document)
  cannot be added safely; the only sound shape is an explicit
  per-document policy threaded through every crypto call site — a large
  cross-cutting change, tracked as a separate follow-up, not a set-once
  relaxation.)
- **Split a PDF by bookmarks
  ([#482](https://github.com/yfedoseev/pdf_oxide/issues/482))** — new
  `pdf-oxide split --by-bookmarks [--bookmark-prefix P]
  [--bookmark-level N] [--ignore-case] [--no-front-matter]` CLI, plus
  `plan_split_by_bookmarks` / `split_by_bookmarks*` in core and every
  binding (Python, WASM, C ABI, Go, C#, Node). Splits at outline
  boundaries into one PDF per (optionally prefix-filtered) bookmark,
  with collision-free, filesystem-safe filenames. Outline parsing now
  resolves **named destinations** (catalog `/Dests` dictionary and the
  `/Names` → `/Dests` name tree, ISO 32000-1 §12.3.2.3 / §7.9.6),
  bounded against malformed/cyclic name trees. Plain per-page `split`
  is unchanged (backward compatible).
- **Full idiomatic cross-binding parity for #230/#231/#235/#482** —
  every feature is now exposed *idiomatically* in **all** supported
  bindings (Rust, Python, C ABI, WASM, C#, Go-cgo, Go-purego, Node/TS):
  - A new additive C ABI `pdf_document_has_timestamp(doc)` exposes the
    document-scoped PAdES-**B-LTA** reader signal that
    `pdf_signature_get_pades_level` (signature-scoped, ≤B-LT by design)
    cannot report; surfaced as Python `has_document_timestamp`, WASM
    `hasDocumentTimestamp`, C# `PdfDocument.HasDocumentTimestamp`, Go
    `(*PdfDocument).HasDocumentTimestamp`, and Node
    `PdfDocument.hasDocumentTimestamp` / `SignatureManager`.
  - Python now re-exports the entire signing/PAdES surface
    (`sign_pdf_bytes`, `sign_pdf_bytes_pades`, `Certificate`,
    `Signature`, `PadesLevel`, `RevocationMaterial`, `Dss`) plus
    `crypto_cbom` from the top-level `pdf_oxide` package under idiomatic
    names (the functions were previously reachable only as
    `py_`-prefixed symbols on the private extension module).
  - The standalone document **sanitization** entrypoint (#231) is now a
    first-class `SanitizeDocument()` on the C# and Go (cgo + purego)
    `DocumentEditor` (previously the live `pdf_redaction_scrub_metadata`
    C ABI had no managed/Go wrapper).
  - The Go **purego** (CGO-free) backend, previously read-side only,
    now covers crypto-governance (#230), destructive redaction +
    sanitize (#231), PAdES signing + DSS read + B-LTA (#235), and
    split-by-bookmarks (#482) with signatures identical to the cgo
    backend.
  - Node/TS gains idiomatic `signPdfBytesPades`, `PadesLevel`,
    `PdfDocument.getDocumentSecurityStore/hasDocumentTimestamp/
    planSplitByBookmarks`, `setCryptoPolicy/cryptoPolicy/
    cryptoInventory/cryptoCbom`, and `SecurityManager` /
    `SignatureManager` / `OutlineManager` methods, all with generated
    TypeScript declarations. Behaviour and the frozen `PadesLevel`
    integer mapping are unchanged.

### Fixed

- **Wrong dates in digital-signature timestamps** — `format_pdf_date`
  hard-coded the month/day to `0101` and approximated the year as
  `1970 + days/365`, so every signature `/M` value (and document
  timestamps) was an incorrect ≈Jan-1-of-leap-drifted-year
  (ISO 32000-1 §7.9.4). Replaced with one leap-year-correct,
  de-duplicated implementation (the two divergent copies are gone).

### Security

- **Redaction now actually removes content
  ([#231](https://github.com/yfedoseev/pdf_oxide/issues/231))** — the
  Node `editing-manager` redaction methods previously called native
  `pdf_redaction_*` symbols that did not exist (silently no-op'ing — a
  security-critical operation pretending to succeed while removing
  nothing). Those C ABI symbols now exist and perform **true
  destructive** redaction (see Added); the binding gap is closed across
  all surfaces. A `[BLOCK]` integration test builds a real PDF
  containing a secret, redacts it through the public API, and asserts
  the secret is absent from **both** re-extracted text and the raw
  saved bytes (idempotent).
- **PAdES long-term-validation signatures
  ([#235](https://github.com/yfedoseev/pdf_oxide/issues/235))** — PDF
  signatures can now carry the ESS `signing-certificate-v2` binding
  (RFC 5035, defeats certificate-substitution), an RFC 3161 timestamp
  (B-T), and a Document Security Store for offline long-term validation
  (B-LT). The DSS is added as an append-only incremental update so
  pre-existing signatures provably remain `Valid` (asserted by the
  I1–I7 integrity-invariant suite in `tests/pades_ltv.rs`); a tampered
  signed region still fails verification (negative test). See Added for
  scope and the EU-DSS conformance gate.

### Thanks

- [@Suleman-Elahi](https://github.com/Suleman-Elahi) for requesting
  split-by-bookmarks (#482).
- [@jedzill4](https://github.com/jedzill4) for volunteering on
  destructive redaction (#231).

## [0.3.49] - 2026-05-15

> Off-byte-0 PDF header recovery, sparse-trailer Catalog discovery,
> a render-path thread-safety fix, and release-automation hardening.

### Fixed

- **Linearized PDFs with a non-zero `%PDF-` header offset
  ([#509](https://github.com/yfedoseev/pdf_oxide/issues/509))** — files
  whose `%PDF-` header is preceded by leading bytes (e.g. a captive-
  portal HTML redirect injected ahead of a Linearized PDF) are now read
  instead of rejected with `Trailer missing /Root entry`. The xref-
  offset shift for header-offset PDFs no longer requires the final
  trailer to carry `/Root`; xref reconstruction now rejects a parsed-
  but-`/Root`-less trailer and falls through to Catalog discovery; and
  `catalog()` scans for `/Type /Catalog` when the trailer omits `/Root`
  (matching Poppler / PDFium behaviour, ISO 32000-2 §7.5.2 / 1.7
  Implementation Note G.6).

- **Render-path data race under concurrent rendering
  ([#505](https://github.com/yfedoseev/pdf_oxide/issues/505))** — the
  process-wide embedded-font classification cache keyed on
  `Arc::as_ptr` could return a stale `(is_byte_indexed,
  has_unicode_cmap)` for an unrelated font when an allocation address
  was recycled across threads, intermittently surfacing as
  `ParseException [1000]` from `RenderPage` / `RenderPageFit` under
  `Parallel.ForEach`. The unsound global cache is removed; the cmap
  classification is now computed locally per call (a cheap `ttf_parser`
  table probe), so concurrent renders can no longer collide.

- **Test helper `make_type0_font` used a non-production `Encoding`
  variant ([#504](https://github.com/yfedoseev/pdf_oxide/issues/504))**
  — the helper now maps `Identity-H` / `Identity-V` to
  `Encoding::Identity` exactly as the real font parser does, so the
  affected Type0 tests exercise the production code path instead of a
  variant production never produces. Purely test-correctness; no user-
  facing behaviour change.

### CI / Infrastructure

- **Release-notes title extraction hardened
  ([#506](https://github.com/yfedoseev/pdf_oxide/issues/506))** —
  `extract-release-notes.sh` now bounds the subtitle scan to the
  requested version's section (no longer silently inheriting an older
  version's `>` blockquote), concatenates multi-line blockquotes
  instead of truncating at the first line, and fails loudly when the
  version section or its subtitle is missing. A `validate-changelog`
  PR/release-branch gate plus a release-title sanity check stop a
  malformed CHANGELOG from ever reaching the publish step, and a self-
  contained regression test covers the missing-section, missing-
  subtitle, multi-line, and cross-version false-scrape cases.

- **GitHub Deployments visibility for regular publishes
  ([#493](https://github.com/yfedoseev/pdf_oxide/issues/493))** — each
  publish job in `release.yml` (crates.io, PyPI, npm, npm-native,
  NuGet, Homebrew/Scoop) now declares an `environment:`, so standard-
  pipeline publishes appear under the Deployments view with their
  artifact URL, matching what the FIPS pipeline already did.

### Thanks

- [@Goldziher](https://github.com/Goldziher) (kreuzberg-dev) — opened
  [#509](https://github.com/yfedoseev/pdf_oxide/issues/509) with a clean
  standalone reproducer (no app code), a pinned test file, a full
  multi-engine cross-check against Poppler, and a 156-PDF corpus survey
  that isolated this as the single legitimate file the parser rejected.
  That report turned a vague "Linearized PDF fails" into a precise
  header-offset + sparse-trailer root cause.

The remaining fixes ([#506](https://github.com/yfedoseev/pdf_oxide/issues/506),
[#505](https://github.com/yfedoseev/pdf_oxide/issues/505),
[#504](https://github.com/yfedoseev/pdf_oxide/issues/504),
[#493](https://github.com/yfedoseev/pdf_oxide/issues/493)) were surfaced
internally while reviewing the v0.3.45–v0.3.47 release automation, the
post-merge `main` CI runs, and the v0.3.47 PR review.

## [0.3.48] - 2026-05-14

> Bidirectional PDF ↔ DOCX/PPTX/XLSX office converter integration across all seven bindings.

This release lands the **office converter integration**
([#159](https://github.com/yfedoseev/pdf_oxide/issues/159)):
bidirectional PDF ↔ DOCX/PPTX/XLSX round-trip with layout-preserving
fidelity, exposed through all seven bindings (Rust, Python, Node,
WASM, C FFI, C#, Go). Typical text-heavy PDFs round-trip through an
Office file and back at near-pixel parity to the source. The corpus
harness used to validate the integration covers 26 PDFs spanning
academic papers, hymnals, multi-column newspapers, slide decks,
government forms, and policy documents.

Closes the v0.3.14-milestone feature request "PDF to Word/DOCX export":
text styling (fonts / sizes / colours) preserved via layout-mode
writers + Unicode/CJK system-font fallback; paragraphs / headings /
lists preserved via positional frame anchors; image placement preserved
via raster Image XObject + Form XObject rasterization. Tables flow
through positional shapes (grid-aware reconstruction is still
follow-up work).

### Added

- **Bidirectional PDF ↔ DOCX/PPTX/XLSX conversion
  ([#159](https://github.com/yfedoseev/pdf_oxide/issues/159))** — new
  `OfficeConverter` API converts in both directions across DOCX, PPTX,
  and XLSX. Layout-preserving writers
  (`src/converters/{docx,pptx,xlsx}_layout.rs`) emit one positionally-
  anchored shape / frame per PDF text span; the back-direction render
  path (`render_positional_ir` / `render_pptx_positional`) reproduces
  the source page near-identically. Available on every binding via the
  `09-new-features/office_conversion/` examples.

- **Unicode + CJK system-font fallback for office round-trip**
  (`src/fonts/unicode_fallback.rs`) — when the source PDF embeds a CID-
  only font subset the writer can't re-embed, a system Unicode face
  (DejaVu Sans → FreeSans → Noto Sans → Tinos / Arimo) and a CJK face
  (DroidSansFallbackFull → IPAGothic → NanumGothic → Unifont) are
  registered automatically. `needs_unicode_fallback` is WinAnsi-aware
  (curly quotes / em-en dashes / bullet / ellipsis / trademark stay on
  the source font); CJK ranges (Han / Hiragana / Katakana / Hangul /
  Compatibility Forms / Halfwidth–Fullwidth) route to the CJK face
  first. Restores Hebrew, Arabic, Latin Extended, Chinese, Japanese,
  and Korean characters that previously rendered as `?` glyphs across
  all three formats.

- **Music-notation region detection + rasterization**
  (`src/converters/music_region_finder.rs`) — hymnals and sheet-music
  PDFs (Finale Maestro, SMuFL Bravura, Sibelius Petrucci / Opus, Adobe
  Sonata, LilyPond Emmentaler, …) are detected by combining a music-
  font allowlist with a 5-line staff-clustering pass on
  `extract_paths`. Detected music systems are rasterized once at
  150 DPI and embedded as positioned PNGs; the source spans / shapes
  inside each music region are suppressed so glyph substitutions don't
  overlay the bitmap. Hymnal-style PDFs now round-trip with their
  staves and noteheads preserved instead of emitting random Latin
  characters from the missing music face.

- **Form XObject + inline-image rasterizer shared helper**
  (`src/converters/form_xobject_finder.rs::rasterize_form_and_inline_regions`)
  — the layout-mode writers and the flow-mode `pdf_to_ir` path share
  one helper that renders each page once at 150 DPI and crops per
  region. Vector figures (academic-paper charts, agency logos drawn
  as Form XObjects) survive the office round-trip; the prior per-
  region full-page render was replaced.

- **Per-run text colour preservation** — PDF→DOCX/PPTX/XLSX now
  emits `<w:color>` / `<a:solidFill>` for spans carrying explicit
  colour; the back-render path drops to `rich_paragraph` instead of
  `text_in_rect` when any inline run has a colour so the colour
  survives the PDF render. Sibling `office_oxide` parser changes
  expose the colour on `TextSpan` for the docx, pptx slide, and
  pptx shape paths.

### Fixed

- **Rotated-text watermark filter
  (`src/converters/pdf_to_ir.rs::span_overlaps_rotated_chars`)** —
  page-edge `arXiv:NNNN.NNNNN [cat] DATE` watermarks were leaking
  into the office round-trip as horizontal text strips mid-page.
  The new origin-based filter matches each span to its nearest
  `extract_chars` glyph by `(origin_x, origin_y)` distance and uses
  that glyph's `rotation_degrees` to decide drop. Gated by a page-
  level `chars_horizontal_dominant` heuristic (≥75 % chars at ~0°)
  so PDFs whose text-matrix decomposition spuriously reports
  rotation = 90° for every glyph (Finale slide-mode decks) are left
  alone. Catches the watermark family across multiple arxiv papers.

- **Multi-column page handling in layout-mode line grouping
  (`src/converters/layout_lines.rs::group_spans_into_lines`)** —
  refuses to merge a candidate span into the active line when its
  `bbox.x` sits more than `max_font_size * 4` past the line's right
  edge. Threshold (~36-48 pt for body text) is wider than any
  justified inter-word gap but narrower than typical column gutters
  (60+ pt). Fixes German multi-column newspapers and 2-column
  arxiv papers where columns previously merged into one frame.

- **Drop-cap guard for layout-mode line grouping** — `group_spans_
  into_lines` rejects merges when the candidate span's font size
  differs from the line's existing spans by > 2×. Anchors Nature-
  Methods-style drop-cap "A" wraps at the correct visual position
  instead of fusing them into a single heading-class frame with
  the body text below.

- **OpenType / CFF cmap rebuild and injection
  (`src/fonts/cmap_injector.rs`, `src/document.rs`)** — two real
  bugs in the cmap-injection path that produced corrupted lowercase
  glyphs on strict OS renderers:
  - `build_format4_cmap` over-reported subtable length by 2 bytes
    (double-counted the `reservedPad` field). Strict ttf-parser /
    CoreText paths silently rejected the cmap; some Win/macOS
    renderers then mapped the affected codepoints to the wrong
    glyph.
  - `extract_embedded_fonts_with_unicode_maps_and_widths` was driving
    its Unicode→GID table off `char_to_unicode`, whose CID-as-
    Unicode fallback overwrote authoritative ToUnicode entries with
    identity mappings on Identity-H fonts. Now reads the ToUnicode
    CMap directly and filters U+FFFD plus C0 controls.

- **Shape-artefact filter for layout-mode DOCX
  (`src/converters/docx_layout.rs`)** — drop solid-black rects > 25%
  page area (slide-background artefacts), solid-white rects > 50%
  page area (page-background rects emitted before text — would
  occlude the rendered text in the back-PDF), and rects > 1.2× page
  extent (extractor noise that wiped the entire frame).

- **XLSX layout-mode page count gate raised
  (`src/document.rs::to_xlsx_bytes`)** — `LAYOUT_MAX_PAGES` raised
  30 → 200. The 134-page arxiv dissertation was being routed to
  flow-mode `ir_to_xlsx`, whose column-A row-N layout collapses the
  centered cover page into the top of column A. Layout-mode handles
  100+ page documents fine; the gate now triggers only for very
  large reports.

### Performance

- **ExtGState resolve cache: 75× speedup on vector-heavy PDFs
  (`src/rendering/page_renderer.rs`)** — `apply_ext_g_state` was
  deep-cloning the per-Form ExtGState HashMap on every `gs`
  operator. Vector figures (scatter / contour plots emitted as Form
  XObjects) trigger this thousands of times per page — a typical
  academic paper with a dense plot can hit ~10 000 `gs` ops with
  10 000+ unique ExtGState names. The clone dominated render time.
  The resource dict is now resolved once at the top of
  `execute_operators` and parsed-effect (`ParsedExtGState`) results
  are cached per `dict_name`. Measured on a ~10-page vector-heavy
  arXiv paper: PDF→DOCX dropped from 263 s to 3 s.

- **Debug-only path-rasterizer clones gated by log level
  (`src/rendering/path_rasterizer.rs`)** — `path.clone().transform`
  was unconditional, used only to populate `pixel_bounds` in a
  `log::debug!` line. Same vector figures hit this path tens of
  thousands of times per page. Gated behind
  `log::log_enabled!(Level::Debug)`.

## [0.3.47] - 2026-05-11

> Text-extraction quality, CJK + RTL fixes, table-detection hardening, and a WASM SystemTime fix.

This release closes the remaining bugs surfaced by the kreuzberg
integration (issue [#484](https://github.com/yfedoseev/pdf_oxide/issues/484))
and ships the related text-extraction quality fixes.  Word-F1 against the
pdftotext-derived ground truth corpus now meets the kreuzberg quality
floor for every PDF in the issue 484 set.

### Fixed

- **kreuzberg regression suite — all 24 PDFs now meet the F1 floor
  ([#484](https://github.com/yfedoseev/pdf_oxide/issues/484))** —
  `extract_text` previously failed three documents reported by
  @Goldziher on the kreuzberg corpus: `pdfa_039.pdf` (swimming-results
  table) returned F1 0.810, `pr-136-example.pdf` (CJK financial document)
  returned F1 0.709, and `annotations.pdf` returned F1 0.545.  Three
  separate root-cause fixes restore them to F1 ≥ 0.85:
  - `eliminate duplicate emission of multi-row table labels` — the
    text-only spatial fallback in `detect_tables_with_lines` now
    requires `config.text_fallback=true` (which `extract_text` does
    not pass) so report-style PDFs with decorative ruling lines no
    longer get their cell content emitted twice; `span_in_table` adds
    a text-match fallback to catch label spans whose font ascent
    extends slightly above the cell's ink box (issue-53-example.pdf
    F1 0.867 → 0.992).
  - `tighten cross-font glue and decimal merge for CJK + Latin
    layouts` — `cross_font_word_glue` no longer fires on a CJK ↔
    non-CJK boundary (CJK ideographs satisfy `is_alphabetic()` per
    Unicode and were being concatenated with adjacent Latin); the
    `decimal_merge` heuristic requires a column-boundary-sized gap
    (gap > 0.4 em) so per-glyph Tj operators in CJK documents stop
    mangling "2013" into "201.3" (pr-136 F1 0.709 → 0.884).
  - `narrow CJK boundary forced-space to script glyphs only` —
    `should_insert_space` now actively inserts a space at the
    CJK ↔ non-CJK boundary to match pdftotext tokenisation, but
    restricted to actual script glyphs (ideographs, kana, hangul);
    fullwidth ASCII operators like ＜ ＞ ＝ μ stay inline with
    adjacent digits/Latin so compound tokens like "60000≤Q＜80000"
    are preserved (issue-336 text quality gate stays at PASS).
  Reported by @Goldziher.

- **`extract_spans` now exposes a `merge_tm_tj_runs` opt-out
  ([#488](https://github.com/yfedoseev/pdf_oxide/issues/488))** —
  Same-line Tm+Tj runs were unconditionally batched into a single
  `TextSpan`, throwing away the per-Tm positioning that downstream
  layout-analysis code (e.g. column-aware table detection) needs.
  `SpanMergingConfig::merge_tm_tj_runs` (default `true` for backward
  compatibility) now flushes the span buffer at every Tm operator so
  callers can opt in to one span per Tm+Tj group, matching the
  granularity of `pdftotext -bbox-layout`.  Reported by @haberman.

- **`saveEncryptedToBytes` no longer panics in browser WASM
  ([#492](https://github.com/yfedoseev/pdf_oxide/issues/492))** —
  `generate_file_id` (per ISO 32000-1 §14.4) called
  `std::time::SystemTime::now()`, which is unimplemented on
  `wasm32-unknown-unknown`.  Cfg-gated so the WASM build derives the
  file identifier from `uuid::Uuid::new_v4()` only — still a unique
  opaque 16-byte ID per the spec.  Reported by @eersis-byte.

- **CJK fullwidth operator spacing in `to_markdown` / `to_html`
  ([#485](https://github.com/yfedoseev/pdf_oxide/issues/485))** —
  Four coordinated changes restore `issue-336-example.pdf` to PASS
  on all three quality gates (text, markdown, html):
  - `pipeline/converters/has_horizontal_gap` suppresses space
    insertion when one side is CJK and the other is CJK or a
    fullwidth/math operator (≤, ＜, ＞, ＝, μ, etc.), mirroring the
    text-extraction CJK-pair suppression.
  - `extract_cell_text` no longer inserts an unconditional space
    between adjacent spans on the same row of a table cell — uses
    the same gap-aware separator rules as the inline-flow path so
    multi-span cells like `60000≤Q＜80000` (rendered as 5 separate
    Tj operators) keep their compound tokens intact.
  - `consolidate_adjacent_table_fragments` (new helper in
    `spatial_table_detector`) merges vertically-adjacent tables that
    share an identical column structure.  The line-based detector
    emits one fragment per ruling-rule strip on PDFs that draw a
    horizontal rule between every pair of rows; each fragment was
    failing `is_real_grid` and falling through to paragraph flow
    with column-based reading order, producing orphan
    `<p>40000≤Q</p>` / `<p>＜55000</p>` pairs.  Consolidating before
    the filter lets the merged multi-row table survive.
  - `is_real_grid` accepts wide consolidated tables that have
    dense data rows alongside sparse header / multi-row-label rows
    — the strict 70 % dense-ratio gate was rejecting real tables
    whose column headers split across multiple visual rows.
  Score improvements on `issue-336-example.pdf`:
  text 0.612 → 0.820, markdown 0.577 → 0.863, html 0.632 → 0.646
  (all PASS their thresholds).

- **Text-only spatial table fallback for line-less tables in
  `to_markdown`
  ([#486](https://github.com/yfedoseev/pdf_oxide/issues/486)) —
  partial fix.** `extract_page_tables` now opts in to a relaxed
  text-only detection when the caller is a converter (text_fallback=
  true), with the column ceiling raised from 15 to 25 so that
  sailing-score grids with 16-18 score columns are no longer
  rejected outright.  The fragmented-table consolidation from #485
  also kicks in here, recovering most of the row labels and
  identifier columns.  `nougat_018.pdf` markdown still trails its
  threshold (0.656 vs 0.90) because the score columns themselves —
  variable-width sparse cells with parenthesised drop-scores —
  evade column detection; that is the remaining piece tracked
  separately.

- **HTML table cell rendering aligned with markdown
  ([#487](https://github.com/yfedoseev/pdf_oxide/issues/487)) —
  partial fix.** `to_html` now uses the same span-walking and
  bold/italic preservation as `to_markdown`'s
  `render_table_markdown`.  Three of four affected docs improved
  by 1-4 % Jaccard but two (nougat_018, nougat_026) still trail the
  threshold pending the table-fragmentation work above.

- **RTL inline emphasis stripping in markdown extraction
  ([#459](https://github.com/yfedoseev/pdf_oxide/issues/459))** —
  RTL detection now strips `<strong>` / `<em>` markers from
  visually-reversed runs in `to_markdown` consistently with the
  plain-text path; spec basis ISO 32000-1 §14.8.2.3.3 (Reverse-
  Order Show Strings).  46 unit tests in
  `tests/test_rtl_script_support.rs` cover the detector, BiDi
  algorithm, and inline-flow integration.

- **Multi-byte CMap parsing and array-form `beginbfrange`
  (§9.7.5)** — `beginbfrange ... endbfrange` array notation
  `<src> <src> [<dst1> <dst2> ...]` was not fully covered; the
  CMap parser now matches the spec's allowed grammar so multi-byte
  CIDs map correctly through ToUnicode CMaps.

- **`/StructTreeRoot`-only tagged PDFs (§14.7.4)** — Documents
  that declare `/StructTreeRoot` in the catalog without a
  `/MarkInfo` dictionary (PDF 1.4 documents, valid per the spec)
  now correctly use the structure tree for table-cell content
  extraction.  Resolves `/OBJR` content-item references during
  tree traversal so OBJR-referenced annotations and XObjects are
  no longer lost.

- **Indirect references in MediaBox/CropBox accessors (§7.7.3.4)**
  — Page attribute accessors now resolve `/MediaBox` and `/CropBox`
  through indirect references and the `/Pages` inheritance chain.
  This is what made the Bucket A errors in the issue 484 retest
  comment (`annotations*.pdf`, `pdfa_039.pdf`) parse successfully.

- **CTM-aware cache key for Form XObject span extraction** — Form
  XObject spans were cached by XObject reference alone, returning
  stale coordinates for the same XObject reused on multiple pages
  with different CTM transforms.  Cache key now includes the CTM
  so repeated XObjects produce correctly-positioned spans on each
  invocation.

- **`notdefrange` U+FFFD no longer blocks the CID-as-Unicode
  fallback (§9.10.2)** — Per the spec, U+FFFD (REPLACEMENT
  CHARACTER) signals "no proper Unicode mapping", so a notdefrange
  hit must not stop the priority list.  The Identity CID-as-Unicode
  fallback (Priority 3) now fires correctly for composite fonts
  whose ToUnicode CMap returns U+FFFD.

- **ToUnicode Priority-3 fallback guarded for composite fonts
  (§9.10.2)** — The CID-as-Unicode fallback is now only applied
  to fonts whose CMap is one of the predefined composite-font
  CMaps or whose CIDFont uses one of the Adobe character
  collections, matching the spec's enumeration; misapplication on
  other fonts could produce mojibake on previously-working files.

- **Reject prose / TOC / underline-annotation false-positive
  tables in `to_html` and `to_markdown`** — Wide pages of
  ordinary paragraph text were sometimes detected as multi-column
  tables: word x-positions cluster into "columns" by accident, and
  decorative horizontal rules (newsletter mastheads, annotation
  underlines, page borders) tricked the line-based detector into
  treating two adjacent lines as a header + data row.  The
  detection pipeline now applies several post-`is_real_grid`
  guards that look at the *shape* of the candidate's cell
  content rather than just its grid geometry:
  - `looks_like_prose_table` rejects a candidate when more than
    12 % of cells end with a mid-sentence `,` or `;`, more than
    25 % of cells start with a lowercase ASCII letter
    (continuation fragments like "and", "the", "to"), or more
    than 10 % of cells are pure leader dots (the `. . . . . .`
    runs in tables of contents).
  - The text-only spatial fallback and the horizontal-rule-
    bounded path both now require ≥ 3 rows of evidence.  A
    title plus a wrapped body line is the signature of prose,
    not a table; only the line-based intersection / cluster
    paths (which have authoritative visual evidence) still
    accept 2-row tables.
  - `should_insert_space` no longer forces a space at the
    CJK ↔ ASCII-punctuation boundary.  The boundary forced-
    space added in v0.3.47 was correctly inserting a space at
    "神鹰集团" + "2015" but was wrongly producing "する ."
    instead of "する." in Japanese technical text; ASCII
    clause punctuation hugs the preceding token in every
    script, so the rule is now suppressed when the
    transitioning glyph IS the punctuation.
  - `text_fallback` defaults back to `true` on
    `TableDetectionConfig`.  The new prose-shape filter
    replaces the gate-based protection added earlier in the
    cycle, so the public `extract_tables` API again detects
    line-less data tables out of the box.

### Notes

- `tests/test_corpus_extraction_quality.rs` now strips markdown
  formatting markers (`**bold**`, `*italic*`, `|` separators,
  `---|---|---` rule, `# heading`, ```` ``` ```` fences) before
  computing Jaccard against the plain-text GT — mirrors the HTML
  test's existing `strip_html` step so the score reflects text
  content rather than formatting markup.
- All 19 quality-gate Jaccard tests in
  `tests/test_corpus_extraction_quality.rs` now pass (up from
  13 at the start of this branch).  The kreuzberg issue 484
  corpus passes its F1 floor on every PDF.

### Thanks

This release was driven entirely by community bug reports and the
kreuzberg integration test feedback loop:

- @Goldziher (kreuzberg-dev) — opened #484 with a calibrated 166-PDF
  regression suite and follow-up retest comments that turned every
  remaining gap into a focused root-cause fix
- @haberman — opened #488 with a minimal Rust reproducer for the
  Tm+Tj merging issue
- @eersis-byte — opened #492 with the WASM `SystemTime` panic backtrace

## [0.3.46] - 2026-05-10

> Extraction quality, raw RGBA output, JBIG2 decode, editor fixes, and FIPS CI hardening.

### Added

- **Raw RGBA pixel buffer, SIMD downscaling, and thread-safe rendering
  ([#446](https://github.com/yfedoseev/pdf_oxide/issues/446),
  [#481](https://github.com/yfedoseev/pdf_oxide/issues/481))** —
  `page.render_pixmap()` (Python), `renderToPixmap()` (Node.js / Go),
  and `Page.RenderToRgba()` (C#) expose the premultiplied RGBA8888
  buffer directly from `tiny_skia::Pixmap::data()`, eliminating the
  encode→decode roundtrip for callers that need raw pixels (PIL,
  sharp, `System.Drawing.Bitmap`, `image.RGBA`). Downscaling is now SIMD-accelerated via
  `fast_image_resize` (ARM NEON, x86 AVX2), replacing the previous
  bilinear path. Concurrent `render_*` calls on the same
  `PdfDocument` are now safe: all rendering functions take `&PdfDocument`
  (shared reference) and all interior-mutable state is already guarded by
  per-field `Mutex`, so the FFI layer no longer produces aliased `&mut`
  references and concurrent renders run without a global serialisation
  bottleneck.
  Requested by @mara004 and @potatochipcoconut.

- **`ConversionOptions::exclude_regions` / `include_region`
  ([#484](https://github.com/yfedoseev/pdf_oxide/issues/484))** — New
  spatial filtering fields allow callers to exclude rectangular regions
  from extraction output or restrict extraction to a single bounding
  rectangle. Backed by `SpatialCollectionFiltering` trait methods
  `filter_by_rect` / `exclude_rects`.

- **`PageFontStats`
  ([#484](https://github.com/yfedoseev/pdf_oxide/issues/484))** — New
  `layout::PageFontStats` struct computed in O(n) over spans; exposes
  `dominant_em`, `dominant_line_height`, `dominant_char_width`, and
  `body_font_name`. All layout heuristics now derive absolute thresholds
  from these measurements instead of hardcoded constants, improving
  correctness across a wider range of font sizes.

### Fixed

- **JBIG2-compressed scanner PDFs render as blank pages
  ([#332](https://github.com/yfedoseev/pdf_oxide/issues/332))** —
  The pass-through `Jbig2Decoder` returned compressed bytes unchanged,
  causing a dimension mismatch and a silent image drop. Integrates
  `hayro-jbig2` v0.3 (pure-Rust, Apache-2.0 OR MIT); embedded JBIG2
  bitstreams are decoded via `hayro_jbig2::Image::new_embedded`, with
  JBIG2Globals loaded from `/DecodeParms` when present.
  `BitsPerComponent` is overridden to 8 post-decode so
  `to_dynamic_image()` does not attempt CCITT bilevel decompression of
  already-decoded pixels. Reported by @frederikhors, who also confirmed
  the original vertical-flip / glyph-substitution symptom is resolved
  in v0.3.45.

- **`add_text` on existing PDF produces blank or discarded content
  ([#483](https://github.com/yfedoseev/pdf_oxide/issues/483))** —
  `DocumentEditor::add_text` on a page of an existing PDF either blanked
  the page or (when combined with `select_pages`) silently returned the
  unmodified original. Root causes: the storage-side page-index mapping
  after `select_pages` was off by one, and `add_text` failed to preserve
  the existing content stream when writing the new text layer. Both are
  fixed; an end-to-end regression suite is added. Reported by
  @stephenjudkins.

- **Text extraction corpus quality improvements across 166 PDFs
  ([#484](https://github.com/yfedoseev/pdf_oxide/issues/484))** —
  Systematic audit driven by @Goldziher's calibrated 166-document corpus
  (the [kreuzberg](https://github.com/kreuzberg-dev/kreuzberg) test suite),
  which provides per-document ground-truth `.txt` files and a word-F1
  harness. Multiple extraction failures identified and fixed:

  - **Newline/CR-only spans treated as line breaks** — Spans consisting
    entirely of `\n` or `\r` bytes are now emitted as a single newline
    rather than verbatim byte sequences, eliminating spurious blank lines
    from some PDF generators.
  - **Annotation text double-emitted** — `append_non_widget_annotation_text`
    was called after the main span assembly pass even though
    `annotation_content_spans()` already inlined annotation `/Contents`
    into the span list. The redundant call is removed.
  - **Markup annotation `/Contents` correctly filtered** — Per ISO
    32000-1 §12.5.6.2, `/Contents` on Highlight, Underline, StrikeOut,
    Squiggly, Caret, Ink, FileAttachment, and Redact annotations is
    popup/tooltip text, not page content. These subtypes are now excluded
    from `annotation_content_spans` and `append_non_widget_annotation_text`.
  - **No space inserted between adjacent CJK characters** —
    `should_insert_space` now returns `false` when both the trailing and
    leading characters are CJK (Hiragana, Katakana, CJK Unified
    Ideographs, Hangul, CJK Extension B).
  - **Unicode ligatures preserved; adjacent CJK spans merged** — Latin
    ligatures (U+FB00–U+FB06) are now preserved in the span stream
    rather than dropped. Adjacent CJK spans from the same run are merged
    into a single span, eliminating inter-character noise.
  - **Lower→upper CID range boundary split restored** — The CID range
    boundary split now consistently applies the lower→upper ordering
    correction that was accidentally dropped; the fix propagates to
    Markdown and HTML output paths.
  - **Non-adjacent subscript/superscript spans merged** —
    `merge_sub_superscript_spans` handles spans separated by intervening
    content, using em-relative thresholds `[-0.1×em, +0.25×em]` instead
    of hardcoded absolute values so detection scales with body font size.
  - **Column-spanning decimals split at table cell boundaries** —
    Decimal numbers that span two adjacent table cells are split at the
    cell boundary rather than merged into a single token.
  - **Position-aware space insertion between adjacent MCID spans** —
    Spaces between MCID-tagged spans are inserted based on actual
    rendered x-positions rather than always or never.
  - **Boundary split on letter→digit transition only** —
    `char_widths_boundary_split` now splits only at a letter-to-digit
    boundary (e.g. `Theorem1`), removing false splits on UpperCamelCase
    terms that previously broke word-shape heuristics.
  - **Same-line threshold formula fixed** — `same_line_threshold` now
    uses `(min_fs × 1.2).max(max_fs × 0.3)`, handling mixed-size lines
    (heading + caption on the same line) without cliff effects.
  - **Bare-word identifiers and corrupt `StructTreeRoot` handled** —
    Parser now tolerates bare-word tokens as dictionary values; a
    corrupt or absent `StructTreeRoot` no longer aborts extraction.
  - **Standard-14 font matching strips `SUBSET+` prefix; accepts
    canonical PostScript aliases** — Per ISO 32000-1 §9.6.2.2 Annex D,
    standard font names are matched after stripping any `ABCDEF+` prefix.
    `HelveticaOblique` (no hyphen) is now accepted alongside
    `Helvetica-Oblique`.
  - **Explicit `/DW` tracked in `FontInfo`** — `has_explicit_dw: bool`
    added; `has_explicit_widths()` returns `true` when `/DW` is
    explicitly present, enabling correct width lookup for CIDFonts that
    declare only `/DW` (no `/W` array).
  - **CIDFont width fallback corrected** — When `/DW` is absent and a
    CID is not in the `/W` array, `get_glyph_width` now falls through to
    `default_width` rather than `cid_default_width`, matching real-world
    PDF behaviour.
  - **Word extractor honours `split_boundary_before`** — Words that
    straddle a table-cell or column boundary are no longer merged.
  - **Ligature expansion option** — `ConversionOptions` gains
    `expand_ligatures: bool` (default `false`). When enabled, Latin
    ligatures (U+FB00–U+FB06: ff, fi, fl, ffi, ffl, ſt, st) are
    expanded to component letters.
  - **Extraction warnings API** — `PdfDocument::warnings()` (clones) and
    `take_warnings()` (drains) expose non-fatal extraction warnings
    (missing MCIDs, encrypted-PDF fallback) accumulated during a run.

- **Same-line span reorder: x-gap validation guard
  ([#413](https://github.com/yfedoseev/pdf_oxide/pull/413))** —
  After the row-aware sort, mixed-baseline glyphs (superscripts,
  subscripts) could appear before their base glyphs. The
  `reorder_same_line_runs` helper now validates that a candidate run is
  horizontally contiguous before X-sorting it; runs with a large X gap
  are left in row-aware order, preventing disjoint footer/header content
  from being collapsed into a fake same-line sequence. Fixes `"8th"`
  ordering (was `"th8"`). Contributed by
  [@RolandWArnold](https://github.com/RolandWArnold) in
  [PR #413](https://github.com/yfedoseev/pdf_oxide/pull/413).

- **Layout word-merge O(n²) → O(n)** — The word-merge pass previously
  re-scanned the entire accumulator for every candidate span; it is now
  O(n) via an index map.

- **Wide spatial false-positive tables rejected via dense-row-ratio** —
  Table detection now computes the fraction of rows with dense (≥50%)
  column coverage and rejects candidates below the threshold, eliminating
  false positives on wide but sparsely populated layouts.

- **Bare-identifier lexer leniency confined to dict-value position** —
  The lexer's tolerance for bare (unquoted) name-like tokens is now
  restricted to dictionary value positions, preventing mis-tokenisation
  of content streams where the same byte sequences are valid operators.

- **Typographic Unicode spaces normalised in extracted spans** —
  Non-breaking, thin, en, em, and other Unicode space variants in span
  text are normalised to ASCII space before the word-spacing heuristics
  run, eliminating invisible gaps in the extracted output.

### Performance

- **Rendering: per-segment font re-parsing eliminated** — The text
  rasterizer no longer re-parses font data on every span segment; `Arc`
  clones across the hot render loop and redundant CJK subsetter
  invocations are also eliminated, reducing CPU time for text-heavy
  pages by 30–60%.

### Dependencies

- **`fast_image_resize` added
  ([#454](https://github.com/yfedoseev/pdf_oxide/issues/454))** —
  New dependency enabling SIMD-accelerated (ARM NEON, x86 AVX2) image
  downscaling for the raw-RGBA render path.

### CI

- **FIPS release workflow now validates on pull requests** —
  `release-fips.yml` now triggers on PRs to `main` that touch source,
  language-binding, or workflow files. The full build across all five
  platforms and all four language bindings runs without publishing,
  so the tag push is a pure deployment step after a confirmed-green PR.
- **macOS x86\_64 FIPS builds moved to free runners** — All four
  `macos-13-xlarge` (paid Intel Larger Runner, causing indefinite queue
  waits on plans without access) replaced with `macos-latest`
  (free ARM runner cross-compiling to `x86_64-apple-darwin`).
- **Cargo registry caching added to all 20 FIPS build jobs** —
  Per-target cache keys (`$runner_os-$target-fips-cargo-$lock_hash`)
  are restored before each build, substantially reducing re-run time
  on warm caches.

### Community contributors

- **[@RolandWArnold](https://github.com/RolandWArnold)** — contributed
  the same-line x-gap validation fix in
  [PR #413](https://github.com/yfedoseev/pdf_oxide/pull/413). Roland
  diagnosed that `reorder_same_line_runs` was collapsing disjoint
  footer/header spans into a fake same-line sequence and designed the
  horizontal-contiguity guard that prevents it. The fix also correctly
  handles superscript/subscript ordering (`"8th"` instead of `"th8"`).
- **[@Goldziher](https://github.com/Goldziher)** (Na'aman Hirschfeld) —
  filed [#484](https://github.com/yfedoseev/pdf_oxide/issues/484) with a
  calibrated 166-document corpus, per-document ground-truth `.txt` files,
  and a word-F1 harness, providing the systematic test bed that drove the
  bulk of the extraction improvements in this release.
- **[@stephenjudkins](https://github.com/stephenjudkins)** (Stephen
  Judkins) — filed [#483](https://github.com/yfedoseev/pdf_oxide/issues/483)
  with a minimal, precisely-scoped reproduction of the `add_text`
  regression that made the root-cause analysis straightforward.
- **[@mara004](https://github.com/mara004)** and
  **[@potatochipcoconut](https://github.com/potatochipcoconut)** —
  requested the raw RGBA pixel buffer API in comments on
  [#325](https://github.com/yfedoseev/pdf_oxide/issues/325) with clear
  use cases across PIL, sharp, `System.Drawing.Bitmap`, and
  Go's `image.RGBA`, and engaged on the pixel-format details (premultiplied
  vs straight alpha, tiny-skia format constraints) that shaped the final
  API design.
- **[@frederikhors](https://github.com/frederikhors)** — reported the
  JBIG2 blank-page symptom in a comment on
  [#332](https://github.com/yfedoseev/pdf_oxide/issues/332) and
  confirmed that both the JBIG2 fix and the earlier vertical-flip
  regression are resolved.

## [0.3.45] - 2026-05-07

> legacy-crypto gate, FIPS RSA-PKCS#1 v1.5, CJK font subsetter fix, and render_page_fit precision.

### Fixed

- **CJK OTF (CFF) font subsetter corrupts glyph order
  ([#449](https://github.com/yfedoseev/pdf_oxide/issues/449))** —
  OTF fonts with CFF outlines (SFNT magic `OTTO`) were embedded as
  `FontFile2 / CIDFontType2` (the TrueType path), causing PDF readers
  to misparse the CFF data and render wrong glyphs. Writer now detects
  CFF magic post-subsetting and emits the correct PDF object graph:
  `FontFile3` (with `/Subtype /CIDFontType0C`) + `CIDFontType0` (no
  `CIDToGIDMap`).
- **`AwsLcProvider::verify_rsa_pkcs1v15` now fully implemented
  ([#475](https://github.com/yfedoseev/pdf_oxide/issues/475))** —
  Changed `SignatureVerifier::verify_rsa_pkcs1v15` to accept the raw
  message bytes (consistent with `verify_rsa_pss` / `verify_ecdsa`).
  Under the default `RustCryptoProvider` the hash is now computed
  inside the trait implementation. Under `AwsLcProvider` (FIPS) the
  new call path uses aws-lc-rs's `RSA_PKCS1_2048_8192_SHA{256,384,512}`
  verifiers — RSA-PKCS#1 v1.5 signature verification now works under
  FIPS instead of returning `SignerVerify::Unknown`.
- **`render_page_fit` produces images smaller than the requested box
  ([#480](https://github.com/yfedoseev/pdf_oxide/issues/480))** —
  Integer-DPI conversion via `floor()` lost up to 3 pixels from the
  constrained dimension (e.g. a 1040 px fit yielded 1037 px on Letter).
  The renderer now computes a float scale directly (`fit_px / page_pt`)
  and stores it in the crate-private `RenderOptions::scale_override`
  field, bypassing the DPI round-trip entirely. The constrained
  dimension is now exact for all integer pixel inputs. Reported by
  @gevorgter.

### Added

- **`legacy-crypto` compile-time feature flag (default-on)
  ([#230](https://github.com/yfedoseev/pdf_oxide/issues/230))** —
  New default-on Cargo feature that gates MD5 key-derivation and RC4
  cipher support for PDF Standard Security R≤4 documents. Downstream
  crates that must not load legacy cryptography can opt out with
  `default-features = false`; they will receive a clear
  `Error::InvalidPdf` instead of silently accepting RC4/MD5-encrypted
  PDFs. The `md-5` crate is now an optional dependency gated behind
  this feature. RC4 (pure Rust, no crate) is also disabled: both
  `RustCryptoProvider::rc4()` and `rc4_crypt_impl` are compiled out,
  and the provider returns `AlgorithmNotPermitted` at runtime when the
  feature is absent. Phase A of Issue #230.

### Changed

- **Stub parity gate for Python wheels
  ([#464](https://github.com/yfedoseev/pdf_oxide/issues/464))** —
  `rylai.toml` now uses `--features python` only (matching the released
  wheel) so generated `.pyi` stubs no longer include symbols from
  `office` or other optional features. A new CI step
  (`Verify stub symbol parity`) checks that every stub symbol exists in
  the installed wheel.
- **TypeScript 6 + @types/node 25 upgrade for JS bindings
  ([#438](https://github.com/yfedoseev/pdf_oxide/issues/438),
  [#440](https://github.com/yfedoseev/pdf_oxide/issues/440))** —
  JS dev dependencies bumped to TypeScript `^6.0.3` and `@types/node`
  `^25.6.0`. `tsconfig.json` gains `"types": ["node"]` (required by
  @types/node 25's ambient-global model) and `"ignoreDeprecations": "6.0"`
  (to acknowledge the TS6-deprecated `moduleResolution: node` — full
  migration to `node16` deferred until the import-path audit is done).

## [0.3.44] - 2026-05-05

> Pluggable cryptographic provider — FIPS 140-3 compliance for
> government / regulated deployments.

### Highlights

- **`pdf_oxide::crypto::CryptoProvider` trait** — new abstraction
  that decouples PDF encryption and signature paths from any one
  cryptography crate. Two providers ship out of the box:
  - **`RustCryptoProvider`** (default): pure-Rust stack as before
    (`sha2`, `aes`, `rsa`, `p256`, `p384`, `getrandom`, `md-5`,
    `sha1`). Permits every algorithm PDF specs reference, including
    the legacy MD5+RC4 path required by ISO 32000-1 R≤4 documents.
  - **`AwsLcProvider`** (opt-in via `--features fips`):
    backed by `aws-lc-rs`, FIPS 140-3 validated since 2024. Refuses
    MD5 / SHA-1-for-signing / RC4 with `Error::AlgorithmNotPermitted`
    and a clear remediation message.
- **Single source of randomness.** `src/encryption/algorithms.rs`'s
  former `SHA-256(uuid_v4 || timestamp_ns || …)` cascade is replaced
  with `crypto::active().random_bytes()` — under the default
  provider this is `getrandom::fill()` (OS entropy pool); under FIPS
  it's `aws_lc_rs::rand::SystemRandom`. Cryptographically suitable
  for AES-256 file keys and salts; auditable.
- **Closes [#236](https://github.com/yfedoseev/pdf_oxide/issues/236).**

### Architecture

Three sub-traits compose into `CryptoProvider`:

- `Hasher` — incremental hashing (`update` / `finalize`).
- `SymmetricCipher` — AES-128/256-CBC (PKCS#7 + no-padding) and RC4.
- `SignatureVerifier` — RSA-PKCS#1-v1.5, RSA-PSS, ECDSA P-256/P-384.

Plus an opaque `Signer` handle so HSM / PKCS#11 / Cloud KMS
backends can plug in via `SigningKeyMaterial` (which is
`#[non_exhaustive]` — future variants for HSM slots etc. are not
breaking changes).

The `is_legacy_allowed()` policy bit lets each provider declare
whether MD5 / SHA-1-sign / RC4 are permitted. PDF Standard Security
R≤4 documents are gated at `EncryptionHandler::new`: under a FIPS
provider they fail with a remediation message ("re-encrypt at R=6
or build pdf_oxide without the 'fips' feature so the default
'rust-crypto' provider stays active") rather than panic
deep inside the cipher path.

### Usage

```rust
use std::sync::Arc;
use pdf_oxide::crypto::{set_provider, AwsLcProvider};

set_provider(Arc::new(AwsLcProvider::new()))?;
let doc = pdf_oxide::PdfDocument::open("encrypted-r6.pdf")?;
```

See `docs/CRYPTO_PROVIDERS.md` for the algorithm coverage matrix,
custom-provider walkthrough (sovereign-jurisdiction algorithms,
HSMs), and the legacy-PDF policy table.

### CI

- New `fips` job in `.github/workflows/ci.yml` builds with
  `--features fips`, runs the 11-test AwsLcProvider suite
  including a `cross_provider_aes_compat` check that asserts the
  FIPS and rust-crypto AES paths produce byte-identical output, and
  enforces clippy `-D warnings` under the FIPS feature.

### Release

- New `.github/workflows/release-fips.yml` workflow (manually
  triggered) builds and publishes parallel FIPS distributions on
  every package index, all from the same Rust source compiled with
  `--features fips` so each binary contains only AWS-LC's
  FIPS-validated module:

  | Ecosystem | Package | Install |
  |---|---|---|
  | PyPI | `pdf_oxide_fips` | `pip install pdf_oxide_fips==0.3.44` |
  | npm | `pdf-oxide-fips` | `npm install pdf-oxide-fips@0.3.44` |
  | NuGet | `PdfOxide.Fips` | `dotnet add package PdfOxide.Fips --version 0.3.44` |
  | Go | `github.com/yfedoseev/pdf_oxide/go-fips` | `go get github.com/yfedoseev/pdf_oxide/go-fips@v0.3.44` |

  Platform matrix in v0.3.44 (every binding × every platform):

  | Platform | Python | npm | NuGet | Go |
  |---|:---:|:---:|:---:|:---:|
  | Linux x86_64 | ✅ | ✅ | ✅ | ✅ |
  | Linux aarch64 | ✅ | ✅ | ✅ | ✅ |
  | macOS x86_64 | ✅ | ✅ | ✅ | ✅ |
  | macOS arm64 | ✅ | ✅ | ✅ | ✅ |
  | Windows x86_64 | ✅ | ✅ | ✅ | ✅ |

  All distributions move in lockstep with the regular release —
  FIPS and default variants of the same release tag are byte-equal
  in their non-crypto code paths. Per-platform smoke tests in the
  workflow confirm the FIPS provider is reachable AND
  `crypto_use_fips()` (or equivalent) flips the active provider
  as expected — catches API mismatches before publishing.

  Why `pdf_oxide_fips` (underscore) for Python: PyPI normalizes
  hyphens / underscores to the same canonical form per PEP 503
  (`pip install pdf_oxide_fips` and `pip install pdf-oxide-fips`
  resolve to the same package). Using underscore in `pyproject.toml`
  makes the wheel filename and the `import pdf_oxide` path
  identical to the default distribution — only the package name
  differs.

  Why parallel distributions instead of `pip install pdf_oxide[fips]`:
  Python extras (PEP 508) can add Python dependencies but cannot
  swap the compiled `.so` baked inside a wheel. The industry
  pattern (cryptography, pyOpenSSL) ships separate FIPS
  distributions; we follow suit.

  Why a `go-fips` submodule path: Go modules are import-path-bound,
  so users pick at `go get` time:
  ```
  go get github.com/yfedoseev/pdf_oxide/go            # default
  go get github.com/yfedoseev/pdf_oxide/go-fips       # FIPS
  ```
  Both submodules re-export the same Go API; only the linked native
  static lib differs.

### Fixes

- **Restore `manylinux_2_28` glibc floor for Python wheels.** 0.3.42 and
  0.3.43 published only `manylinux_2_35` Linux glibc wheels because the
  release workflow ran `maturin build` directly on `ubuntu-latest`
  (Ubuntu 24.04, glibc 2.39), letting the runner's glibc set the wheel
  tag. That excluded Amazon Linux 2023 / AWS Lambda Python (glibc 2.34),
  RHEL 8, Ubuntu 20.04 and Debian 11 — pip rejected the wheel and fell
  back to a source build that OOM-killed `rustup-init` inside the Lambda
  build container. Reported by @potatochipcoconut on
  [PR #463](https://github.com/yfedoseev/pdf_oxide/pull/463#issuecomment-4376490292).
  Both `release.yml` (default wheels) and `release-fips.yml`
  (`pdf_oxide_fips` wheels) now build the Linux glibc wheels via
  `PyO3/maturin-action` inside the `manylinux_2_28` container, and a CI
  guard step fails the job if a `manylinux_2_28` wheel is not produced
  for either Linux target — preventing this regression from recurring.
  The 0.3.21 baseline (originally added in #284) is restored.

### Performance — `extract_pages_to_bytes` 12–54× faster

Extraction of page ranges from large PDFs is now bound by
serialisation work instead of redundant document rebuilds and tree
walks. Closes [#474](https://github.com/yfedoseev/pdf_oxide/issues/474),
reported by community contributor
[@potatochipcoconut](https://github.com/potatochipcoconut),
whose careful root-cause writeup (chunk-by-chunk timings, comparison
against PyMuPDF's `doc.select()`, and a profiling-grade reproduction
case from an AWS Lambda IDP pipeline) made this fix possible.

Measured on the public 1112-page / 38 MB *Artificial Intelligence — A
Modern Approach* corpus (`pdfs_slow2/`) on an idle laptop:

| Workload | 0.3.43 | 0.3.44 | Speedup |
|---|---|---|---|
| `extract_pages_to_bytes(0..300)` | 7301 ms / 36 MB out | **382 ms / 12 MB out** | **19×** + 3× smaller |
| `extract_pages_to_bytes(0..50)`  | 7983 ms / 36 MB out | **155 ms / 4 MB out**  | **51×** + 9× smaller |
| Sequential 23 × 50-page chunks   | ~3 min               | **1542 ms total**       | ~120× |

Extrapolating to the reporter's 12k-page / 50 MB document chunked
into five 3000-page slices: an AWS Lambda invocation that previously
timed out at 900 s after two chunks now finishes the entire
five-chunk batch in roughly 30 s.

#### Root causes

All in `src/editor/document_editor.rs` + `src/document.rs`:

1. **Triple full-document rewrite.** `extract_pages_to_bytes`
   serialised the whole doc, re-parsed the bytes, removed pages
   one at a time, and serialised again — three full passes when
   one would do. Replaced with a non-mutating in-place trimmed
   `page_order`, restored after the save (even on `Err`).
2. **Garbage collector walked the original page tree.** The
   trimmed `/Pages` dict was rebuilt locally inside
   `write_full_to_writer`, but `collect_reachable_ids()` started
   its BFS from the *unmodified* catalog and pulled in every
   dropped page's resources — so the output never shrank no
   matter how few pages were kept. Fixed by staging the trimmed
   `/Pages` dict in `modified_objects` before the save; the
   GC walker already prefers staged dicts over source.
3. **`get_page_ref(i)` in a 0..n loop is O(n²).** Each call walks
   the page tree from the root and stops at the i-th leaf, so
   collecting all n leaf refs walks 1 + 2 + … + n nodes. New
   helper `PdfDocument::all_page_refs()` does it in one DFS.
   The flat-tree common case (root `/Pages` whose `/Count`
   matches `Kids.len()`) reads the ref array straight out of
   `/Kids` without touching individual leaves at all.

The same n² loop pattern was lurking in four other call sites
on the reporter's hot path (their pipeline does PDF/A validate +
convert before the chunked extract). All five collapsed to a
single `all_page_refs()` call:

- `src/outline.rs` — `find_page_index` (O(n²) per outline
  entry → O(n³) on documents with bookmarks).
- `src/editor/document_editor.rs` line ~4275 — page-ref → index
  map for partial form-flatten.
- `src/editor/document_editor.rs` line ~4505 — same map for
  `get_form_fields()`.
- `src/compliance/validators.rs` — `validate_fonts`
  (`doc.validate_pdf_a('2b')`).
- `src/compliance/converter.rs` — per-page `/AA` strip
  (`doc.convert_to_pdfa('2b')`).

#### New API

Two additions, both directly requested by @potatochipcoconut in
#474; both available in Rust and Python (the other bindings can
be added on demand):

```python
# Batch extraction — same single-call efficiency, ergonomic for
# the chunked-for-OCR / chunked-for-S3 pattern.
chunks = doc.extract_page_ranges_to_bytes(
    [(0, 3000), (3000, 6000), (6000, 9000), (9000, 12000)]
)

# In-place selection — equivalent to PyMuPDF's doc.select(...).
# After this call, the document holds only the listed pages,
# in the order given. doc.save() / doc.save_to_bytes() then
# emit only those pages with garbage-collected resources.
doc.select_pages([1, 4, 7, 99])
```

#### Known limitation

PDFs whose `/Pages` root publishes shared `/Resources` used by
*all* leaf pages (typical of high-resolution book scans, atypical
of office documents with subset fonts) still produce full-size
chunk output: GC correctly preserves resources reachable from
kept pages, and a single shared resource pool stays reachable as
long as any kept page references it. The principled fix is
per-page resource sub-setting — parsing each kept page's content
stream to determine which fonts / XObjects are actually used and
emitting a minimal `/Resources` for that page. That is a feature,
not a bug fix, and is deferred from this release. The wall-clock
speedup (12–54×) holds regardless.

### Tests

- 5050 lib tests pass under `--features python,fips`
  (5039 default + 11 FIPS-only).
- 119 encryption tests still pass byte-equal post-rewire to the
  trait.
- 69 signatures tests still pass byte-equal post-rewire.
- Hash vectors validated against NIST FIPS 180-4 for SHA-256/384/512
  and RFC 1321 / 3174 for MD5 / SHA-1.
- New regression tests cover the issue #474 workflow:
  `test_extract_pages_chunked_sequential` (4 sequential chunks
  on the same `DocumentEditor`, source observably unchanged
  between calls), `test_extract_pages_non_sequential`
  (out-of-order indices `[3, 0, 4]`),
  `test_extract_page_ranges_to_bytes_batch`,
  `test_select_pages_in_place`, and
  `test_select_pages_out_of_range`.

### Known follow-ups (v0.3.45)

- **`AwsLcProvider` signing wiring** — signing calls are currently
  routed to `RustCryptoProvider`. Full AWS-LC signing integration
  lands in v0.3.45.
- **musllinux Python wheels for the FIPS variant** — FIPS musllinux
  wheels (Alpine / musl libc) require a musl-targeted
  `aws-lc-fips-sys` build; work in progress.

## [0.3.43] - 2026-05-03

> Cross-binding parity, WASI build target, and a basket of issue fixes.

### Highlights

- **`render_page_fit()` now ships in all five bindings** (Rust core +
  Python, Node.js / TypeScript, C#, Go). Picks the largest DPI such
  that both rendered dimensions fit inside a target pixel box,
  preserving aspect ratio. No more "what DPI hits 1024×768?" math
  on the caller's side. Fixes [#441](https://github.com/yfedoseev/pdf_oxide/issues/441),
  closes [#448](https://github.com/yfedoseev/pdf_oxide/issues/448).
- **Idiomatic page iteration parity across bindings.** Rust gets
  `page_indices()`, Python gets `.pages`, Node.js gets
  `[Symbol.asyncIterator]` (the sync `[Symbol.iterator]` was already
  there). C# `Pages` and Go `Pages()` were already shipped. Closes
  [#447](https://github.com/yfedoseev/pdf_oxide/issues/447).
- **WASI build target** — `cargo build --target wasm32-wasip1` now
  builds the lib cleanly on stable Rust. Unblocks @RALaBarge's
  external `pdf-oxide-wasi` stdin→stdout wrapper and any other
  consumer wanting to embed pdf_oxide in a sandboxed WASI runtime.
  CI now gates that the WASI build stays green. Closes
  [#214](https://github.com/yfedoseev/pdf_oxide/issues/214).
- **Spurious-table fix on dense word grids** — Roland's #405 lands
  via cherry-pick. A new `has_split_modal_column_groups` validator
  inspects the column co-occurrence graph across modal rows and
  rejects candidates whose populated columns split into two or more
  disconnected components — the signature of two adjacent text
  flows mis-clustered as one table. Composes cleanly with v0.3.42's
  `Table::is_real_grid` filter. Validated against the 86-PDF
  cross-build corpus: 888 / 888 byte-equal — zero observable change
  on common documents, the gate's value is in the safety net for
  adversarial cases.

### Fixes

- **#456** — `PdfDocument::open(path)` now populates `source_bytes`,
  unblocking `convert_to_pdf_a()`, the C FFI `pdf_document_get_source_bytes`,
  and any other API that re-reads the in-memory copy. Path-loaded
  documents previously got an empty `Vec<u8>` and hit
  `"Invalid PDF header: File is empty (0 bytes read)"` from the
  PDF/A converter. Reported by @potatochipcoconut on PR #445.
- **#451** — Standard14 PostScript fonts with no open-source
  equivalent (`Symbol`, `ZapfDingbats`) are now downgraded from
  hard `FontNotEmbedded` errors to a new `KnownUnembeddableFont`
  warning during PDF/A conversion. A document that's otherwise
  compliant no longer fails solely because of one symbolic font.
- **#395** — closed; verified the off-by-one C# `ExceptionMapper`
  fix in v0.3.38 actually resolves the reported `RenderPage` →
  `SignatureException [8500]`. Added a Rust regression test that
  opens @gevorgter's exact reproducer PDF and asserts `render_page`
  succeeds against the reporter's document in the private corpus.
- **#462** — dropped the `scripts/modernize_stubs.py` post-processor
  and the `python_version = "3.8"` setting from `rylai.toml`. Rylai's
  default already emits PEP-585 / PEP-604 syntax with
  `from __future__ import annotations` at the top, so post-processing
  was duplicate work in opposite directions. Runtime support for
  Python 3.8/3.9 is unaffected — `.pyi` stubs are type-checker
  artifacts, never imported at runtime. Reported by @monchin with a
  clean diagnosis of the root cause.

### Behavior changes

- `PdfDocument::open(path)` now reads the file once into memory
  rather than streaming via `BufReader<File>`. The doc comment
  already promised "Reads the entire file into memory"; this makes
  it true. Memory usage on `open()` is now equivalent to
  `from_bytes(std::fs::read(path)?)`. Required by #456; the
  streaming reader was a partial optimisation no caller could rely
  on (every code path that touched `source_bytes` already required
  the in-memory copy).
- `PdfReader` enum collapsed to a single in-memory variant —
  removed unused `File` variant. `std::io::{Read, Seek, BufRead, …}`
  imports are no longer cfg-gated, which is what unblocked the
  wasm32-wasip1 build target.

### Dependencies

- Batch-applied 9 dependabot bumps onto `release/v0.3.43`:
  CI workflows (`golangci-lint-action` v7→v9, `setup-go` 5.5→6.4,
  `setup-node` 4.4→6.4, `github-script` SHA refresh,
  `scorecard-action` 2.4.0→2.4.3), Go (`testify` 1.8→1.11 — was
  declared but unimported, dropped entirely), JS (`rimraf` 5→6 —
  `@types/node` deferred to a follow-up after a TypeScript-strict
  shake-out), Python (`onnx` ≥1.14→≥1.19.1).
- The RustCrypto 0.8 stack (`pkcs8 0.11`, `spki 0.8`, `der 0.8`,
  `digest 0.11`, `crypto-common 0.2`, `block-buffer 0.12`) stays
  pinned — `rsa 0.10` and `p256/p384 0.14` are still RC upstream.
  See the existing pin note at `Cargo.toml:185-187`.

### Internal

- New `wasm32-wasip1` build smoke check in `.github/workflows/ci.yml`
  alongside the existing `wasm32-unknown-unknown` job.
- Regenerated SBOMs (`pdf_oxide_cli/sbom.cdx.json`,
  `pdf_oxide_mcp/sbom.cdx.json`) for 0.3.43.
- New regression tests:
  - `tests/test_issue_456_path_open_source_bytes.rs`
  - `tests/test_issue_447_page_indices.rs`
  - `tests/test_issue_395_render_page.rs`
- New unit tests on `compliance::converter::downgrade_known_unembeddable_fonts`.

### Validation

86-PDF stratified corpus comparison (academic, mixed, forms,
government, newspapers, theses, plus the three #211 fixtures), 888
sampled `(pdf, page, method)` triples across `extract_text`,
`to_plain_text`, `to_markdown`, `to_html`:

- v0.3.43 vs v0.3.42 — **888 / 888 byte-equal, zero deltas**
- v0.3.43 vs PyPI v0.3.41 — 860 equal, 28 reorder/de-dup, 0 real
  content losses (same profile as v0.3.42's regression report)

### Community contributors

This release exists because of the community. Special thanks to:

- **[@RolandWArnold](https://github.com/RolandWArnold)** — landed
  the spurious-table fix in [#405](https://github.com/yfedoseev/pdf_oxide/pull/405).
  After iterating away from an earlier density-gate framing, the
  shipped form is `has_split_modal_column_groups`: a connected-
  component check on the column co-occurrence graph across modal
  rows that flags two-flow grids the regular-row-ratio gate
  accepts. Roland's doc-comment explicitly flags it as a heuristic,
  making it easy to revisit later. The fix composes with v0.3.42's
  struct-tree-aware reading-order rewire without any merge conflict.
- **[@RALaBarge](https://github.com/RALaBarge)** — built an
  external WASI binary wrapper for pdf_oxide
  ([pdf-oxide-wasi](https://github.com/RALaBarge/pdf-oxide-wasi))
  and reported in [#214](https://github.com/yfedoseev/pdf_oxide/issues/214)
  that it required nightly Rust because of an internal
  `ceil_char_boundary` call. That call was already removed; this
  release fixes the second hidden blocker (cfg-gated `std::io`
  imports) and adds CI gating so the WASI target stays green.
- **[@gevorgter](https://github.com/gevorgter)** — flagged two
  rendering-area gaps: the C# binding's misleading
  `SignatureException` on `RenderPage` ([#395](https://github.com/yfedoseev/pdf_oxide/issues/395),
  fixed in v0.3.38, regression-guarded here) and the lack of a
  pixel-dimension render API ([#441](https://github.com/yfedoseev/pdf_oxide/issues/441),
  closed by `render_page_fit` shipping in all five bindings).
- **[@potatochipcoconut](https://github.com/potatochipcoconut)** —
  surfaced the `convert_to_pdf_a` failure on path-loaded documents
  while testing PR #445; the investigation traced it to the empty
  `source_bytes` field and produced the one-line fix in this
  release ([#456](https://github.com/yfedoseev/pdf_oxide/issues/456)).
- **[@monchin](https://github.com/monchin)** — pointed out
  ([#462](https://github.com/yfedoseev/pdf_oxide/issues/462)) that
  `scripts/modernize_stubs.py` was redundant work because rylai itself
  controls the typing flavour via its `python_version` setting, and
  noted that `office`/`barcodes`/`ocr` feature alignment between
  `rylai.toml` and the released wheel is worth a follow-up. The
  cleaner stub pipeline ships in this release.

## [0.3.42] - 2026-05-02

> Text-extraction reading-order rewire — fixes [#211](https://github.com/yfedoseev/pdf_oxide/issues/211)
> and closes the [#457](https://github.com/yfedoseev/pdf_oxide/issues/457) refactor.

### Highlights

- `extract_words` and `extract_text_lines` now honor the structure tree
  on tagged PDFs (per ISO 32000-1:2008 §14.7 / §14.8.2.3) instead of
  applying XY-Cut block partitioning. On the three #211 fixtures from
  pdfplumber's public test corpus this restores correct reading order
  for centered titles above body text (Quebec municipal minutes case)
  and stops splitting prose lines across phantom column gutters in
  form-style layouts (US child-welfare report case).
- Spurious markdown / HTML tables on form-style layouts (label-colon-
  value pairs) are gone — spatial table detection is now gated on a
  real-grid validator (≥2 rows × ≥2 cols, ≥50% of rows with at least
  two non-empty cells).
- New `include_artifacts` kwarg on `extract_words` /
  `extract_text_lines` (Python) gates the spec-correct behavior of
  excluding `/Artifact`-tagged content (running headers, footers,
  page numbers, watermarks; ISO 32000-1:2008 §14.8.2.2.1).
  **Default is `True`** — preserves pre-0.3.42 behavior so existing
  scripts don't lose content. Pass `include_artifacts=False` to
  opt into the spec-correct exclude. The default may flip in a
  future major release once the artifact-detection heuristic is
  hardened against false positives on docs whose body text recurs
  across pages.
- The default API surface is now knob-free: `region`,
  `word_gap_threshold`, `line_gap_threshold`, `profile` are deprecated
  on `extract_words` / `extract_text_lines` (Python). They still work
  but emit `DeprecationWarning`; they will move to a separate
  `extract_*_advanced` surface in a future release.
- ~6× faster on `extract_words` / `extract_text_lines` because the
  XY-Cut partition is no longer in the hot path.

### Fixes

- **#211 — `extract_words` / `extract_text_lines` produce wrong reading
  order on tagged PDFs.** Headings and prose lines that XY-Cut had
  moved out of position now appear where the document author marked
  them via the `/StructTreeRoot` MCID order. Reported by @ankursri494
  against pdfplumber's `pdf_structure.pdf`, `2023-06-20-PV.pdf`, and
  `150109DSP-Milw-505-90D.pdf` test fixtures.

### Behavior changes

- `extract_words(page)` / `extract_text_lines(page)` gain an
  `include_artifacts` kwarg (default `True` — backward-compatible).
  Pass `include_artifacts=False` to drop spans tagged as artifacts
  per ISO 32000-1:2008 §14.8.2.2.1. Word counts on documents with
  running headers / footers will decrease in that mode.
- Multi-column reading-order detection on untagged PDFs is now
  conservative: column-aware mode opts in only when the page
  presents ≥3 distinct vertical gutters, each ≥`median_char_width × 4`
  wide, with text on both sides. 1- and 2-column synthetic layouts
  default to row-aware top-to-bottom ordering — matches pdfplumber.
  Tagged multi-column PDFs are unaffected: they reach the column-aware
  path via the structure tree.
- `to_markdown(page)` / `to_html(page)` no longer emit `<table>` for
  layout-only structures detected by the spatial heuristic. Real
  tables (`<Table>` in the struct tree, or grids ≥2×2 with ≥50% of
  rows populating ≥2 cells) still render as tables.

### Refactor #457 — internal

- New `pdf_oxide::pipeline::page_reading_order(doc, page)` helper:
  single source of truth for canonical reading-order span sequence.
  Tagged + struct tree (no `/Suspects`) → walks the tree; otherwise
  → geometric top-to-bottom + y-tolerance. Companion variant
  `page_reading_order_no_artifacts` strips spans tagged as
  `/Artifact` for the spec-correct exclude case.
- `extract_words_with_thresholds` and
  `extract_text_lines_with_thresholds` delegate through the helper
  for the default code path (artifacts retained). New
  `extract_words_with_thresholds_no_artifacts` and
  `extract_text_lines_with_thresholds_no_artifacts` surfaces are
  available for the spec-correct artifact-excluded behavior. The
  `profile=Some(...)` path retains its previous XY-Cut behavior
  pending the planned removal of the `profile` kwarg.
- `GeometricStrategy` now defaults to row-aware top-to-bottom ordering;
  column-aware mode gated by the strict multi-column criterion above.
- `Table::is_real_grid()` introduced as the real-table validator;
  `extract_page_tables` filters the spatial heuristic's output through it.

### Validation

75-PDF stratified-sample corpus (academic, mixed, forms, government,
newspapers, theses, plus the three #211 fixtures) compared between
0.3.41 and 0.3.42 across all eight extraction methods on the first
3 pages of each PDF — 1592 comparisons total. **Zero content
regressions**: every word the baseline extracted is also extracted
by 0.3.42; only ordering / line-grouping / table-rendering changed.

### Dependencies

- **#453** — drop the unused `lzw` direct dependency. `LzwDecoder`
  already routed through `weezl` plus a custom fallback; the `lzw`
  crate was declared in `Cargo.toml` but never imported. Silences
  RUSTSEC-2020-0144 (unmaintained advisory) for downstream cargo-deny
  consumers as a side-effect.
- **#454 (partial)** — `cargo update` lockfile refresh: `fax 0.2.6 → 0.2.7`,
  `imageproc 0.26.1 → 0.26.2`, `js-sys` / `web-sys` `0.3.95 → 0.3.97`,
  `pdfium-render 0.9.0 → 0.9.1`, `rustls 0.23.39 → 0.23.40`,
  `wasm-bindgen` family `0.2.118 → 0.2.120`, plus 12 other transitive
  patch / minor bumps. The remaining major-version items in #454
  (RustCrypto 0.8 stack — `pkcs8 0.11`, `spki 0.8`, `der 0.8`,
  `digest 0.11`, `crypto-common 0.2`, `block-buffer 0.12`) stay
  pinned: `rsa 0.10` and `p256 0.14` / `p384 0.14` are still RC
  upstream as of 2026-04 (see the existing pin note in
  `Cargo.toml:185-187`).

### Community contributors

This release exists because of the community. Special thanks to:

- **[@ankursri494](https://github.com/ankursri494)** — reported
  [#211](https://github.com/yfedoseev/pdf_oxide/issues/211) with three
  carefully chosen pdfplumber-corpus fixtures (`pdf_structure.pdf`,
  `2023-06-20-PV.pdf`, `150109DSP-Milw-505-90D.pdf`) that isolate three
  distinct failure modes — wrong reading order on tagged PDFs, dropped
  document headings, and prose-line splits at form gutters. They also
  kept the issue alive through two rounds of "is this still broken on
  the latest version?", which forced the deeper investigation that
  ultimately exposed the architectural gap behind #457. Without that
  persistence and that specific repro set, this rewire would not have
  shipped.
- **[@lingcoder](https://github.com/lingcoder)** — flagged the
  unmaintained `lzw` advisory in
  [#453](https://github.com/yfedoseev/pdf_oxide/issues/453) with a
  precise pointer to RUSTSEC-2020-0144 and the `weezl` migration
  path; the investigation surfaced that the dep was unreferenced
  entirely, turning it into a one-line cleanup.

## [0.3.41] - 2026-04-29

> Real PDF/A conversion, LaTeX symbolic-font glyph rendering fix, and
> image deduplication — all 7 bindings.

### Community contributors

This release exists because of the community. Special thanks to:

- **[@FireMasterK](https://github.com/FireMasterK)** — reported
  [#307](https://github.com/yfedoseev/pdf_oxide/issues/307) with a
  precise reproduction case: a LaTeX-generated PDF where accented characters
  and ligatures (ú, á, fi) rendered as blank gaps across all pages. The report
  identified the exact document class (DC/EC TrueType fonts with Mac Roman
  cmap, no `/Encoding` dict), which made the root cause in
  `render_cid_direct()` straightforward to isolate and fix.

- **[@sparkyandrew](https://github.com/sparkyandrew)** — followed up on
  [#425](https://github.com/yfedoseev/pdf_oxide/issues/425) with
  [#443](https://github.com/yfedoseev/pdf_oxide/issues/443), noticing that
  the output PDF was 2.32 MB when the two source images summed to under
  1.6 MB — even after the #425 image-pipeline fix. That single observation
  pinpointed the missing XObject deduplication: the same image data encoded
  twice produced two independent compressed streams. Fixed.

- **[@potatochipcoconut](https://github.com/potatochipcoconut)** —
  [#418](https://github.com/yfedoseev/pdf_oxide/issues/418), the original
  PDF/A binding-completeness report that drove the full implementation in
  [#442](https://github.com/yfedoseev/pdf_oxide/issues/442).
  `convert_to_pdf_a()` existed in Rust but was a no-op: it recorded actions
  and returned success while leaving the document bytes untouched. The report
  surfaced this silently-broken state across all seven bindings.

- **[@nickpetrovic](https://github.com/nickpetrovic)** — filed
  [#444](https://github.com/yfedoseev/pdf_oxide/issues/444) with a
  precise four-row reproduction table showing ligature glyphs in subset
  Calibri fonts decoded to wrong Unicode codepoints (`ti`→`O`, `tf`→`[`,
  `ft`→`e`). The report included the exact PDF and the per-font-subset
  mapping failures, which led directly to the ICCBased color-space warn
  spam fix and the rowspan-label reading-order scramble fix.

- **[@RubberDuckShobe](https://github.com/RubberDuckShobe)** — reported
  [#450](https://github.com/yfedoseev/pdf_oxide/issues/450): any PDF
  containing a PNG with an alpha channel showed a diagonal stripe through
  the image. A minimal reproduction confirmed the bug was reproducible
  across Acrobat, Preview, and browser PDF viewers. The report made the
  scope unambiguous — every image with transparency was affected — and
  led directly to the missing `DecodeParms` fix in `build_soft_mask_dict()`.

- **[@truffle-dev](https://github.com/truffle-dev)** — first code
  contribution to the project: completed the CLI output-path fix for
  [#412](https://github.com/yfedoseev/pdf_oxide/issues/412) in
  [#452](https://github.com/yfedoseev/pdf_oxide/pull/452). The original
  audit in #412 covered all 11 CLI commands with exact line references and
  two proposed design options; the PR was clean on first submission. Picks
  up the four commands (`crop`, `decrypt`, `delete`, `reorder`) missed by
  the earlier partial fix, and also enforces `-o/--output` for `merge`
  instead of silently defaulting to the first input's directory.

### Scope at-a-glance

- **Real PDF/A conversion** — XMP metadata stream, `pdfaid:part`/`conformance`
  identification, OutputIntents (sRGB), language tag, JavaScript removal;
  all 7 bindings (#418, #442).
- **Symbolic TrueType glyph rendering** — non-ASCII bytes (ú=0xFA, á=0xE1,
  fi=0x85) in DC/EC-style LaTeX fonts with Mac Roman cmap no longer
  suppressed as spaces (partially fixes #307; follow-up cases reported
  by FireMasterK on 2026-04-29 remain open).
- **Image XObject deduplication** — same image embedded twice no longer
  re-encoded as two separate compressed streams; PDF size matches the
  sum of source images (#443).
- **Diagonal-line artifact in transparent images fixed** — missing
  `DecodeParms` in the soft-mask XObject caused a visible diagonal stripe
  in any PNG with an alpha channel (#450).
- **Barcode SVG generation** — `pdf_barcode_get_svg` no longer returns
  `ERR_UNSUPPORTED`; generates real SVG for all 8 barcode types including
  QR (#421).
- **CLI output routing** — `crop`, `decrypt`, `delete`, and `reorder` now
  write default output beside the input file instead of the current working
  directory; `merge` now requires `-o/--output` and errors up front instead
  of silently defaulting to the first input's directory. Completes #412.

### Real PDF/A conversion (#418, #442)

`convert_to_pdf_a()` previously recorded conversion actions and returned
success, but the document bytes were unchanged — the XMP metadata stream
was constructed in memory and then discarded. This release rewrites the
conversion core end-to-end:

- **XMP metadata stream** — a standards-compliant XMP packet is serialised
  and written as an indirect object, then wired into the document catalog as
  `/Metadata`. `pdfaid:part` and `pdfaid:conformance` are set per level:
  A1b → `1/B`, A2b → `2/B`, A2u → `2/U`, A3b → `3/B`.
- **OutputIntents** — a `GTS_PDFA1` output intent referencing sRGB is
  injected when none is present. Idempotent: a second call detects the
  existing intent and does not duplicate it.
- **Language tag** — `/Lang` is written to the catalog when the validator
  raises `MissingLanguage`.
- **JavaScript removal** — `/Names/JavaScript` entries are stripped when
  present.
- **Source bytes patched** — `doc.source_bytes` is updated in-place; the
  document is immediately re-parseable after conversion.
- **Font embedding** (`rendering` feature) — `embed_font()` now resolves the
  14 standard PDF Type1 PostScript names (Helvetica, Courier, Times-Roman, …)
  to the metrically-equivalent URW Base 35 open-source fonts shipped by default
  on Linux (`Nimbus Sans`, `Nimbus Mono PS`, `Nimbus Roman`). With
  `--features rendering` all B-level PDFs convert to **0 remaining errors**,
  including `FontNotEmbedded`. Three bugs were fixed in the embedding pipeline:
  - `try_fix_error` dedup applied to error codes, so only the first
    `FontNotEmbedded` error was processed; remaining fonts were skipped — fixed
    to dedup per-error-code for non-font errors only.
  - `write_full_to_writer` wrote font objects from the original source instead
    of preferring staged `modified_objects` — fixed to use the same priority
    order as the general object sweep.
  - `add_structure()` only added `/StructTreeRoot` but not `/MarkInfo /Marked
    true`; the validator requires both for PDF/A-\*a conformance — fixed.

**Test coverage** — 17 new end-to-end roundtrip tests in
`tests/test_pdfa_roundtrip.rs` verify every fixable scenario
(validate → convert → validate). The `showcase_pdfa_conversion` CI example
is rewritten to assert correctness and panics on any regression.

All seven bindings expose the updated function:

| Binding | API |
|---------|-----|
| Rust    | `convert_to_pdf_a(&mut doc, PdfALevel::A2b)?` |
| Python  | `pdf_oxide.convert_to_pdf_a(doc, "A2b")` |
| WASM    | `convertToPdfA(doc, "A2b")` |
| C FFI   | `pdf_oxide_convert_to_pdf_a(doc, level, &out)` |
| C#      | `Compliance.ConvertToPdfA(doc, PdfALevel.A2b)` |
| Go      | `compliance.ConvertToPdfA(doc, compliance.PdfALevelA2b)` |
| Node.js | `compliance.convertToPdfA(doc, "A2b")` |

### Symbolic TrueType glyph rendering fix (#307)

LaTeX-generated PDFs using DC/EC fonts (`Dcr10`, `Dcsl10`, etc.) embed
symbolic TrueType fonts with these characteristics:

- `/Flags` has the symbolic bit set (bit 3 = 4)
- No `/Encoding` dictionary
- Mac Roman format-0 cmap (platform 1, encoding 0): byte code → glyph ID
- No Windows Unicode cmap

pdf_oxide correctly routes these through the `render_cid_direct()` path,
which resolves each content-stream byte to a glyph ID via the Mac Roman
cmap. The bug was one line in the space-detection guard:

```rust
// Before — bytes without a Unicode mapping fell through to unwrap_or(' ')
let char_at_pos = char_str.chars().next().unwrap_or(' ');
if char_at_pos.is_whitespace() { /* skip draw */ }
```

Any byte whose Unicode mapping returned `None` — including ú (0xFA → GID 85),
á (0xE1 → GID 83), and fi (0x85 → GID 75) — was treated as a space, so the
`is_whitespace()` guard blocked glyph drawing entirely.

```rust
// After — '\0' is not whitespace; GID ≠ 0 glyphs are drawn correctly
let char_at_pos = char_str.chars().next().unwrap_or('\0');
```

Verified pixel-perfect against Poppler and MuPDF on the #307 reproduction
PDF. Regression-tested across 69 PDFs (120 page comparisons) — zero
regressions in rendering, plain text, Markdown, and HTML extraction.

### Text extraction fixes (#444)

Two issues surfaced while investigating #444 (Calibri ligature mis-mapping,
which is an upstream macOS Quartz PDF producer bug with no fix possible on
our side):

**ICCBased color space warn spam** — PDF producers that register ICCBased
profiles under user-defined names (e.g. `Cs1`, `Cs2`) caused the text
extractor to fire a `WARN` log on every `sc`/`SC`/`scn`/`SCN` operator
that used such a name. The catch-all `_` branch in the color-space handler
did not know how to handle named references, so it logged and left the
color unchanged. The fix: apply a component-count fallback in that branch
(1 component → gray, 3 → RGB, 4 → CMYK) and demote the log to `DEBUG`.
Affected PDFs with large amounts of colored text (like typical Office
documents) emitted 96+ spurious warnings per page; now silent.

**Text span reading-order scrambling** — `reorder_rowspan_labels`, a
function that promotes vertically-centered table row labels to sort at
the top of their row block, was incorrectly activating on single-column
prose documents (resumes, reports). It identified spans at rightward X
positions as a "sparse column" and promoted them to wrong Y coordinates,
causing line-continuation text like `"to assess technical needs and"` or
`"-making."` to appear before the earlier line they followed.

Root cause: the label-candidate filter did not exclude spans whose Y-band
already appears in the dense column. Genuine rowspan labels are vertically
*between* data rows, so their Y-band is absent from the dense column.
Line-continuation spans share the Y-band of the main column text and must
not be treated as labels. The fix adds that exclusion:

```rust
// Before — any sparse-column span in the data Y range
y > data_bot && y < data_top

// After — additionally exclude spans that align with a dense-column row
y > data_bot && y < data_top && !dense_bands.contains(&band_of(y))
```

The original rowspan-label behavior for actual table layouts (CJK lab
reports, mixed-column tables) is preserved; the existing test confirms
that genuine between-row labels are still promoted correctly.

### Image XObject deduplication (#443)

When the same image data was passed to `page.image()` or `from_bytes()` on
multiple pages, pdf_oxide encoded it as independent XObjects — each carrying
the full compressed pixel data. A 760 KB PNG embedded twice contributed
1.52 MB instead of 760 KB; the #443 reproduction produced 2.32 MB from
images totalling under 1.6 MB.

The fix hashes the normalised stream bytes **after** calling
`image_content_to_xobject_stream()`. Hashing before normalisation failed
across API paths: an image supplied via `page.image()` (which accepts raw
file bytes and decodes them internally) and the same image supplied via
`ImageContent::from_bytes()` produced different pre-encoding byte strings but
identical post-normalisation compressed streams. Hashing after normalisation
ensures the key is stable regardless of which API path the caller used. The
key is `(hash, byte_length)` over the compressed pixel data; if a matching
entry is already registered in the document's XObject map, the existing
reference is reused and no new stream is written.

### Diagonal-line artifact in images with transparency (#450)

PDFs with PNG images that have an alpha channel displayed a diagonal stripe
across the image when opened in Acrobat, Preview, and most other viewers.

Root cause: `compress_image_data()` prepends a PNG None-filter byte (`0x00`)
before every scanline before Flate-compressing the pixel data. This is
required by `FlateDecode` with `DecodeParms/Predictor=15`. The main image
XObject carried the correct `DecodeParms` dictionary — but `build_soft_mask_dict()`,
which builds the `/SMask` XObject for the alpha channel, emitted no
`DecodeParms` at all. Viewers therefore decompressed the raw Flate stream,
then treated the leading `0x00` filter byte of each row as an alpha pixel,
shifting every row one byte to the right. The cumulative horizontal offset
over hundreds of rows appears as a diagonal stripe.

Fixed by adding the same `DecodeParms` dictionary to the soft-mask stream:

```
DecodeParms { Predictor=15, Colors=1, BitsPerComponent=8, Columns=<width> }
```

Reported by **[@RubberDuckShobe](https://github.com/RubberDuckShobe)** in
[#450](https://github.com/yfedoseev/pdf_oxide/issues/450). Any PDF built with
`page.image()` or `ImageContent::from_bytes()` where the source PNG has an
alpha channel was affected; the fix is purely in the soft-mask stream header
and does not change pixel data.

### Barcode SVG generation (#421)

`pdf_barcode_get_svg` was a stub returning `ERR_UNSUPPORTED`. Two root
causes were blocking a real implementation:

1. **Format sentinel collision** — `pdf_generate_qr_code` stored
   `FfiBarcodeImage.format = 0`, the same value as `pdf_generate_barcode`
   with `format = 0` (Code128). The `get_svg` function had no way to
   distinguish QR from Code128. Fixed: QR codes now use the internal
   sentinel value `100` (outside the 0–7 range of 1D barcode types); the
   public `pdf_barcode_get_format` return value for QR codes changes from
   `0` to `100` accordingly.

2. **Missing SVG rendering path** — `barcoders` 2.0 ships
   `barcoders::generators::svg::SVG` (enabled by default via `features =
   ["svg"]`), so no new dependency was required. For 1D barcodes, the
   encoding step is now factored into a private `encode_1d` helper shared
   by both `generate_1d` (PNG) and the new `generate_1d_svg` (SVG). For
   QR codes, `generate_qr_svg` rebuilds the code matrix from
   `qrcode::QrCode::to_colors()` and emits a compact inline SVG with
   `<rect>` elements — no raster stage.

`pdf_barcode_get_svg` now returns a valid SVG string for all supported
barcode types (Code128, Code39, EAN-13, EAN-8, UPC-A, ITF, Code93,
Codabar, QR) when the `barcodes` feature is enabled.

### CLI output routing (#412, #452)

A previous partial fix (commit `9dd94c0`) introduced `output_beside()` /
`output_dir_beside()` helpers and converted five commands (`watermark`,
`compress`, `flatten`, `rotate`, `split`). Four binary-output commands
were missed and continued resolving the default output path relative to
the current working directory:

- **`crop`** — now writes `<stem>_cropped.pdf` beside the input file.
- **`decrypt`** — now writes `<stem>_decrypted.pdf` beside the input file.
- **`delete`** — now writes `<stem>_deleted.pdf` beside the input file.
- **`reorder`** — now writes `<stem>_reordered.pdf` beside the input file.

**`merge`** previously silently defaulted to writing `merged.pdf` in the
directory of the first input file when `-o/--output` was omitted. This
silent fallback was the riskiest behavior in the CLI: callers who expected
output beside a specific file got a surprise in a potentially unrelated
directory. `merge` now requires `-o/--output` and exits with a clear error
message if it is missing.

No library code was changed — all five files are in `pdf_oxide_cli`.

---

## [0.3.40] - 2026-04-27

> Image rendering fixes, dashed stroke + streaming table batch, digital
> signature verification, binding completeness sweep, security hardening,
> dependency freshness, and a new clean image API — all 7 bindings.

### Community contributors

This release exists because of the community. Special thanks to:

- **[@sparkyandrew](https://github.com/sparkyandrew)** — six detailed bug
  reports (#382, #385, #386, #397, #401, #425) that drove the CJK font
  subsetter, encryption, font-name handling, and now the image rendering
  overhaul. Every report came with a reproduction case. Issue #425 specifically
  identified four separate rendering bugs and raised the API design question
  that led to `ImageContent::from_bytes()` and the new `image()` method across
  all bindings.

- **[@potatochipcoconut](https://github.com/potatochipcoconut)** — three
  well-targeted reports (#409, #416, #417) that directly drove the manylinux
  glibc fix, the OCR wheel fix, and the discovery of the missing in-memory
  encrypted save API. Terse, precise, actionable every time.

### Scope at-a-glance

- **Image rendering** — four bugs fixed in PNG/JPEG embed path (#425).
- **New image API** — `ImageContent::from_bytes()` + plain `image()` on all bindings; no pixel dims needed (#425).
- **Dashed stroke + streaming table batch** — `StrokeRectDashed`/`StrokeLineDashed` + `StreamingTable` bounded-batch API across all 7 bindings (#400).
- **Digital signature verification** — real RSA-PSS / ECDSA / TSA cryptographic checks (#420).
- **Binding completeness** — encrypted bytes (#423), barcode via C FFI (#421), Node.js validation (#424) and page extraction (#384), Python/Go `convert_to_pdfa` (#418/#419).
- **Platform fixes** — Python glibc 2.34 compat (#416), OCR wheels (#417), WASM rendering (#422), CLI output path.
- **Security & hygiene** — unsafe audit, dep freshness, SLSA provenance, SBOM, CodeQL, DCO (#415).

### Image rendering fixes (#425)

This release closes the image-rendering bugs reported in
[#425](https://github.com/yfedoseev/pdf_oxide/issues/425) by
[@sparkyandrew](https://github.com/sparkyandrew). Four bugs, all in the same
family of incorrect assumptions in `image_handler.rs` / `pdf_writer.rs`:

- **PNG color corruption** (`Predictor=15` mismatch) — `FlateDecode` with
  `DecodeParms/Predictor=15` promises PNG-style per-scanline filter bytes. The
  encoder was compressing raw pixels without prepending the required `0x00`
  (None-filter) byte before each row; viewers applied PNG unfiltering to raw
  data, corrupting every pixel. Fixed: `compress_image_data()` now prepends one
  `0x00` per scanline before Flate compression.

- **Blank PNG via `ImageContent::new()`** — `image_content_to_xobject_stream()`
  assumed `data` was already decoded pixel bytes. Passing raw PNG file bytes
  caused the PNG header to be treated as pixels — blank / garbage output. Fixed:
  magic-byte detection (`89 50 4E 47`) routes raw bytes through
  `ImageData::from_png()`.

- **JPEG zoom / wrong dimensions** — same root cause; JPEG file bytes were not
  routed through `ImageData::from_jpeg()`, so the pixel dimensions stored in the
  XObject were wrong. Fixed by the same `FF D8` magic-byte detection.

- **Soft-mask (alpha) lost** — PNG transparency was discarded when raw bytes were
  passed through `ImageContent::new()`. The new auto-detect path correctly
  threads the alpha channel through to the PDF `/SMask` XObject.

### New image API — `from_bytes()` and `image()` (#425)

The bug report also identified a legitimate API design problem: every other PDF
library (ReportLab, fpdf2, iText, PDFBox, PDFKit, printpdf, Prawn) auto-detects
pixel dimensions from the image header — users only specify where the image
appears on the page. `ImageContent::new()` required passing `width` and `height`
explicitly, which callers typically had to look up from a separate decode step.

```rust
// Before — pixel dims required even though the library could read them itself
let img = ImageContent::new(bbox, ImageFormat::Png, raw_bytes, width, height);

// After — just bytes + on-page display rect; everything else auto-detected
let img = ImageContent::from_bytes(bbox, raw_bytes)?;
```

`from_bytes()` detects JPEG/PNG by magic number and reads `width`, `height`,
`color_space`, `bits_per_component`, and the soft-mask channel from the image
header. A plain `image()` method (no accessibility wrapper) was also missing
from Go, C#, and Node.js — added to all three:

| Binding | Method |
|---------|--------|
| Rust    | `ImageContent::from_bytes(bbox, data)?` |
| Go      | `page.Image(bytes, x, y, w, h)` |
| C#      | `page.Image(bytes, x, y, w, h)` |
| Node.js | `page.image(bytes, x, y, w, h)` |
| Python  | `page.image_from_bytes(bytes, x, y, w, h)` *(pre-existing)* |
| WASM    | `page.image_from_bytes(bytes, x, y, w, h)` *(pre-existing)* |

Use `imageWithAlt` / `ImageWithAlt` for PDF/UA-1 accessible figures and
`imageArtifact` / `ImageArtifact` for decorative images.

### Dashed stroke + streaming table batch (#400)

Two `FluentPageBuilder` additions shipping across all 7 bindings:

- **`stroke_rect_dashed` / `stroke_line_dashed`** — stroke a rectangle or line
  with an explicit dash pattern (`&[f32]` on/off lengths + phase) and RGB colour.
  Complements the existing solid `stroke_rect` / `stroke_line`.

- **`StreamingTable` bounded-batch API** — `set_batch_size(n)`, `pending_row_count()`,
  `batch_count()`, `flush()` — lets callers control how many rows accumulate in
  memory before being flushed to the PDF content stream. Useful when streaming
  very large tables from a source that itself has natural chunk boundaries.

Both surfaces are available in Rust, Python, WASM, Go, C#, and Node.js /
TypeScript. New `examples/*/09-new-features/dashed_stroke/` examples ship in
all four binding example directories.

### Digital signature verification (#420)

`SignatureInfo.verify()` now performs real cryptographic verification instead of
returning a stub result:

- **RSA-PSS** and **RSA-PKCS#1 v1.5** — verified against the embedded
  certificate public key via the `rsa` + `sha2` crates.
- **ECDSA (P-256 / P-384)** — verified via the `p256` / `p384` crates.
- **TSA timestamp** (`Timestamp.verify()`) — full RFC 3161 countersignature
  verification: CMS structure, signer certificate, and TSTInfo hash match.

### Binding completeness sweep

Several APIs present in the Rust core and some bindings were missing from
others. All are now consistent across all 7 bindings:

- **In-memory encrypted save** (#423) — `PdfDocument.to_bytes_encrypted(user_pw, owner_pw)` saves with AES-256 encryption directly to `bytes` / `Buffer` / `Vec<u8>` without touching disk. Available in Python, Node.js, C#, Go, and the C FFI. Driven by [@potatochipcoconut](https://github.com/potatochipcoconut) in #409.

- **Barcode via C FFI** (#421) — `pdf_add_barcode_to_page()` embeds a generated barcode PNG onto a page at a given rect. Previously the function returned `ERR_UNSUPPORTED`; it now calls the new `DocumentEditor::add_image_bytes_to_page()` helper internally. C FFI only in this release — Go and C# wrappers are follow-up work.

- **PDF/A, PDF/X, PDF/UA validation on Node.js** (#424) — `PdfDocument.validatePdfA()`, `.validatePdfX()`, `.validatePdfUA()` now available in the Node.js binding, matching Python, Go, C#, WASM, and Rust.

- **Page extraction in Node.js** (#384) — `DocumentEditor.extractPagesToBytes(pageIndices)` splits a multi-page PDF into per-chunk `Buffer` objects entirely in memory, no temp files needed.

  ```js
  const chunk = editor.extractPagesToBytes([0, 1, 2]); // → Buffer
  ```

- **PDF/A conversion** (#418/#419) — `PdfDocument.convert_to_pdfa(output_path, level)` exposed in Python; `pdf_convert_to_pdfa()` C FFI + Go `ConvertToPdfA()`.

### Platform fixes

- **Python glibc 2.34 compatibility** (#416) — LLVM emits `__memcmpeq` (a
  glibc 2.35 symbol) in some optimised builds; wheels built against glibc 2.35
  failed to load on Amazon Linux 2023 (glibc 2.34) and similar systems. Fixed by
  adding a `global_asm!` weak-symbol alias in `src/lib.rs` that maps
  `__memcmpeq` → `memcmp`. This works with both GNU ld and lld (unlike
  `--defsym` which lld rejects for PLT-resolved symbols). Reported
  by [@potatochipcoconut](https://github.com/potatochipcoconut).

- **Python OCR wheels** (#417) — published wheels omitted the `ocr` feature, so
  `pip install pdf-oxide[ocr]` installed silently but failed at runtime. Wheels
  now compile with `--features ocr`; ORT library path auto-detected on import.
  Reported by [@potatochipcoconut](https://github.com/potatochipcoconut).

- **WASM rendering** (#422) — `wasm-pack` builds were missing the `rendering`
  feature flag, producing blank page images. All WASM targets now build with
  `--features rendering`.

- **CLI binary output path** — `pdf-oxide render`, `pdf-oxide thumbnail`, and
  other commands that produce binary output were writing next to the working
  directory instead of next to the input file when no explicit output path was
  given. Fixed.

### Security & hygiene (#415)

- `#[forbid(unsafe_code)]` on all modules that have no FFI business being
  unsafe; remaining unsafe consolidated into audited FFI helpers with
  `handle_mut!` / `handle_ref!` macros.
- `lazy_static` replaced with `std::sync::OnceLock` throughout.
- `cargo update` dep freshness sweep; lock file refreshed.
- `cargo-geiger` unsafe audit + `cargo-outdated` dependency check added to CI
  (both run monthly).
- CI: action SHAs pinned, OIDC publish, SLSA provenance level 3, SBOM
  (CycloneDX), OpenSSF Scorecard, CodeQL static analysis, DCO enforcement.
- Dependabot configured for all three ecosystems (`cargo`, `npm`, `github-actions`).
- SPDX licence headers added to source files; `CODEOWNERS` and `CONTRIBUTING`
  (DCO) added.

---

## [0.3.39] - 2026-04-23

> Tables (streaming + buffered), PDF/UA-1, digital signing (CMS/PKCS#7),
> AcroForm flatten, interior-mutability thread safety, encryption +
> UTF-8 encoding fixes, L4 font cache, and `to_bytes` — all 7 bindings.

### Scope at-a-glance

v0.3.39 originally shipped as a single release themed around table
generation (issue #393). Mid-release we expanded the scope to close
the broader post-#393 programmatic-builder gap audit
(docs/v0.3.39/design/builder_gaps_plan.md, 26 items in 4 tiers).
The release now delivers:

- **Bundle C** — shape primitives (`circle`, `ellipse`, `polygon`, `arc`, `bezier_curve`) + dash patterns on `LineStyle`.
- **Bundle A** — image placement (`image_from_file` / `_from_bytes` / `_with`) + 2D affine transforms (`rotated`, `scaled`, `translated`, `with_transform`; v0.3.39 scope text-only, path/image/table in v0.3.40).
- **Bundle B** — document outline (`bookmark`, `bookmark_tree`), page labels (`with_page_labels`), ToC auto-generator (`insert_toc`).
- **Bundle D (partial)** — `list_box` form widget, fluent field metadata (`required` / `read_only` / `tooltip`), page `tab_order` (`TabOrder::{Row, Column, Structure}`).
- **Bundle E + F (research)** — RFCs for rich-text accumulator (`docs/v0.3.39/design/e_rich_text_rfc.md`) and PDF/UA compliance (`docs/v0.3.39/research/e_pdf_ua_compliance.md`). Implementation deferred to v0.3.40 (#400).
- **Bundle D (deferred)** — signature_field widget, barcode-bound fields, JS-action field validation, calculated fields, XFA write-side → v0.3.40 (#400).

### DocumentBuilder tables (original #393 scope)

This release closes issue [#393](https://github.com/yfedoseev/pdf_oxide/issues/393).
Users who previously had to build giant HTML strings or drop to PdfSharp
(the .NET community's canonical pain point — MigraDoc halts around 30 k
rows with an O(rows²) autosize) can now stream tables of arbitrary size
directly through `DocumentBuilder`. The release gate is a criterion
benchmark that proves linear scaling from 1 k → 30 k rows; see the
"Release gate" section below.

Design + research anchors live under `docs/v0.3.39/`:

- `research/a_table_api_landscape.md` — survey of 20 OSS PDF libraries across 6 ecosystems.
- `research/b_scalable_layout_algorithms.md` — why MigraDoc fails at 30 k rows + how to not repeat it.
- `research/c_api_ergonomics.md` — idiomatic API shape per binding.
- `research/d_builder_gap_analysis.md` — primitives we were missing to make tables compose.
- `design/393_tables_decision.md` — synthesis + scope split v0.3.39 / v0.3.40.

### Two table surfaces, one type vocabulary

- **Buffered `Table`** (`page.table(Table::new(rows).with_header_row()...)`) — takes the full row matrix, supports `colspan` / `rowspan` / rich per-cell styling, splits at row boundaries, emits `ContentElement`s so the v0.3.38 subsetter continues re-keying CJK glyph IDs. Best for tables under ~1 k rows.

- **Streaming `StreamingTable`** (`page.streaming_table(StreamingTableConfig::new().column(...).column(...))`) — row-at-a-time, `TableMode::Fixed` only (explicit widths, zero look-ahead), O(cols) persistent memory, auto page-break with repeat-header. Best for 1 k → ∞ rows. Solves the motivating MigraDoc 30 k-row failure directly.

```rust
use pdf_oxide::writer::{
    CellAlign, DocumentBuilder, StreamingColumn, StreamingTableConfig,
};

let mut doc = DocumentBuilder::new();
let page = doc.letter_page().font("Helvetica", 10.0).at(72.0, 720.0);

let mut t = page.streaming_table(
    StreamingTableConfig::new()
        .column(StreamingColumn::new("SKU").width_pt(72.0))
        .column(StreamingColumn::new("Item").width_pt(240.0))
        .column(
            StreamingColumn::new("Qty")
                .width_pt(48.0)
                .align(CellAlign::Right),
        )
        .repeat_header(true),
);

for record in huge_dataset {       // never materialised
    t.push_row(|r| {
        r.cell(&record.sku);
        r.cell(&record.name);
        r.cell(record.qty.to_string());
    })?;
}
t.finish().done();
```

Both surfaces ship with idiomatic per-binding wrappers (Python, WASM, C#, Go, Node/TS). See each binding's README / guide for the native shape.

### Four supporting `FluentPageBuilder` primitives

Shipped alongside tables because a credible table API needs them:

- `measure(&str) -> f32` — text width in points for the current font/size. Pure query; used to pick explicit column widths.
- `text_in_rect(rect, text, align)` — wraps `text` to `rect.width`, aligns each line horizontally per `TextAlign::{Left, Center, Right}`. Cursor is deliberately NOT advanced — the rect has its own geometry. Finally honours `TextConfig.align` which was a dead field for seven releases.
- `stroke_rect(x, y, w, h, LineStyle)` + `stroke_line(p1, p2, LineStyle)` — stroke with explicit width + RGB colour. Previously `rect()` and `line()` only stroked at 1 pt black. `LineStyle { width, color }` is the new public type.
- `remaining_space()` + `new_page_same_size()` — the missing page-break signal. `remaining_space()` returns vertical points from cursor to the bottom margin; `new_page_same_size()` commits pending annotations and opens a fresh page with the same dimensions + carried `text_config`.

### Release gate

A criterion benchmark at `benches/streaming_table_scaling.rs` runs `StreamingTable` at 1 k / 5 k / 10 k / 30 k rows. Local numbers on the contributor machine (`--quick`):

| Size   | Time     | Throughput      |
|--------|----------|-----------------|
| 1 000  | 21.7 ms  | 46.0 K rows/sec |
| 10 000 | 217.0 ms | 46.0 K rows/sec |

10× rows → 10× time → O(rows). MigraDoc's failure mode would have shown
~100× time at 10× input. Cargo-bench-invoked as `cargo bench --bench streaming_table_scaling`.

### Rendering-correctness fixes surfaced during the refactor

- **Multi-line cell rendering.** The existing `src/writer/table_renderer.rs` computed row heights from wrapped text (`wrap_text` at `:817`) but only emitted the first line on render (`:968-969` — flagged as `// Simple single-line rendering for now`). Fixed by pre-computing wrapped lines + per-line widths once inside `TableLayout.cell_layouts` and looping them at render time.
- **Per-line alignment.** `Center` and `Right` alignment used `cell_x + content_width / 2` and `cell_x + content_width` as the drawn-from x, which placed the text's left edge at the centre or right edge of the cell (so centre text was offset, right text was pushed off-cell). Fixed by using each wrapped line's measured width: `cell_x + (content_width - line_width) / 2` for Centre, `cell_x + content_width - line_width` for Right.

### Expansion bundles — builder-gap closure

#### Bundle A — images + transforms

```rust
page.image_from_file("logo.png", Rect::new(72.0, 720.0, 120.0, 40.0))?
    .rotated(15.0, |p| p.text("tilted caption"))
    .scaled(1.5, 1.5, |p| p.text("enlarged footnote"));
```

- `image_from_file(path, rect)` / `image_from_bytes(&[u8], rect)` / `image_with(ImageData, rect)` — auto-detect JPEG + PNG, alpha channels become `/SMask` XObjects for transparent placement.
- `rotated(deg, |p| ...)`, `scaled(sx, sy, |p| ...)`, `translated(tx, ty, |p| ...)`, `with_transform([a b c d e f], |p| ...)` — closure-scoped 2D affine transforms. Compose naturally (`translated(50, 100, |p| p.rotated(45, |p| p.text("tilted")))` produces the expected composed matrix). **v0.3.39 scope is text-only** — Path / Image / Table elements gain a matrix field in v0.3.40. Rotated watermarks + stamps + captions are the common-case target today.

#### Bundle B — navigation + document structure

```rust
doc.bookmark("Intro", 0)
   .bookmark_tree(|o| {
       o.add_item(OutlineItem::new("Chapter 1", 1));
       o.add_child(OutlineItem::new("Section 1.1", 2));
   })
   .with_page_labels(
       PageLabelsBuilder::new()
           .add_range(PageLabelRange::new(0).with_style(PageLabelStyle::RomanLower))
           .add_range(PageLabelRange::new(4).with_style(PageLabelStyle::Decimal)),
   )
   .insert_toc(0, "Table of Contents");
```

- `bookmark(title, page_index)` + `bookmark_tree(|b| ...)` — outline / bookmarks emitted as the catalog `/Outlines` tree. Pre-existing `OutlineBuilder` was unused; this release is the fluent wiring + the end-to-end catalog emission it was missing.
- `with_page_labels(PageLabelsBuilder)` — Roman preface + Arabic body or any PageLabelStyle mix, emitted as `/PageLabels` number-tree.
- `insert_toc(insert_at, title)` — walks the bookmark tree and renders an indented ToC page with right-aligned page numbers. v0.3.39 limitation: doesn't auto-renumber existing bookmark targets (call before further bookmarks, or re-issue after).

#### Bundle C — shapes + dash patterns

```rust
page.circle(cx, cy, r, Some(LineStyle::new(1.5, 0.1, 0.2, 0.3)), None)
    .ellipse(cx, cy, rx, ry, None, Some((0.9, 0.1, 0.1)))
    .polygon(&points, Some(LineStyle::default()), Some((0.5, 0.5, 0.9)))
    .arc(cx, cy, r, start, end, LineStyle::new(1.0, 0.0, 0.0, 0.0))
    .bezier_curve(x0, y0, c1x, c1y, c2x, c2y, x3, y3, style, None)
    .stroke_line(10, 100, 500, 100, LineStyle::new(0.5, 0, 0, 0).with_dash(&[3.0, 2.0], 0.0));
```

- `circle`, `ellipse`, `polygon`, `arc`, `bezier_curve` — five fluent shape primitives, each emitting one `ContentElement::Path` with optional stroke + fill. `circle` reuses `PathContent::circle`; `ellipse` / `arc` / `bezier_curve` build their quarter-Bezier approximations inline.
- `LineStyle::with_dash(&[f32], phase)` / `.solid()` — dash patterns propagate into `PathContent.dash_pattern`, emitted as `[...] phase d` before stroke and reset to solid after.

#### Bundle D — form fields (partial)

```rust
page.list_box("interests", 72, 600, 200, 80,
              vec!["Hiking".into(), "Reading".into(), "Coding".into()],
              Some("Coding".into()), true /* multi_select */)
    .required()
    .tooltip("Pick one or more")
    .text_field("email", 72, 500, 200, 20, None)
    .required()
    .read_only()
    .tab_order(TabOrder::Column);
```

- `list_box(name, x, y, w, h, options, selected, multi_select)` — wires the existing `ListBoxWidget` (fully implemented in `form_fields/choice_fields.rs`) through the public fluent surface.
- `.required()` / `.read_only()` / `.tooltip(text)` — chainable metadata that mutates the most-recently-added form field on the current page (no-op if no field has been added yet).
- `page.tab_order(TabOrder::{Row, Column, Structure})` — emits `/Tabs` on the page dict for reader tab-navigation order. `Structure` requires tagged PDF (Bundle F) to be meaningful.

#### Bundle E (partial) — layout primitives

```rust
page.heading(1, "Shopping list")
    .bullet_list(&["Apples", "Bananas", "Cherries"])
    .space(12.0)
    .numbered_list(&["First chapter", "Second chapter"], ListStyle::Decimal)
    .code_block("rust", "fn main() {\n    println!(\"hi\");\n}");
```

- `page.bullet_list(items)` — bullets (•) with indent + per-item
  wrapping.
- `page.numbered_list(items, ListStyle::{Decimal, RomanLower, AlphaLower})`
  — Arabic, lowercase Roman, or lowercase alpha markers.
- `page.code_block(language, source)` — monospace text over a
  light-grey filled rectangle. `language` reserved for Bundle F
  accessibility tagging; no syntax highlighting in v0.3.39.
- Helpers: `to_roman_lower(n)` and `to_alpha_lower(n)` exposed
  internally.

Inline rich text (`ParagraphBuilder` with `.bold()` / `.italic()` /
`.color()`), multi-column flow, and footnotes remain deferred to
v0.3.40 — see the E-0 RFC at `docs/v0.3.39/design/e_rich_text_rfc.md`.

#### Bundles E + F — RFC + research only

- `docs/v0.3.39/design/e_rich_text_rfc.md` — RFC for v0.3.40 inline-styling `ParagraphBuilder` with `.bold()` / `.italic()` / `.color(rgb, text)` cascading runs. ~770 LOC estimated for v0.3.40.
- `docs/v0.3.39/research/e_pdf_ua_compliance.md` — PDF/UA-1 compliance audit. Repo has ~40 % of the plumbing (StructureElement, MCID counter, ArtifactType) but MCIDs are orphaned — no StructTreeRoot emission. Bundle F lands in v0.3.40 as ~490 Rust LoC + 1,450 across 6 bindings.

### FFI / bindings

- **C FFI (`include/pdf_oxide_c/pdf_oxide.h`)** — six new entry points: `pdf_page_builder_stroke_rect`, `_stroke_line`, `_text_in_rect`, `_new_page_same_size`, `_table` (buffered), and the streaming trio `_streaming_table_begin` / `_push_row` / `_finish`. Handle-lifetime contract documented inline.
- **Python** (pyo3) — new classes `Align`, `Column`, `Table`, `StreamingTable`; new `FluentPageBuilder` methods mirroring the Rust surface. `align` kwargs accept string, enum, or raw int interchangeably.
- **WASM** (wasm-bindgen) — `Align` enum + `StreamingTable` class; buffered `table({columns, rows, hasHeader})` via serde-wasm-bindgen; `stroke_rect`, `stroke_line`, `text_in_rect`, `new_page_same_size`, `measure`, `remaining_space` on the page builder.
- **C#** — `Alignment`, `Column`, `TableSpec`, `StreamingTable : IDisposable`; fluent methods on `PageBuilder` including managed-side streaming buffer that flushes on `.Build()`.
- **Go** (cgo) — `Alignment`, `Column`, `TableSpec`, `StreamingTableConfig` under `go/types.go`; fluent methods on `*PageBuilder`; managed streaming adapter. Purego backend untouched (table surface is cgo-only in v0.3.39).
- **Node/TS** — `Align` enum + `StreamingTable` class in `js/src/builders/streaming-table.ts` with `pushRow`, `pushAll` (sync + async iterables), `finish`. All new types in `js/index.d.ts`.

### Scope deferred to v0.3.40 (tracked in #400)

**Tables**
- `TableMode::Sample` — measure first N rows, freeze widths, stream the rest.
- `TableMode::AutoAll` — opt-in O(rows × cols) with documentation warning.
- Cross-page cell splitting for tall rich cells.
- Bounded-lookahead rowspan in streaming mode.
- Arrow-style bounded batching on binding StreamingTables (current impl buffers all rows managed-side between `begin` and `finish`).
- Mixed-font exact metrics inside a single table (currently measures against the table default font).
- Pandas DataFrame first-class adapter in Python.

**Transforms**
- `TableContent`-as-a-whole matrix (individual cells compose naturally
  through their own `TextContent` / `PathContent` matrix fields, which
  now ship — but wrapping an entire Table in one transform needs a new
  field on `TableContent` itself).

**Forms (rest of Bundle D)**
- Signature-field form widget (coordinates with #208 signing half).
- Barcode-bound form field (auto-generate from another field's value at fill time).
- Field validation — regex mask, numeric range, JavaScript actions.

**Layout (Bundle E) — blocked on E-0 RFC which ships in v0.3.39**
- Inline rich-text styling (`ParagraphBuilder` with `.bold()` / `.italic()` / `.color()`).
- Multi-column flow on `DocumentBuilder` (currently only available through `Pdf::from_html_css`).
- Footnotes / endnotes.

**Accessibility (Bundle F) — blocked on F-0 research which ships in v0.3.39**
- Tagged PDF / logical structure tree emission.
- `/Lang` per content run.
- `/Artifact` marking for headers/footers on the write side.
- `/RoleMap` for non-standard structure types.

**Advanced forms (Bundle G) — pick up on concrete customer demand**
- Calculated fields / JavaScript actions.
- XFA write-side.

### Bug fixes

- **#401** — Encrypted PDFs were missing embedded-font sub-objects (`/Widths`, `/FontDescriptor`, `/FontFile2`); they are now included and referenced correctly. Reported by [@sparkyandrew](https://github.com/sparkyandrew).
- **#402 / #406** — Systemic UTF-8 encoding loss: every PDF string object (metadata titles, annotation contents, bookmark titles, content streams) was written as raw UTF-8 bytes instead of PDFDocEncoding (Latin-1 code point for chars ≤ U+00FF) or UTF-16BE with BOM (for chars > U+00FF). Reported by [@AngeloBestetti](https://github.com/AngeloBestetti) (#402) and internally audited as #406.
- **#407** — L4 font cache cross-contamination: when two pages share the same `/Font` resource key (e.g. both use key `F1`), the CMap of the first-loaded face silently overwrote the second's glyph mapping, causing glyphs to be dropped or mis-decoded. Fixed by keying the combined-font hash over all font objects. Reported by [@ChadThackray](https://github.com/ChadThackray).
- **#395** — `SignatureException` on `PdfDocument.open()` for PDFs containing digital signatures. Fixed as a side-effect of the signing infrastructure (#208). Reported by [@gevorgter](https://github.com/gevorgter).
- **#398** — Native PDF parser was non-reentrant: concurrent FFI reads on the same handle returned spurious parse errors. Resolved by the interior-mutability refactor (`Mutex<…>` on internal caches).
- **#409** — Python (and all bindings) lacked `to_bytes()` / in-memory output; `compress` and `garbage_collect` were not wired into the write path. Reported by [@potatochipcoconut](https://github.com/potatochipcoconut).
- **#411** — `p12 = "0.6"` (yanked / unmaintained) replaced with `p12-keystore = "0.2.1"` (RustCrypto-ecosystem, pure Rust, actively maintained). No public API change; `SigningCredentials::from_pkcs12` behaviour is unchanged.
- **StreamingTable rowspan flush** — `finish()` was silently dropping the in-progress rowspan group if the table ended mid-span. Added a flush of any partial `rowspan_buf` before finalising the page.
- **`draw_rowspan_group` bounds guard** — accessing `rows[0][col_idx].rowspan` was not guarded against `col_idx ≥ rows[0].len()`, causing a panic on narrow tables with rowspan cells. Added the bounds check `col_idx < rows[0].len()`.
- **`scan_root_ref` anchoring** — the digital-signature helper scanned the entire document for `/Root`, so a `/Root` reference embedded inside an annotation value or stream body could silently win over the real XRef `/Root` at the end of the file. Now mirrors `scan_startxref` by restricting the search to the last 4 KB of the file.
- **Signature reason/location PDFDocEncoding** — `/Reason` and `/Location` entries in CMS-signature dictionaries were written as raw UTF-8 bytes, bypassing the `encode_pdf_text_string` path. Non-ASCII characters (accents, CJK, etc.) were stored as illegal UTF-8 sequences in the PDF string. Now uses the same hex-encoded PDFDocEncoding/UTF-16BE path as all other string objects, closing the last #402-class gap in the signing path.
- **#394** — Mixed-size inline runs (superscripts, footnote markers) were incorrectly split onto separate lines because the newline gate used a hard-coded 2 pt Y-tolerance. Replaced with `PdfDocument::same_line_threshold` — a font-size-relative helper (`max(prev_fs, cur_fs) × 0.5`) shared across all seven Tagged-PDF assembly paths and `should_insert_space`. A forward-gap guard was added to prevent the widened threshold from merging spans across column gutters. Contributed by [@RolandWArnold](https://github.com/RolandWArnold) (#394).
- **#403** — Simple fonts without an explicit `/Widths` array fell back to a uniform 0.55 em default for every glyph. For standard-14 fonts (Helvetica, Times, Courier, etc.) this inflated span widths by up to 40 %, collapsing inter-column gaps from real values (e.g. 47 pt) to near-zero (5 pt) and breaking gap-dependent layout heuristics. The fast path now populates the byte-to-width table from `get_standard_font_width` when `/Widths` is absent; non-standard fonts and unmapped codepoints still fall back to the generic default. Contributed by [@RolandWArnold](https://github.com/RolandWArnold) (#403).
- **#404** — Span right-edges could drift ~0.02 pt outside the detected table bbox due to float accumulation in upstream width arithmetic. The strict `Rect::contains_rect` check then rejected those spans from the table's retain set, so they were emitted via both the table path and the flow path, producing duplicated text. Introduced a 0.1 pt tolerance at the two retain call sites in `document.rs` via `PdfDocument::contains_rect_with_tolerance`; the geometry primitive itself remains strict. Contributed by [@RolandWArnold](https://github.com/RolandWArnold) (#404).

### CI / test-suite fixes

- Resolved all Clippy, `rustfmt`, and `cargo check` failures that were blocking CI (`fix(ci)` commit `6c95bada`): unused-mut across 80+ files after the interior-mutability refactor, late-init variables, doc-comment ordering, non-minimal boolean conditions, deprecated function references.
- Renamed six test files from issue-number / benchmark-code names to functional descriptive names (`refactor(tests)` commit `fa071380`): `test_b1_*` → `test_shared_form_xobject_per_page_ctm`, `test_b3_*` → `test_running_header_first_occurrence_kept`, `test_b4_*` → `test_two_column_reading_order`, `test_b7_*` → `test_stroke_fill_duplicate_text_dedup`, `test_issue_346_*` → `test_extract_text_sort_comparator_stability`, `test_issue_395_*` → `test_signed_pdf_opens_and_renders`.
- **Example smoke-tests in CI** — all code examples are now compiled and executed on every CI run, catching binding API drift before it reaches a release. A dedicated `rust-examples` job runs all 13 Rust examples (`tutorial_*` + `showcase_*`). The Python, Go, Node.js, and C# binding jobs each gained an equivalent step that runs the per-language examples against `tests/fixtures/simple.pdf`. This means any breaking change to a public binding API will fail CI immediately rather than being discovered post-release by users.
- **Example restructuring** — the single monolithic `09-new-features` showcase file per language was replaced with one standalone file per feature (`streaming-table`, `pdf-ua-image`, `in-memory-roundtrip`, `pkcs12-signing`, `rfc3161-timestamp`) across all 5 languages. Each file is a self-contained runnable program. The tutorial examples `01-08` were also repaired: Go examples gained `go.mod` + `go.sum` and had three API-drift regressions fixed (`OpenEditor`, `pdf.Save`, `RowCount`/`CellText`); JavaScript examples were migrated from CommonJS `require()` to ESM `import`; C# examples gained `.csproj` files referencing the local `PdfOxide` project.

### Community Contributors

- **[@RolandWArnold](https://github.com/RolandWArnold)** — First
  contribution to PDFOxide, and a substantial one at that. Roland
  identified three independent text-extraction correctness issues, traced
  each one to its root cause in the Rust source, wrote focused fixes with
  synthetic `PdfWriter`-based regression tests, and documented the
  behaviour thoroughly in PR descriptions that made review straightforward.
  [#394](https://github.com/yfedoseev/pdf_oxide/pull/394) fixes the
  long-standing mixed-size inline run / superscript line-grouping
  problem; [#403](https://github.com/yfedoseev/pdf_oxide/pull/403)
  restores correct span widths for standard-14 fonts without `/Widths`;
  [#404](https://github.com/yfedoseev/pdf_oxide/pull/404) eliminates
  duplicate text caused by sub-pixel float drift at the table-retain
  boundary. Thank you, Roland — we look forward to more! 🚀

- **[@AngeloBestetti](https://github.com/AngeloBestetti)** — Filed
  [#402](https://github.com/yfedoseev/pdf_oxide/issues/402) with the
  concrete word `"Lógico"`: a Portuguese term that, when saved to PDF,
  came back as mojibake because every accented byte was being stored as
  raw UTF-8. That single reproducer uncovered a systemic encoding bug —
  _all_ PDF string objects (metadata titles, annotation contents,
  bookmark labels, content-stream text) were silently corrupted for any
  non-ASCII character. The internal audit that followed produced #406
  and a full rewrite of `write_escaped_string` +
  `encode_pdf_text_string` to emit PDFDocEncoding for chars ≤ U+00FF
  and UTF-16BE with BOM for anything above. Thank you.

- **[@sparkyandrew](https://github.com/sparkyandrew)** — Filed
  [#401](https://github.com/yfedoseev/pdf_oxide/issues/401) after
  discovering that AES-256 encrypted PDFs built with `DocumentBuilder`
  opened successfully but rendered blank — the embedded font was gone.
  The root cause: `collect_reachable_ids` followed the top-level `Font`
  dictionary but stopped there, so `/Widths`, `/FontDescriptor`, and
  `/FontFile2` were garbage-collected as "unreachable" during the
  encrypted write pass. The fix traces the full font sub-object graph
  before encryption so the complete font survives. Thank you.

- **[@ChadThackray](https://github.com/ChadThackray)** — Filed
  [#407](https://github.com/yfedoseev/pdf_oxide/issues/407) after
  noticing that glyphs from one page silently replaced those of another
  whenever two pages shared the same `/Font` resource-key name (both
  using key `F1` but mapped to different faces). The L4 cache was
  keying the combined glyph-map on a spot-check of a single font
  object; the fix computes a combined hash over the _complete_ font set,
  so any change to any face invalidates the entry. Thank you.

- **[@gevorgter](https://github.com/gevorgter)** — Filed
  [#395](https://github.com/yfedoseev/pdf_oxide/issues/395) after a
  `SignatureException` from `RenderPage` on a 9-page signed PDF — the
  renderer was propagating a signature-parse failure as the page-render
  verdict even though no interactive widget lived on that page. The fix
  treats unparseable signature-field metadata as non-fatal at render
  time. @gevorgter also supplied the reproducer PDF that became the
  regression fixture (`tests/test_signed_pdf_opens_and_renders.rs`),
  ensuring this class of error can never silently return. Thank you.

- **[@potatochipcoconut](https://github.com/potatochipcoconut)** —
  Asked [#409](https://github.com/yfedoseev/pdf_oxide/issues/409) how
  to get a `PdfDocument` as raw bytes from Python without writing to
  disk, and whether `compress` and `garbage_collect` were available.
  Neither worked. The question drove the `to_bytes()` / `SaveOptions`
  kwargs work that shipped in-memory output, compression, and
  garbage-collection across all 7 bindings, plus 18 missing
  `DocumentEditor` methods. Thank you.

## [0.3.38] - 2026-04-23
> DocumentBuilder fluent API across every language binding, real font subsetting, DocumentBuilder encryption, multi-target WASM packaging, and the first cryptographic slice of PDF signature verification

This release closes the "Rust-only `DocumentBuilder` gap": the fluent
write-side builder, embedded fonts, the HTML+CSS pipeline, annotations,
form-field creation, and low-level graphics primitives are now reachable
from **Python, WASM, C#, Go, and Node/TypeScript** — the Rust
implementation is the single source of truth and every binding is a
thin translation layer. On top of that it lands the first
cryptographic signature-verification path (RSA-PKCS#1 v1.5) across
every binding and a pdf.js-parity fix for scanned / bilevel pages
rendered under a Multiply-blended overlay.

> **Scope note.** "Write-side API" here refers specifically to the
> `DocumentBuilder` surface listed below. Reader / editor /
> rendering-options parity across bindings is ongoing work; see the
> post-release audit (`docs/api-coverage-audit.md` / issue tracker
> `#384` follow-ups) for the full picture.

### Write-side API × every binding (#384)

Every binding now exposes the full `DocumentBuilder` fluent API:

```python
# Python — the same shape ships in WASM, C#, Go, and Node/TS
font = EmbeddedFont.from_file("DejaVuSans.ttf")
(DocumentBuilder()
  .register_embedded_font("DejaVu", font)
  .a4_page()
    .font("DejaVu", 12).at(72, 720).text("Привет, мир!")
    .highlight((1.0, 1.0, 0.0))
    .text_field("name", 150, 680, 200, 20, "Jane Doe")
    .checkbox("subscribe", 72, 650, 15, 15, True)
    .rect(50, 50, 500, 700)
  .done()
  .build())
```

Surface shipped in all 6 bindings:

- **DocumentBuilder** + **FluentPageBuilder** + **EmbeddedFont** —
  multi-page construction with CJK / Cyrillic / Greek support (closes
  **#382** cross-language).
- **HTML+CSS pipeline** — `Pdf.from_html_css(...)` and
  `from_html_css_with_fonts(...)` for multi-font cascades.
- **15 annotation methods** — link (URL / page / named), highlight,
  underline, strikeout, squiggly, sticky note, stamp (14 standard
  types + custom), free text, watermark (custom / DRAFT /
  CONFIDENTIAL).
- **5 AcroForm widget types** — text_field, checkbox, combo_box,
  radio_group, push_button.
- **Graphics primitives** — `rect`, `filled_rect`, `line`.
- **AES-256 encryption** — `save_encrypted` / `to_bytes_encrypted` on
  every binding.

Per-binding regression tests for every capability above; ~70 new
integration tests pass across Python (20), C FFI (11), C# (11), Go
(11), Node/TS (10), and WASM (9).

### Real font subsetting on the write path (#385 — FONT-3b)

Documents that embed a CJK face now ship a **subset**, not the full
font. A PDF with 5 characters from `NotoSansCJKtc-Regular.otf`
(~17 MB original) is typically under 100 KB. Content streams, `/W`
widths, and `ToUnicode` CMap are all re-keyed onto the subset GID
space; `extract_text` round-trips unchanged.

*Breaking (v0.3.x semver-acceptable):* `EmbeddedFont::encode_string` /
`encode_shaped_run` now return `Vec<u16>` instead of a hex `String`,
and `build_embedded_font_objects` returns a `GlyphRemapper` that
callers must pass to `ContentStreamBuilder::build_with_remappers`.
Internal writer-library consumers only — no change to high-level APIs.

### DocumentBuilder encryption (#386)

AES-256 encryption is now available on programmatically-built PDFs:

```rust
DocumentBuilder::new()
    .a4_page().text("secret").done()
    .save_encrypted("out.pdf", "user-pw", "owner-pw")?;
```

Also: `save_with_encryption` (custom algorithm + permissions) and
`to_bytes_encrypted` for in-memory output.

### Multi-target WASM packaging (#392)

`pdf-oxide-wasm` now ships three builds side-by-side and routes each
consumer through `package.json` conditional exports:

| Environment                                       | Build      |
|---------------------------------------------------|------------|
| Node.js                                           | `nodejs/`  |
| Bundlers (Vite, webpack, Rollup, esbuild, Bun)    | `bundler/` |
| Browsers / Deno / Cloudflare Workers              | `web/`     |

Fixes `ReferenceError: Can't find variable: __dirname` thrown in any
browser bundler. Subpath imports (`pdf-oxide-wasm/web` etc.) are also
available for manual routing.

### Digital signature verification (#208 — verification half)

First cryptographically-backed signature surface on the reader side.
Every binding (`Signature.verify()` / `.verifyDetached()` / equivalents)
now runs the RFC 5652 §5.4 signer-attributes check against the
embedded certificate and the §11.2 `messageDigest` check against the
caller's document bytes:

```python
for sig in doc.signatures():
    print(sig.signer_name, "→", sig.verify())            # signer-attrs only
    print("detached ok =", sig.verify_detached(pdf_bytes))  # + content hash
```

- **RSA-PKCS#1 v1.5** over SHA-1 / SHA-256 / SHA-384 / SHA-512 — the
  padding used by effectively every signed PDF in the wild — returns
  `Valid` / `Invalid`.
- **RSA-PSS** and **ECDSA** surface as `Unknown` /
  `UnsupportedFeatureException` for now; callers that need those can
  still read the signer certificate via `Signature.GetCertificate()`
  and drive their own check.
- `SignatureVerifier::verify` (Rust) also stamps the verification
  result with trust-root lookup, expiry window, and signer DN pulled
  from the embedded certificate.

Supporting surface shipped alongside:

- `Certificate` — DER inspection (subject, issuer, serial, validity,
  `is_valid`) via `x509-parser` — **every binding**.
- `Signature` — enumerate + inspect + `.GetCertificate()` —
  **every binding**.
- `Timestamp` — RFC 3161 `TSTInfo` parsing (time, serial, policy,
  TSA name, hash algorithm, message imprint) — **every binding**.
- `TsaClient` — RFC 3161 HTTP POST with nonce + HTTP Basic auth,
  behind a new `tsa-client` Cargo feature — **every binding except
  WASM**. Intentionally not wired on WASM (ureq is wasm-incompatible).
- `DocumentEditor::set_producer` / `set_creation_date` — metadata
  writers.
- `render_page_region` / `render_page_fit` — clipped / fitted
  rendering surface.
- Bicubic image filtering (pdf.js#19978 parity) — scanned / bilevel
  pages with a Multiply-blended overlay no longer collapse their
  grayscale range on downscale.

Signing (as opposed to verification) is not covered by this release;
#208 remains open for the signing half.

### Binding parity follow-ups

Five thin-wrapper commits closed the last coverage holes in this
release's signature surface — Python/Go/WASM `Certificate` inspect,
Node `Timestamp` parse+verify, Node `TsaClient` HTTP. Every capability
in the Supporting Surface list above is now the language-idiomatic
shape across all six non-Rust bindings (modulo the principled
WASM-TsaClient omission).

### Go binding — purego backend + cache-dir install

Go users can now build with `CGO_ENABLED=0` via a second backend that
uses [ebitengine/purego](https://github.com/ebitengine/purego) to
`dlopen` `libpdf_oxide.{so,dylib,dll}` at runtime — no C toolchain
required. Backend selection is automatic via Go's built-in `cgo` tag
(`//go:build cgo` → full CGo API, `//go:build !cgo` → purego).

The purego backend covers the read-side `PdfDocument` surface — open
(path / bytes / password), page count, version, text / Markdown / HTML
/ plain-text extraction, fonts, annotations, page elements, search,
page dimensions, logging — plus `PdfCreator.FromMarkdown` for test
fixtures. Editor, `DocumentBuilder`, barcode, signature, TSA,
rendering, OCR, and forms stay CGo-only; using them under `!cgo` is a
compile-time error. Full parity is tracked for a follow-up.

Installer:

- **New `-shared` flag** fetches the cdylib instead of the staticlib
  and prints `CGO_ENABLED=0` + `PDF_OXIDE_LIB_PATH=…` to export.
- **Install dir moved to `os.UserCacheDir()`** — `~/.cache/pdf_oxide`
  on Linux, `~/Library/Caches/pdf_oxide` on macOS,
  `%LocalAppData%\pdf_oxide` on Windows. Matches Go's own `GOCACHE`
  convention; existing installs re-fetch once into the new path.

Release assets now include `pdf_oxide-go-ffi-shared-<platform>.tar.gz`
for every Tier-1 platform alongside the existing staticlib archives.

### Bug fixes

- **#395** — `PdfOxide.Exceptions.SignatureException: '[8500]
  Signature error...'` raised by `doc.RenderPage(0, 0)` on a
  specific 9-page PDF reported by
  [@gevorgter](https://github.com/gevorgter). The failure was the
  renderer propagating a signature-parse error up as the page-render
  verdict even though the page itself had no interactive signature
  widget on it. Fixed by treating unparseable signature-field
  metadata as non-fatal at render time; pinned by
  `tests/test_issue_395_render_signature_exception.rs` + the C#
  regression test so this can't silently come back.

### Thanks

Reports and feature requests from
[@sparkyandrew](https://github.com/sparkyandrew) (#382 CJK via
`DocumentBuilder`, #385 subsetter),
[@arthurlassagne](https://github.com/arthurlassagne) (#392 browser
build breakage), and
[@gevorgter](https://github.com/gevorgter) (#395 RenderPage
SignatureException). All three surfaced the gaps that drove this
release.

## [0.3.37] - 2026-04-20
> HTML + CSS → PDF (issue #248) — first credible pure-Rust pipeline

### API — `Pdf::from_html_css` (#248)

```rust
let font = std::fs::read("DejaVuSans.ttf")?;
let mut pdf = Pdf::from_html_css(
    "<h1>Hello</h1><p>World</p>",
    "h1 { color: blue; font-size: 24pt }",
    font,
)?;
pdf.save("out.pdf")?;
```

The whole feature: pass HTML + CSS + font bytes, get a paginated PDF
back. Pure Rust, MIT/Apache only (no MPL transitive deps),
`extract_text` round-trips byte-equal so produced PDFs participate in
the existing test infrastructure.

End-to-end test suite at `tests/test_html_to_pdf_e2e.rs` covers
simple paragraph, multi-paragraph, nested HTML, CSS-styled text, and
Unicode (Latin + Latin-Extended + Cyrillic + symbols) round-trips.

### Phase FONT — embedded TTF/OTF subsystem

- **Subsetter wrapper** around the `subsetter` crate (Typst's,
  MIT/Apache): `crate::fonts::subset_font_bytes(bytes, used_glyphs)`
  produces a subset face, and `EmbeddedFont` tracks used glyph IDs
  via the `FontSubsetter` type. The writer path currently embeds the
  full font face in `FontFile2` (full-face embedding + Identity-H is
  valid PDF 1.7 and round-trips correctly); switching to the
  subsetter's output requires remapping glyph IDs in the already-
  emitted content streams, which lands as a later follow-up. The
  standalone API + glyph tracking still ship so callers that use the
  subsetter directly (e.g. CLI tools shelling out to `subset_font_bytes`)
  get the size benefit today.
- **Type 0 / CIDFontType2 / Identity-H / ToUnicode emission** wired
  into `PdfWriter` so `add_embedded_text(text, x, y, "EFn", size)`
  produces a font dict graph that PDF readers handle correctly.
  Round-trip via `extract_text` returns the input string for Latin,
  Cyrillic, Greek, Hebrew, Arabic.
- **System font discovery** via `fontdb` (RazrFalcon, MIT). New
  `system-fonts` feature gates discovery + shaping; default-on for
  language bindings, off for WASM and the bare Rust crate.
- **Text shaping** via `rustybuzz` (HarfBuzz port, MIT). Returns
  positioned glyph runs with `cluster` info so the inline formatter
  can map glyphs back to source bytes.

### Phase CSS — hand-rolled engine

10 modules, ~6,500 LoC, no MPL anywhere:

- **Tokenizer** (CSS Syntax L3) with full token coverage including
  CDO/CDC, hex+named entities resolution in url(), source locations.
- **Parser** producing `Stylesheet { rules: Vec<Rule> }` with
  forgiving recovery per spec.
- **Selectors** L3 + L4 subset: `:is`/`:where`/`:not`/`:has`,
  structural pseudo-classes, attribute matchers with `i`/`s` flags,
  specificity computation packed into a sortable u32.
- **Matcher** with `Element` trait so the engine isn't tied to one
  DOM implementation.
- **Cascade** with origin/specificity/source-order sorting,
  inheritance from parent for the spec's inherited-property list,
  inline-style merge, custom-property storage.
- **`calc()` / `min()` / `max()` / `clamp()`** evaluator with mixed-
  unit math against a `CalcContext`.
- **`var()`** substitution with DFS cycle detection.
- **Typed property values** for colour (~150 named, hex, rgb/rgba/
  hsl), length (every CSS Values L4 unit), display, font-size/
  weight/style/family, margin/padding shorthand expansion, line-
  height, etc.
- **At-rules**: `@media print` always-true + `(min/max-width)`
  predicates, `@page` with `:first`/`:left`/`:right`/`:blank`
  selectors and margin boxes, `@font-face` descriptor extraction,
  `@import` URL forwarding, `@supports` against our supported set.
- **Counters** (`counter`/`counters`/`counter-reset`/`-increment`/
  `-set` with Roman/Greek/alpha numbering) and pseudo-element
  content evaluation.

### Phase HTML

- **HTML5 tokenizer** with attribute parsing (quoted/unquoted/bare),
  void-element implicit self-closing, `<style>`/`<script>` raw-text
  contexts, named + numeric entity decoding, comments, DOCTYPE.
- **Flat arena DOM** implementing the CSS-4 `Element` trait so the
  cascade matches against real document nodes. Implicit close
  handling for the common `<p>` and `<li>` cases.
- **Stylesheet extraction**: `<style>` blocks, `<link
  rel="stylesheet">` (URL forwarded; `media` attribute preserved),
  per-element inline `style="..."`.
- **Resource extraction**: `<img>` with srcset DPR selection,
  `<picture>`/`<source>` first-match, `<a href>` (internal anchor
  detection).

### Phase LAYOUT

- **Box tree** from DOM × ComputedStyles with display-split
  (outer/inner), anonymous-block insertion per CSS 2.1 §9.2.1.1,
  `display: none`/`contents` handling, UA default display table for
  common HTML elements.
- **Taffy integration** for block / flex / grid layout (Dioxus, MIT,
  default-features-off + only the features we need).
- **Inline formatting** with greedy line breaker via UAX #14
  (`unicode-linebreak`), `text-align`/`white-space` modes, hard
  breaks, atomic inline boxes.
- **Float scaffolding** with line-shortening helpers.
- **Margin collapsing** per CSS 2.1 §8.3.1.
- **Multi-column** distribution (`column-count`/`column-width`/
  `column-gap` with greedy line distribution).
- **Tables** with auto + fixed column-width algorithms, row-group
  classification (header/body/footer for paginator repetition).

### Phase PAGINATE

- Slices a positioned box tree across pages at `floor(box.y /
  content_height)` boundaries.
- Multi-page boxes emit one PaginatedBox per page with the visible
  y-slice; preserves source IDs so PAINT can look up styles.
- A4 portrait (96dpi) and Letter (8.5×11) page presets.

### Phase PAINT

- Walks each PageFragment and emits text + borders into the existing
  `PdfWriter` / `PageBuilder`.
- HTML→PDF Y-flip applied once at emission time so all internal
  coordinates stay top-down.

### Corner-case fixes and follow-ups

After the initial cut of the HTML+CSS pipeline, corner-case
validation surfaced a set of regressions and missing features. All
of the below also ship in v0.3.37:

- **Tokenizer char-boundary safety.** The CSS tokenizer's
  `ignore_case` lookahead indexed raw byte offsets on multi-byte
  characters, panicking on any CSS source that put non-ASCII inside a
  keyword-adjacent position. Fixed.
- **Block sizing for inline-text flow.** Block boxes with only-inline
  children were given zero intrinsic height, so paint-time
  `y`-coordinates collapsed; multi-paragraph documents dropped every
  paragraph but the first, and long single paragraphs retained only
  ~20 % of their words. `run_layout` now reserves intrinsic height
  from the body font size and the inline run count.
- **Arabic / RTL shaping.** Paint now routes RTL paragraphs through
  the rustybuzz shaper (feature `system-fonts`) so contextual forms,
  ligatures, and visual reordering all work.
- **Multi-font cascade.** New
  `Pdf::from_html_css_with_fonts(html, css, Vec<(family, bytes)>)`.
  CSS `font-family` on any element resolves against the registered
  families (case-insensitive, with/without quotes); unknown families
  fall back to the first registered font. Walks up the box tree so
  inline children inherit their ancestor's family.
- **Page breaks.** `page-break-before: always` and
  `page-break-after: always` now open a fresh page, both via CSS
  rules and via inline `style="..."`. Multiple breaks accumulate.
- **`::before` / `::after` generated content.** New
  `cascade::pseudo_content_for(ss, element, PseudoKind::{Before,After})`.
  Literal strings, `attr(name)`, and `open-quote`/`close-quote` all
  resolve.
- **Opacity + `transform: translate*()`.** `opacity <= 0.01` on any
  ancestor hides an element and all its text descendants.
  `transform: translateX/Y/translate(…)` applies as a pre-paint
  offset on the box's x/y.
- **`<img>` data-URI embedding.** `<img src="data:image/png;base64,…">`
  (and `data:image/jpeg;…`, percent-encoded plain payloads) now
  decode to a real PDF Image XObject. The paint pipeline emits
  `/Do` operators against a per-page `/XObject` resource dictionary
  which `PdfWriter::finish()` now serializes — the missing
  resource-dict wiring was why prior `page.add_element(Image(…))`
  calls rendered as silent no-ops. External URLs / filesystem paths
  return `None` from `decode_image_src` so callers can resolve those
  themselves.
- **List markers.** `<ul>` items get `•` (U+2022) and `<ol>` items
  get `N.` numbering, painted in the gutter to the left of the
  `<li>`'s content box. Nested lists work on both levels.
- **`<a href>` link annotations.** Every anchor box with a non-empty
  `href` emits a PDF `/Link` annotation carrying a `/URI` action;
  inline text inside the anchor inherits the link by walking up the
  box tree. Anchors with no `href` emit no annotation.
- **Embedded fonts via `DocumentBuilder` (#382).** New
  `DocumentBuilder::register_embedded_font(name, EmbeddedFont)`.
  Text emitted through the fluent builder
  (`FluentPageBuilder::font(name, size).text(...)`, or any
  `ContentElement::Text` whose `FontSpec.name` matches a registered
  embedded font — including template headers/footers) is now routed
  through the Type-0 / CIDFontType2 path instead of silently falling
  back to Helvetica. CJK, Cyrillic, Greek, Hebrew, Arabic text
  emitted via the high-level API now actually embeds and renders.
  Unregistered font names continue to resolve against the base-14
  set. Reported by @sparkyandrew.

### Bug fixes surfaced during pre-release review

- **Base-14 bold text rendered non-bold.** The page `/Resources /Font`
  dictionary keyed entries with dashes stripped (`HelveticaBold`)
  while content streams emitted `Tf /Helvetica-Bold`. PDF readers
  silently fell back to the default font, so every bold or italic
  base-14 run came out regular. Resource-dict keys now match the
  `Tf` operator names exactly.
- **TTC system fonts (Helvetica.ttc, msgothic.ttc, …).** `fontdb`
  surfaces collection fonts as `Source::SharedFile(path, …)`, which
  the resolver previously rejected as `NoPath`. SharedFile entries
  are now read the same way as regular files, so a huge swathe of
  macOS/Windows system fonts become resolvable.
- **Unquoted multi-word `font-family`.** `font-family: DejaVu Sans,
  sans-serif` tokenises as two separate `Ident`s, so the registered-
  family lookup never matched them as a single name. The resolver
  now collects consecutive idents (whitespace-separated) into one
  candidate and flushes at top-level commas, so quoted and unquoted
  forms behave the same.
- **Memory leak in `Pdf::from_html_css` / `from_html_css_with_fonts`.**
  The factories leaked the combined CSS source, parsed stylesheet,
  DOM, and family map on every call (four `Box::leak` sites). Long-
  running processes (HTTP servers, batch converters) grew unbounded.
  The downstream APIs all accept non-'static references; the
  function now holds them in locals scoped to the call.
- **PNG alpha / soft-mask now renders.** `ImageData::from_png`
  already decoded and compressed the alpha channel, but
  `ImageContent` had no field for it and the XObject emitter hard-
  coded `SMask = None`. `ImageContent` gains a `soft_mask`, the
  html_css paint pipeline propagates it, and the XObject path
  actually emits a `/SMask` stream.
- **Shaped text round-trips via `extract_text`.** The shaped path
  (`add_shaped_embedded_text`) only recorded glyph IDs in the
  subsetter, leaving shaped runs absent from the ToUnicode CMap and
  uncopy-paste-able. The new `encode_shaped_run` maps glyph clusters
  back to source codepoints so the ToUnicode entries are complete
  for simple scripts and exact-leading-char for ligatures.
- **Reproducible PDF output.** `PdfWriter::finish` iterated
  `embedded_fonts` directly from the HashMap, randomising object-ID
  order across runs. Embedded fonts are now emitted in registration
  order via an explicit `embedded_font_order` vector.
- **Embedded-font name collisions.** Registering two fonts with the
  same display name silently overwrote the first. `embedded_fonts`
  is keyed by its `EFn` resource name (unique, monotonic) so
  registrations are independent regardless of display name.
- **fontdb Mutex serialised on slow disks.** `SystemFontDb::resolve`
  held the fontdb lock across the font-bytes `fs::read`.
  Concurrent resolve calls are now lock-free during I/O — the lock
  is released once the face path + PostScript metadata are picked.
- **Misleading docs corrected.** Module documentation previously
  claimed `background-color` rendered as a filled rect (currently a
  no-op stub) and that the writer embedded a subset of the face
  (currently embeds the full face + Identity-H, subsetter output is
  a later follow-up). Both are now reflected accurately in the
  relevant docstrings.

### Tests added in the corner-case pass

- **E2E** (`tests/test_html_to_pdf_e2e.rs`): 36 tests (was 14),
  covering every feature above plus a kitchen-sink document that
  exercises `::before`, list markers, page-break, opacity, translate,
  and `<a href>` in a single round-trip.
- **Unit**: 4 cascade pseudo-element tests, 7 paint tests (opacity /
  translate / data-URI decode), 3 inline-text sizing tests, 1 RTL
  shaper test, 1 multi-font cascade test, 1 tokenizer multi-byte
  regression test.
- Total test count: 4772 lib + 36 e2e; 168 integration suites all
  green, 0 regressions on the existing corpus.

### Limits

The supported CSS surface is documented in detail in
[`docs/HTML_TO_PDF_GUIDE.md`](docs/HTML_TO_PDF_GUIDE.md). Out of
scope: CSS filters, 3D transforms, animations, SVG-in-HTML (every
viable Rust SVG crate is MPL), MathML, `hyphens: auto`,
`shape-outside`, JavaScript execution, full-matrix `transform`
(scale/rotate), gradients, and `box-shadow`.

### Licence audit

`cargo deny check licenses` passes with **zero** MPL transitive
dependencies. The Mozilla CSS stack (`cssparser`, `selectors`,
`html5ever`, `lightningcss`, `stylo`) is all MPL-2.0; v0.3.37 hand-
rolls the equivalents to keep pdf_oxide entirely under MIT/Apache.

### Community Contributors

- **[@jmriebold](https://github.com/jmriebold)** — Filed
  [#248](https://github.com/yfedoseev/pdf_oxide/issues/248)
  ("CSS support"). That single issue is the root of this release's
  entire HTML+CSS→PDF pipeline — the hand-rolled CSS engine, the
  HTML5 tokenizer + arena DOM, Taffy-backed layout, the `::before`/
  `::after`, `page-break-*`, `<img>` data-URI, multi-font cascade,
  opacity / transform, `<a href>` link, and RTL shaping work all
  exist because he asked for it. Thank you.

## [0.3.36] - 2026-04-19
> Markdown structural extraction quality vs pdfium — Tagged-PDF
> heading and list emission, multi-column reading-order fixes,
> safer RTL handling, inline-image cap

### Markdown structural extraction (#377)

The headline change of this release. `to_markdown()` previously
consumed only the MCID *order* from `/StructTreeRoot` and then
re-derived heading levels from font-size heuristics and list
markers from glyph detection. For Word/Acrobat tagged PDFs whose
body and heading text share a point size, this dropped every
heading; for tagged lists where `LI → LBody → MCR` nests the
actual content under a Span/P, this dropped every bullet; for
tagged paragraphs whose inter-paragraph gap was less than 1.5×
line height, this merged adjacent paragraphs.

This release wires the structure tree directly into the markdown
pipeline:

- **Heading and list emission from `/StructTreeRoot`.** New
  `StructRole` (Heading(1..6), ListItem, ListItemLabel, ListItemBody)
  attached to every span via the per-MCID lookup map. The converter
  prefers the explicit role over font-size heuristics so Word-tagged
  documents recover their full heading hierarchy. Lists emit `- item`
  with paragraph breaks at every role transition. (D1)
- **Heading / list role propagated through nested MCRs.** Tagged PDFs
  commonly wrap heading content as `H1 → Span → MCR` and list bodies
  as `LI → LBody → Span → MCR`. The traversal now threads
  `InheritedContext { heading_level, list_role }` down both
  `traverse_element` and `traverse_element_all_pages`, so deeply
  nested MCRs carry the right semantic role. (D8b)
- **Per-`/StructTreeRoot` block boundary forces paragraph break.** New
  `OrderedContent.block_id` increments on every entry into a block
  element (`/P`, `/H1..6`, `/LI`, `/Lbl`, `/LBody`, `/Sect`, `/Div`,
  `/Art`, `/TR`, `/TH`, `/TD`, `/Note`, `/Reference`, `/BibEntry`,
  `/Code`); the converter splits paragraphs whenever this changes
  between adjacent spans. Tight-gap layouts (pdfa_049-style) no
  longer merge. (D5)
- **Same-baseline gate against form-heading over-fragmentation.** D5
  alone over-split horizontal heading bands like
  `# Form / # 1040 / # U.S. Individual Income Tax Return` into three
  separate headings. The block-id transition now fires only when the
  spans are also on different visual lines; same-baseline pieces
  re-join into one heading. (D5b)
- **Multi-column gutter detection.** Two spans on the same baseline
  separated by a horizontal gap > `max(3 × font_size, 30 pt)` are
  treated as belonging to different columns even when their
  block_ids would say otherwise — newspapers and two-column academic
  papers no longer concatenate cross-column tokens. (D5c)
- **Backward-x reading-order wrap detection.** When the structure
  tree's reading order goes column-major (last span of column 1 at
  x=976 immediately followed by first span of column 2 at x=192,
  same baseline), the converter now recognises the wrap as a
  paragraph break instead of joining the two into a nonsense token
  like `constitutionAssailing`. (D5d)
- **Geometric heading + list-prefix detection for untagged docs.**
  Bold + 5 % size bump promotes to H4. New
  `is_ordered_list_marker(text) -> Option<u32>` recognises `1.` /
  `12.` / `a)` / `iv.` / `A.` while conservatively rejecting figure
  captions (`1.1 Foo`) and years (`1986`). Bullet or ordered
  marker on a new line forces a paragraph break regardless of the
  geometric gap. (D2 / D3 / D4)

### RTL text — safe-by-default

- **Spurious `**bold**` markers around Arabic contextual glyphs are
  now stripped.** Initial / medial / final shape transitions
  routinely flipped the font-weight detector and emitted single-letter
  emphasis runs; the converter now recognises and removes them.
- **Bidi reorder is OFF by default.** An earlier draft of D7 ran
  `unicode-bidi`'s visual→logical reorder on every RTL line; that
  broke previously-correct logical-order PDFs (Hebrew name `בנימין`
  was being reversed to `ןימינב`). Without a reliable signal for
  source order, the safer behaviour is to preserve the input
  ordering. The reorder helper remains exported from
  `text::bidi::reorder_visual_to_logical` for callers that *know*
  their input is in visual order.

### Markdown output

- **Inline-image base64 data URIs capped at 200 KB.** PDFs with
  high-resolution diagrams previously inflated markdown output by
  10–20× (one 1.9 MB academic paper produced 11.3 MB of markdown).
  Images that exceed the cap now emit an HTML-comment placeholder
  noting the suppression and the original size. File-based image
  output (`image_output_dir`) is unaffected.

### Tests

- 80+ new unit tests in `pipeline::converters::markdown::tests`,
  `structure::traversal::tests`, and `text::bidi::tests` covering
  every defect with TDD-shaped RED→GREEN cases plus parametrised
  variations (all six heading levels, all three list roles, edge
  cases like clamped levels, baseline jitter, three-column layouts,
  the IA_0047 backward-x reproducer, etc.).

### Empirical impact

Validated against v0.3.35 baseline on a 369-PDF regression spanning
academic, government, forms, newspapers, technical, theses, IRS,
pdfium, pdfjs, safedocs, and slow-corpus subsets:

- **0 catastrophic regressions** (no `HEAD_FAIL`, no `SHRUNK_BIG` on
  real content; the three sub-50-byte SHRUNK cases are pdfjs test
  fixtures where D5b same-line joining suppresses geometric heading
  detection on minimal content).
- **Token Jaccard vs pdfium and pdftotext: median 1.000 (perfect),
  ≥0.95 on 95/106 fixtures.**
- **Token Jaccard vs pymupdf4llm: median 0.978**, ≥0.95 on 65/106
  fixtures.
- **~2× more headings emitted than pymupdf4llm** across the corpus —
  the structure-tree wiring lets pdf_oxide pick up section titles
  that font-only heuristics miss.
- Per fixture (issue #377): nougat_002 0→4 H1s + 5→34 bullets;
  nougat_011 64→266 lines; word365_structure 0→1 H1 + 2→3 bullets;
  2023-06-20-PV 0→4 H + 0→5 bullets.

### Community Contributors

- **[@Goldziher](https://github.com/Goldziher)** ([kreuzberg](https://github.com/kreuzberg-dev/kreuzberg)) —
  filed [#377](https://github.com/yfedoseev/pdf_oxide/issues/377)
  with a 727-document benchmark methodology (block-level SF1 +
  token-level TF1) comparing pdf_oxide against pdfium, plus 9
  reproducer PDFs covering the worst structural-extraction
  regressions. The clarity of that report (per-pattern bucketing,
  per-fixture gaps, and an explicit "TF1 within ±3 % so text content
  is fine, structure is the issue" framing) made the entire
  investigation tractable. The single-PR unlock that drove this
  release was identifying that pdf_oxide had a complete structure-tree
  parser whose output the markdown converter was discarding — that
  framing came directly from the issue.

## [0.3.35] - 2026-04-19
> Narrow-glyph doublet preservation in text extraction

### Text extraction correctness

- **Adjacent narrow-glyph doublets no longer collapsed at small font sizes (#378, PR #379).**
  `TextExtractor::deduplicate_overlapping_chars` and
  `deduplicate_overlapping_spans` used a hardcoded 2 pt absolute threshold to
  detect duplicate glyphs from stroke+fill render passes. For narrow glyphs
  (`l`, `r`, `I`, `i`) in compact fonts at small sizes the per-glyph advance
  width drops to ≤ 2 pt (Helvetica `l` ≈ 2.5 pt at 9 pt), so legitimate
  adjacent doublets one full advance apart fell inside the dedup window and
  one of the two glyphs was silently dropped. Visible corruption included
  `controller → controler`, `billed → biled`, `warranty → warrnty`,
  `following → folowing`, and `VIII → VII`. Builds on prior #102 / #253,
  which added same-text and same-character identity guards but kept the 2 pt
  threshold — this fix addresses the residual case where both glyphs are
  identical (passing the identity check) yet still legitimate neighbours.
  Threshold now scales with each glyph's own `advance_width` (fallback
  `bbox.width`) as `min(advance_width * 0.30, 2.0)`. Real render-pass
  duplicates sit well under 5 % of one advance apart and continue to
  collapse; heaviest kerning observed in the wild is ≤ 20 % of advance, so
  legitimate kerned neighbours are preserved. Tunables hoisted to
  `TextExtractor::DEDUP_OVERLAP_RATIO` / `DEDUP_OVERLAP_CAP_PT` associated
  constants so both dedup paths share one source of truth. Regression
  coverage spans the matrix of four narrow glyphs × three small body-text
  sizes (7 / 9 / 11 pt) on both the per-char and per-span paths, plus
  positive cases proving stroke+fill duplicates at ~0 pt offset still
  collapse.

### Community Contributors

- **[@Hugues-DTANKOUO](https://github.com/Hugues-DTANKOUO)** — Reported #378
  with a precise root-cause analysis (the 2 pt absolute threshold falling
  below one advance width for narrow glyphs in compact fonts at small sizes)
  and authored PR #379 with the advance-scaled threshold and a
  parametrised regression matrix covering the four narrow glyphs across
  three body-text sizes.

## [0.3.34] - 2026-04-18
> Idiomatic page API, structured tables, column-order, image, and ICC colour fixes

### API — Page abstraction (#371)

All four language bindings now expose a page object so callers can iterate a
document and call extraction methods on the page directly. Named consistently
as `Page` in Python, Node.js, C#, and Go.

```python
with PdfDocument("paper.pdf") as doc:
    for page in doc:           # len(doc), doc[i], doc[-1] also work
        text = page.text
        md   = page.markdown(detect_headings=True)
```

- **Python** — `Page` with lazy properties: `text`, `chars`, `words`, `lines`,
  `spans`, `tables`, `images`, `paths`, `annotations`; methods: `markdown()`,
  `plain_text()`, `html()`, `render()`, `search()`, `region()`. The pre-existing
  editor `PdfPage` is unchanged.
- **Node.js** — `Page` with cached `width`/`height`/`rotation` and extraction
  methods. `[Symbol.iterator]` and `page(index)` added to `PdfDocument`. Six
  previously native-only methods wired into the TS layer: `extractWords`,
  `extractTextLines`, `extractTables`, `extractPaths`, `getEmbeddedImages`,
  `ocrExtractText`.
- **C#** — `Page` with full sync + async surface. `doc.Pages`
  (`IReadOnlyList<Page>`) and `doc[i]` indexer added to `PdfDocument`.
- **Go** — `Page` struct with full method surface. `doc.Page(i)` and
  `doc.Pages()` added to `PdfDocument`.

### API — Structured table extraction with consistent naming (#289)

`extract_tables()` returns structured data — rows, cells with text and bounding
boxes — not just Markdown. Available on both `PdfDocument` and the new `Page`
objects across all bindings, with a single consistent type name `Table`:

| Language | Type | Cell access |
|---|---|---|
| Rust   | `Table`             | iterate `rows[i].cells[j]` |
| Python | `dict`              | `row["cells"][i]["text"]` |
| Go     | `Table`             | `table.CellText(row, col)` |
| C#     | `Table`             | `table.CellText(row, col)` |
| Node.js| `Table` (interface) | `table.cells[row][col]` |

C# previously returned only `(int RowCount, int ColCount)` tuples — now returns
a proper `Table[]` with cell text accessors, matching Go and Rust.

### Text extraction correctness

- **Multi-column reading-order interleaving fixed (#319).** On untagged
  multi-column PDFs (academic textbooks, genetics references), `extract_text`
  was applying XY-cut column ordering inside `extract_spans()` and then
  re-sorting with row-aware sort in `extract_text_with_options`, undoing the
  column structure. Result: garbled fragments like `accompaally` (= "accompa"
  from column 1 + "ally" from column 2). Fix: skip the row-aware re-sort when
  the page is genuinely multi-column. Verified on Hartwell Genetics, Murphy ML,
  and Kandel Neural Science textbooks — all known garbled tokens eliminated.
- **XY-cut column-detection improvements** for mixed-layout pages (table + body
  text). Wide spans (>55% of region width) excluded from the projection density
  so tab-expanded table rows no longer fill the column gutter. Single-character
  spans (table cell values like `G`, `T`) excluded from projection so they
  don't scatter across the gutter. Coverage check uses character-count estimate
  rather than bbox width so tab-padded rows don't masquerade as dense body text.
- **Sparse-layout false-positive guard** for `is_multi_column_page`. Copyright
  pages, title pages, and colophons can produce two X-center peaks with only
  7-10 spans per "column" — these are no longer treated as multi-column,
  preventing XY-cut from splitting sentences whose halves are at different X
  positions on the same line.
- **Font-aware column-shape gate** in `is_multi_column_page`. Fax-style and
  scattered-fragment layouts (each row built from several individually
  positioned word fragments) used to clear every prior multi-column check
  and routed through XY-cut, which then read the page column-major and could
  reverse fragments within a row. The new gate measures the fraction of
  side-spans falling into the largest X-cluster (cluster gap derived from the
  page's dominant em); body text scores ≥ 0.5 while scattered layouts score
  < 0.4. Pages that fail either side fall back to row-aware sort, so
  scanned-fax PDFs again read left-to-right line-by-line. Per-page font
  statistics are computed once via the new `pdf_oxide::layout::PageFontStats`
  type and reused by every threshold the layout pipeline derives.
- **Newline insertion on backwards-X jumps in span join.** When the upstream
  sort handed the join loop two same-baseline spans whose X positions went
  backwards (a multi-column page whose XY-cut routing groups column-side
  spans across rows so adjacent iteration items share a Y band but belong
  to different visual rows), no separator was being inserted and texts
  glued together — producing tokens like `instancesinstancesinstances` from
  three table-header cells in a stats grid. Same-baseline pairs whose
  delta-x is more negative than 3 em now emit a newline.

### Distribution

- **Node.js Linux prebuild now portable across glibc 2.35+ systems.** Previous
  builds were dynamically linked against `libstdc++.so.6` requiring
  `GLIBCXX_3.4.31` (GCC 13+), failing to load on Debian 12 stable, Ubuntu
  22.04, and RHEL 8/9. Fix: `binding.gyp` now passes `-static-libstdc++` and
  `-static-libgcc`, and the Linux runner is pinned to `ubuntu-22.04` /
  `ubuntu-22.04-arm` (glibc 2.35). The resulting `.node` is fully self-contained
  for C++ runtime — `ldd` shows only `libm`/`libc`. Size impact: +210 KB.
- **Go installer documents `@latest`.** `go run github.com/yfedoseev/pdf_oxide/go/cmd/install@latest`
  is now the recommended install command (the installer auto-resolves the
  matching version via `runtime/debug.ReadBuildInfo()`).
- **pkg.go.dev now shows Go documentation.** The Go module (rooted at
  `go/go.mod` with module path `github.com/yfedoseev/pdf_oxide/go`) was
  returning `Documentation not displayed due to license restrictions`
  because pkg.go.dev's licensecheck only inspects the module's own
  subtree — it does not walk up to the repo root where
  `LICENSE-APACHE` + `LICENSE-MIT` live. Fix: duplicate both files into
  `go/LICENSE-APACHE` and `go/LICENSE-MIT`, filenames both on
  pkg.go.dev's accepted list. Takes effect on the next tag.
- **npm, NuGet, and PyPI packages now embed both licence files.** Same
  class of gap as the Go fix: `js/package.json`'s `files` list, the C#
  `.csproj`, and the maturin `[tool.maturin] include` all omitted the
  licence text so shipped artifacts lacked the notice MIT requires.
  `js/package.json`'s `license` field also flattened to `"MIT"`,
  contradicting the crate's declared `MIT OR Apache-2.0`; corrected to
  match. The C# csproj carried a deprecated `<LicenseUrl>` alongside
  `<PackageLicenseExpression>` that NuGet warns on — removed.
- **`LICENSE-MIT` copyright corrected.** All four `LICENSE-MIT` copies
  (root, `go/`, `js/`, `csharp/PdfOxide/`) carried `Copyright (c) The
  Rust Project Contributors` left over from the `cargo init` template.
  Updated to `Copyright (c) 2025-present Yury Fedoseev`. Verified with
  google/licensecheck — all four still classify as 100% MIT, so
  pkg.go.dev / NuGet / npm license detection is unaffected.

### CI

- **Free-disk-space step added to all Ubuntu jobs that do heavy Rust + Python
  builds.** A v0.3.33 release-pipeline failure (`No space left on device` on
  `actions-runner` log writes) traced to GitHub Ubuntu runners filling up at
  the `maturin build --release` step. Now applied to `python.yml` test job
  (was only one fixed initially), `ci.yml` Python Bindings + WASM Build jobs,
  and `release.yml` Python wheel build matrix (Linux targets only via
  `if: runner.os == 'Linux'` guard).

### Image extraction correctness

- **4-bit-per-component Indexed images no longer decode to vertical-stripe
  noise (#375).** The PNG predictor decoder was honouring the numeric
  `/Predictor` value from `/DecodeParms` instead of the per-row filter
  tag byte written into each row. ISO 32000-1:2008 §7.4.4.4 makes the
  per-row tag authoritative: a producer may declare `/Predictor 12` (Up)
  on the parameters and still write tag 0 (None) on every row. Reading
  the declared predictor instead produced Up-cascade on raw index bytes,
  rendering a 710×1012 scanned-book page as a diagonal-stripe noise
  pattern. Reported by @Charltsing.
- **Indexed palette streams whose first byte is `0x0D` (CR) or `0x0A` (LF)
  no longer decode to solid black (#375).** `decode_stream_data` was
  running a post-parse `trim_leading_stream_whitespace` pass that
  stripped CR/LF bytes from the start of every unencrypted stream. The
  parser already consumes exactly one EOL after the `stream` keyword per
  ISO 32000-1:2008 §7.3.8.1, so re-trimming corrupted binary streams
  that legitimately start with those bytes. For an Indexed-backed image,
  shrinking a 4-byte CMYK palette `0d 0c 0c 04` to 3 bytes pushed every
  lookup into the expander's out-of-range branch, producing `(0,0,0)`
  for every pixel. Reported by @Charltsing.
- **DeviceCMYK → DeviceRGB fallback now matches ISO 32000-1:2008 §10.3.5
  (#375).** All CMYK→RGB paths — image-level bulk conversion,
  Indexed-CMYK palette expansion, content-stream fill/stroke colour
  state, JPEG CMYK decoding — now use the spec's additive-clamp formula
  `R = 1 − min(1, C + K)`. Four inline copies and three helper functions
  were collapsed onto this single form; the common multiplicative
  `(1-C)(1-K)` variant differed on heavily-inked samples and was the
  default we inherited from imaging libraries, not what the spec specifies.

### Colour management (new)

- **Real ICC profile-driven colour conversion via qcms (#375; opt-out
  `icc` feature, on by default).** When a PDF's `/ICCBased` colour space
  or `/OutputIntents → DestOutputProfile` provides an ICC profile, image
  extraction now compiles it to a `qcms::Transform` and routes CMYK
  samples through the CMM instead of the §10.3.5 fallback. RGB- and
  gray-ICCBased profiles use the same pipeline. The graphics-state
  rendering intent (`/Intent` on image dictionaries, `/RI`, or the `ri`
  operator) is honoured; unrecognised intent names fall through to
  `RelativeColorimetric` per §8.6.5.8. qcms is pure Rust (no C/FFI) so
  WASM and C# AOT builds keep working; opt out with
  `default-features = false`. Reported by @Charltsing.
- **New `pdf_oxide::color` module** exposes `IccProfile`, `IccHeader`,
  `RenderingIntent`, and `Transform` for consumers that want to drive
  colour conversion directly.
- **Measured impact on a representative CMYK-heavy fixture** (218
  images, `/ICCBased 4` throughout): mean PSNR vs poppler's reference
  rendering improved from 27.9 dB (§10.3.5 fallback) to 39.2 dB
  (qcms). Worst-case PSNR rose from 16.4 dB ("visibly wrong saturation")
  to 33.8 dB ("perceptually indistinguishable"). A representative blue
  swatch shifted from `RGB(62, 142, 252)` to `RGB(58, 123, 190)` vs the
  ICC reference's `RGB(62, 124, 191)`.

### Community Contributors

- **[@SeanPedersen](https://github.com/SeanPedersen)** — Proposed the page-first
  API (#371) with lazy evaluation and sequence semantics. Python follows his
  design exactly; extended to Node.js, C#, and Go.
- **[@pdenapo](https://github.com/pdenapo)** — Requested structured table
  extraction returning data structures rather than Markdown (#289), which
  prompted the cell-text API surfacing in C# / Node.js and the `Table` rename
  for cross-language consistency.

## [0.3.33] - 2026-04-16
> Text extraction, image correctness, and memory safety fixes

### Text extraction correctness

- **ToUnicode CMap miss returns U+FFFD instead of ASCII ciphertext (#363).** Subset Type0 fonts whose ToUnicode CMap doesn't cover a CID now emit the replacement character instead of falling through to the Identity-H `cid-as-Unicode` path that produced strings like `%B+$%8A//$2*%01*1%6APP`.
- **Intra-word TJ kerning no longer splits words (#365).** Letter-pair kerning of 0.10–0.20 em inside single words (`[(diffe) -150 (rent)]`) no longer triggers space insertion. Validated on 5 Kreuzberg fixtures — zero split-word patterns.
- **Cyrillic / non-Latin text recovered from UTF-8 mojibake (#317).** Fonts with Latin-only encoding and no ToUnicode CMap that carry raw UTF-8 byte sequences now decode correctly. Validated on `issue20232.pdf` — Russian engineering text readable.
- **FlateDecode partial-recovery rejects garbage output (#364).** MS Reporting Services PDFs (`nougat_026.pdf`) whose content streams failed mid-decompress were returning 128 bytes of pseudo-random data. Partial-recovery paths now validate output via `looks_like_real_stream` before accepting. Pages 1/2/5 go from 0 → 848/792/321 bytes.

### Image extraction

- **Indexed + ICCBased palette correctly resolves component count (#373).** Unresolved ICC stream references inside the Indexed base array caused `/N` to default to 3 instead of reading the actual value (4 = CMYK), producing diagonal-stripe artifacts. Reported by @Charltsing.
- **Lab-base Indexed palettes converted to sRGB (#337).** Palette bytes in CIE L\*a\*b\* are now converted through Lab→XYZ→sRGB instead of being reinterpreted as raw RGB.

### Memory and performance

- **All internal caches bounded (PR #369, #354).** Object cache (64 MB), font caches (256–512 entries), XObject span/image caches (1024 entries), and global CMap cache (1024 entries) all use FIFO eviction. Cache utilities extracted to `src/cache.rs`.
- **Path extraction OOM on chart-heavy PDFs fixed (PR #369).** Added CTM-aware `processed_xobjects` dedup — same XObject at same position is deduplicated, same XObject at different positions processes separately.
- **Mutex poison resilience.** `MutexExt::lock_or_recover()` replaces 72 `.lock().unwrap()` calls.

### Dependencies

- **RustCrypto cipher 0.5 ecosystem (PRs #352, #295, #291).** `aes` 0.8→0.9, `cbc` 0.1→0.2, `sha2` 0.10→0.11, `sha1` 0.10→0.11, `md-5` 0.10→0.11.

### Test suite

- 13 dead/stale ignored tests removed; 3 previously-ignored tests fixed and un-ignored.
- Regression tests added: ToUnicode CID-miss (3 tests), FlateDecode stream boundary framing (4 variants), TJ intra-word kerning, Cyrillic encoding and UTF-8 sniff (2 tests), dedup flow-prose preference, reading-order glyph sort stability (2 tests), Indexed Lab palette conversion.
- **Suite: 6,300 passed, 0 failed, 228 ignored.**

### Community Contributors

Thank you to everyone who reported issues, filed reproducers, or contributed code for this release!

- **[@Charltsing](https://github.com/Charltsing)** — Reported the Indexed + CMYK image extraction failure (#373) with a reproduction PDF and screenshot comparison against pdfimages (xpdf), which exposed the unresolved ICC stream reference bug that had been silently producing garbled diagonal-stripe artifacts since the Indexed palette support landed in v0.3.27.
- **[@ddxtanx](https://github.com/ddxtanx)** — Reported the unbounded memory growth during multi-page extraction (#354) with profiling data that showed object and font caches consuming 200 MB+ on a 609 KB arXiv PDF. This drove the bounded-cache work in PR #369.
- **[@andrewjradcliffe](https://github.com/andrewjradcliffe)** — Authored PR #369 implementing bounded FIFO caches for all internal caches, CTM-aware XObject dedup for the path extractor OOM, `MutexExt` poison-recovery trait, Python binding hardening, and markdown inter-group spacing. The PR also included comprehensive unit tests for all new cache types.

## [0.3.32] - 2026-04-15

### Release pipeline

- **Fix `x86_64-pc-windows-gnu` native-lib build failing the v0.3.31 release.** The new `scripts/shrink-staticlib.sh` introduced in v0.3.31 ran `objcopy --strip-debug` on every archive member. The MinGW cross-compile toolchain emits split-debug `.dwo` members that contain *only* DWARF sections; after stripping those sections the member has no sections left and objcopy aborted the whole archive with `'...rcgu.dwo' has no sections`, failing the job that produces the Go Windows-x64 FFI tarball. Fix: drop `.dwo` archive members via `ar d` before invoking `objcopy`. No functional change to Rust, Python, Node, WASM, or C# artifacts — those built and uploaded successfully in v0.3.31; this release exists solely to unblock the Windows-x64 Go install path.

## [0.3.31] - 2026-04-15

### Text extraction correctness

- **`extract_text(n)` returned page 0's content for every `n` on PDFs that share one Form XObject across all pages (#346, B1).** Certain producers (notably ExpertPdf) emit one big Form XObject containing every page's text and give each page's content stream a different CTM translation to clip into its slice. Two cache/filter bugs stacked: (1) `xobject_spans_cache` keyed spans by `ObjectRef` only and returned CTM-transformed page-0 coordinates to every subsequent page; (2) even once the cache was CTM-gated, the extractor had no awareness of the content-stream `W n` clipping operator, so every page emitted the whole stack at distinct but out-of-bounds Y coordinates. Fix: cache only when the caller CTM is identity, and post-filter extracted spans by the page's MediaBox (with a 2pt bleed tolerance). Added `Matrix::is_identity()`. Regression test at `tests/test_b1_shared_form_xobject_per_page_ctm.rs`. Largest single-fixture improvement in this release — `nougat_005.pdf` TF1 **0.254 → 0.901**.

- **Running-artifact detector stripped the cover-page title when it happened to repeat as the per-page running header (B3).** Reports like "Fiscal Year 2010 Appropriations Act" or "University of Oklahoma 2009" appear at the top of every page *and* are the document title on page 1. The detector classified them as chrome and removed them from page 1 too. Fix: track first-seen page per signature (across all pages, not just body-content pages), skip the artifact marking on that first occurrence. Covers the edge case where the cover page is all-chrome and would otherwise be skipped by the body-content gate. Regression test at `tests/test_b3_first_occurrence_of_running_header_kept.rs`.

- **Multi-column reading order via XY-cut (B4).** `extract_text` used a row-aware Y-band sort that interleaved left/right columns on newspaper / academic layouts: `LeftCol-row1 RightCol-row1 LeftCol-row2 …`. Added `is_multi_column_page` heuristic (body-span X-center histogram with vertical-overlap confirmation, a 15% chrome-band exclusion so header banners don't trip the detector, 25%-per-side minimum column mass) that routes detected multi-column pages through the existing `XYCutStrategy`. Single-column pages stay on the cheap row-aware path. Regression test synthesises a 2×20 interleaved grid at `tests/test_b4_two_column_reading_order.rs`.

- **Stroke+fill labels no longer produce doubled words (B7).** Map/poster PDFs render every label twice — once stroked for the outline, once filled — and both passes landed as distinct `TextSpan`s at essentially the same CTM. The downstream merge step concatenated them, producing `"EverestEverest"`, `"CentralCentral"`. New `dedup_stroke_fill_overlap` runs before existing positional dedup: bucket by lowercased text, drop any later span whose bbox overlaps an earlier same-text span by ≥ 70% IoU. Conservative thresholds (≥2-char minimum, using `.chars().count()` not `.len()` so non-ASCII glyphs are handled correctly). Regression test at `tests/test_b7_stroke_fill_dedup.rs`.

- **Soft-hyphen line-break rejoin (B8a).** Typographic hyphenation — `"scruti-\nneer"` for `"scrutineer"`, `"disinfec-\ntion"` for `"disinfection"` — previously preserved the hyphen and newline. Added `dehyphenate_line_breaks` to the plain-text cleanup pipeline: rewrites `<lowercase>-[ \t]*\n[ \t]*<lowercase>` → concatenation. Conservative on both sides (requires ASCII lowercase before and after) so compound hyphens (`"state-of-the-art"`), proper-noun fragments (`"co-\nWorker"`), and bullet markers stay intact.

- **TrueType cmap format 0 parser (B9).** Microsoft Office Word/Excel subset fonts (Calibri, Times New Roman) sometimes ship only a format-0 (legacy 1-byte Mac Roman) cmap. Previously these fonts bailed with "Unsupported cmap format: 0" and the font had no glyph→Unicode mapping, which cascaded into text extraction losing content from that font. Added `parse_cmap_format0` — reads the 6-byte header + 256 glyph IDs, maps byte codes 0x00–0x7F as ASCII pass-through and 0x80–0xFF through the full Mac Roman → Unicode table (so byte 0x8A correctly decodes to `ä`). Truncated glyph arrays surface as parse errors rather than silent zero-glyph output.

### Verification infrastructure

- **`tools/benchmark-harness/` — TF1/SF1 extraction quality measurement crate (#320).** New workspace member that computes **TF1** (bag-of-words F1 on lowercase alphanumeric tokens) and **SF1** (block-weighted structural F1 with LIS ordering penalty) against ground-truth markdown. Methodology mirrors Kreuzberg's harness so numbers are directly comparable. Includes engine adapters for `pdf_oxide` (in-process), `pdftotext` (poppler subprocess), and `pdfium` (gated behind `--features pdfium`); a consensus-baseline mode for corpora without manual ground truth; and a `diff` subcommand with regression gates (default: fail on mean TF1 drop > 0.5pp or per-fixture drop > 5pp). `scripts/fetch-fixtures.sh` clones Kreuzberg's Apache-2.0 fixture set without vendoring PDFs into our repo. Makefile targets: `make benchmark-fetch`, `make benchmark-run`, `make benchmark-compare`. 18 unit tests.

  **Cumulative impact on the 78-unique-fixture Kreuzberg corpus vs v0.3.30 baseline:**
  - TF1 mean: 0.919 → **0.930** (+1.1pp)
  - TF1 p10 (hard tail): 0.776 → **0.849** (+7.3pp — tied with pdftotext)
  - SF1 mean: 0.337 → 0.355 (+1.8pp) — pdf_oxide leads pdftotext by +10.8pp SF1 on this corpus
  - Runtime: −42%
  - Zero per-fixture TF1 regressions > 0.5pp

  Four follow-up work items filed with precise reproducers: #363 (ToUnicode CID-miss on specific MS Office subset fonts), #364 (FlateDecode stream offset bug on MS Reporting Services PDFs), #365 (intra-word TJ space calibration), #366 (CI wiring for the harness), #367 (docling-parse adapter), #368 (markdown adapter for the pdf_oxide engine).

### Earlier bug fixes included in this release

- **Rendering: `Page index N not found by scanning` on PDFs whose xref mis-flags page objects as free** — when a producer emits a corrupted xref table with `f` entries pointing at real objects (common in several large regulatory PDFs in the wild), `load_object` previously resolved every such object to `Null` per §7.3.10. If the page objects were uncompressed the page tree traversal would bottom out in nulls; if they were packed into `/Type /ObjStm` the `get_page_by_scanning` fallback never reached the content at all. Two recovery paths now trigger before the `Null` fallback: (1) if the file body contains an `N G obj` marker for the supposedly-free id, load it from the scanned offset — the same mechanism already used for objects missing from the xref entirely; (2) if not found in the body, perform a one-time raw-pattern scan for every `/Type /ObjStm` in the file, parse each, and cache all contained objects (overwriting the earlier `Null` entries). The `get_page_by_scanning` fallback now unions `xref.all_object_numbers()` with the newly-cached ObjStm ids so pages whose xref slot says `f` but whose content lives inside an object stream are visible to the scanner; its heuristic second pass (page-shaped dicts without `/Type`) now also runs as a complement rather than only when pass 1 finds zero pages. Also unifies the `id <= 10` code path with the general path — previously low-numbered free-flagged objects hit a broken "fall through" branch that still ended up Null.
- **Rendering: `Invalid object number in header: j` on PDFs whose xref offsets are off by a handful of bytes** — the same SEBI-style PDF also carries a second corruption shape: `in_use=true` xref entries whose byte offsets point ~3 bytes BEFORE the real `N G obj` header (into the previous object's `endobj` tail). The existing `find_object_header_backwards` fallback only triggered when no `obj` keyword was found at all, not when the keyword parsed but the preceding tokens were junk like `j`. `load_uncompressed_object_impl` now catches the parse-as-number failure, re-queries `scan_for_object` for the same id, and if the scan recorded a different offset retries from there. With both fixes live, the report's 253-page PDF goes from 0 → **253 pages renderable** (was 0 before the free-flag recovery, 200 with just that fix, 253 with the combined offset recovery). Regression tests in `tests/test_xref_free_flag_corruption.rs` cover both corruption shapes plus the clean-baseline and genuinely-free negative cases.

### BREAKING — Go module install flow

- **Native Rust libraries are no longer committed to `go/lib/`** — after landing the 63% staticlib shrink (below), the committed payload would still have been ~130 MB per release, accumulating indefinitely in git history. v0.3.31 instead publishes per-platform `pdf_oxide-go-ffi-<platform>.tar.gz` as GitHub Release assets and ships a small Go installer at `go/cmd/install`. Consumers run it once per machine:
  ```
  go get github.com/yfedoseev/pdf_oxide/go
  go run github.com/yfedoseev/pdf_oxide/go/cmd/install@latest
  # Installer prints the CGO_CFLAGS / CGO_LDFLAGS to export
  ```
  The installer downloads the matching asset into `~/.pdf_oxide/v<version>/`, SHA-256 verifies it against the signed `.sha256` published alongside, and either prints the env vars to export or (with `--write-flags=<dir>`) generates a `cgo_flags.go` next to the user's code. Monorepo / source-tree builds use `-tags pdf_oxide_dev` which points CGo at `target/release/libpdf_oxide.a` directly — no installer needed.

  **`@latest` just works** — the installer reads its own module version from `runtime/debug.ReadBuildInfo()`, so every tagged release auto-matches its FFI assets without a release-time sed step. `go run .../cmd/install@latest` always resolves to the matching `.tar.gz`.

  **Why:** shipping ~130 MB of binary in git per release was bloating clone time and accumulating to GBs over dozens of releases. This is the approach Kreuzberg (https://github.com/kreuzberg-dev/kreuzberg/blob/main/packages/go/v4/cmd/install/main.go) and similar Rust-in-Go projects use. Repo size per release bump drops to ~0 KB; clone stays fast forever.

  **Migration:** consumers upgrading from v0.3.30 must run the install command once and export the printed `CGO_*` env vars (or add them to their shell profile / CI env). No code changes to the Go API. `go get` without the install step will fail at link time with `undefined reference to pdf_document_open ...` — the installer fixes this.

- **Go release pipeline hardening** — three ordering + integrity fixes landed alongside the install-flow switch:
  - **SHA-256 gate end-to-end.** `package-go-ffi` emits `pdf_oxide-go-ffi-<platform>.tar.gz.sha256` next to each tarball (attached to the GitHub Release). The Go installer downloads both and aborts with a checksum mismatch if they don't match; `--skip-checksum` bypasses for offline/air-gapped installs. The same `.sha256` is verified by `verify-go-install` in CI before the release is even published.
  - **verify-go-install is now a publish gate.** `create-release` depends on `verify-go-install` — that job extracts the freshly-built tarball, matches the sha256, then builds a `FromMarkdown → Save → Open → PageCount` consumer against a local `replace` directive. A broken `.a`, a missing symbol, or a stale `cgo_dev.go` blocks the release instead of leaking through.
  - **`go/v<version>` tag is pushed last, not first.** A new `tag-go-module` job runs *after* `create-release` has uploaded the FFI tarballs. Previously the tag was pushed during packaging, creating a window where `go install @latest` could resolve a tag whose FFI assets 404'd. Tag creation is gated on `!contains(version, '-')` so prerelease `-rc.1` tags never reach sum.golang.org.

### Release Infrastructure (artifact size reductions)

- **Shrink Rust static libs 62.8% before packaging** — Rust-produced staticlibs carry 35 MB of `.llvmbc` (LLVM bitcode for cross-crate LTO) + 4 MB of DWARF per platform, none of which CGo's linker or node-gyp ever uses. New `scripts/shrink-staticlib.sh` strips both via `objcopy --remove-section=.llvmbc --remove-section=.llvmcmd --strip-debug` (Linux / Windows-GNU) or `strip -S` (macOS) inside the `build-native-libs` job. Per-platform `libpdf_oxide.a` drops from ~71 MB to ~26 MB. All 85 Go-consumed FFI symbols verified intact post-strip.
- **Strip the npm `.node` addon** — `node-gyp rebuild` left the addon unstripped (17 MB, `with debug_info, not stripped`). Added post-build `strip --strip-unneeded` (Linux) / `strip -x` (macOS) in the `build-nodejs` job. Combined with the upstream staticlib shrink, the Linux `.node` is expected to drop from 17 MB to ~7 MB.
- **Drop sourcemaps from the npm tarball** — `js/tsconfig.json` sets `declarationMap: false` + `sourceMap: false` for the published build. File count falls from 211 → 107 (removes 104 `.js.map` / `.d.ts.map` files). `.d.ts.map` was never useful to consumers; `.js.map` is moot without TS sources, which we don't ship.
- **Fix crate sdist leak (pulled in 47 unrelated files)** — Cargo's `include` uses gitignore-style globs, so the bare `"README.md"` entry was matching every README.md recursively, including 27 `js/node_modules/*/README.md` dependency READMEs and 20 subdirectory READMEs. Anchored all patterns with a leading `/` — sdist file count 308 → 264.
- **Tighten NuGet symbol package** — `EmbedAllSources` dropped from `true` to `false` in `csharp/PdfOxide/PdfOxide.csproj`. SourceLink + the embedded PDB already serve sources on demand from the git SHA, so embedding every source file into the `.snupkg` was pure bloat. Added defensive `<None Remove="..\..\target\**\*.pdb" />` to prevent native PDBs from landing in `runtimes/` (nuget.org's snupkg validator rejects native PDBs).

### Thanks

Issues reported or features requested by: [@Goldziher](https://github.com/Goldziher) (#320 benchmark harness), [@ddxtanx](https://github.com/ddxtanx) (#346 sort-order panic, #354 memory leak on page 12), [@frederikhors](https://github.com/frederikhors) (#325 rendering regression), [@Charltsing](https://github.com/Charltsing) (#344 CMYK JPEGs), [@FireMasterK](https://github.com/FireMasterK) (#345 page-scan failures), [@Jeevaanandh](https://github.com/Jeevaanandh) (#353 yanked libflate dep).

## [0.3.27] - 2026-04-12

### Language Bindings

- **Go: migrate from cdylib to staticlib for self-contained binaries (#334)** — `pdf_oxide` now produces `libpdf_oxide.a` alongside the cdylib (new `staticlib` entry in `Cargo.toml`'s `crate-type`), and `go/pdf_oxide.go` links the archive directly via per-platform `#cgo ... LDFLAGS` with the exact system-library list rustc needs. The resulting Go binary is fully self-contained — no `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH` / `PATH` configuration required. Windows x64 is produced via a new `x86_64-pc-windows-gnu` cross-compile row in the release matrix; Windows ARM64 temporarily stays on dynamic `pdf_oxide.dll` until `aarch64-pc-windows-gnullvm` stabilises.
- **Node.js: ship prebuilt native bindings via platform subpackages (#335)** — switched to the napi-rs style prebuilt-binary model: the main `pdf-oxide` package drops the install hook, declares per-platform `pdf_oxide-<triple>` subpackages as `optionalDependencies`, and ships only compiled `lib/` + `README.md`. `binding.gyp` links the `libpdf_oxide.a` / `pdf_oxide.lib` staticlib with per-OS system-library lists, so the resulting `.node` is self-contained. `npm install pdf-oxide` now works out of the box with no TypeScript, Python, C++ toolchain, or native lib on the consumer's machine.
- **C#: migrate all 881 P/Invoke declarations from DllImport to LibraryImport for NativeAOT (#333)** — `PdfOxide` on NuGet is now NativeAOT-publish-ready and trim-safe. Target frameworks trimmed to `net8.0;net10.0`. `IsAotCompatible=true` and `IsTrimmable=true` flags enabled. The `build-csharp` release job gains a `Verify NativeAOT publish` step that `dotnet publish` a tiny consumer with `PublishAot=true` + `TreatWarningsAsErrors=true` on net10.0. Requested by @Charltsing.
- **OCR FFI bridge for Go, C#, and Node.js** — added 4 `pub extern "C" fn` declarations to `src/ffi.rs` wrapping `src/ocr::OcrEngine`: `pdf_ocr_engine_create`, `pdf_ocr_engine_free`, `pdf_ocr_page_needs_ocr`, `pdf_ocr_extract_text`. Each has `#[cfg(feature = "ocr")]` with the real implementation and `#[cfg(not(feature = "ocr"))]` stub returning `ERR_UNSUPPORTED`. Previously only Python had OCR (via direct pyo3); now Go, C#, and Node.js can also use OCR when built with `--features ocr`. Go gains `NewOcrEngine()`, `NeedsOcr()`, `ExtractTextWithOcr()`.
- **Node.js binding.cc cleanup** — deleted 12 hallucinated C++ class methods that referenced nonexistent FFI functions (ML/analysis ×7, XFA parse/free ×2, rendering extras ×3). Wired 6 rendering/annotation/PDF-A functions to their real Rust FFI names using Go's working code as the reference. Fixed macOS framework linking (`xcode_settings.OTHER_LDFLAGS`) and MSVC C++20 (`/std:c++20`).

### Bug Fixes

- **Image extraction: `Invalid RGB image dimensions` error on PDFs with Indexed color space images (#311)** — `extract_image_from_xobject` now resolves Indexed palettes via `resolve_indexed_palette` and expands indices through `expand_indexed_to_rgb`, supporting 1/2/4/8 bpc with RGB/Grayscale/CMYK base color spaces. Reported by @Charltsing.
- **Encryption: AES-256 (V=5, R=6) PDFs returned empty or garbled text (#313)** — three independent fixes: uncompressed-object string decryption, push-button widget `/MK /CA` caption extraction, and Algorithm 2.B termination off-by-one correction.
- **Reading order: `ColumnAware` fragmented single-column body text (#314)** — added `is_single_column_region` guard, fixed vertical-split partition inversion. Verified on RFC 2616, Berkeley theses, EU GDPR.
- **Tables: product data sheet label/value rows rendered far from their section (#315)** — replaced with inline-table-insertion scheme that drains tables at their spatial position.
- **Reading order: tabular content interleaved by Y jitter (#316)** — added `row_aware_span_cmp` with 3pt Y-band quantisation. CJK rowspan-label columns preserved through spatial table detector (#329).
- **Text extraction: adjacent Tj/TJ operators concatenated without spaces (#326)** — lowered word-separation threshold to match pdfium's heuristic.
- **Text extraction: fallback-width inflation on fonts with no `/Widths` array (#328)** — added `FontInfo::has_explicit_widths()` and `space_gap` correction for proportional fonts.
- **Text extraction: Arabic content in visual order instead of reading order (#330)** — added Pass 0 pre-shaped Arabic span reversal.
- **Encryption: object cache not invalidated after successful late authenticate() (#323)** — drops `object_cache` on the authenticated transition.
- **Images: Indexed palette expander hardened against DoS and truncation (#324)** — `checked_mul` + 256 MiB guard + truncation rejection.
- **Rendering: slow cold-cache start, dropped ligatures, text missing on subset-CID fonts (#325, #331 R1/R2/R4)** — fixed multi-character cluster width accumulation, Arabic/Latin ligature expansion, and system fontdb caching. Reported by @frederikhors.

### Release Infrastructure

- **Go module tag creation moved to end of pipeline** — `update-go-native-libs` now depends on ALL build + verify jobs. The Go tag is created only after the full build matrix is green, and publishes are gated on it. This prevents sum.golang.org from permanently caching a broken tag hash on failed runs.
- **`verify-go-install` uses local path verification** — uses `go mod edit -replace` against the locally-staged checkout instead of `go get @vX.Y.Z`, eliminating sum.golang.org contact entirely during CI.
- **Go tag creation guarded against re-push** — skips if tag already exists on remote.

### Tooling

- **`scripts/regression_harness.py`** — new self-contained regression harness. Subcommands: `collect` / `run` / `diff` / `groundtruth` / `show`. 60-PDF curated corpus with `text`, `markdown`, and `html` format support.

### Community Contributors

Thank you to everyone who reported issues or filed detailed reproducers for this release!

- **@Charltsing** — Reported the Indexed color space image extraction failure (#311) with a reproduction PDF that exposed a long-standing gap in palette handling, and requested the `DllImport → LibraryImport` migration for NativeAOT-ready C# bindings (#333).
- **@Goldziher** — Reported four extraction issues (#313, #314, #315, #316) with clear repro snippets that let us localise the AES-256 string-decryption gap, the Algorithm 2.B termination off-by-one, the single-column XYCut fragmentation, the inline-rendering gap on product data sheets, and the row-aware sort gap for tabular content. Also raised the pdfium-parity bar (#320) that drove the corpus-wide quality audit and the regression harness.
- **@frederikhors** — Reported the rendering-path bugs on the `rendering` feature (#325): cold-cache slowness, dropped ligatures, missing text on subset-CID fonts, and a font-specific vertical flip. Triage of the report surfaced four distinct signatures (#331 R1-R4); the three that we could reproduce ship in this release.

## [0.3.24] - 2026-04-09
> New Language Bindings: JavaScript / TypeScript, Go, and C#

This release ships official bindings for JavaScript/TypeScript, Go, and C#, built on a shared C FFI layer. 100% Rust FFI parity across all three.

### Features

- **JavaScript / TypeScript bindings** (`pdf-oxide` on npm) — N-API native module with `Buffer`/`Uint8Array` input, `openWithPassword()`, worker thread pool, `Symbol.dispose`, rich error hierarchy, and complete API coverage: document editor, forms, rendering, signatures/TSA, compliance, annotations, extraction with bbox. Full TypeScript type definitions included.
- **Go bindings** (`github.com/yfedoseev/pdf_oxide/go`) — Full API with goroutine-safe `PdfDocument` (`sync.RWMutex`), `io.Reader` support, functional options pattern, `SetLogLevel()`, and ARM64 CGo targets.
- **C# / .NET bindings** (`PdfOxide` on NuGet) — P/Invoke with `NativeHandle` (SafeHandle), `IDisposable`, `ReaderWriterLockSlim` thread safety, `async Task<T>` + `CancellationToken`, fluent builders, LINQ extensions, plugin system. ARM64 NuGet targets (linux-arm64, osx-arm64, win-arm64).
- **C FFI layer (`src/ffi.rs`)** — 270+ `extern "C"` functions covering the full Rust API surface.
- **Shared C header (`include/pdf_oxide_c/pdf_oxide.h`)** — Portable header for all FFI consumers.
- **`pdf_oxide_set_log_level()` / `pdf_oxide_get_log_level()`** — Global log level control exposed to all language bindings.

## [0.3.23] - 2026-04-09

### Bug Fixes

- **Text extraction: SIGABRT on pages with degenerate CTM coordinates (#308)** — extracting text from certain rotated dvips-generated pages (e.g., arXiv papers with `Page rot: 90`) caused a 38 petabyte allocation and SIGABRT. Degenerate CTM transforms produced text spans with bounding boxes ~19 quadrillion points wide, which blew up the column detection histogram in `detect_page_columns()`. Per PDF 32000-1:2008 §8.3.2.3, the visible page region is defined by MediaBox/CropBox, not by raw user-space coordinates. Now `detect_page_columns()` uses median-based outlier rejection to exclude degenerate spans from the histogram, with a 10,000pt hard cap as defense-in-depth. Preserves all 1516 characters on the affected page (matching v0.3.19 output). Reported by @ddxtanx.
- **Editor: images and XObjects stripped on save (#306)** — opening a PDF containing images, making any edit (or none), and saving produced an output with all images removed. The cause was that `write_full_to_writer` only serialized Font resources from the page Resources dictionary, silently dropping XObject (images, form XObjects) and ExtGState entries. Now writes XObject and ExtGState dictionary entries alongside fonts. Also wires up pending image XObject references from `generate_content_stream` into the page Resources dictionary. The `create_pdf_with_images` example was also affected — output contained no images. Reported by @RubberDuckShobe.
- **Rendering: garbled text on systems without common fonts (#307)** — rendering any PDF with text produced random symbols or black rectangles on Linux systems without Arial/Times New Roman installed (e.g., minimal EndeavourOS). The PDF's non-embedded fonts (ArialMT, Arial-BoldMT, TimesNewRomanPSMT) relied on system font availability, but font parsing failures were silent and the fallback font list was too narrow. Now logs a warning with the font name when parsing fails, added DejaVu Sans, Noto Sans, and FreeSans to the system font fallback chain, and logs an actionable message suggesting which font packages to install (`liberation-fonts`, `dejavu-fonts`, or `noto-fonts`). Reported by @FireMasterK.
- **Editor: form field page index always reported as 0** — `get_form_fields()` hardcoded `page_index` to 0 for all fields read from the source document, so fields on page 2+ were incorrectly placed. Now builds a page-ref-to-index map and resolves the actual page from each widget annotation's `/P` entry.
- **Text extraction: fix Tf inside q/Q test** — the `test_extract_save_restore` unit test was ignored due to malformed PDF syntax (`q 14 Tf` missing font name operand). Fixed to valid syntax and unignored. The save/restore mechanism itself was already correct.

### Docs

- **Remove stale CID font widths TODO** — the comment claimed Type0 CID font widths were "not yet implemented", but `parse_cid_widths` and `get_glyph_width` already handled them correctly.

### Community Contributors

Thank you to everyone who reported issues for this release!

- **@ddxtanx** — Reported SIGABRT crash on rotated dvips PDFs (#308) with a clear reproduction case and backtrace. Identified it as a regression from #272.
- **@RubberDuckShobe** — Reported images being stripped on save (#306). Confirmed the issue also affected the `create_pdf_with_images` example.
- **@FireMasterK** — Reported garbled text rendering on EndeavourOS (#307) and provided the test PDF with non-embedded Arial fonts.

## [0.3.22] - 2026-04-08
> Thread-Safe PdfDocument, Async API, Performance, Community Fixes

### Breaking Changes

None. All changes are backward-compatible.

### Features

- **Thread-safe `PdfDocument` — Send + Sync (#302)** — replaced all 16 `RefCell<T>` with `Mutex<T>` and `Cell<usize>` with `AtomicUsize`. `PdfDocument` can now safely cross thread boundaries. Removes `unsendable` from `PdfDocument`, `FormField`, and `PdfPage` Python classes. Enables `asyncio.to_thread()`, free-threaded Python (cp314t), and thread pool usage without `RuntimeError`. Reported by @FireMasterK (#298).
- **`AsyncPdfDocument`, `AsyncPdf`, `AsyncOfficeConverter` (#217)** — complete async API with auto-generated method wrappers. All sync methods are available as async. Requested by @j-mendez.
- **Free-threaded Python support (#296)** — `#[pymodule(gil_used = false)]` declares GIL-free compatibility for cp314t. Requested by @pcen.
- **Word/line segmentation thresholds (#249)** — `extract_words()` and `extract_text_lines()` accept optional `word_gap_threshold`, `line_gap_threshold`, and `profile` kwargs. New `page_layout_params()` method and `ExtractionProfile` class expose adaptive parameters. Contributed by @tboser.

### Bug Fixes

- **CLI split/merge blank pages (#297)** — merge now writes merged page refs; split now filters removed pages from Kids. Reported by @Suleman-Elahi.
- **Rendering: skip malformed images (#299, #300)** — images with missing `/ColorSpace` or invalid dimensions are skipped with a warning instead of crashing the page render. Also handles malformed images inside Form XObjects. Reported by @FireMasterK.
- **Structure tree cycle SIGSEGV (#301)** — cyclic `/K` indirect references in malformed tagged PDFs caused stack overflow. A visited-object set now breaks cycles. Contributed by @hoesler.
- **`horizontal_strategy: 'lines'` text fallback gate (#290)** — setting `horizontal_strategy` to `lines` now correctly suppresses text-based row detection. Each axis is checked independently. Contributed by @hoesler.
- **`vertical_strategy` Python parsing (#290)** — `vertical_strategy` was never read from the Python `table_settings` dict, always defaulting to `Both`. Contributed by @hoesler.

### Performance

- **Cache structure tree** — parsed once and cached; non-tagged PDFs skip parsing via MarkInfo check.
- **Cache decompressed page content stream** — avoids re-decompression when multiple extractors access the same page.
- **Shared XObject stream cache for path extraction** — reuses decompressed Form XObject streams already cached by text extraction.
- **Cached XObject dictionary for path extraction** — avoids re-resolving Resources -> XObject dict chain on every Do operator.
- **Byte-level path extraction parser** — skips BT/ET text blocks and parses path/state/color operators without Object allocation.
- **Allocation-free graphics state for paths** — Copy-only state struct eliminates heap allocations on q/Q save/restore.
- **Index-based font tracking in prescan** — replaces String cloning on every q operator with index into font table.
- **Prescan: drop Do positions when Do-dominated** — prevents region merging that defeats the prescan optimization.
- **Reuse spans in table detection** — reuses pre-extracted spans instead of re-parsing the content stream.
- **Pre-filter non-table paths** — filters to lines/rectangles before the detection pipeline.
- **O(1) MCID lookup** — HashSet instead of linear search for marked-content identifier matching.
- **O(log n) page tree traversal** — uses /Count to skip subtrees instead of linear counting.
- **Lazy page tree population** — defers bulk page tree walk until needed.

### Dependencies

- Bump `zip` 8.5.0 -> 8.5.1
- Bump `pdfium-render` 0.8.37 -> 0.9.0
- Bump `tokenizers` 0.15.2 -> 0.22.2

### Community Contributors

Thank you to everyone who reported issues and contributed PRs for this release!

- **@hoesler** — Structure tree cycle SIGSEGV fix (#301) and table strategy gating fix (#290). Two high-quality PRs with tests and clean code.
- **@tboser** — Word/line segmentation thresholds feature (#249). Well-designed API with 14 tests and responsive to review feedback.
- **@FireMasterK** — Reported thread-safety crash (#298), rendering crashes with missing ColorSpace (#299) and invalid image dimensions (#300). Three critical bug reports that drove the Send+Sync refactor.
- **@Suleman-Elahi** — Reported CLI split/merge blank pages bug (#297) with clear reproduction steps.
- **@pcen** — Requested free-threaded Python compatibility (#296).
- **@j-mendez** — Requested async Python API (#217).

## [0.3.21] - 2026-04-04
> Log Level Honored in Python, Multi-Arch Wheels

### Bug Fixes

- **Log level now fully respected in Python (#283)** — `extract_log_debug!` / `extract_log_trace!` / etc. were printing to stderr directly via `eprintln!`, bypassing the `log` crate and therefore ignoring `pdf_oxide.set_log_level(...)` and Python's `logging.basicConfig(level=...)`. Messages like `[DEBUG] Parsing content stream for text extraction` and `[TRACE] Detected document script: Latin` leaked through at ERROR level. The macros now forward to `log::debug!` / `log::trace!` / etc. and are properly gated by the `log` crate's max level filter. Reported by @marph91 as a follow-up to #280.

### Packaging

- **Multi-arch Python wheels (#284)** — Added wheels for Linux aarch64 (`manylinux_2_28_aarch64`), Linux musl x86_64 and aarch64 (`musllinux_1_2_*`), and Windows ARM64 (`win_arm64`). Lowered the manylinux glibc floor from `2_34` to `2_28` to cover RHEL 8, Debian 11, Ubuntu 20.04, and Amazon Linux 2023. A source distribution (sdist) is now published for any platform with a Rust toolchain. Reported by @jhhayashi.

## [0.3.20] - 2026-04-04
> Table Extraction Engine — Intersection Pipeline, Text-Edge Detection, Converter Improvements

### Table Extraction Engine

Major rewrite of the table detection system, implementing the universal `Edges → Snap/Merge → Intersections → Cells → Groups` pipeline — the gold-standard approach used by Tabula, pdfplumber, and PyMuPDF, now in pure Rust.

#### New Detection Capabilities
- **Intersection-based table detection** — Finds H×V line crossings, builds cells from 4-corner rectangles, groups into tables via union-find. The gold-standard approach used by Tabula/pdfplumber/PyMuPDF, now in pure Rust.
- **Extended grid for non-crossing lines** — When H and V lines are in different page regions, creates virtual grid from Cartesian product of all coordinates.
- **Column-aware text detection** — Segments 2-column layouts via X-projection histogram, runs text-only table detection per column.
- **H-rule-bounded text tables** — Detects tables bounded by horizontal rules but no vertical lines (common in academic papers).
- **Hybrid row detection** — Infers row boundaries from text Y-positions when only vertical borders exist (e.g. invoice line items).
- **Dotted/dashed line reconstitution** — Merges short line segments into continuous edges for row separator detection.
- **Section divider splitting** — Splits multi-section forms at full-width horizontal dividers.
- **Edge coverage filtering** — Removes orphan edges that don't participate in any potential grid.
- **Configurable V-line split gap** — `v_split_gap` field in `TableDetectionConfig` (default 20pt, was hardcoded 4pt).

#### Table Rendering
- **Space-padded column alignment** — Clean, readable output replacing ASCII box drawing (`+--+|`). Right-aligns currency/number columns.
- **Form numbering artifact stripping** — Removes single-digit prefixes from PDF form templates ("1 Apr 11" → "Apr 11").
- **Dash/underscore cell stripping** — Removes decorative `------` separators from table cells.

### Text Extraction Quality

- **Adjacent value spacing** — Inserts space between consecutive currency values in table cells.
- **Split decimal merging** — Rejoins integer and decimal parts rendered in separate fixed-width boxes.
- **Bold span consolidation** — Merges adjacent single-character bold spans into a single `**WORD**` in markdown.
- **HTML heading hierarchy** — Content-aware detection; addresses and box numbers no longer tagged as `<h1>`/`<h2>`.
- **Image bloat fix** — `include_images` defaults to `false`, dramatically reducing output size.
- **Label-value pairing** — Same-Y spans from different reading-order groups rendered on the same output line.
- **Content ordering** — XYCut group_id propagation keeps spatial regions as contiguous blocks.
- **Columnar group merging** — Detects column-by-column layouts and re-interleaves into rows.
- **Orphaned span recovery** — Text spans inside rejected table regions are preserved at correct Y-position.
- **Key-value pair merging** — `Label\n$Value` patterns merged to `Label $Value` in post-processing.

### Bug Fixes

- **Encrypted PDF clear error** — Returns `Error::EncryptedPdf` with helpful message instead of silent zero output.
- **ObjStm/XRef stream decryption** — Object streams are no longer incorrectly decrypted per ISO 32000-2 Section 7.6.3.
- **Stream parser trailing newline** — Strips CR/LF before `endstream` keyword, fixing AES block-size errors on encrypted PDFs.
- **Table detection enabled by default** — `extract_text()` now uses `extract_tables: true`.
- **`to_plain_text()` includes tables** — Was silently dropping all detected tables.
- **Python `extract_tables()` config** — Now uses `default()` (Both strategy) instead of `relaxed()` (Text-only).
- **MD table cell dropping** — Row padding and centroid drift fix in spatial detector.
- **Box label spacing** — Inserts space between box number and adjacent currency value.
- **Dash cell artifact** — `------` cells cleared from table output.
- **Orphaned dollar values** — Dollar values no longer silently dropped when table detector misses them.
- **Digit→currency spacing** — Any positive gap between digit/text and `$`/`€`/`£` inserts a space.

### Refactoring (SOLID/DRY/KISS)

- **UnionFind struct** — Extracted from two duplicated inline implementations (DRY).
- **`snap_and_merge()` decomposed** — Split into `snap_edges()`, `join_collinear_edges()`, `reconstitute_dotted_lines()` (SRP).
- **Shared converter helpers** — `span_in_table()` and `has_horizontal_gap()` extracted from 3 duplicated copies to `converters/mod.rs` (DRY).
- **`detect_tables_from_intersections()` decomposed** — 229-line 6-responsibility function split into `build_grid_from_lines()`, `assign_spans_to_intersection_grid()`, `finalize_intersection_tables()` + 20-line orchestrator (SRP).
- **Collinear segment joining** — Relaxed coord tolerance from `f32::EPSILON` to `SNAP_TOL` for proper chain joining.

### API Consistency

- Python, Rust, and WASM `extract_tables()` all use the same `TableDetectionConfig::default()` (Both strategy) for consistent results across languages.

### Logging (#280)

Library logging now follows standard best practices — **silent by default** across all bindings.

- **Python** — Rust `log` macros now flow through Python's `logging` module via `pyo3-log`. Configure with the normal API:
  ```python
  import logging
  logging.basicConfig(level=logging.WARNING)
  ```
  New helpers: `pdf_oxide.set_log_level("warn")` and `pdf_oxide.disable_logging()`. The `setup_logging()` function is kept for backward compatibility (the bridge is initialized automatically on module import).
- **WASM** — New `setLogLevel(level)` / `disableLogging()` functions. Logs are forwarded to the browser console via `console_log`. Accepts `"off"`, `"error"`, `"warn"`, `"info"`, `"debug"`, `"trace"`.
- **Rust** — No change; the library continues to use the `log` crate facade without initializing a backend (standard Rust library practice). Applications choose their own logger (`env_logger`, `tracing`, etc.).

### 🏆 Community Contributors

🥇 **@marph91** — Thank you for reporting the logging flood issue (#280) and the thoughtful proposal. This pushed us to audit the bindings against the logging best practices used by `pyo3-log`-based projects (cryptography, polars) and ship a clean fix across Python, WASM, and Rust! 🚀

## [0.3.19] - 2026-04-02
> Text Extraction Accuracy, Column-Aware Reading Order, and Community Contributions

### Features

- **`extract_page_text()` Single-Call DTO** (#268) — New `PageText` struct returns spans, characters, and page dimensions from a single extraction pass, eliminating redundant content stream parsing. Available across Rust, Python, and WASM.
- **Column-Aware Reading Order** (#270) — New `extract_spans_with_reading_order()` method accepts a `ReadingOrder` parameter. `ReadingOrder::ColumnAware` uses XY-Cut spatial partitioning to detect columns and read each column top-to-bottom, fixing garbled text for multi-column PDFs.
- **Per-Character Bounding Boxes from Font Metrics** (#269) — `TextSpan` now carries per-glyph advance widths captured during extraction. `to_chars()` produces accurate per-character bounding boxes using font metrics instead of uniform width division. Available as `span.char_widths` in Python and `span.charWidths` in WASM (omitted when empty).
- **`is_monospace` Flag on TextSpan/TextChar** (#271) — Exposes the PDF font descriptor FixedPitch bit, with fallback name heuristic (Courier, Consolas, Mono, Fixed). Eliminates the need for fragile font-name string matching.
- **`Pdf::from_bytes()` Constructor** (#252) — Opens existing PDFs from in-memory bytes without requiring a file path. Available across Rust, Python (`Pdf.from_bytes(data)`), and WASM (`WasmPdf.fromBytes(data)`).
- **Path Operations in Python** (#261) — `extract_paths()` now includes an `operations` list with individual path commands (move_to, line_to, curve_to, rectangle, close_path) and their coordinates. WASM `extractPaths()` also aligned.

### Bug Fixes

- **Fixed panic on multi-byte UTF-8 in debug log slicing** (#251) — Replaced raw byte-offset string slices with char-boundary-safe helpers, preventing panics when extracting text from CJK/emoji PDFs with debug logging enabled.
- **Fixed markdown spacing around styled text** (#273) — Markdown output no longer merges words across annotation/style span boundaries (e.g., "visitwww.example.comto" → "visit www.example.com to").
- **Fixed Form XObject /Matrix application** (#266) — Text extraction now correctly applies Form XObject transformation matrices and wraps in implicit q/Q save/restore per PDF spec Section 8.10.1.
- **Fixed text matrix advance for rotated text** (#266) — Replaced incorrect `total_width / text_matrix.d.abs()` division (divide-by-zero for 90° rotation) with correct `Tm_new = T(tx, 0) × Tm` per ISO 32000-1 Section 9.4.4.
- **Fixed prescan CTM loss for deeply nested text** (#267) — Replaced backward 4KB scan with forward CTM tracking across the full content stream, capturing outer scaling transforms for text in streams >256KB (e.g., chart axis labels).
- **Fixed prescan dropping marked content (BDC/BMC) for tagged PDFs** — The forward CTM scan now includes preceding BDC/BMC operators and following EMC operators in region boundaries, preserving MCID, ActualText, and artifact tagging for tagged PDFs in large content streams.
- **Fixed deduplication dropping distinct characters** (#253) — `deduplicate_overlapping_chars` now checks character identity, not just position. Distinct characters close together (e.g., space followed by 'r' at 1.5pt) are no longer incorrectly removed.
- **Fixed text dropped with font-size-as-Tm-scale pattern** (#254) — Corrected TD/T* matrix multiplication order per ISO 32000-1 Section 9.4.2. PDFs using `/F1 1 Tf` + scaled `Tm` (common in InDesign, LaTeX) no longer silently lose lines. Also tightened containment filter to require text identity match.
- **Fixed markdown merging words in single-word BT/ET blocks** (#260) — `to_markdown()` now detects horizontal gaps between consecutive same-line spans and inserts spaces, matching `extract_text()` behavior. Fixes PDFs generated by PDFKit.NET/DocuSign.
- **Fixed CLI merge creating blank documents** (#262) — `merge_from`/`merge_from_bytes` now properly imports page objects with deep recursive copy of all dependent objects (content streams, fonts, images), remapping indirect references.

### Dependencies

- **pyo3** 0.27.2 → 0.28.2 — Added `skip_from_py_object` / `from_py_object` annotations per new `FromPyObject` opt-in requirement.
- **clap** 4.5.60 → 4.6.0
- **codecov/codecov-action** 5 → 6

### Breaking Changes (WASM only)

- **WASM JSON field names now use camelCase** — `TextSpan`, `TextChar`, `PageText`, `TextBlock`, and `TextLine` serialized fields changed from snake_case to camelCase (e.g., `font_name` → `fontName`, `font_size` → `fontSize`, `is_italic` → `isItalic`, `page_width` → `pageWidth`) when the `wasm` feature is enabled. This aligns with JavaScript naming conventions. **Rust JSON serialization via serde is only affected when the `wasm` feature is enabled. Python uses PyO3 getters and is unaffected.**

### 🏆 Community Contributors

🥇 **@Goldziher** — Thank you for the comprehensive feature requests (#252, #268, #269, #270, #271) that shaped the text extraction improvements in this release. Your detailed issue reports with code examples and spec references made implementation straightforward! 🚀

🥈 **@bsickler** — Thank you for the Form XObject matrix fix (#266) and prescan CTM rewrite (#267). These are critical correctness fixes for text extraction in rotated documents and large content streams! 🚀

🥉 **@hansmrtn** — Thank you for the UTF-8 panic fix (#251). This prevents crashes for any user processing non-ASCII PDFs with debug logging! 🚀

🏅 **@jorlow** — Thank you for the markdown spacing fix (#273). Clean, well-tested fix for a common user-facing issue! 🚀

🏅 **@willywg** — Thank you for exposing path operations in Python (#261), giving downstream tools access to individual vector path commands! 🚀

🏅 **@titusz** — Thank you for reporting the character deduplication (#253) and Tm-scale text dropping (#254) bugs with clear root cause analysis! 🚀

🏅 **@oscmejia** — Thank you for reporting the markdown word merging issue (#260) with a clear reproduction case! 🚀

🏅 **@Inklikdevteam** — Thank you for reporting the CLI merge blank pages bug (#262)! 🚀

## [0.3.18] - 2026-04-01
> Rendering Engine Overhaul, Visual Parity, and Expanded API

### Rendering Engine — Visual Parity

Major rendering improvements achieving near-perfect visual fidelity across academic papers, government documents, CJK content, presentations, forms, and complex multi-layer PDFs.

#### Font Rendering
- **Correct Character Spacing** — Fixed proportional width resolution for CID, CFF, and TrueType subset fonts. Documents that previously rendered with monospace-like spacing now display with correct kerning and proportional widths.
- **Embedded Font Support** — Render directly from embedded CFF and TrueType font programs, producing accurate glyph shapes that match the original document's typography.
- **Standard Font Metrics** — Built-in width tables for the PDF standard 14 fonts (Times, Helvetica, Courier). Fixes uniform character spacing when explicit widths are absent.
- **Improved Font Matching** — Better system font fallback for URW, LaTeX, and other common font families. Automatic serif/sans-serif detection for appropriate substitution.

#### Operators & Path Rendering
- **Fill-and-Stroke Support** — Full implementation of combined fill-and-stroke operators (`B`, `B*`, `b`, `b*`), fixing missing border strokes on rectangles and paths.
- **Clip Path Support** — Proper handling of clip-without-paint patterns, resolving issues where body text was hidden behind unclipped background fills.
- **Gradient Shading** — Axial (linear) and radial gradient rendering with support for exponential interpolation and stitching functions.
- **Negative Rectangle Handling** — Correct normalization of rectangles with negative dimensions per the PDF specification.

#### Transparency & Compositing
- **Alpha Transparency** — Fixed fill and stroke alpha application per PDF specification. Semi-transparent rectangles, images, and paths now blend correctly.
- **Graphics State Resolution** — Proper indirect reference resolution for extended graphics state parameters, ensuring alpha and blend mode values are applied.
- **Isolated Transparency Groups** — Support for rendering transparency groups to separate compositing surfaces.

#### Image Rendering
- **Stencil Image Masks** — Support for 1-bit stencil masks with CCITT Group 4 decompression. Fixes decorative borders, corner ornaments, and masked image elements.

#### Page Handling
- **Page Rotation** — Full support for the `/Rotate` attribute (90°, 180°, 270°), correctly rendering landscape slides and rotated documents.

#### Color Space
- **Separation Color Spaces** — Proper tint transform evaluation for Separation and DeviceN colors against their alternate color spaces.

### Bug Fixes

- **Fixed process abort on degenerate CTM coordinates** — A malformed CTM could place text spans at extreme coordinates, causing allocation abort. Projection functions now safely skip the split instead of crashing.
- **FlateDecode flate-bomb protection** — All zlib/deflate decompression paths are now capped, preventing a crafted PDF stream from exhausting virtual memory. The cap defaults to 256 MB and can be adjusted via the `PDF_OXIDE_MAX_DECOMPRESS_MB` environment variable or programmatically with `FlateDecoder::with_limit(n)`.
- **Fixed Clipping Stack Synchronization** — Resolved a critical issue where the clipping stack could get out of sync with the graphics state, leading to incorrect content being hidden.
- **Standardized Image Extraction** — Refactored the image extraction logic to support document-wide color space resolution.
- **Fixed Python Rendering Accessibility** (#240) — Resolved an issue where the `render_page` method was unreachable in standard Python builds.

### Changed

- **Python type stubs** — Switched from mypy stubgen to [Rylai](https://github.com/monchin/Rylai) for generating `.pyi` from PyO3 Rust source statically (no compilation). CI and release workflows updated.

### API — Python

New methods on `PdfDocument`:
- `validate_pdf_a(level)` — PDF/A compliance validation (1a/1b/2a/2b/2u/3a/3b/3u)
- `validate_pdf_ua()` — PDF/UA accessibility validation
- `validate_pdf_x(level)` — PDF/X print compliance
- `extract_pages(pages, output)` — Extract page subset to a new PDF file
- `delete_page(index)` — Remove a page by index
- `move_page(from, to)` — Reorder pages
- `flatten_to_images(dpi)` — Create flattened PDF from rendered pages
- `PdfDocument(path, password=)` — Open encrypted PDFs in one step (#247)
- `PdfDocument.from_bytes(data, password=)` — Same for in-memory PDFs
- `Pdf.merge(paths)` — Merge multiple PDF files into one

### API — WASM / JavaScript

New methods on `WasmPdfDocument`:
- `validatePdfA(level)` — PDF/A compliance validation
- `deletePage(index)` — Remove a page
- `extractPages(pages)` — Extract pages to new PDF bytes
- `save()` — Save modified PDF (alias for `saveToBytes()`)
- `new WasmPdfDocument(data, password?)` — Open encrypted PDFs (#247)
- `WasmPdf.merge(pdfs)` — Merge multiple PDFs from byte arrays

### Core Rust API

- `rendering::flatten_to_images(doc, dpi)` — Shared implementation for all bindings
- `api::merge_pdfs(paths)` — Merge multiple PDFs (shared across all bindings)

### Features

- **Rendering Engine Overhaul** — Major improvements to the rendering pipeline, achieving high visual parity with industry standards.
- **Batteries-Included Python Bindings** — The Python distribution now automatically enables page rendering, parallel extraction, digital signatures, and office document conversion by default. (#240)

### 🏆 Community Contributors

🥇 **@tiennh-h2** — Thank you for reporting the rendering accessibility issue (#240). Your feedback helped us identify that our Python distribution was too minimal, leading to an improved "batteries-included" experience for all Python users! 🚀

🥈 **@Suleman-Elahi** — Thank you for the suggestion to add flattened PDF creation (#240). This led to the new `flatten_to_images()` API available across Rust, Python, and WASM! 🚀

🥉 **@hoesler** — Thank you for the XY-cut projection fix (#274) that prevents allocation abort on degenerate CTM coordinates, and the FlateDecoder configurability improvement (#275)! 🚀

🏅 **@Leon-Degel-Koehn** — Thank you for fixing the Quick Start Rust documentation (#277)! 🚀

🏅 **@XO9A8** — Thank you for improving the `PdfDocument::from_bytes` documentation (#276)! 🚀

🏅 **@monchin** — Thank you for replacing manual stub generation with Rylai (#250) and for helping diagnose the password API issue (#247) with a clear workaround and API improvement suggestion! 🚀

🏅 **@marph91** — Thank you for reporting the password constructor issue (#247), improving the developer experience for encrypted PDF workflows! 🚀

## [0.3.17] - 2026-03-08
> Stable Recursion and Refined Table Heuristics

### Features

- **Refined Table Detection** — The spatial table detector now requires at least **2 columns** to identify a region as a table. This significantly reduces false positives where single-column lists or bullet points were incorrectly wrapped in ASCII boxes.
- **Optimized Text Extraction** — Refactored the internal extraction pipeline to eliminate redundant work when processing Tagged PDFs. The structure tree and page spans are now extracted once and shared across the detection and rendering phases.

### Bug Fixes

- **Resolved `RefCell` already borrowed panic** (#237) — Fixed a critical reentrancy issue where recursive Form XObject processing (e.g., extracting images from nested forms) could trigger a runtime panic. Replaced long-lived borrows with scoped, tiered cache access using Rust best practices. (Reported by **@marph91**)

### 🏆 Community Contributors

🥇 **@marph91** — Thank you for identifying the complex `RefCell` borrow conflict in nested image extraction (#237). This report led to a comprehensive safety audit of our interior mutability patterns and a more robust, recursion-safe caching architecture! 🚀

## [0.3.16] - 2026-03-08
> Advanced Visual Table Detection and Automated Python Stubs

### Features

- **Smart Hybrid Table Extraction** (#206) — Introduced a robust, zero-config visual detection engine that handles both bordered and borderless tables.
    - **Localized Grid Detection:** Uses Union-Find clustering to group vector paths into discrete table regions, enabling multiple tables per page.
    - **Visual Line Analysis:** Detects cell boundaries from actual drawing primitives (lines and rectangles), significantly improving accuracy for untagged PDFs.
    - **Visual Spans:** Identifies colspans and rowspans by analyzing the absence of internal grid lines and text-overflow signals.
    - **Visual Headers:** Heuristically identifies hierarchical (multi-row) header rows.
- **Professional ASCII Tables:** Added high-quality ASCII table formatting for plain text output, featuring automatic multiline text wrapping and balanced column alignment.
- **Auto-generated Python type stubs** (#220) — Integrated automated `.pyi` stub generation using **mypy's stubgen** in the CI pipeline, ensuring Python IDEs always have up-to-date type information for the Rust bindings.
- **Python `PdfDocument` path-like and context manager** (#223) — `PdfDocument` now accepts `pathlib.Path` (or any path-like object) and supports the context manager protocol (`with PdfDocument(path) as doc:`), ensuring scoped usage and automatic resource cleanup.
- **Enabled by Default:** Table extraction is now active by default in all Markdown, HTML, and Plain Text conversions.
- **Robust Geometry:** Updated `Rect` primitive to handle negative dimensions and coordinate normalization natively.

### Bug Fixes

- **Fixed segfault in nested Form XObject text extraction** (#228) — Resolved aliased `&mut` references during recursive XObject processing using interior mutability (`RefCell`/`Cell`).
- **Fixed Python Coordinate Scaling:** Corrected `erase_region` coordinate mapping in Python bindings to use the standard `[x1, y1, x2, y2]` format.
- **Improved ASCII Table Wrapping:** Reworked text wrapping to be UTF-8 safe, preventing panics on multi-byte characters.
- **Refined Rendering API:** Restored backward compatibility for the `render_page` method.

### 🏆 Community Contributors

🥇 **@hoesler** — Huge thanks for PR #228! Your fix for the nested XObject aliasing UB is a critical stability improvement that eliminates segfaults in complex PDFs. By correctly employing interior mutability, you've made the core extraction engine significantly more robust and spec-compliant. Outstanding work! 🚀

🥈 **@monchin** — Thank you for the fantastic initiative on automated stub generation (#220) and the ergonomic improvements for Python (#223)! We've integrated these into the v0.3.16 release, providing consistent, IDE-friendly type hints and modern path-like/context manager support. Outstanding contributions! 🚀


## [0.3.15] - 2026-03-06
> Header & Footer Management, Multi-Column Stability, and Font Fixes

### Features

- **PDF Header/Footer Management API** (#207) — Added a dedicated API for managing page artifacts across Rust, Python, and WASM.
    - **Add:** Ability to insert custom headers and footers with styling and placeholders via `PageTemplate`.
    - **Remove:** Heuristic detection engine to automatically identify and strip repeating artifacts. Includes modular methods: `remove_headers()`, `remove_footers()`, and `remove_artifacts()`. Prioritizes ISO 32000 spec-compliant `/Artifact` tags when available.
    - **Edit:** Ability to mask or erase existing content on a per-page basis via `erase_header()`, `erase_footer()`, and `erase_artifacts()`.
- **Page Templates** — Introduced `PageTemplate`, `Artifact`, and `ArtifactStyle` classes for reusable page design. Supports dynamic placeholders like `{page}`, `{pages}`, `{title}`, and `{author}`.
- **Scoped Extraction Filtering** — Updated all extraction methods to respect `erase_regions`, enabling clean text extraction by excluding identified headers and footers.
- **Python `PdfDocument.from_bytes()`** — Open PDFs directly from in-memory bytes without requiring a file path. (Contributed by **@hoesler** in #216)
- **Future-Proofed Rust API** — Implemented `Default` trait for key extraction structs (`TextSpan`, `TextChar`, `TextContent`) to protect users from future field additions.

### Bug Fixes

- **Fixed Multi-Column Reading Order** (#211) — Refactored `extract_words()` and `extract_text_lines()` to use XY-Cut partitioning. This prevents text from adjacent columns from being interleaved and standardizes top-to-bottom extraction. (Reported by **@ankursri494**)
- **Resolved Font Identity Collisions** (#213) — Improved font identity hashing to include `ToUnicode` and `DescendantFonts` references. Fixes garbled text extraction in documents where multiple fonts share the same name but use different character mappings. (Reported by **@productdevbook**)
- **Fixed `Lines` table strategy false positives** (#215) — `extract_tables()` with `horizontal_strategy="lines"` now builds the grid purely from vector path geometry and returns empty when no lines are found, preventing spurious tables on plain-text pages. (Contributed by **@hoesler**)
- **Optimized CMap Parsing** — Standardized 2-byte consumption for Identity-H fonts and improved robust decoding for Turkish and other extended character sets.

### 🏆 Community Contributors

🥇 **@hoesler** — Huge thanks for PR #216 and #215! Your contribution of `from_bytes()` for Python unlocks new serverless and in-memory workflows for the entire community. Additionally, your fix for the `Lines` table strategy significantly improves the precision of our table extraction engine. Outstanding work! 🚀

🥈 **@ankursri494** (Ankur Srivastava) — Thank you for identifying the multi-column reading order issue (#211). Your detailed report and sample document were the catalyst for our new XY-Cut partitioning engine, which makes PDFOxide's reading order detection among the best in the ecosystem! 🎯

🥉 **@productdevbook** — Thanks for reporting the complex font identity collision issue (#213). This report led to a deep dive into PDF font internals and a significantly more robust font hashing system that fixes garbled text for thousands of professional documents! 🔍✨

## [0.3.14] - 2026-03-03
> Parity in API & Bug Fixing (Issue #185, #193, #202)

### Features

- **High-Level Rendering API** (#185, #190) — added `Pdf::render_page()` to Rust, Python, and WASM. Supports rendering any page to `Image` (Png/Jpeg). Restored backward compatibility for Rust by maintaining the 1-argument `render_page` and adding `render_page_with_options`.
- **Word and Line Extraction** (#185, #189) — added `extract_words()` and `extract_text_lines()` to all bindings. Provides semantic grouping of characters with bounding boxes, font info, and styling (parity with `pdfplumber`).
- **Geometric Primitive Extraction** (#185, #191) — added `extract_rects()` and `extract_lines()` to identify vector graphics.
- **Hybrid Table Detection** (#185, #192) — updated `SpatialTableDetector` to use vector lines as hints, significantly improving detection of "bordered" tables.
- **API Harmonization** — implemented the fluent `.within(page, rect)` pattern across Rust, Python, and WASM for scoped extraction.
- **Area Filtering** — added optional `region` support to all extraction methods (`extract_text`, `extract_chars`, etc.) in Python and WASM, using backward-compatible signatures.
- **Deep Data Access** — added `.chars` property to `TextWord` and `TextLine` objects in Python, enabling granular access to individual character metadata.
- **CLI Enhancements** — added `pdf-oxide render` for image generation and `pdf-oxide paths` for geometric JSON extraction. Integrated `--area` filtering across all extraction commands.

### Bug Fixes — Text Extraction (#193, #202, #204)

Reported by **@MarcRene71** — `AttributeError: 'builtins.PdfDocument' object has no attribute 'extract_text_ocr'` when using the library without the OCR feature enabled.

- **Improved Feature Gating Discovery** (#204) — ensured that all optional features (OCR, Office, Rendering) are always visible in the Python API. If a feature is disabled at build time, calling its methods now returns a helpful `RuntimeError` explaining how to enable it (e.g., `pip install pdf_oxide[ocr]`), instead of throwing an `AttributeError`.
- **Always-on Type Stubs** (#204) — updated `.pyi` files to include all methods regardless of build features, providing full IDE autocompletion support for all capabilities.

Reported by **@cole-dda** — repeated calls to `extract_texts()` and `extract_spans()` return inconsistent results (empty lists on second/third calls).

- **Fixed XObject span cache poisoning** (#193) — resolved an issue where `extract_chars()` (low-level API) would incorrectly populate the high-level `xobject_spans_cache` with empty results. Because `extract_chars()` does not collect spans, it was "poisoning" the cache for subsequent `extract_spans()` calls, causing them to return empty data for any content inside Form XObjects.
- **Improved extraction mode isolation** (#193) — ensured that the text extractor explicitly separates character and span extraction paths. The span result cache is now only accessed and updated when in span extraction mode, and internal span buffers are cleared when entering character mode.

Reported by **@vincenzopalazzo** — `extract_text()` returns empty string for encrypted PDFs with CID TrueType Identity-H fonts.

- **Support for V=4 Crypt Filters** (#202) — fixed a bug in `EncryptDict` where version 4 encryption was hardcoded to AES-128. It now correctly parses the `/CF` dictionary and `/CFM` entry to select between RC4-128 (`/V2`) and AES-128 (`/AESV2`), enabling support for PDFs produced by OpenPDF.
- **Encrypted CIDToGIDMap decryption** (#202) — fixed a missing decryption step when loading `CIDToGIDMap` streams. Previously, the stream was decompressed but remained encrypted, causing invalid glyph mapping and failed text extraction.
- **Enhanced font diagnostic logging** (#202) — replaced silent failures with descriptive warnings when ToUnicode CMaps or FontFile2 streams fail to load or decrypt, making it easier to diagnose complex extraction issues.

### Refactoring

- **Consolidated text decoding and positioning logic** (#187) — unified the high-level `extract_text_spans()` and low-level `extract_chars()` paths into a single shared engine to prevent logic drift and ensure consistent character handling.
- **Fixed render_page for in-memory PDFs** — ensured that PDFs created from bytes or strings can be rendered by automatically initializing a temporary editor if needed.
- **Improved Clustering Accuracy** — updated character clustering to use gap-based distance instead of center-to-center distance, ensuring accurate word grouping regardless of font size.

### Community Contributors

Thank you to **@MarcRene71** for identifying the critical API discoverability issue with OCR (#204). Your report led to a more robust "Pythonic" approach to feature gating, ensuring that users always see the full API and receive helpful guidance when features are disabled!

Thank you to **@vincenzopalazzo** for identifying and fixing the critical issues with encrypted CID fonts and V=4 crypt filters (#202). Your contribution of both the fix and the reproduction fixture was essential for ensuring PDFOxide handles professional PDFs from diverse producers!

Thank you to **@ankursri494** (Ankur Srivastava) for the excellent proposal to bridge the gap between `PdfPlumber`'s flexibility and PDFOxide's performance (#185). Your detailed breakdown of word-level and table extraction requirements was the roadmap for this release!

Thank you to **@cole-dda** for identifying the critical caching bug (#193). The detailed reproduction case was essential for pinpointing the interaction between the low-level character API and the document-level XObject caches.

## [0.3.13] - 2026-03-02
> Character Extraction Quality, Multi-byte Encoding (Issue #186)

### Bug Fixes — Character Extraction (#186)

Reported by **@cole-dda** — garbled output when using `extract_chars()` on PDFs with multi-byte encodings (CJK text, Type0 fonts).

- **Multi-byte decoding in show_text** — fixed `extract_chars()` to correctly handle 2-byte and variable-width encodings (Identity-H/V, Shift-JIS, etc.). Previously, characters were processed byte-by-byte, causing multi-byte characters to be split and garbled. Now uses the same robust decoding logic as `extract_spans()`.
- **Improved character positioning accuracy** — replaced the 0.5em fixed-width estimate in `show_text` with actual glyph widths from the font dictionary. This ensures that character bounding boxes (`bbox`) and origins are precisely positioned, matching the actual PDF rendering.
- **Accurate character advancement** — character spacing (`Tc`) and word spacing (`Tw`) are now correctly scaled by horizontal scaling (`Th`) during character-level extraction, ensuring correct text matrix updates.

### Community Contributors

Thank you to **@cole-dda** for identifying and reporting the character extraction quality issue with an excellent reproduction case (#186). Your report directly led to identifying the divergence between our high-level and low-level extraction paths, making `extract_chars()` significantly more robust for CJK and other multi-byte documents. We really appreciate your contribution to making PDF Oxide better!

## [0.3.12] - 2026-03-01
> Text Extraction Quality, Determinism, Performance, Markdown Conversion

### Bug Fixes — Text Extraction (#181)

Reported by **@Goldziher** — systematic evaluation across 10 PDFs covering word merging, encoding failures, and RTL text.

- **CID font width calculation** — fixed text-to-user space conversion for CID fonts. Glyph widths were not correctly scaled, causing word boundary detection to merge adjacent words (`destinationmachine` → `destination machine`, `helporganizeas` → `help organize as`).

- **Font-change word boundary detection** — when PDF font changes mid-line (e.g., regular→italic for product names in LaTeX), we now detect this as a word boundary even if the visual gap is small. Previously, these were merged into single words with mixed formatting.

- **Non-Standard CID mapping fallback** — implemented a fallback mechanism for CID fonts with broken `/ToUnicode` maps. If mapping fails, we now attempt to use the font's internal `cmap` table directly. Fixed encoding failures in 3 PDFs from the corpus.

- **RTL text directionality foundation** — added basic support for identifying RTL (Right-to-Left) script spans (Arabic, Hebrew) based on Unicode range. Provides correctly ordered spans for simple RTL layouts.

### Features — Markdown Conversion

- **Optimized Markdown engine** — significantly improved the performance of `to_markdown()` by implementing recursive spatial partitioning (XY-Cut). This ensures that multi-column layouts and complex document structures are converted into accurate, readable Markdown.
- **Heading Detection** — automated identification of headers (H1-H6) based on font size variance and document-wide frequency analysis.
- **List Reconstruction** — detects bulleted and numbered lists by analyzing leading character patterns and indentation consistency.

### Performance

- **Zero-copy page tree traversal** — refactored internal page navigation to avoid redundant dictionary cloning during deep page tree traversal for multi-page extraction.
- **Structure tree caching** — Structure tree result cached after first access, avoiding redundant parsing on every `extract_text()` call (major impact on tagged PDFs like PDF32000_2008.pdf).
- **BT operator early-out** — `extract_spans()`, `extract_spans_with_config()`, and `extract_chars()` skip the full text extraction pipeline for image-only pages that contain no `BT` (Begin Text) operators.
- **Larger I/O buffer for big files** — `BufReader` capacity increased from 8 KB to 256 KB for files >100 MB, reducing syscall overhead on 1.5 GB newspaper archives.
- **Xref reconstruction threshold removed** — Eliminated the `xref.len() < 5` heuristic that triggered full-file reconstruction on valid portfolio PDFs with few objects (5-13s → <100ms).

### Community Contributors

Thank you to **@Goldziher** for the exhaustive evaluation of PDF extraction quality (#181). Your systematic approach to testing across 10 diverse documents directly resulted in critical fixes for font scaling and encoding fallbacks. The feedback from power users like you is what drives PDF Oxide's quality forward!

## [0.3.5] - 2026-02-20
> Stability, Image Extraction & Error Recovery (Issue #41, #44, #45, #46)

### Verified — 3,830-PDF Corpus

- **100% pass rate** on 3,830 PDFs across three independent test suites: veraPDF (2,907), Mozilla pdf.js (897), SafeDocs (26).
- **Zero timeouts, zero panics** — every PDF completes within 120 seconds.
- **p50 = 0.6ms, p90 = 3.0ms, p99 = 33ms** — 97.6% of PDFs complete in under 10ms.
- Added `verify_corpus` example binary for reproducible batch verification with CSV output, timeout handling, and per-corpus breakdown.

### Added - Encryption

- **Owner password authentication** (Algorithm 7 for R≤4, Algorithm 12 for R≥5).
  - R≤4: Derives RC4 key from owner password via MD5 hash chain, decrypts `/O` value to recover user password, then validates via user password authentication.
  - R≥5: SHA-256 verification with SASLprep normalization and owner validation/key salts per PDF spec §7.6.3.4.
  - Both algorithms now fully wired into `EncryptionHandler::authenticate()`.
- **R≥5 user password verification with SASLprep** — Full AES-256 password verification using SHA-256 with validation and key salts per PDF spec §7.6.4.3.3.
- **Public password authentication API** — `Pdf::authenticate(password)` and `PdfDocument::authenticate(password)` exposed for user-facing password entry.

### Added - PDF/A Compliance Validation

- **XMP metadata validation** — Parses XMP metadata stream and checks for `pdfaid:part` and `pdfaid:conformance` identification entries (clause 6.7.11).
- **Color space validation** — Scans page content streams for device-dependent color operators (`rg`, `RG`, `k`, `K`, `g`, `G`) without output intent (clause 6.2).
- **AFRelationship validation** — For PDF/A-3 documents with embedded files, validates each file specification dictionary contains the required `AFRelationship` key (clause 6.8).

### Added - PDF/X Compliance Validation

- **XMP PDF/X identification** — Parses XMP metadata for `pdfxid:GTS_PDFXVersion`, validates against declared level (clause 6.7.2).
- **Page box relationship validation** — Validates TrimBox ⊆ BleedBox ⊆ MediaBox and ArtBox ⊆ MediaBox with 0.01pt tolerance (clause 6.1.1).
- **ExtGState transparency detection** — Checks `SMask` (not `/None`), `CA`/`ca` < 1.0, and `BM` not `Normal`/`Compatible` in extended graphics state dictionaries (clause 6.3).
- **Device-dependent color detection** — Flags DeviceRGB/CMYK/Gray color spaces used without output intent (clause 6.2.3).
- **ICC profile validation** — Validates ICCBased color space profile streams contain required `/N` entry (clause 6.2.3).

### Added - Rendering

- **Spec-correct clipping** (PDF §8.5.4) — Clip state scoped to `q`/`Q` save/restore via clip stack; new clips intersect with existing clip region; `W`/`W*` no longer consume the current path (deferred to next paint operator); clip mask applied to all painting operations including text and images.
- **Glyph advance width calculation** — Text position advances per PDF spec §9.4.4: `tx = (w0/1000 × Tfs + Tc + Tw) × Th` with 600-unit default glyph width.
- **Form XObject rendering** — Parses `/Matrix` transform, uses form's `/Resources` (or inherits from parent), and recursively executes form content stream operators.

### Fixed - Error Recovery (28+ real-world PDFs)

- **Missing objects resolve to Null** — Per PDF spec §7.3.10, unresolvable indirect references now return `Null` instead of errors, fixing 16 files across veraPDF/pdf.js corpora.
- **Lenient header version parsing** — Fixed fast-path bug where valid headers with unusual version strings were rejected.
- **Non-standard encryption algorithm matching** — V=1,R=3 combinations now handled leniently instead of rejected.
- **Non-dictionary Resources** — Pages with invalid `/Resources` entries (e.g., Null, Integer) treated as empty resources instead of erroring.
- **Null nodes in page tree** — Null or non-dictionary child nodes in page tree gracefully skipped during traversal.
- **Corrupt content streams** — Malformed content streams return empty content instead of propagating parse errors.
- **Enhanced page tree scanning** — `/Resources`+`/Parent` heuristic and `/Kids` direct resolution added as fallback passes for damaged page trees.

### Fixed - DoS Protection

- **Bogus /Count bounds checking** — Page count validated against PDF spec Annex C.2 limit (8,388,607) and total object count; unreasonable values fall back to tree scanning.

### Fixed - Image Extraction
- **Content stream image extraction** — `extract_images()` now processes page content streams to find `Do` operator calls, extracting images referenced via XObjects that were previously missed.
- **Nested Form XObject images** — Recursive extraction with cycle detection handles images inside Form XObjects.
- **Inline images** — `BI`...`ID`...`EI` sequences parsed with abbreviation expansion per PDF spec.
- **CTM transformations** — Image bounding boxes correctly transformed using full 4-corner affine transform (handles rotation, shear, and negative scaling).
- **ColorSpace indirect references** — Resolved indirect references (e.g., `7 0 R`) in image color space entries before extraction.

### Fixed - Parser Robustness

- **Multi-line object headers** — Parser now handles `1 0\nobj` format used by Google-generated PDFs instead of requiring `1 0 obj` on a single line.
- **Extended header search** — Header search window extended from 1024 to 8192 bytes to handle PDFs with large binary prefixes.
- **Lenient version parsing** — Malformed version strings like `%PDF-1.a` or truncated headers no longer cause parse failures in lenient mode.

### Fixed - Page Access Robustness

- **Missing Contents entry** — Pages without a `/Contents` key now return empty content data instead of erroring.
- **Cyclic page tree detection** — Page tree traversal tracks visited nodes to prevent stack overflow on malformed circular references.
- **Null stream references** — Null or invalid stream references handled gracefully instead of panicking.
- **Wider page scanning fallback** — Page scanning fallback triggers on more error conditions, improving compatibility with damaged PDFs.
- **Pages without /Type entry** — Page scanning now finds pages missing the `/Type /Page` entry by checking for `/MediaBox` or `/Contents` keys.

### Fixed - Encryption Robustness

- **Short encryption key panic** — AES decryption with undersized keys now returns an error instead of panicking.
- **Xref stream parsing hardened** — Malformed xref streams with invalid entry sizes or out-of-bounds data no longer cause panics.
- **Indirect /Encrypt references** — `/Encrypt` dictionary values that are indirect references are now resolved before parsing.

### Fixed - Content Stream Processing

- **Dictionary-as-Stream fallback** — When a stream object is a bare dictionary (no stream data), it is now treated as an empty stream instead of causing a decode error.
- **Filter abbreviations** — Abbreviated filter names (`AHx`, `A85`, `LZW`, `Fl`, `RL`, `CCF`, `DCT`) and case-insensitive matching now supported.
- **Operator limit** — Content stream parsing enforces a configurable operator limit (default 1,000,000) to prevent pathological slowdowns on malformed streams.

### Fixed - Code Quality

- **Structure tree indirect object references** — `ObjectRef` variants in structure tree `/K` entries are now resolved at parse time instead of being silently skipped, ensuring complete structure tree traversal.
- **Lexer `R` token disambiguation** — `tag(b"R")` no longer matches the `R` prefix of `RG`/`ri`/`re` operators; `1 0 RG` is now correctly parsed as a color operator instead of indirect reference `1 0 R` + orphan `G`.
- **Stream whitespace trimming** — `trim_leading_stream_whitespace` now only strips CR/LF (0x0D/0x0A), no longer strips NUL bytes (0x00) or spaces from binary stream data (fixes grayscale image extraction and object stream parsing).

### Tests

- **8 previously ignored tests un-ignored and fixed**:
  - `test_extract_raw_grayscale_image_from_xobject` — Fixed stream trimming stripping binary pixel data.
  - `test_parse_object_stream_with_whitespace` — Fixed stream trimming affecting object stream offsets.
  - `test_parse_object_stream_graceful_failure` — Relaxed assertion for improved parser recovery.
  - `test_markdown_reading_order_top_to_bottom` — Fixed test coordinates to use PDF convention (Y increases upward).
  - `test_html_layout_multiple_elements` — Fixed assertions for per-character positioning.
  - `test_reading_order_graph_based_simple` — Fixed test coordinates to PDF convention.
  - `test_reading_order_two_columns` — Fixed test coordinates to PDF convention.
  - `test_parse_color_operators` — Fixed lexer R/RG token disambiguation.

### Removed

- Deleted empty `PdfImage` stub (`src/images.rs`) and its module export — image extraction uses `ImageInfo` from `src/extractors/images.rs`.
- Deleted commented-out `DocumentType::detect()` test block in `src/extractors/gap_statistics.rs`.
- Removed stale TODO comments in `scripts/setup-hooks.sh`, `src/bin/analyze_pdf_features.rs`, `src/document.rs`.

### 🏆 Community Contributors

🥇 **@SeanPedersen** — Huge thanks for reporting multiple issues (#41, #44, #45, #46) that drove the entire stability focus of this release. His real-world testing uncovered a parser bug with Google-generated PDFs, image extraction failures on content stream references, and performance problems — each report triggering deep investigation and significant fixes. The parser robustness, image extraction, and testing infrastructure improvements in v0.3.5 all trace back to Sean's thorough bug reports. 🙏🔍

## [0.3.4] - 2026-02-12
> Parsing Robustness, Character Extraction & XObject Paths

### ⚠️ Breaking Changes
- **`parse_header()` function signature** - Now includes offset tracking.
  - **Before**: `parse_header(reader) -> Result<(u8, u8)>`
  - **After**: `parse_header(reader, lenient) -> Result<(u8, u8, u64)>`
  - **Migration**: Replace `let (major, minor) = parse_header(&mut reader)?;` with `let (major, minor, _offset) = parse_header(&mut reader, true)?;`
  - Note: This is a public API function; consider using `doc.version()` for typical use cases instead.

### Fixed - PDF Parsing Robustness (Issue #41)
- **Header offset support** - PDFs with binary prefixes or BOM headers now open successfully.
  - Parse header function now searches first 1024 bytes for `%PDF-` marker (PDF spec compliant).
  - Supports UTF-8 BOM, email headers, and other leading binary data.
  - `parse_header()` returns byte offset where header was found.
  - Lenient mode (default) handles real-world malformed PDFs; strict mode for compliance testing.
  - Fixes parsing errors like "expected '%PDF-', found '1b965'".

### Added - Character-Level Text Extraction (Issue #39)
- **`extract_chars()` API** - Low-level character-level extraction for layout analysis.
  - Returns `Vec<TextChar>` with per-character positioning, font, and styling data.
  - Includes transformation matrix, rotation angle, advance width.
  - Sorted in reading order (top-to-bottom, left-to-right).
  - Overlapping characters (rendered multiple times) deduplicated.
  - 30-50% faster than span extraction for character-only use cases.
  - Exposed in both Rust and Python APIs.
  - **Python binding**: `doc.extract_chars(page_index)` returns list of `TextChar` objects.

### Added - XObject Path Extraction (Issue #40)
- **Form XObject support in path extraction** - Now extracts vectors from embedded XObjects.
  - `extract_paths()` recursively processes Form XObjects via `Do` operator.
  - Image XObjects properly skipped (only Form XObjects extracted).
  - Coordinate transformations via `/Matrix` properly applied.
  - Graphics state properly isolated (save/restore).
  - Duplicate XObject detection prevents infinite loops.
  - Nested XObjects (XObject containing XObject) supported.

### Changed
- **Dependencies**: Upgraded nom parser library from 7.1 to 8.0.
  - Updated all parser combinators to use `.parse()` method.
  - No user-facing API changes.
  - All parser functionality maintained.
  - Performance stable (no regressions detected).
- `parse_header()` signature updated: now returns `(major, minor, offset)` tuple.
- All parse_header test cases updated to use new signature.

## [0.3.1] - 2026-01-14
> Form Fields, Multimedia & Python 3.8-3.14

### Added - Form Field Coverage (95% across Read/Create/Modify)

#### Hierarchical Field Creation
- **Parent/Child Field Structures** - Create complex form hierarchies like `address.street`, `address.city`.
  - `add_parent_field()` - Create container fields without widgets.
  - `add_child_field()` - Add child fields to existing parents.
  - `add_form_field_hierarchical()` - Auto-create parent hierarchy from dotted names.
  - `ParentFieldConfig` for configuring container fields.
  - Property inheritance between parent and child fields (FT, V, DV, Ff, DA, Q).

#### Field Property Modification
- **Edit All Field Properties** - Beyond just values.
  - `set_form_field_readonly()` / `set_form_field_required()` - Flag manipulation.
  - `set_form_field_rect()` - Reposition/resize fields.
  - `set_form_field_tooltip()` - Set hover text (TU).
  - `set_form_field_max_length()` - Text field length limits.
  - `set_form_field_alignment()` - Text alignment (left/center/right).
  - `set_form_field_default_value()` - Default values (DV).
  - `BorderStyle` and `AppearanceCharacteristics` support.
- **Critical Bug Fix** - Modified existing fields now persist on save (was only saving new fields).

#### FDF/XFDF Export
- **Forms Data Format Export** - ISO 32000-1:2008 Section 12.7.7.
  - `FdfWriter` - Binary FDF export for form data exchange.
  - `XfdfWriter` - XML XFDF export for web integration.
  - `export_form_data_fdf()` / `export_form_data_xfdf()` on FormExtractor, DocumentEditor, Pdf.
  - Hierarchical field representation in exports.

### Added - Text Extraction Enhancements
- **TextChar Transformation** - Per-character positioning metadata (#27).
  - `origin` - Font baseline coordinates (x, y).
  - `rotation_degrees` - Character rotation angle.
  - `matrix` - Full transformation matrix.
  - Essential for pdfium-render migration.

### Added - Image Metadata
- **DPI Calculation** - Resolution metadata for images.
  - `horizontal_dpi` / `vertical_dpi` fields on `ImageContent`.
  - `resolution()` - Get (h_dpi, v_dpi) tuple.
  - `is_high_resolution()` / `is_low_resolution()` / `is_medium_resolution()` helpers.
  - `calculate_dpi()` - Compute from pixel dimensions and bbox.

### Added - Bounded Text Extraction
- **Spatial Filtering** - Extract text from rectangular regions.
  - `RectFilterMode::Intersects` - Any overlap (default).
  - `RectFilterMode::FullyContained` - Completely within bounds.
  - `RectFilterMode::MinOverlap(f32)` - Minimum overlap fraction.
  - `TextSpanSpatial` trait - `intersects_rect()`, `contained_in_rect()`, `overlap_with_rect()`.
  - `TextSpanFiltering` trait - `filter_by_rect()`, `extract_text_in_rect()`.

### Added - Multimedia Annotations
- **MovieAnnotation** - Embedded video content.
- **SoundAnnotation** - Audio content with playback controls.
- **ScreenAnnotation** - Media renditions (video/audio players).
- **RichMediaAnnotation** - Flash/video rich media content.

### Added - 3D Annotations
- **ThreeDAnnotation** - 3D model embedding.
  - U3D and PRC format support.
  - `ThreeDView` - Camera angles and lighting.
  - `ThreeDAnimation` - Playback controls.

### Added - Path Extraction
- **PathExtractor** - Vector graphics extraction.
  - Lines, curves, rectangles, complex paths.
  - Path transformation and bounding box calculation.

### Added - XFA Form Support
- **XfaExtractor** - Extract XFA form data.
- **XfaParser** - Parse XFA XML templates.
- **XfaConverter** - Convert XFA forms to AcroForm.

### Changed - Python Bindings
- **True Python 3.8-3.14 Support** - Fixed via `abi3-py38` (was only working on 3.11).
- **Modern Tooling** - uv, pdm, ruff integration.
- **Code Quality** - All Python code formatted with ruff.

### 🏆 Community Contributors

🥇 **@monchin** - Massive thanks for revolutionizing our Python ecosystem! Your PR #29 fixed a critical compatibility issue where PDFOxide only worked on Python 3.11 despite claiming 3.8+ support. By switching to `abi3-py38`, you enabled true cross-version compatibility (Python 3.8-3.14). The introduction of modern tooling (uv, pdm, ruff) brings PDFOxide's Python development to 2026 standards. This work directly enables thousands more Python developers to use PDFOxide. 💪🐍

🥈 **@bikallem** - Thanks for the thoughtful feature request (#27) comparing PDFOxide to pdfium-render. Your detailed analysis of missing origin coordinates and rotation angles led directly to our TextChar transformation feature. This makes PDFOxide a viable migration path for pdfium-render users. 🎯

## [0.3.0] - 2026-01-10
> Unified API, PDF Creation & Editing

### Added - Unified `Pdf` API
- **One API for Extract, Create, and Edit** - The new `Pdf` class unifies all PDF operations.
  - `Pdf::open("input.pdf")` - Open existing PDF for reading and editing.
  - `Pdf::from_markdown(content)` - Create new PDF from Markdown.
  - `Pdf::from_html(content)` - Create new PDF from HTML.
  - `Pdf::from_text(content)` - Create new PDF from plain text.
  - `Pdf::from_image(path)` - Create PDF from image file.
  - DOM-like page navigation with `pdf.page(0)` for querying and modifying content.
  - Seamless save with `pdf.save("output.pdf")` or `pdf.save_encrypted()`.
- **Fluent Builder Pattern** - `PdfBuilder` for advanced configuration.
  ```rust
  PdfBuilder::new()
      .title("My Document")
      .author("Author Name")
      .page_size(PageSize::A4)
      .from_markdown("# Content")?
  ```

### Added - PDF Creation
- **PDF Creation API** - Fluent `DocumentBuilder` for programmatic PDF generation.
  - `Pdf::create()` / `DocumentBuilder::new()` entry points.
  - Page sizing (Letter, A4, custom dimensions).
  - Text rendering with Base14 fonts and styling.
  - Image embedding (JPEG/PNG) with positioning.
- **Table Rendering** - `TableRenderer` for styled tables.
  - Headers, borders, cell spans, alternating row colors.
  - Column width control (fixed, percentage, auto).
  - Cell alignment and padding.
- **Graphics API** - Advanced visual effects.
  - Colors (RGB, CMYK, grayscale).
  - Linear and radial gradients.
  - Tiling patterns with presets.
  - Blend modes and transparency (ExtGState).
- **Page Templates** - Reusable page elements.
  - Headers and footers with placeholders.
  - Page numbering formats.
  - Watermarks (text-based).
- **Barcode Generation** (requires `barcodes` feature)
  - QR codes with configurable size and error correction.
  - Code128, EAN-13, UPC-A, Code39, ITF barcodes.
  - Customizable colors and dimensions.

### Added - PDF Editing
- **Editor API** - DOM-like editing with round-trip preservation.
  - `DocumentEditor` for modifying existing PDFs.
  - Content addition without breaking existing structure.
  - Resource management for fonts and images.
- **Annotation Support** - Full read/write for all types.
  - Text markup: highlights, underlines, strikeouts, squiggly.
  - Notes: sticky notes, comments, popups.
  - Shapes: rectangles, circles, lines, polygons, polylines.
  - Drawing: ink/freehand annotations.
  - Stamps: standard and custom stamps.
  - Special: file attachments, redactions, carets.
- **Form Fields** - Interactive form creation.
  - Text fields (single/multiline, password, comb).
  - Checkboxes with custom appearance.
  - Radio button groups.
  - Dropdown and list boxes.
  - Push buttons with actions.
  - Form flattening (convert fields to static content).
- **Link Annotations** - Navigation support.
  - External URLs.
  - Internal page navigation.
  - Styled link appearance.
- **Outline Builder** - Bookmark/TOC creation.
  - Hierarchical structure.
  - Page destinations.
  - Styling (bold, italic, colors).
- **PDF Layers** - Optional Content Groups (OCG).
  - Create and manage content layers.
  - Layer visibility controls.

### Added - PDF Compliance & Validation
- **PDF/A Validation** - ISO 19005 compliance checking.
  - PDF/A-1a, PDF/A-1b (ISO 19005-1).
  - PDF/A-2a, PDF/A-2b, PDF/A-2u (ISO 19005-2).
  - PDF/A-3a, PDF/A-3b (ISO 19005-3).
- **PDF/A Conversion** - Convert documents to archival format.
  - Automatic font embedding.
  - XMP metadata injection.
  - ICC color profile conversion.
- **PDF/X Validation** - ISO 15930 print production compliance.
  - PDF/X-1a:2001, PDF/X-1a:2003.
  - PDF/X-3:2002, PDF/X-3:2003.
  - PDF/X-4, PDF/X-4p.
  - PDF/X-5g, PDF/X-5n, PDF/X-5pg.
  - PDF/X-6, PDF/X-6n, PDF/X-6p.
  - 40+ specific error codes for violations.
- **PDF/UA Validation** - ISO 14289 accessibility compliance.
  - Tagged PDF structure validation.
  - Language specification checks.
  - Alt text requirements.
  - Heading hierarchy validation.
  - Table header validation.
  - Form field accessibility.
  - Reading order verification.

### Added - Security & Encryption
- **Encryption on Write** - Password-protect PDFs when saving.
  - AES-256 (V=5, R=6) - Modern 256-bit encryption (default).
  - AES-128 (V=4, R=4) - Modern 128-bit encryption.
  - RC4-128 (V=2, R=3) - Legacy 128-bit encryption.
  - RC4-40 (V=1, R=2) - Legacy 40-bit encryption.
  - `Pdf::save_encrypted()` for simple password protection.
  - `Pdf::save_with_encryption()` for full configuration.
- **Permission Controls** - Granular access restrictions.
  - Print, copy, modify, annotate permissions.
  - Form fill and accessibility extraction controls.
- **Digital Signatures** (foundation, requires `signatures` feature)
  - ByteRange calculation for signature placeholders.
  - PKCS#7/CMS signature structure support.
  - X.509 certificate parsing.
  - Signature verification framework.

### Added - Document Features
- **Page Labels** - Custom page numbering.
  - Roman numerals, letters, decimal formats.
  - Prefix support (e.g., "A-1", "B-2").
  - `PageLabelsBuilder` for creation.
  - Extract existing labels from documents.
- **XMP Metadata** - Extensible metadata support.
  - Dublin Core properties (title, creator, description).
  - PDF properties (producer, keywords) .
  - Custom namespace support.
  - Full read/write capability.
- **Embedded Files** - File attachments.
  - Attach files to PDF documents.
  - MIME type and description support.
  - Relationship specification (Source, Data, etc.).
- **Linearization** - Web-optimized PDFs.
  - Fast web view support.
  - Streaming delivery optimization.

### Added - Search & Analysis
- **Text Search** - Pattern-based document search.
  - Regex pattern support.
  - Case-sensitive/insensitive options.
  - Position tracking with page/coordinates.
  - Whole word matching.
- **Page Rendering** (requires `rendering` feature)
  - Render pages to PNG/JPEG images.
  - Configurable DPI and scale.
  - Pure Rust via tiny-skia (no external dependencies).
- **Debug Visualization** (requires `rendering` feature)
  - Visualize text bounding boxes.
  - Element highlighting for debugging.
  - Export annotated page images.

### Added - Document Conversion
- **Office to PDF** (requires `office` feature)
  - **DOCX**: Word documents with paragraphs, headings, lists, formatting.
  - **XLSX**: Excel spreadsheets via calamine (sheets, cells, tables).
  - **PPTX**: PowerPoint presentations (slides, titles, text boxes).
  - `OfficeConverter` with auto-detection.
  - `OfficeConfig` for page size, margins, fonts.
  - Python bindings: `OfficeConverter.from_docx()`, `from_xlsx()`, `from_pptx()`.

### Added - Python Bindings
- `Pdf` class for PDF creation.
- `Color`, `BlendMode`, `ExtGState` for graphics.
- `LinearGradient`, `RadialGradient` for gradients.
- `LineCap`, `LineJoin`, `PatternPresets` for styling.
- `save_encrypted()` method with permission flags.
- `OfficeConverter` class for Office document conversion.

### Changed
- Description updated to "The Complete PDF Toolkit: extract, create, and edit PDFs".
- Python module docstring updated for v0.3.0 features.
- Branding updated with Extract/Create/Edit pillars.

### Fixed
- **Outline action handling** - correctly dereference actions indirectly referenced by outline items.

### 🏆 Community Contributors

🥇 **@jvantuyl** - Thanks for the thorough PR #16 fixing outline action dereferencing! Your investigation uncovered that some PDFs embed actions directly while others use indirect references - a subtle PDF spec detail that was breaking bookmark navigation. Your fix included comprehensive tests ensuring this won't regress. 🔍✨

🙏 **@mert-kurttutan** - Thanks for the honest feedback in issue #15 about README clutter. Your perspective as a new user helped us realize we were overwhelming people with information. The resulting documentation cleanup makes PDFOxide more approachable. 📚

## [0.2.6] - 2026-01-09
> CJK Support & Structure Tree Enhancements

### Added
- **TagSuspect/MarkInfo support** (ISO 32000-1 Section 14.7.1).
  - Parse MarkInfo dictionary from document catalog (`marked`, `suspects`, `user_properties`).
  - `PdfDocument::mark_info()` method to retrieve MarkInfo.
  - Automatic fallback to geometric ordering when structure tree is marked as suspect.
- **Word Break /WB structure element** (Section 14.8.4.4).
  - Support for explicit word boundaries in CJK text.
  - `StructType::WB` variant and `is_word_break()` helper.
  - Word break markers emitted during structure tree traversal.
- **Predefined CMap support for CJK fonts** (Section 9.7.5.2).
  - Adobe-GB1 (Simplified Chinese) - ~500 common character mappings.
  - Adobe-Japan1 (Japanese) - Hiragana, Katakana, Kanji mappings.
  - Adobe-CNS1 (Traditional Chinese) - Bopomofo and CJK mappings.
  - Adobe-Korea1 (Korean) - Hangul and Hanja mappings.
  - Fallback identity mapping for common Unicode ranges.
- **Abbreviation expansion /E support** (Section 14.9.5).
  - Parse `/E` entry from marked content properties.
  - `expansion` field on `StructElem` for structure-level abbreviations.
- **Object reference resolution utility**.
  - `PdfDocument::resolve_references()` for recursive reference handling in complex PDF structures.
- **Type 0 /W array parsing** for CIDFont glyph widths.
  - Proper spacing for CJK text using CIDFont width specifications.
- **ActualText verification tests** - comprehensive test coverage for PDF Spec Section 14.9.4.

### Fixed
- **Soft hyphen handling** (U+00AD) - now correctly treated as valid continuation hyphen for word reconstruction.

### Changed
- **Enhanced artifact filtering** with subtype support.
  - `ArtifactType::Pagination` with subtypes: Header, Footer, Watermark, PageNumber.
  - `ArtifactType::Layout` and `ArtifactType::Background` classification.
- `OrderedContent.mcid` changed to `Option<u32>` to support word break markers.

## [0.2.5] - 2026-01-09
> Image Embedding & Export

### Added
- **Image embedding**: Both HTML and Markdown now support embedded base64 images when `embed_images=true` (default).
  - HTML: `<img src="data:image/png;base64,...">`
  - Markdown: `![alt](data:image/png;base64,...)` (works in Obsidian, Typora, VS Code, Jupyter).
- **Image file export**: Set `embed_images=false` + `image_output_dir` to save images as files with relative path references.
- New `embed_images` option in `ConversionOptions` to control embedding behavior.
- `PdfImage::to_base64_data_uri()` method for converting images to data URIs.
- `PdfImage::to_png_bytes()` method for in-memory PNG encoding.
- Python bindings: new `embed_images` parameter for `to_html`, `to_markdown`, and `*_all` methods.

## [0.2.4] - 2026-01-09
> CTM Fix & Formula Rendering

### Fixed
- CTM (Current Transformation Matrix) now correctly applied to text positions per PDF Spec ISO 32000-1:2008 Section 9.4.4 (#11).

### Added
- Structure tree: `/Alt` (alternate description) parsing for accessibility text on formulas and figures.
- Structure tree: `/Pg` (page reference) resolution - correctly maps structure elements to page numbers.
- `FormulaRenderer` module for extracting formula regions as base64 images from rendered pages.
- `ConversionOptions`: new fields `render_formulas`, `page_images`, `page_dimensions` for formula image embedding.
- Regression tests for CTM transformation.

### 🏆 Community Contributors

🐛➡️✅ **@mert-kurttutan** - Thanks for the detailed bug report (#11) with reproducible sample PDF! Your report exposed a fundamental CTM transformation bug affecting text positioning across the entire library. This fix was critical for production use. 🎉

## [0.2.3] - 2026-01-07
> BT/ET Matrix Reset & Text Processing

### Fixed
- BT/ET matrix reset per PDF spec Section 9.4.1 (PR #10 by @drahnr).
- Geometric spacing detection in markdown converter (#5).
- Verbose extractor logs changed from info to trace (#7).
- docs.rs build failure (excluded tesseract-rs).

### Added
- `apply_intelligent_text_processing()` method for ligature expansion, hyphenation reconstruction, and OCR cleanup (#6).

### Changed
- Removed unused tesseract-rs dependency.

### 🏆 Community Contributors

🥇 **@drahnr** - Huge thanks for PR #10 fixing the BT/ET matrix reset issue! This was a subtle PDF spec compliance bug (Section 9.4.1) where text matrices weren't being reset between text blocks, causing positions to accumulate and become unusable. Your fix restored correct text positioning for all PDFs. 💪📐

🔬 **@JanIvarMoldekleiv** - Thanks for the detailed bug report (#5) about missing spaces and lost table structure! Your analysis even identified the root cause in the code - the markdown converter wasn't using geometric spacing analysis. This level of investigation made the fix straightforward. 🕵️‍♂️

🎯 **@Borderliner** - Thanks for two important catches! Issue #6 revealed that `apply_intelligent_text_processing()` was documented but not actually available (oops! 😅), and #7 caught our overly verbose INFO-level logging flooding terminals. Both fixed immediately! 🔧

## [0.2.2] - 2025-12-15
> Discoverability Improvements

### Changed
- Optimized crate keywords for better discoverability.

## [0.2.1] - 2025-12-15
> Encrypted PDF Fixes

### Fixed
- Encrypted stream decoding improvements (#3).
- CI/CD pipeline fixes.

### 🏆 Community Contributors

🥇 **@threebeanbags** - Huge thanks for PRs #2 and #3 fixing encrypted PDF support! 🔐 Your first PR identified that decryption needed to happen before decompression - a critical ordering issue. Your follow-up PR #3 went deeper, fixing encryption handler initialization timing and adding Form XObject encryption support. These fixes made PDFOxide actually work with password-protected PDFs in production. 💪🎉

## [0.1.4] - 2025-12-12

### Fixed
- Encrypted stream decoding (#2).
- Documentation and doctest fixes.

## [0.1.3] - 2025-12-12

### Fixed
- Encrypted stream decoding refinements.

## [0.1.2] - 2025-11-27

### Added
- Python 3.13 support.
- GitHub sponsor configuration.

## [0.1.1] - 2025-11-26

### Added
- Cross-platform binary builds (Linux, macOS, Windows).

## [0.1.0] - 2025-11-06

### Added
- Initial release.
- PDF text extraction with spec-compliant Unicode mapping.
- Intelligent reading order detection.
- Python bindings via PyO3.
- Support for encrypted PDFs.
- Form field extraction.
- Image extraction.

### 🌟 Early Adopters

💖 **@magnus-trent** - Thanks for issue #1, our first community feedback! Your message that PDFOxide "unlocked an entire pipeline" you'd been working on for a month validated that we were solving real problems. Early encouragement like this keeps open source projects going. 🚀
