//! Main document editing interface.
//!
//! Provides the DocumentEditor type for modifying PDF documents.

use crate::document::PdfDocument;
use crate::editor::form_fields::FormFieldWrapper;
use crate::editor::resource_manager::ResourceManager;
use crate::editor::text_patch::TextEditLayout;
use crate::elements::{ContentElement, StructureElement};
use crate::error::{Error, Result};
use crate::extractors::HierarchicalExtractor;
use crate::geometry::Rect;
use crate::object::{Object, ObjectRef};
use crate::writer::{hoist_appearance_streams, ContentStreamBuilder, ObjectSerializer};
use std::collections::{HashMap, HashSet};
#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::io::BufWriter;
use std::io::{Seek, Write};
use std::path::Path;

/// The page attributes a page inherits from its ancestors (§7.7.3.4,
/// Table 30): the reader's page carries them when the page itself does not.
const INHERITABLE_PAGE_KEYS: [&str; 4] = ["Resources", "MediaBox", "CropBox", "Rotate"];

/// Document metadata (Info dictionary).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct DocumentInfo {
    /// Document title
    pub title: Option<String>,
    /// Document author
    pub author: Option<String>,
    /// Document subject
    pub subject: Option<String>,
    /// Document keywords (comma-separated)
    pub keywords: Option<String>,
    /// Creator application
    pub creator: Option<String>,
    /// PDF producer
    pub producer: Option<String>,
    /// Creation date (PDF date format)
    pub creation_date: Option<String>,
    /// Modification date (PDF date format)
    pub mod_date: Option<String>,
    /// Whether the document has been trapped (`/Trapped`, a name: `True`,
    /// `False` or `Unknown`; Table 317).
    pub trapped: Option<String>,
    /// Every other entry, by key: Table 317 makes any key beyond the standard
    /// ones a text string. Kept so an edit does not drop them.
    pub custom: std::collections::BTreeMap<String, String>,
}

impl DocumentInfo {
    /// The creation date parsed (§7.9.4), or `None` when absent or not a
    /// PDF date.
    pub fn parsed_creation_date(&self) -> Option<crate::date::PdfDate> {
        self.creation_date
            .as_deref()
            .and_then(crate::date::PdfDate::parse)
    }

    /// The modification date parsed (§7.9.4), or `None` when absent or not a
    /// PDF date.
    pub fn parsed_mod_date(&self) -> Option<crate::date::PdfDate> {
        self.mod_date
            .as_deref()
            .and_then(crate::date::PdfDate::parse)
    }

    /// Create a new empty DocumentInfo.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the title.
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Set the author.
    pub fn author(mut self, author: impl Into<String>) -> Self {
        self.author = Some(author.into());
        self
    }

    /// Set the subject.
    pub fn subject(mut self, subject: impl Into<String>) -> Self {
        self.subject = Some(subject.into());
        self
    }

    /// Set the keywords.
    pub fn keywords(mut self, keywords: impl Into<String>) -> Self {
        self.keywords = Some(keywords.into());
        self
    }

    /// Set the creator.
    pub fn creator(mut self, creator: impl Into<String>) -> Self {
        self.creator = Some(creator.into());
        self
    }

    /// Set the producer.
    pub fn producer(mut self, producer: impl Into<String>) -> Self {
        self.producer = Some(producer.into());
        self
    }

    /// Convert to a PDF Info dictionary object. Its entries are text strings
    /// (Table 317, §7.9.2.2): PDFDocEncoding or UTF-16BE, not UTF-8 bytes.
    pub fn to_object(&self) -> Object {
        let mut dict = HashMap::new();

        if let Some(ref title) = self.title {
            dict.insert("Title".to_string(), Object::text_string(title));
        }
        if let Some(ref author) = self.author {
            dict.insert("Author".to_string(), Object::text_string(author));
        }
        if let Some(ref subject) = self.subject {
            dict.insert("Subject".to_string(), Object::text_string(subject));
        }
        if let Some(ref keywords) = self.keywords {
            dict.insert("Keywords".to_string(), Object::text_string(keywords));
        }
        if let Some(ref creator) = self.creator {
            dict.insert("Creator".to_string(), Object::text_string(creator));
        }
        if let Some(ref producer) = self.producer {
            dict.insert("Producer".to_string(), Object::text_string(producer));
        }
        if let Some(ref creation_date) = self.creation_date {
            dict.insert(
                "CreationDate".to_string(),
                Object::String(creation_date.as_bytes().to_vec()),
            );
        }
        if let Some(ref mod_date) = self.mod_date {
            dict.insert("ModDate".to_string(), Object::String(mod_date.as_bytes().to_vec()));
        }
        if let Some(ref trapped) = self.trapped {
            dict.insert("Trapped".to_string(), Object::Name(trapped.clone()));
        }
        for (key, value) in &self.custom {
            if !crate::document::STANDARD_INFO_KEYS.contains(&key.as_str()) {
                dict.insert(key.clone(), Object::text_string(value));
            }
        }

        Object::Dictionary(dict)
    }

    /// Parse from a PDF Info dictionary object.
    ///
    /// PDF text strings are UTF-16BE-with-BOM or PDFDocEncoding, never raw
    /// UTF-8 (ISO 32000-1:2008 §7.9.2.2) — decoded via
    /// [`crate::optional_content::decode_pdf_text_string`], which every
    /// other text-string call site in this codebase already uses.
    pub fn from_object(obj: &Object) -> Self {
        use crate::optional_content::decode_pdf_text_string;
        let mut info = Self::default();

        if let Some(dict) = obj.as_dict() {
            if let Some(Object::String(s)) = dict.get("Title") {
                info.title = decode_pdf_text_string(s).into();
            }
            if let Some(Object::String(s)) = dict.get("Author") {
                info.author = decode_pdf_text_string(s).into();
            }
            if let Some(Object::String(s)) = dict.get("Subject") {
                info.subject = decode_pdf_text_string(s).into();
            }
            if let Some(Object::String(s)) = dict.get("Keywords") {
                info.keywords = decode_pdf_text_string(s).into();
            }
            if let Some(Object::String(s)) = dict.get("Creator") {
                info.creator = decode_pdf_text_string(s).into();
            }
            if let Some(Object::String(s)) = dict.get("Producer") {
                info.producer = decode_pdf_text_string(s).into();
            }
            if let Some(Object::String(s)) = dict.get("CreationDate") {
                info.creation_date = decode_pdf_text_string(s).into();
            }
            if let Some(Object::String(s)) = dict.get("ModDate") {
                info.mod_date = decode_pdf_text_string(s).into();
            }
            if let Some(Object::Name(n)) = dict.get("Trapped") {
                info.trapped = Some(n.clone());
            }
            #[expect(clippy::iter_over_hash_type, reason = "inserts into a sorted map")]
            for (key, value) in dict {
                if let (false, Object::String(s)) =
                    (crate::document::STANDARD_INFO_KEYS.contains(&key.as_str()), value)
                {
                    info.custom.insert(key.clone(), decode_pdf_text_string(s));
                }
            }
        }

        info
    }
}

/// Information about a page.
#[derive(Debug, Clone)]
pub struct PageInfo {
    /// Page index (0-based)
    pub index: usize,
    /// Page width in points
    pub width: f32,
    /// Page height in points
    pub height: f32,
    /// Page rotation (0, 90, 180, 270)
    pub rotation: i32,
    /// Object reference for this page
    pub object_ref: ObjectRef,
}

/// Every object of `bytes`, a file this editor has just written in the
/// classic layout, with its trailer's `/Root`, `/Info` and `/ID`.
fn whole_document(bytes: Vec<u8>) -> Result<crate::writer::whole_file::WholeDocument> {
    let doc = PdfDocument::from_bytes(bytes)?;
    let mut objects = std::collections::BTreeMap::new();
    let table = doc.xref_table();
    for id in table.all_object_numbers() {
        if id == 0 || !table.get(id).is_some_and(|e| e.in_use) {
            continue;
        }
        let generation = doc.object_generation(id);
        let mut object = doc.load_object(ObjectRef::new(id, generation))?;
        // A stream states the length of the data it holds, whatever its
        // /Length said: the reader may have found the data's end itself.
        if let Object::Stream { dict, data } = &mut object {
            dict.insert("Length".to_string(), Object::Integer(data.len() as i64));
        }
        objects.insert(id, (generation, object));
    }
    let trailer = doc.trailer().as_dict().cloned().unwrap_or_default();
    let root = trailer
        .get("Root")
        .and_then(|r| r.as_reference())
        .ok_or_else(|| Error::InvalidPdf("Missing catalog reference".to_string()))?;
    Ok(crate::writer::whole_file::WholeDocument {
        version: doc.version(),
        objects,
        root,
        info: trailer.get("Info").and_then(|r| r.as_reference()),
        id: doc.file_identifier(),
    })
}

/// Declare in `doc`'s catalog that AES-256 (R6), ISO 32000-2 encryption, is
/// written to a file of an earlier version as Adobe's extension level 8 to
/// 1.7 (§7.12), the declaration the classic encrypted save makes.
fn declare_aes256_extension(doc: &mut crate::writer::whole_file::WholeDocument) -> Result<()> {
    let extensions = |doc: &crate::writer::whole_file::WholeDocument| -> Option<Object> {
        doc.objects
            .get(&doc.root.id)?
            .1
            .as_dict()?
            .get("Extensions")
            .cloned()
    };
    let adbe = Object::Dictionary(HashMap::from([
        ("BaseVersion".to_string(), Object::Name("1.7".to_string())),
        ("ExtensionLevel".to_string(), Object::Integer(8)),
    ]));
    match extensions(doc) {
        Some(Object::Reference(r)) if doc.objects.contains_key(&r.id) => {
            if let Some((_, Object::Dictionary(d))) = doc.objects.get_mut(&r.id) {
                d.insert("ADBE".to_string(), adbe);
                return Ok(());
            }
        },
        _ => {},
    }
    let mut dict = match extensions(doc) {
        Some(Object::Dictionary(d)) => d,
        _ => HashMap::new(),
    };
    dict.insert("ADBE".to_string(), adbe);
    match doc.objects.get_mut(&doc.root.id) {
        Some((_, Object::Dictionary(catalog))) => {
            catalog.insert("Extensions".to_string(), Object::Dictionary(dict));
            Ok(())
        },
        _ => Err(Error::InvalidPdf("the catalog is not a dictionary".to_string())),
    }
}

/// Refuse a layout that cannot be written as asked, rather than write a file
/// without the property the caller asked for.
///
/// An incremental update of a linearized file leaves it an ordinary file
/// (Annex F.1), so a linearized save is a full rewrite; and this writer does
/// not linearize a file of object streams, whose hint tables would describe
/// object streams instead of objects (F.3.1).
fn refuse_unwritable_layout(options: &SaveOptions) -> Result<()> {
    if options.linearize && options.incremental {
        return Err(Error::InvalidOperation(
            "a linearized file is a full rewrite (ISO 32000-1 Annex F.1: an incremental update \
             leaves a file no longer linearized); save without incremental"
                .to_string(),
        ));
    }
    if options.linearize && options.object_streams {
        return Err(Error::Unsupported(
            "linearized output with object streams is not written; save with one of \
             linearize and object_streams"
                .to_string(),
        ));
    }
    Ok(())
}

/// Whether an incremental update's classic `trailer` carries the previous
/// trailer's entry `key` verbatim (§7.5.6: "all the entries except the Prev
/// entry"). `/Size`, `/Prev`, `/Root`, `/Info` and `/ID` are written by the
/// update itself, and `/XRefStm` names a stream of the earlier section.
///
/// When the source's last section is a cross-reference stream, its
/// "trailer" is the stream's dictionary (§7.5.8.2), which also holds the
/// stream's own bookkeeping: `/Type /XRef`, `/W`, `/Index` (Table 17) and
/// `/Filter`, `/DecodeParms`, `/Length`, `/DL` (Table 5). Those describe a
/// stream that is not in this section, and a trailer with `/Type /XRef`
/// claims to be one, so they are not carried; only Table 15's entries are.
/// The update is a classic table whose `/Prev` names the earlier stream,
/// the chain §7.5.8.4 describes for a reader of PDF 1.5 and later.
fn incremental_trailer_carries(key: &str) -> bool {
    !matches!(
        key,
        "Size"
            | "Prev"
            | "Root"
            | "Info"
            | "XRefStm"
            | "ID"
            | "Type"
            | "W"
            | "Index"
            | "Filter"
            | "DecodeParms"
            | "Length"
            | "DL"
    )
}

/// The codes a value is written in to be shown in a `/DA` font
/// (§9.4.3: a string's bytes are the current font's character codes).
pub(crate) struct DaFontCodes {
    codes: HashMap<char, u16>,
    /// Two-byte codes: a `Type0` font with an Identity CMap (§9.7.6.2).
    two_byte: bool,
}

impl DaFontCodes {
    pub(crate) fn code(&self, c: char) -> Option<u16> {
        self.codes.get(&c).copied()
    }

    /// `s` as a string operand in the font's codes — a hex string of
    /// two-byte codes, or a literal string of one-byte codes with every
    /// byte outside printable ASCII written as an octal escape (§7.3.4.2) —
    /// or `None` when a character has no code. Line ends are not drawn (a
    /// single-line field shows one line).
    pub(crate) fn operand(&self, s: &str) -> Option<String> {
        let chars = s.chars().filter(|c| !matches!(c, '\r' | '\n'));
        let mut out = String::with_capacity(s.len() * 4 + 2);
        if self.two_byte {
            out.push('<');
            for c in chars {
                out.push_str(&format!("{:04X}", self.code(c)?));
            }
            out.push('>');
        } else {
            out.push('(');
            for c in chars {
                match self.code(c)? {
                    code @ (0x28 | 0x29 | 0x5C) => {
                        out.push('\\');
                        out.push(char::from(code as u8));
                    },
                    code @ 0x20..=0x7E => out.push(char::from(code as u8)),
                    code => out.push_str(&format!("\\{code:03o}")),
                }
            }
            out.push(')');
        }
        Some(out)
    }
}

/// The width, in 1000-unit em, of WinAnsi `code` in Helvetica: the font a value is
/// drawn in when its `/DA` font is not among the form's default resources
/// ([`DocumentEditor::build_text_appearance_resources`] puts Helvetica in its
/// place), so it is also the font its width is measured in.
fn stand_in_font_width(code: u16) -> f32 {
    u8::try_from(code)
        .ok()
        .and_then(|c| crate::fonts::font_dict::standard14_width("Helvetica", c))
        .unwrap_or(500.0)
}

/// The codes of `font` for the characters of `text`, read back from the
/// font's own code-to-Unicode mapping (§9.10.2), so a code is used only
/// when the font says it shows that character. Without a font in `/DR` the
/// name is taken for a standard font in WinAnsiEncoding (Annex D). The
/// error names the first character the font has no code for.
pub(crate) fn da_font_codes(
    font: Option<&crate::fonts::FontInfo>,
    text: &str,
) -> std::result::Result<DaFontCodes, String> {
    let (codes, needed) = da_font_coverage(font, text)?;
    if let Some(c) = needed.iter().find(|c| !codes.codes.contains_key(c)) {
        return Err(format!("it has no code for {c:?} (U+{:04X})", u32::from(*c)));
    }
    Ok(codes)
}

/// The codes `font` has for the characters of `text` it can show, and the
/// distinct characters `text` needs: [`da_font_codes`] without the refusal of a
/// character it has none for. `Err` when the font's codes cannot be read at all.
fn da_font_coverage(
    font: Option<&crate::fonts::FontInfo>,
    text: &str,
) -> std::result::Result<(DaFontCodes, Vec<char>), String> {
    let needed: Vec<char> = {
        let mut v: Vec<char> = text.chars().filter(|c| !matches!(c, '\r' | '\n')).collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let mut codes: HashMap<char, u16> = HashMap::new();
    let two_byte = match font {
        None => {
            for &c in &needed {
                if let Some(b) = crate::fonts::encoding::unicode_to_winansi(u32::from(c)) {
                    codes.insert(c, u16::from(b));
                }
            }
            false
        },
        Some(font) if font.subtype == "Type0" => {
            // §9.7.4.3: Identity-V is written top to bottom; the value is laid
            // out along a horizontal line.
            if font.wmode != 0 {
                return Err("it is a vertical font (Identity-V), and the value is laid out \
                            horizontally"
                    .to_string());
            }
            if !matches!(font.encoding, crate::fonts::Encoding::Identity) {
                return Err(format!(
                    "its CMap is not Identity-H or Identity-V ({:?}), so its codes for the \
                     value are not known",
                    font.encoding
                ));
            }
            // The codes come from the font's ToUnicode CMap read backwards
            // (§9.10.3), one lookup per distinct character, and each is kept
            // only when the font maps it back to that character.
            let Some(cmap) = font.to_unicode.as_ref().and_then(|t| t.get()) else {
                return Err("it has no ToUnicode CMap, so its codes for the value are not known"
                    .to_string());
            };
            for &c in &needed {
                let code = cmap
                    .lowest_code_for(c)
                    .and_then(|code| u16::try_from(code).ok())
                    .filter(|&code| single_char(font.char_to_unicode(u32::from(code))) == Some(c));
                if let Some(code) = code {
                    codes.insert(c, code);
                }
            }
            true
        },
        Some(font) => {
            // A code is usable when the font can lay it out and draw it: a font
            // that declares /Widths gives each glyph it has a width (§9.6.2.1:
            // a code outside /FirstChar../LastChar, or of no width, has none to
            // place), and an embedded program says which glyphs exist (§9.6.6;
            // a subset keeps the widths of glyphs it dropped, §9.6.4).
            let subset = font.base_font.split_once('+').is_some_and(|(tag, _)| {
                tag.len() == 6 && tag.bytes().all(|b| b.is_ascii_uppercase())
            });
            //
            // With a readable program the program decides (a zero-width glyph,
            // a combining mark, is still a glyph). Without one the declared
            // width does: get_glyph_width gives /MissingWidth outside
            // FirstChar..LastChar (Table 122), and a standard font the reader
            // supplies keeps its own metrics for the codes /Widths leaves out.
            let declared = subset || font.has_explicit_widths();
            let program = font.embedded_glyph_codes();
            // A subset is never the reader's own copy of a standard font.
            let standard = !subset
                && font.subtype != "Type3"
                && font.embedded_font_data.is_none()
                && crate::fonts::font_dict::standard14_width(&font.base_font, b'A').is_some();
            for code in 0..=255u16 {
                let usable = match &program {
                    Some(present) => present[usize::from(code)],
                    None if declared => {
                        font.get_glyph_width(code) > 0.0
                            || (standard
                                && u8::try_from(code).ok().is_some_and(|b| {
                                    crate::fonts::font_dict::standard14_width(&font.base_font, b)
                                        .is_some_and(|w| w > 0.0)
                                }))
                    },
                    None => true,
                };
                if !usable {
                    continue;
                }
                if let Some(c) = single_char(font.char_to_unicode(u32::from(code))) {
                    if needed.binary_search(&c).is_ok() {
                        codes.entry(c).or_insert(code);
                    }
                }
            }
            false
        },
    };
    Ok((DaFontCodes { codes, two_byte }, needed))
}

/// The one character `s` holds, if it holds exactly one.
fn single_char(s: Option<String>) -> Option<char> {
    let s = s?;
    let mut chars = s.chars();
    let c = chars.next()?;
    chars.next().is_none().then_some(c)
}

/// Options for saving the document.
#[derive(Debug, Clone, Default)]
pub struct SaveOptions {
    /// Use incremental update (append to original file)
    pub incremental: bool,
    /// Compress streams
    pub compress: bool,
    /// Linearized ("fast web view") output, ISO 32000-1 Annex F: the first
    /// page's objects first, behind a linearization dictionary, a first-page
    /// cross-reference table and a hint stream, so a reader can show page 0
    /// before the rest of the file arrives. A linearized file is a full
    /// rewrite: with `incremental`, or on a document whose signatures make
    /// the save incremental, the save is refused, and so it is together
    /// with `object_streams`, which this writer does not linearize.
    pub linearize: bool,
    /// Remove unused objects
    pub garbage_collect: bool,
    /// Encryption configuration (None = no encryption)
    pub encryption: Option<EncryptionConfig>,
    /// Pack the objects that are not streams into compressed object streams
    /// indexed by a cross-reference stream (ISO 32000-1 §7.5.7, §7.5.8),
    /// which makes a file of many small objects markedly smaller. Both need
    /// PDF 1.5: a full rewrite of an older document declares 1.5 in its
    /// header, an incremental update in the catalog's `/Version` (§7.7.2).
    /// Off by default: the classic cross-reference table is read by every
    /// reader, including those older than PDF 1.5.
    pub object_streams: bool,
}

impl SaveOptions {
    /// Create options for full rewrite (default).
    pub fn full_rewrite() -> Self {
        Self {
            incremental: false,
            compress: true,
            garbage_collect: true,
            ..Default::default()
        }
    }

    /// Create options for incremental update.
    pub fn incremental() -> Self {
        Self {
            incremental: true,
            compress: false,
            garbage_collect: false,
            ..Default::default()
        }
    }

    /// Create options with encryption enabled.
    ///
    /// Uses full rewrite mode since incremental updates don't support
    /// adding encryption to an existing PDF.
    pub fn with_encryption(config: EncryptionConfig) -> Self {
        Self {
            incremental: false,
            compress: true,
            garbage_collect: true,
            encryption: Some(config),
            ..Default::default()
        }
    }
}

/// Encryption algorithm for PDF security.
///
/// Per ISO 32000-1:2008 Section 7.6, PDF supports multiple encryption algorithms.
/// This enum represents the commonly used algorithms.
///
/// **Note**: This is a placeholder for v0.4.0 encryption support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EncryptionAlgorithm {
    /// RC4 with 40-bit key (PDF 1.1+, considered weak).
    Rc4_40,
    /// RC4 with 128-bit key (PDF 1.4+).
    Rc4_128,
    /// AES with 128-bit key (PDF 1.5+).
    Aes128,
    /// AES with 256-bit key (PDF 1.7 Extension Level 3+, recommended).
    #[default]
    Aes256,
}

/// Permission flags for encrypted PDFs.
///
/// Per ISO 32000-1:2008 Section 7.6.3.2, these flags control what operations
/// are permitted when the document is opened with the user password.
///
/// **Note**: This is a placeholder for v0.4.0 encryption support.
#[derive(Debug, Clone, Default)]
pub struct Permissions {
    /// Allow printing the document.
    pub print: bool,
    /// Allow high-resolution printing.
    pub print_high_quality: bool,
    /// Allow modifying the document contents.
    pub modify: bool,
    /// Allow copying or extracting text and graphics.
    pub copy: bool,
    /// Allow adding annotations and form fields.
    pub annotate: bool,
    /// Allow filling in form fields.
    pub fill_forms: bool,
    /// Allow extracting content for accessibility.
    pub accessibility: bool,
    /// Allow document assembly (insert, rotate, delete pages).
    pub assemble: bool,
}

impl Permissions {
    /// Create with all permissions granted.
    pub fn all() -> Self {
        Self {
            print: true,
            print_high_quality: true,
            modify: true,
            copy: true,
            annotate: true,
            fill_forms: true,
            accessibility: true,
            assemble: true,
        }
    }

    /// Create with minimal permissions (view only).
    pub fn read_only() -> Self {
        Self {
            accessibility: true, // Always allow for compliance
            ..Default::default()
        }
    }

    /// Convert permissions to the 32-bit P value for the encryption dictionary.
    ///
    /// PDF Spec: Table 22 - User access permissions
    ///
    /// The returned value has reserved bits set appropriately:
    /// - Bits 7-8 must be 1
    /// - Bits 13-32 must be 1 (for compatibility)
    pub fn to_bits(&self) -> i32 {
        // Base value with required reserved bits set
        // Bits 7-8 (0-indexed: 6-7) and bits 13-32 (0-indexed: 12-31) must be 1
        let mut bits: i32 = 0xFFFFF0C0u32 as i32;

        // Bit 3 (0-indexed: 2): Print
        if self.print {
            bits |= 1 << 2;
        }

        // Bit 4 (0-indexed: 3): Modify contents
        if self.modify {
            bits |= 1 << 3;
        }

        // Bit 5 (0-indexed: 4): Copy or extract text and graphics
        if self.copy {
            bits |= 1 << 4;
        }

        // Bit 6 (0-indexed: 5): Add or modify annotations
        if self.annotate {
            bits |= 1 << 5;
        }

        // Bit 9 (0-indexed: 8): Fill in form fields (R>=3)
        if self.fill_forms {
            bits |= 1 << 8;
        }

        // Bit 10 (0-indexed: 9): Extract text for accessibility (R>=3)
        if self.accessibility {
            bits |= 1 << 9;
        }

        // Bit 11 (0-indexed: 10): Assemble document (R>=3)
        if self.assemble {
            bits |= 1 << 10;
        }

        // Bit 12 (0-indexed: 11): Print high quality (R>=3)
        if self.print_high_quality {
            bits |= 1 << 11;
        }

        bits
    }
}

/// Configuration for PDF encryption on save.
///
/// This struct configures how a PDF should be encrypted when saved.
/// Use with `SaveOptions::with_encryption()` to enable encryption.
///
/// # Example (Planned for v0.4.0)
///
/// ```ignore
/// use pdf_oxide::editor::{EncryptionConfig, EncryptionAlgorithm, Permissions};
///
/// let config = EncryptionConfig {
///     user_password: "user123".to_string(),
///     owner_password: "owner456".to_string(),
///     algorithm: EncryptionAlgorithm::Aes256,
///     permissions: Permissions::all(),
///     encrypt_metadata: true,
/// };
/// ```
///
/// **Note**: This is a placeholder for v0.4.0 encryption support.
/// Currently, PDFs are saved without encryption.
#[derive(Debug, Clone)]
pub struct EncryptionConfig {
    /// Password required to open the document (can be empty for no user password).
    pub user_password: String,
    /// Password for full access and changing security settings.
    pub owner_password: String,
    /// Encryption algorithm to use.
    pub algorithm: EncryptionAlgorithm,
    /// Permission flags when opened with user password.
    pub permissions: Permissions,
    /// Whether the document-level metadata stream is encrypted
    /// (`/EncryptMetadata`, ISO 32000-1 Table 20; default `true`). When
    /// `false` the XMP metadata stream is written unencrypted so indexers can
    /// read it. Only the crypt-filter based ciphers (AES-128, AES-256) can
    /// leave it clear; a save with RC4 and `false` is refused.
    pub encrypt_metadata: bool,
}

impl Default for EncryptionConfig {
    fn default() -> Self {
        Self {
            user_password: String::new(),
            owner_password: String::new(),
            algorithm: EncryptionAlgorithm::default(),
            permissions: Permissions::all(),
            encrypt_metadata: true,
        }
    }
}

impl EncryptionConfig {
    /// Create a new encryption config with the given passwords.
    pub fn new(user_password: impl Into<String>, owner_password: impl Into<String>) -> Self {
        Self {
            user_password: user_password.into(),
            owner_password: owner_password.into(),
            ..Default::default()
        }
    }

    /// Set the encryption algorithm.
    pub fn with_algorithm(mut self, algorithm: EncryptionAlgorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    /// Set the permissions.
    pub fn with_permissions(mut self, permissions: Permissions) -> Self {
        self.permissions = permissions;
        self
    }

    /// Set whether the metadata stream is encrypted (default `true`).
    pub fn with_encrypt_metadata(mut self, encrypt_metadata: bool) -> Self {
        self.encrypt_metadata = encrypt_metadata;
        self
    }
}

/// Trait for editable document operations.
///
/// [`DocumentEditor`], its one implementation, has each of these as a method
/// of its own, so callers need not import the trait. The trait cannot be used
/// as `dyn EditableDocument` (its save methods are generic).
#[deprecated(
    since = "0.3.79",
    note = "call the same methods on `DocumentEditor` directly; the trait has one implementation and cannot be a trait object. Removed in 0.4.0"
)]
pub trait EditableDocument {
    /// Get document metadata.
    fn get_info(&mut self) -> Result<DocumentInfo>;

    /// Set document metadata.
    fn set_info(&mut self, info: DocumentInfo) -> Result<()>;

    /// Get the number of pages.
    fn page_count(&mut self) -> Result<usize>;

    /// Get information about a specific page.
    fn get_page_info(&mut self, index: usize) -> Result<PageInfo>;

    /// Remove a page by index.
    fn remove_page(&mut self, index: usize) -> Result<()>;

    /// Move a page from one index to another.
    fn move_page(&mut self, from: usize, to: usize) -> Result<()>;

    /// Duplicate a page.
    fn duplicate_page(&mut self, index: usize) -> Result<usize>;

    /// Save the document to a file.
    fn save(&mut self, path: impl AsRef<Path>) -> Result<()>;

    /// Save with specific options.
    fn save_with_options(&mut self, path: impl AsRef<Path>, options: SaveOptions) -> Result<()>;
}

/// A dictionary's entries in key order. Importing an object allocates a new
/// id for each reference it meets, so walking a dictionary in its hash order
/// numbered the imported objects differently on every run; ISO 32000-1:2008
/// §7.3.7 says a dictionary's entries "shall be unordered … That ordering
/// shall be ignored".
fn entries_by_key(dict: &HashMap<String, Object>) -> Vec<(&String, &Object)> {
    let mut entries: Vec<(&String, &Object)> = dict.iter().collect();
    entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
    entries
}

/// What importing form data did: how many fields were set, and which named
/// fields the document does not have.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FormDataImport {
    /// Fields whose value was set.
    pub applied: usize,
    /// Names in the file that match no field of the document.
    pub unmatched: Vec<String>,
}

/// PDF document editor.
///
/// Provides a high-level interface for modifying PDF documents.
/// Changes are tracked and can be saved either as incremental updates
/// or as a complete rewrite.
pub struct DocumentEditor {
    /// Source document (for reading)
    source: PdfDocument,
    /// Path to the source file
    source_path: String,
    /// Modified objects (object ID -> new object)
    modified_objects: HashMap<u32, Object>,
    /// New objects to add (will be assigned new IDs)
    new_objects: Vec<Object>,
    /// Next object ID to use for new objects
    next_object_id: u32,
    /// Modified metadata
    modified_info: Option<DocumentInfo>,
    /// Page order (indices into original pages, or negative for removed)
    page_order: Vec<i32>,
    /// Number of pages in original document
    original_page_count: usize,
    /// Track if document has been modified
    is_modified: bool,
    /// Incremented by every change, so a reader holding a view of the
    /// edited document can tell whether it is current.
    edit_generation: u64,
    /// Modified page content (page_index → new structure, full replacement)
    modified_content: HashMap<usize, StructureElement>,
    /// Overlay additions for source-loaded pages (source_page_index → new elements).
    /// These are appended to the original content stream rather than replacing it.
    overlay_additions: HashMap<usize, Vec<ContentElement>>,
    /// Resource manager for fonts/images
    resource_manager: ResourceManager,
    /// Track if structure tree needs rebuilding
    structure_modified: bool,
    /// Modified page annotations (page_index → annotations)
    modified_annotations: HashMap<usize, Vec<crate::editor::dom::AnnotationWrapper>>,
    /// The document outline the caller replaced (`Some(Some(..))`) or
    /// removed (`Some(None)`); `None` leaves the source's outline.
    outline_change: Option<Option<crate::writer::OutlineBuilder>>,
    /// Modified page properties (rotation, boxes)
    modified_page_props: HashMap<usize, ModifiedPageProps>,
    /// Erase regions per page (whiteout overlays)
    erase_regions: HashMap<usize, Vec<[f32; 4]>>,
    /// Pages where annotations should be flattened
    flatten_annotations_pages: std::collections::HashSet<usize>,
    /// Pages where redactions should be applied
    apply_redactions_pages: std::collections::HashSet<usize>,
    /// Programmatic redaction regions queued per source page index
    /// (in addition to any `/Redact` annotations), used by destructive
    /// redaction.
    redaction_regions: HashMap<usize, Vec<crate::redaction::RedactionRegion>>,
    /// Destructively-redacted replacement content bytes per source page
    /// index, produced by `apply_redactions_destructive` and written by
    /// the save path as the page's single new `/Contents` stream so the
    /// old content object is GC'd (no residual recoverable bytes, G6).
    redacted_content: HashMap<usize, Vec<u8>>,
    /// The page content of a source page after
    /// [`DocumentEditor::replace_page_text`]: the page's own content stream(s)
    /// with only the show strings of the matched text changed, written as the
    /// page's single `/Contents` stream (the other operators, fonts and
    /// resources are the page's own).
    patched_content: HashMap<usize, Vec<u8>>,
    /// The overlays (Table 192 /RO or /OverlayText) the redacted content of
    /// a source page invokes as `/RedactOv{i}`, written as form XObjects.
    redaction_overlays: HashMap<usize, Vec<RedactionOverlay>>,
    /// Object ids of the *original* `/Contents` streams of redacted
    /// pages. These hold the pre-redaction (secret) bytes and must NEVER
    /// be emitted, independent of GC reachability — the hard G6 guarantee
    /// (an earlier report; reachability alone is insufficient because the page is only
    /// repointed transiently during the write).
    redacted_orphan_ids: std::collections::HashSet<u32>,
    /// The destructive redaction regions (with their edge padding) of each
    /// source page that had annotations written inline in its `/Annots` under
    /// them. Having no object number, such an entry cannot be dropped as a
    /// redacted orphan; the save leaves out every inline entry (other than a
    /// widget or a Redact annotation) whose rectangle meets one of these
    /// regions, wherever earlier edits left it in the array.
    redacted_inline_annots: HashMap<usize, Vec<(crate::redaction::RegionSet, f32)>>,
    /// Image modifications per page: page_index -> (image_name -> modification)
    image_modifications: HashMap<usize, HashMap<String, ImageModification>>,
    /// Pages where form fields should be flattened
    flatten_forms_pages: std::collections::HashSet<usize>,
    /// Flag to remove AcroForm from catalog after form flattening
    remove_acroform: bool,
    /// Warnings collected during form flattening (e.g. widgets with no /AP stream)
    flatten_warnings: Vec<String>,
    /// The version a full rewrite declares in its header, where it is not
    /// the source's — set by a conversion to a level based on an earlier PDF.
    output_version: Option<(u8, u8)>,
    /// Embedded files to add to the document
    embedded_files: Vec<crate::writer::EmbeddedFile>,
    /// Files associated with a page (its `/AF`, PDF 2.0 §14.13), keyed by the
    /// source page they are attached to.
    page_associated_files: Vec<(usize, crate::writer::EmbeddedFile)>,
    /// Files associated with objects other than the catalog and pages
    /// (annotations, XObjects, structure elements): embedded on save and
    /// listed in the object's `/AF` array.
    object_associated_files: Vec<(ObjectRef, crate::writer::EmbeddedFile)>,
    /// The staged form of each object that gained `/AF` entries at a save,
    /// from before the first save, so that a later save adds them once.
    object_af_baseline: HashMap<u32, Option<Object>>,
    /// Modified or new form fields (field name → wrapper)
    modified_form_fields: HashMap<String, FormFieldWrapper>,
    /// Deleted form field names
    deleted_form_fields: HashSet<String>,
    /// Flag indicating AcroForm dictionary needs rebuilding on save
    acroform_modified: bool,
    /// Save changes the source's certification or field locks forbid
    /// (§12.8.2), set only by [`Self::allow_changes_certification_forbids`].
    certification_override: bool,
    /// Rewrite a signed document in full although that invalidates its
    /// signatures, set only by [`Self::allow_invalidating_signatures`].
    signature_rewrite_override: bool,
    /// Pages imported from other PDFs via merge operations.
    /// Each entry contains a page object and all its dependent objects,
    /// with references remapped to new IDs in this document.
    merged_pages: Vec<MergedPageData>,
}

/// Data for a single page imported from another PDF during a merge operation.
#[derive(Debug, Clone)]
struct MergedPageData {
    /// The page dictionary object (with remapped references).
    page_object: Object,
    /// All dependent objects (fonts, content streams, resources, etc.)
    /// keyed by their new object ID in this document.
    objects: Vec<(u32, Object)>,
    /// The page's object number, when it was given one on import so its
    /// annotations' `/P` could name it; else one is given at save.
    page_id: Option<u32>,
    /// The root fields of the page's widgets, which join `/AcroForm
    /// /Fields` when the page is saved.
    form_fields: Vec<ObjectRef>,
    /// The source's optional content groups the page brought along, with
    /// whether the source's default configuration turns each off; they join
    /// `/OCProperties` when the page is saved (§8.11.4).
    layers: Vec<(ObjectRef, bool)>,
}

/// Tracks modified page properties.
#[derive(Debug, Clone, Default)]
pub struct ModifiedPageProps {
    /// New rotation value (0, 90, 180, 270)
    pub rotation: Option<i32>,
    /// New MediaBox
    pub media_box: Option<[f32; 4]>,
    /// New CropBox
    pub crop_box: Option<[f32; 4]>,
}

/// Stores annotation appearance data for flattening.
#[derive(Debug, Clone)]
struct AnnotationAppearance {
    /// Content stream bytes from the appearance
    content: Vec<u8>,
    /// BBox of the appearance XObject
    bbox: [f32; 4],
    /// Rect of the annotation on the page
    annot_rect: [f32; 4],
    /// Optional transformation matrix from the appearance
    matrix: Option<[f32; 6]>,
    /// Resources used by the appearance
    resources: Option<Object>,
    /// Extra indirect objects this appearance depends on (e.g. an embedded
    /// fallback-font object graph), written verbatim alongside the appearance
    /// XObject. Empty for self-contained appearances.
    extra_objects: Vec<(u32, Object)>,
}

/// Information about an image on a page.
///
/// Built by the library only; `#[non_exhaustive]` lets it gain fields without
/// breaking a caller that reads it.
#[derive(Debug, Clone, serde::Serialize)]
#[non_exhaustive]
pub struct ImageInfo {
    /// XObject name (e.g., "Im1"): the page-level `Do` that paints it. For an
    /// image inside a form ([`Self::inside_form`]) it is the form's name.
    pub name: String,
    /// What the editing calls take and give: `x`, `y` are the translation
    /// (`e`, `f`) of the matrix the image is painted under, `width` and
    /// `height` the lengths of its first two columns. For an image that is
    /// flipped or turned this is not its bounding box; see [`Self::bbox`].
    pub bounds: [f32; 4],
    /// The bounding box of the painted image on the page: `x`, `y`, width,
    /// height.
    pub bbox: [f32; 4],
    /// Full transformation matrix [a, b, c, d, e, f]
    pub matrix: [f32; 6],
    /// The image is painted by a form XObject the page paints, not by the
    /// page itself. It is listed for reading; the editing calls refuse its
    /// name, since a `cm` before the form's `Do` moves the whole form.
    pub inside_form: bool,
}

/// Modification to apply to an image.
#[derive(Debug, Clone)]
struct ImageModification {
    /// New x position (if Some, changes position)
    x: Option<f32>,
    /// New y position (if Some, changes position)
    y: Option<f32>,
    /// New width (if Some, changes width)
    width: Option<f32>,
    /// New height (if Some, changes height)
    height: Option<f32>,
}

/// A page's `/Contents` resolved to object references. See
/// [`DocumentEditor::page_contents_refs`].
#[derive(Debug, Default, Clone)]
struct PageContentsRefs {
    /// The array object's own reference, when `/Contents` was an indirect
    /// reference to an array (shape D). Stale once the page is rewritten.
    container: Option<crate::object::ObjectRef>,
    /// The content streams, in order, with nulls and dangling references
    /// already skipped.
    streams: Vec<crate::object::ObjectRef>,
}

/// Refuse a merge source whose content cannot be read: encrypted and not
/// authenticated, its strings and streams would be copied as ciphertext.
fn ensure_readable_source(source: &PdfDocument) -> Result<()> {
    if source.is_authenticated() {
        Ok(())
    } else {
        Err(Error::InvalidOperation(
            "the merge source is encrypted and not authenticated; open it with its password \
             and merge it with merge_from_document"
                .to_string(),
        ))
    }
}

impl DocumentEditor {
    /// Open a PDF document for editing.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let editor = DocumentEditor::open("document.pdf")?;
    /// ```
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_str = path.as_ref().to_string_lossy().to_string();
        let mut source = PdfDocument::open(path.as_ref())?;

        // Get page count
        let page_count = source.page_count()?;

        // Find the highest object ID to know where to start for new objects
        let next_id = Self::next_free_object_id(&source);

        // Initialize page order as sequential
        let page_order: Vec<i32> = (0..page_count as i32).collect();

        Ok(Self {
            source,
            source_path: path_str,
            modified_objects: HashMap::new(),
            new_objects: Vec::new(),
            next_object_id: next_id,
            modified_info: None,
            page_order,
            original_page_count: page_count,
            is_modified: false,
            edit_generation: 0,
            modified_content: HashMap::new(),
            overlay_additions: HashMap::new(),
            resource_manager: ResourceManager::new(),
            structure_modified: false,
            modified_annotations: HashMap::new(),
            outline_change: None,
            modified_page_props: HashMap::new(),
            erase_regions: HashMap::new(),
            flatten_annotations_pages: std::collections::HashSet::new(),
            apply_redactions_pages: std::collections::HashSet::new(),
            redaction_regions: HashMap::new(),
            redacted_content: HashMap::new(),
            patched_content: HashMap::new(),
            redaction_overlays: HashMap::new(),
            redacted_orphan_ids: std::collections::HashSet::new(),
            redacted_inline_annots: HashMap::new(),
            image_modifications: HashMap::new(),
            flatten_forms_pages: std::collections::HashSet::new(),
            remove_acroform: false,
            flatten_warnings: Vec::new(),
            output_version: None,
            embedded_files: Vec::new(),
            page_associated_files: Vec::new(),
            object_associated_files: Vec::new(),
            object_af_baseline: HashMap::new(),
            modified_form_fields: HashMap::new(),
            deleted_form_fields: HashSet::new(),
            acroform_modified: false,
            certification_override: false,
            signature_rewrite_override: false,
            merged_pages: Vec::new(),
        })
    }

    /// Give the editor's source the access `reader` was opened with (its
    /// password's or certificate's key), when the editor was opened on the
    /// reader's bytes: without it an encrypted source cannot be read or
    /// saved. See [`PdfDocument::share_access_from`].
    pub(crate) fn share_access_from(&mut self, reader: &PdfDocument) -> Result<()> {
        self.source.share_access_from(reader)
    }

    /// Whether the editor's source can be read: not encrypted, or opened
    /// with its key.
    pub(crate) fn has_access(&self) -> bool {
        self.source.is_authenticated()
    }

    /// Open a PDF document for editing from an existing PdfDocument object.
    pub fn from_document(mut source: PdfDocument) -> Result<Self> {
        let page_count = source.page_count()?;
        let next_id = Self::next_free_object_id(&source);
        let page_order: Vec<i32> = (0..page_count as i32).collect();

        // Carry the document's own erase regions across.
        //
        // `PdfDocument::erase_region` — which `remove_header`, `remove_footer`
        // and `remove_artifacts` populate — writes into
        // `PdfDocument::erase_regions`. This constructor used to initialise the
        // editor's map empty, so those regions were dropped on the floor:
        // `remove_footers` reported spans erased, the text surfaces agreed, and
        // the saved bytes still carried the footer. The editor's own map is
        // consumed correctly at save time, so the plumbing on the far side was
        // always fine — the two maps were simply never connected.
        //
        // The other two constructors keep an empty map, correctly: they do not
        // start from a `PdfDocument` that could carry regions.
        //
        // `Rect { x, y, width, height }` becomes `[x0, y0, x1, y1]`, the
        // editor's convention — the same conversion `python.rs`'s
        // `sync_editor_erasures` has been doing by hand, which is why the
        // Python surface already worked and the Rust one did not.
        let erase_regions: HashMap<usize, Vec<[f32; 4]>> = source
            .erase_regions
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
            .iter()
            .map(|(page, rects)| {
                let converted = rects
                    .iter()
                    .map(|r| [r.x, r.y, r.x + r.width, r.y + r.height])
                    .collect();
                (*page, converted)
            })
            .collect();

        Ok(Self {
            source,
            source_path: String::new(),
            modified_objects: HashMap::new(),
            new_objects: Vec::new(),
            next_object_id: next_id,
            modified_info: None,
            page_order,
            original_page_count: page_count,
            is_modified: false,
            edit_generation: 0,
            modified_content: HashMap::new(),
            overlay_additions: HashMap::new(),
            resource_manager: ResourceManager::new(),
            structure_modified: false,
            modified_annotations: HashMap::new(),
            outline_change: None,
            modified_page_props: HashMap::new(),
            erase_regions,
            flatten_annotations_pages: std::collections::HashSet::new(),
            apply_redactions_pages: std::collections::HashSet::new(),
            redaction_regions: HashMap::new(),
            redacted_content: HashMap::new(),
            patched_content: HashMap::new(),
            redaction_overlays: HashMap::new(),
            redacted_orphan_ids: std::collections::HashSet::new(),
            redacted_inline_annots: HashMap::new(),
            image_modifications: HashMap::new(),
            flatten_forms_pages: std::collections::HashSet::new(),
            remove_acroform: false,
            flatten_warnings: Vec::new(),
            output_version: None,
            embedded_files: Vec::new(),
            page_associated_files: Vec::new(),
            object_associated_files: Vec::new(),
            object_af_baseline: HashMap::new(),
            modified_form_fields: HashMap::new(),
            deleted_form_fields: HashSet::new(),
            acroform_modified: false,
            certification_override: false,
            signature_rewrite_override: false,
            merged_pages: Vec::new(),
        })
    }

    /// Open a PDF document for editing from in-memory bytes.
    ///
    /// This is the equivalent of `open()` but works with byte data instead of a file path,
    /// making it suitable for WASM environments where filesystem access is unavailable.
    ///
    /// Takes the bytes as [`PdfDocument::from_bytes`] does: a `Vec<u8>`, or
    /// an `Arc<Vec<u8>>` that a reader already holds — such as its
    /// [`PdfDocument::source_bytes`] — which the editor then shares rather
    /// than copies.
    pub fn from_bytes(data: impl Into<std::sync::Arc<Vec<u8>>>) -> Result<Self> {
        let mut source = PdfDocument::from_bytes(data)?;
        let page_count = source.page_count()?;
        let next_id = Self::next_free_object_id(&source);
        let page_order: Vec<i32> = (0..page_count as i32).collect();

        Ok(Self {
            source,
            source_path: String::new(),
            modified_objects: HashMap::new(),
            new_objects: Vec::new(),
            next_object_id: next_id,
            modified_info: None,
            page_order,
            original_page_count: page_count,
            is_modified: false,
            edit_generation: 0,
            modified_content: HashMap::new(),
            overlay_additions: HashMap::new(),
            resource_manager: ResourceManager::new(),
            structure_modified: false,
            modified_annotations: HashMap::new(),
            outline_change: None,
            modified_page_props: HashMap::new(),
            erase_regions: HashMap::new(),
            flatten_annotations_pages: std::collections::HashSet::new(),
            apply_redactions_pages: std::collections::HashSet::new(),
            redaction_regions: HashMap::new(),
            redacted_content: HashMap::new(),
            patched_content: HashMap::new(),
            redaction_overlays: HashMap::new(),
            redacted_orphan_ids: std::collections::HashSet::new(),
            redacted_inline_annots: HashMap::new(),
            image_modifications: HashMap::new(),
            flatten_forms_pages: std::collections::HashSet::new(),
            remove_acroform: false,
            flatten_warnings: Vec::new(),
            output_version: None,
            embedded_files: Vec::new(),
            page_associated_files: Vec::new(),
            object_associated_files: Vec::new(),
            object_af_baseline: HashMap::new(),
            modified_form_fields: HashMap::new(),
            deleted_form_fields: HashSet::new(),
            acroform_modified: false,
            certification_override: false,
            signature_rewrite_override: false,
            merged_pages: Vec::new(),
        })
    }

    /// Deprecated alias for `from_bytes`.
    #[deprecated(since = "0.3.15", note = "Use `from_bytes` instead")]
    pub fn open_from_bytes(data: Vec<u8>) -> Result<Self> {
        Self::from_bytes(data)
    }

    /// Save the document to an in-memory byte vector.
    ///
    /// This is the equivalent of `save()` but returns bytes instead of writing to a file,
    /// making it suitable for WASM environments where filesystem access is unavailable.
    ///
    /// A document with signed signature fields is written as an incremental
    /// update, which keeps its signatures; see
    /// [`Self::allow_invalidating_signatures`].
    pub fn save_to_bytes(&mut self) -> Result<Vec<u8>> {
        self.save_to_bytes_with_options(SaveOptions::full_rewrite())
    }

    /// The document as edited, written as a new file by a full rewrite
    /// whatever its signatures. For internal callers whose output is a new
    /// document — a page extract, a merge, a conversion's working copy, the
    /// reread a binding or a form-data export makes — not a save of this
    /// one; the public `save*` entry points keep the signature rules of
    /// [`Self::allow_invalidating_signatures`].
    pub(crate) fn snapshot_bytes(&mut self) -> Result<Vec<u8>> {
        let mut cursor = std::io::Cursor::new(Vec::new());
        self.write_full_to_writer(&mut cursor, &SaveOptions::full_rewrite())?;
        Ok(cursor.into_inner())
    }

    /// Save the document to an in-memory byte vector with specific options.
    /// With `incremental`, the source's bytes are returned followed by an
    /// incremental update (§7.5.6). A document with signed signature fields
    /// is written that way too, unless
    /// [`Self::allow_invalidating_signatures`] is set.
    pub fn save_to_bytes_with_options(&mut self, options: SaveOptions) -> Result<Vec<u8>> {
        use std::io::Cursor;
        refuse_unwritable_layout(&options)?;
        // A refused change is named as such before the signature check, which
        // would otherwise report it as a change that needs a full rewrite.
        self.check_certification()?;
        if options.incremental || self.save_keeps_signatures(&options)? {
            return self.write_incremental_to_bytes(options.object_streams);
        }
        let mut cursor = Cursor::new(Vec::new());
        self.write_full_to_writer(&mut cursor, &options)?;
        Ok(cursor.into_inner())
    }

    /// The key/value pairs of a name tree (§7.9.6), leaves in order. Links
    /// back to a node already read and nesting past 32 levels are not followed.
    fn collect_name_tree(
        doc: &PdfDocument,
        node: &Object,
        depth: usize,
        visited: &mut std::collections::HashSet<ObjectRef>,
        out: &mut Vec<(Vec<u8>, Object)>,
    ) {
        if depth > 32 {
            return;
        }
        let resolved;
        let node = match node {
            Object::Reference(r) => {
                if !visited.insert(*r) {
                    return;
                }
                match doc.load_object(*r) {
                    Ok(o) => {
                        resolved = o;
                        &resolved
                    },
                    Err(_) => return,
                }
            },
            other => other,
        };
        let Some(dict) = node.as_dict() else {
            return;
        };
        if let Some(Object::Array(pairs)) = dict.get("Names") {
            for [key, value] in pairs.as_chunks::<2>().0 {
                if let Object::String(key) = key {
                    out.push((key.clone(), value.clone()));
                }
            }
        }
        if let Some(Object::Array(kids)) = dict.get("Kids") {
            for kid in kids {
                Self::collect_name_tree(doc, kid, depth + 1, visited, out);
            }
        }
    }

    /// Find the maximum object ID in the document.
    /// The first object number the file does not use: one past its highest
    /// (Table 15's `/Size`), and past every object it actually holds.
    fn next_free_object_id(doc: &PdfDocument) -> u32 {
        // Table 15 makes /Size one past the highest object number, but a new
        // number must be past every object the file actually holds: /Size can
        // be missing, understated, or from a rebuilt table, and a number the
        // file already uses would silently redefine that object.
        let size = doc
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Size"))
            .and_then(|s| s.as_integer())
            .and_then(|size| u32::try_from(size).ok())
            .unwrap_or(0);
        let past_highest = doc.highest_known_object_id().saturating_add(1);
        size.max(past_highest)
    }

    /// Allocate a new object ID.
    fn allocate_object_id(&mut self) -> u32 {
        let id = self.next_object_id;
        self.next_object_id += 1;
        id
    }

    /// Allocate a new object ID (accessible to sibling crate modules).
    pub(crate) fn alloc_id(&mut self) -> u32 {
        self.allocate_object_id()
    }

    /// Stage a new or modified object (accessible to sibling crate modules).
    pub(crate) fn insert_modified(&mut self, id: u32, obj: Object) {
        self.modified_objects.insert(id, obj);
        self.mark_modified();
    }

    /// Look up a staged object by ID (accessible to sibling crate modules).
    pub(crate) fn get_modified(&self, id: u32) -> Option<&Object> {
        self.modified_objects.get(&id)
    }

    /// Object `r` as staged so far, or as the source has it.
    pub(crate) fn current_object(&self, r: ObjectRef) -> Option<Object> {
        match self.modified_objects.get(&r.id) {
            Some(staged) => Some(staged.clone()),
            None => self.source.load_object(r).ok(),
        }
    }

    /// Remove `triggers` from the action owner at `site` (see
    /// [`crate::actions`]), staging the edit, and return the actions removed.
    ///
    /// The owner is re-read as staged so far, so two edits of one object — a
    /// page's `/AA` and an annotation written into its `/Annots` — both land.
    pub(crate) fn remove_action_triggers(
        &mut self,
        site: crate::actions::OwnerSite,
        triggers: &[crate::actions::Trigger],
    ) -> Result<Vec<Object>> {
        use crate::actions::{self, AnnotsSite, OwnerSite};
        let not_dict = |what: &str| Error::InvalidPdf(format!("{what} is not a dictionary"));
        let removed_from = |owner: &HashMap<String, Object>,
                            load: &dyn Fn(ObjectRef) -> Option<Object>| {
            actions::triggers(owner, load)
                .into_iter()
                .filter(|(t, _)| triggers.contains(t))
                .map(|(_, action)| action)
                .collect::<Vec<_>>()
        };
        match site {
            OwnerSite::Catalog | OwnerSite::Indirect(_) => {
                let r = match site {
                    OwnerSite::Indirect(r) => r,
                    _ => self
                        .source
                        .trailer()
                        .as_dict()
                        .and_then(|d| d.get("Root"))
                        .and_then(|r| r.as_reference())
                        .ok_or_else(|| {
                            Error::InvalidPdf("Missing catalog reference".to_string())
                        })?,
                };
                let load = |r: ObjectRef| self.current_object(r);
                let Some(Object::Dictionary(owner)) = load(r) else {
                    return Err(not_dict("an action owner"));
                };
                let removed = removed_from(&owner, &load);
                let edited = actions::without_triggers(&owner, triggers, &load);
                self.insert_modified(r.id, Object::Dictionary(edited));
                Ok(removed)
            },
            OwnerSite::InlineAnnotation { annots, index } => {
                let load = |r: ObjectRef| self.current_object(r);
                let (holder, mut array) = match annots {
                    AnnotsSite::InPage(page) => match load(page) {
                        Some(Object::Dictionary(d)) => match d.get("Annots") {
                            Some(Object::Array(a)) => (page, a.clone()),
                            _ => return Err(not_dict("a page's /Annots holder")),
                        },
                        _ => return Err(not_dict("a page")),
                    },
                    AnnotsSite::Array(r) => match load(r) {
                        Some(Object::Array(a)) => (r, a),
                        _ => return Err(Error::InvalidPdf("/Annots is not an array".to_string())),
                    },
                };
                let Some(Object::Dictionary(annot)) = array.get(index) else {
                    return Err(not_dict("an inline annotation"));
                };
                let removed = removed_from(annot, &load);
                array[index] =
                    Object::Dictionary(actions::without_triggers(annot, triggers, &load));
                let replacement = match annots {
                    AnnotsSite::InPage(page) => {
                        let Some(Object::Dictionary(mut d)) = load(page) else {
                            return Err(not_dict("a page"));
                        };
                        d.insert("Annots".to_string(), Object::Array(array));
                        Object::Dictionary(d)
                    },
                    AnnotsSite::Array(_) => Object::Array(array),
                };
                self.insert_modified(holder.id, replacement);
                Ok(removed)
            },
        }
    }

    /// Serialise all staged changes to bytes, re-parse, and reset staging state
    /// so that subsequent reads (e.g. from the validator) see the mutations.
    pub(crate) fn commit_in_place(&mut self) -> Result<()> {
        if !self.is_modified {
            return Ok(());
        }
        let new_bytes = self.snapshot_bytes()?;
        self.source = PdfDocument::from_bytes(new_bytes)?;
        self.modified_objects.clear();
        self.new_objects.clear();
        self.next_object_id = Self::next_free_object_id(&self.source);
        self.is_modified = false;
        Ok(())
    }

    /// Replace the source document wholesale from external bytes.
    ///
    /// Used when a conversion step produces a completely new PDF (e.g. transparency
    /// flattening via re-rendering) rather than mutating individual objects.
    /// Clears all staged modifications so subsequent fixes operate on the new document.
    pub(crate) fn replace_source_bytes(&mut self, bytes: Vec<u8>) -> Result<()> {
        self.source = PdfDocument::from_bytes(bytes)?;
        self.modified_objects.clear();
        self.new_objects.clear();
        self.next_object_id = Self::next_free_object_id(&self.source);
        // is_modified stays false: the source already holds the new bytes and
        // no objects are staged, so commit_in_place() would be a no-op anyway.
        // Subsequent insert_modified/alloc calls will flip it back to true.
        // The document did change, which a reader's view must see.
        self.edit_generation += 1;
        Ok(())
    }

    /// Consume the editor and return the underlying document.
    pub fn into_source(self) -> PdfDocument {
        self.source
    }

    /// Apply page property modifications to a page object.
    ///
    /// Returns a new page object with the modifications applied.
    fn apply_page_props_to_object(
        &self,
        page_obj: &Object,
        props: &ModifiedPageProps,
    ) -> Result<Object> {
        let page_dict = page_obj
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Page is not a dictionary".to_string()))?;

        let mut new_dict = page_dict.clone();

        // Apply rotation if modified
        if let Some(rotation) = props.rotation {
            new_dict.insert("Rotate".to_string(), Object::Integer(rotation as i64));
        }

        // Apply MediaBox if modified
        if let Some(media_box) = props.media_box {
            let box_array = Object::Array(vec![
                Object::Real(media_box[0] as f64),
                Object::Real(media_box[1] as f64),
                Object::Real(media_box[2] as f64),
                Object::Real(media_box[3] as f64),
            ]);
            new_dict.insert("MediaBox".to_string(), box_array);
        }

        // Apply CropBox if modified
        if let Some(crop_box) = props.crop_box {
            let box_array = Object::Array(vec![
                Object::Real(crop_box[0] as f64),
                Object::Real(crop_box[1] as f64),
                Object::Real(crop_box[2] as f64),
                Object::Real(crop_box[3] as f64),
            ]);
            new_dict.insert("CropBox".to_string(), box_array);
        }

        Ok(Object::Dictionary(new_dict))
    }

    /// Check if the document has unsaved changes.
    pub fn is_modified(&self) -> bool {
        self.is_modified
    }

    /// A number that changes whenever the document is edited: a view of the
    /// edited document built at one generation is current while the
    /// generation is unchanged.
    pub fn edit_generation(&self) -> u64 {
        self.edit_generation
    }

    /// Record a change.
    /// Allow, or stop allowing, changes the source document's certification
    /// (DocMDP) or signed-field locks (FieldMDP) forbid (ISO 32000-1:2008
    /// §12.8.2.2–§12.8.2.4). By default such a change is refused with an
    /// error naming the permission; saving it anyway invalidates those
    /// signatures, so it is the caller's explicit choice.
    pub fn allow_changes_certification_forbids(&mut self, allow: bool) {
        self.certification_override = allow;
    }

    /// Allow, or stop allowing, a full rewrite of a document with signed
    /// signature fields.
    ///
    /// ISO 32000-1:2008 §12.8.1: a signature covers the bytes of the file its
    /// `/ByteRange` names, and a full rewrite renumbers and reserialises
    /// them, so every signature in the output fails. By default a save of a
    /// signed document — `save`, `save_to_bytes` and their `_with_options`
    /// forms without `incremental` — is written as an incremental update
    /// (§7.5.6), which keeps the signed bytes as they are; when the pending
    /// edits or options need a full rewrite (page or content changes,
    /// flattening, encryption, ...) the save is refused with an error naming
    /// the signatures. With this set, such a save is rewritten in full and
    /// the signatures are invalidated: the caller's explicit choice.
    pub fn allow_invalidating_signatures(&mut self, allow: bool) {
        self.signature_rewrite_override = allow;
    }

    /// §12.8.2.3: a usage-rights signature (`/Perms /UR3`, `/UR`) covers the
    /// original bytes, which a full rewrite does not keep; a reader would report
    /// it broken and switch the features it enables off. A full rewrite removes
    /// the entries from the catalog it writes (and `/Perms` if nothing is left;
    /// the certification, `/DocMDP`, is not touched) and says which it removed.
    fn drop_usage_rights(&mut self, catalog_obj: &mut Object) {
        let Some(catalog_dict) = catalog_obj.as_dict() else {
            return;
        };
        let Some(perms) = catalog_dict.get("Perms") else {
            return;
        };
        let perms = self
            .source
            .resolve_object(perms)
            .unwrap_or_else(|_| perms.clone());
        let Some(mut perms) = perms.as_dict().cloned() else {
            return;
        };
        let removed: Vec<&str> = ["UR3", "UR"]
            .into_iter()
            .filter(|k| perms.remove(*k).is_some())
            .collect();
        if removed.is_empty() {
            return;
        }
        let mut new_catalog = catalog_dict.clone();
        if perms.is_empty() {
            new_catalog.remove("Perms");
        } else {
            new_catalog.insert("Perms".to_string(), Object::Dictionary(perms));
        }
        *catalog_obj = Object::Dictionary(new_catalog);
        let names: Vec<String> = removed.iter().map(|k| format!("/{k}")).collect();
        self.flatten_warnings.push(format!(
            "the document's usage-rights signature ({}) is removed: a full rewrite does not \
             keep the bytes it covers (ISO 32000-1 §12.8.2.3)",
            names.join(", ")
        ));
    }

    /// What an error that sends the caller to a full rewrite adds for a
    /// signed document, which the default save does not rewrite: how to ask
    /// for one, and what it costs.
    fn full_rewrite_hint(&self) -> &'static str {
        if self.source.attesting_signature_count() > 0 && !self.signature_rewrite_override {
            " (the document is signed: call allow_invalidating_signatures(true) to save a \
             full rewrite, which invalidates its signatures)"
        } else {
            ""
        }
    }

    /// Whether a save that was not asked to be incremental must be written
    /// as one to keep the document's signatures (see
    /// [`Self::allow_invalidating_signatures`]); an error when it cannot be.
    fn save_keeps_signatures(&self, options: &SaveOptions) -> Result<bool> {
        if self.signature_rewrite_override || options.incremental {
            return Ok(false);
        }
        // Usage rights (§12.8.2.3) do not hold a full rewrite back: it drops
        // them, reported (see write_full_to_writer_inner). Without a rewrite
        // the incremental update below keeps them valid.
        let signed = self.source.attesting_signature_count();
        let mut needs_rewrite = self.edits_an_incremental_update_cannot_write();
        if signed == 0 {
            return Ok(self.source.usage_rights_signature_count() > 0
                && needs_rewrite.is_empty()
                && options.encryption.is_none()
                && !options.linearize);
        }
        if options.encryption.is_some() {
            needs_rewrite.push("encryption");
        }
        if options.linearize {
            needs_rewrite.push("linearized output");
        }
        if needs_rewrite.is_empty() {
            return Ok(true);
        }
        Err(Error::InvalidOperation(format!(
            "the document has {signed} signed signature field(s); {} need a full rewrite, which \
             changes the bytes their /ByteRange covers and invalidates them (ISO 32000-1 \
             §12.8.1). Call allow_invalidating_signatures(true) to rewrite anyway",
            needs_rewrite.join(", ")
        )))
    }

    /// Refuse a field change a FieldMDP lock or the DocMDP level forbids.
    fn check_field_change(&self, name: &str) -> Result<()> {
        if self.certification_override {
            return Ok(());
        }
        let mdp = self.source.certification();
        if mdp.doc_mdp == Some(1) {
            return Err(Error::InvalidOperation(
                "the document's DocMDP certification (P 1) permits no changes".to_string(),
            ));
        }
        if mdp.locks(name) {
            return Err(Error::InvalidOperation(format!(
                "field '{name}' is locked by a signed field's FieldMDP lock"
            )));
        }
        Ok(())
    }

    /// Refuse a save whose changes the source's DocMDP level forbids: P 1
    /// permits none; P 2 filling in fields and signing; P 3 those and
    /// annotations (Table 254). Field locks are checked as well.
    fn check_certification(&self) -> Result<()> {
        if self.certification_override || !self.is_modified {
            return Ok(());
        }
        let mdp = self.source.certification();
        if let Some(name) = self
            .modified_form_fields
            .keys()
            .chain(self.deleted_form_fields.iter())
            .find(|n| mdp.locks(n))
        {
            return Err(Error::InvalidOperation(format!(
                "field '{name}' is locked by a signed field's FieldMDP lock"
            )));
        }
        // Flattening bakes a field's widgets into the page and takes the
        // field out of the form: a change to a locked field (Table 256).
        if !mdp.locks.is_empty() {
            let flattened: Vec<usize> = self
                .flatten_forms_pages
                .iter()
                .chain(self.flatten_annotations_pages.iter())
                .copied()
                .collect();
            for page in flattened {
                if let Some(name) = self
                    .field_names_on_source_page(page)
                    .into_iter()
                    .find(|n| mdp.locks(n))
                {
                    return Err(Error::InvalidOperation(format!(
                        "flattening page {} would change field '{name}', which a signed \
                         field's FieldMDP lock covers",
                        page + 1
                    )));
                }
            }
        }
        let Some(level) = mdp.doc_mdp else {
            return Ok(());
        };
        let refuse = |what: &str| {
            Err(Error::InvalidOperation(format!(
                "the document's DocMDP certification (P {level}) does not permit {what}"
            )))
        };
        if level == 1 {
            return refuse("any change");
        }
        let page_order_changed = self.page_order.len() != self.original_page_count
            || self
                .page_order
                .iter()
                .enumerate()
                .any(|(i, &p)| p != i as i32);
        if page_order_changed
            || !self.modified_content.is_empty()
            || !self.patched_content.is_empty()
            || !self.overlay_additions.is_empty()
            || !self.modified_page_props.is_empty()
            || !self.erase_regions.is_empty()
            || !self.redaction_regions.is_empty()
            || !self.image_modifications.is_empty()
            || !self.flatten_annotations_pages.is_empty()
            || !self.apply_redactions_pages.is_empty()
            || !self.embedded_files.is_empty()
            || !self.page_associated_files.is_empty()
            || !self.object_associated_files.is_empty()
            || !self.merged_pages.is_empty()
            || self.outline_change.is_some()
            || !self.deleted_form_fields.is_empty()
            || self.modified_info.is_some()
            // Table 254: P 2 and P 3 permit filling in the form's fields,
            // not adding fields or flattening them away.
            || !self.flatten_forms_pages.is_empty()
            || self.remove_acroform
            || self.modified_form_fields.values().any(|w| w.is_new())
        {
            return refuse("changes beyond filling in fields, signing and annotations");
        }
        if level == 2 && !self.modified_annotations.is_empty() {
            return refuse("annotation changes");
        }
        Ok(())
    }

    /// The fully qualified names of the fields whose widgets are on source
    /// page `page` (§12.7.3.2: the partial names `/T` of the field and its
    /// ancestors, joined by periods). A widget that cannot be read names
    /// nothing.
    fn field_names_on_source_page(&self, page: usize) -> Vec<String> {
        let Ok(page_ref) = self.source.get_page_ref(page) else {
            return Vec::new();
        };
        let Some(page) = self.current_object(page_ref) else {
            return Vec::new();
        };
        let annots = match page.as_dict().and_then(|d| d.get("Annots")) {
            Some(a) => self.current_resolved(a),
            None => None,
        };
        let mut names = Vec::new();
        for annot in annots
            .as_ref()
            .and_then(Object::as_array)
            .into_iter()
            .flatten()
        {
            let Some(widget) = self.current_resolved(annot) else {
                continue;
            };
            let Some(widget) = widget.as_dict() else {
                continue;
            };
            if widget.get("Subtype").and_then(Object::as_name) != Some("Widget") {
                continue;
            }
            let mut parts: Vec<String> = Vec::new();
            let mut node = Some(widget.clone());
            let mut seen = HashSet::new();
            while let Some(dict) = node {
                if let Some(t) = dict.get("T").and_then(Object::as_string) {
                    parts.push(crate::text_string::decode_text_string(t));
                }
                node = dict
                    .get("Parent")
                    .and_then(Object::as_reference)
                    .filter(|r| seen.insert(r.id) && seen.len() <= 64)
                    .and_then(|r| self.current_object(r))
                    .and_then(|o| o.as_dict().cloned());
            }
            if !parts.is_empty() {
                parts.reverse();
                names.push(parts.join("."));
            }
        }
        names
    }

    fn mark_modified(&mut self) {
        self.is_modified = true;
        self.edit_generation += 1;
    }

    /// Get the source file path.
    pub fn source_path(&self) -> &str {
        &self.source_path
    }

    /// The metadata as it stands: the edited `/Info` if there is one,
    /// otherwise the source document's, read by the one reader that resolves
    /// a direct `/Info` and entries stored as references. Reading changes
    /// nothing, so it takes `&self`; the FFI getters rely on that to read
    /// through a `const` handle.
    pub(crate) fn current_info(&self) -> Result<DocumentInfo> {
        if let Some(ref info) = self.modified_info {
            return Ok(info.clone());
        }
        self.source.document_info()
    }

    /// Get immutable reference to the source document.
    pub fn source(&self) -> &PdfDocument {
        &self.source
    }

    /// Get mutable reference to the source document.
    ///
    /// This provides access to PdfDocument methods for extraction and conversion.
    pub fn source_mut(&mut self) -> &mut PdfDocument {
        &mut self.source
    }

    /// Get the PDF version.
    pub fn version(&self) -> (u8, u8) {
        self.source.version()
    }

    /// Make a full rewrite declare `version` in its header instead of the
    /// source's. The caller answers for the content: nothing is removed that
    /// the declared version lacks.
    pub(crate) fn set_output_version(&mut self, version: (u8, u8)) {
        self.output_version = Some(version);
    }

    // === Metadata operations ===

    /// Get the document title.
    pub fn title(&mut self) -> Result<Option<String>> {
        let info = self.get_info()?;
        Ok(info.title)
    }

    /// Set the document title.
    pub fn set_title(&mut self, title: impl Into<String>) {
        let title = title.into();
        if self.modified_info.is_none() {
            self.modified_info = Some(self.get_info().unwrap_or_default());
        }
        if let Some(ref mut info) = self.modified_info {
            info.title = Some(title);
        }
        self.mark_modified();
    }

    /// Get the document author.
    pub fn author(&mut self) -> Result<Option<String>> {
        let info = self.get_info()?;
        Ok(info.author)
    }

    /// Set the document author.
    pub fn set_author(&mut self, author: impl Into<String>) {
        let author = author.into();
        if self.modified_info.is_none() {
            self.modified_info = Some(self.get_info().unwrap_or_default());
        }
        if let Some(ref mut info) = self.modified_info {
            info.author = Some(author);
        }
        self.mark_modified();
    }

    /// Get the document subject.
    pub fn subject(&mut self) -> Result<Option<String>> {
        let info = self.get_info()?;
        Ok(info.subject)
    }

    /// Set the document subject.
    pub fn set_subject(&mut self, subject: impl Into<String>) {
        let subject = subject.into();
        if self.modified_info.is_none() {
            self.modified_info = Some(self.get_info().unwrap_or_default());
        }
        if let Some(ref mut info) = self.modified_info {
            info.subject = Some(subject);
        }
        self.mark_modified();
    }

    /// Get the document keywords.
    pub fn keywords(&mut self) -> Result<Option<String>> {
        let info = self.get_info()?;
        Ok(info.keywords)
    }

    /// Set the document keywords.
    pub fn set_keywords(&mut self, keywords: impl Into<String>) {
        let keywords = keywords.into();
        if self.modified_info.is_none() {
            self.modified_info = Some(self.get_info().unwrap_or_default());
        }
        if let Some(ref mut info) = self.modified_info {
            info.keywords = Some(keywords);
        }
        self.mark_modified();
    }

    /// Get the document producer (tool that produced the PDF).
    pub fn producer(&mut self) -> Result<Option<String>> {
        let info = self.get_info()?;
        Ok(info.producer)
    }

    /// Set the document producer. Persists to `/Info.Producer` on save.
    pub fn set_producer(&mut self, producer: impl Into<String>) {
        let producer = producer.into();
        if self.modified_info.is_none() {
            self.modified_info = Some(self.get_info().unwrap_or_default());
        }
        if let Some(ref mut info) = self.modified_info {
            info.producer = Some(producer);
        }
        self.mark_modified();
    }

    /// Get the raw PDF creation-date string (e.g. `D:20260421120000Z`).
    pub fn creation_date(&mut self) -> Result<Option<String>> {
        let info = self.get_info()?;
        Ok(info.creation_date)
    }

    /// Set the raw PDF creation-date string. Persists to
    /// `/Info.CreationDate` on save.
    pub fn set_creation_date(&mut self, date: impl Into<String>) {
        let date = date.into();
        if self.modified_info.is_none() {
            self.modified_info = Some(self.get_info().unwrap_or_default());
        }
        if let Some(ref mut info) = self.modified_info {
            info.creation_date = Some(date);
        }
        self.mark_modified();
    }

    // === Page operations ===

    /// Get the current page count (after modifications).
    pub fn current_page_count(&self) -> usize {
        self.page_order.iter().filter(|&&i| i >= 0).count() + self.merged_pages.len()
    }

    /// Translate a user-visible (output-order) page index to the internal source page index.
    ///
    /// Per-page HashMaps (erase_regions, overlay_additions, modified_page_props, …) are keyed
    /// by source index so that the serialization loop—which iterates `page_order` and already
    /// uses source indices—can find entries regardless of how `select_pages` / `remove_page`
    /// has reordered the output.
    ///
    /// When no reordering has been applied `page_order = [0, 1, 2, …]` so the mapping is the
    /// identity and there is no observable difference for callers.
    fn output_to_source_index(&self, output: usize) -> usize {
        self.page_order
            .iter()
            .filter(|&&i| i >= 0)
            .map(|&i| i as usize)
            .nth(output)
            .unwrap_or(output)
    }

    /// The source index of every page in the output, in output order. A
    /// page merged or added in this session has no source index and is
    /// left out.
    pub(crate) fn output_source_indices(&self) -> Vec<usize> {
        self.page_order
            .iter()
            .filter_map(|&i| usize::try_from(i).ok())
            .collect()
    }

    /// The source document's page objects, in page-tree order.
    ///
    /// The document's own walk, not a second one: that walk refuses a node
    /// that is its own ancestor (ISO 32000-1:2008 §7.7.3.2) and counts a
    /// node without `/Kids` as a page as `page_count` does, so an editor
    /// index and a reader index name the same page.
    fn get_page_refs(&mut self) -> Result<Vec<ObjectRef>> {
        self.source.all_page_refs()
    }

    /// Extract a subset of pages into a new PDF and write it to `output`.
    ///
    /// `pages` is a list of 0-based indices of the document as edited so far;
    /// the output holds those pages in the order given, a repeated index
    /// repeating its page as a page object of its own. The current document
    /// is not modified.
    pub fn extract_pages(&mut self, pages: &[usize], output: impl AsRef<Path>) -> Result<()> {
        let bytes = self.extract_pages_to_bytes(pages)?;
        // The output may be the file the source reads (see `write_incremental`).
        #[cfg(not(target_arch = "wasm32"))]
        return self.write_output_file(output.as_ref(), &bytes);
        #[cfg(target_arch = "wasm32")]
        {
            std::fs::write(output, bytes)?;
            Ok(())
        }
    }

    /// Extract a subset of pages and return the result as PDF bytes.
    ///
    /// `pages` is a list of 0-based indices to keep, written in the order
    /// given; a repeated index repeats its page as a page object of its own
    /// (sharing the content streams and resources), so every `/Kids` entry
    /// is a distinct page with its own `/Parent`. The current document is not
    /// modified.
    pub fn extract_pages_to_bytes(&mut self, pages: &[usize]) -> Result<Vec<u8>> {
        if pages.is_empty() {
            return Err(Error::InvalidPdf("pages list must not be empty".to_string()));
        }

        let page_count = self.page_count()?;
        for &page in pages {
            if page >= page_count {
                return Err(Error::InvalidPdf(format!(
                    "Page index {} out of range (document has {} pages)",
                    page, page_count
                )));
            }
        }

        // Slow path for documents with appended pages from merge_from(), and
        // for a request that names one page more than once.
        //
        // Merged pages live in a separate vector the fast path's page_order
        // does not represent; reopened from a snapshot, they are ordinary
        // pages at the same indices.
        //
        // A repeated index must not write one page object twice in /Kids:
        // a page node has one /Parent (ISO 32000-1 §7.7.3.2), so the tree
        // would no longer be a tree — the reason duplicate_page gives its
        // copy its own dictionary. On the reopened copy every later
        // occurrence of an index becomes such a duplicate (its own page
        // dictionary, sharing content streams and resources by reference),
        // and the copy is extracted with those distinct indices, in the
        // requested order.
        let mut seen = std::collections::HashSet::with_capacity(pages.len());
        let repeats = pages.iter().any(|&p| !seen.insert(p));
        if !self.merged_pages.is_empty() || repeats {
            let snapshot = self.snapshot_bytes()?;
            let mut copy = DocumentEditor::from_bytes(snapshot)?;
            if !copy.merged_pages.is_empty() {
                return Err(Error::InvalidPdf(
                    "a reopened snapshot still holds merged pages".to_string(),
                ));
            }
            let mut first = std::collections::HashSet::with_capacity(pages.len());
            let mut distinct: Vec<usize> = Vec::with_capacity(pages.len());
            for &page in pages {
                if first.insert(page) {
                    distinct.push(page);
                } else {
                    distinct.push(copy.duplicate_page(page)?);
                }
            }
            // `distinct` names no page twice, so this call does not come back
            // here for repeats; if duplicates were added it takes the merged
            // path once more and then the fast path.
            return copy.extract_pages_to_bytes(&distinct);
        }

        // Fast path: serialise once with a trimmed page_order and a staged
        // Pages dict, so collect_reachable_ids() drops orphan objects from
        // dropped pages instead of walking the original page tree.
        let visible: Vec<i32> = self
            .page_order
            .iter()
            .filter(|&&i| i >= 0)
            .copied()
            .collect();
        let new_order: Vec<i32> = pages.iter().map(|&i| visible[i]).collect();

        // Stage a trimmed /Pages dict in modified_objects so GC reachability
        // sees only kept pages. write_full_to_writer rebuilds its own Kids
        // list, so this staging only matters for the GC walk.
        let pages_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
            .and_then(|catalog_ref| self.source.load_object(catalog_ref).ok())
            .and_then(|catalog_obj| {
                catalog_obj
                    .as_dict()
                    .and_then(|d| d.get("Pages"))
                    .and_then(|p| p.as_reference())
            });

        // Resolve all leaf page refs in one tree walk (avoids O(n²) of calling
        // get_page_ref(i) per index).
        // A tree that cannot be walked has no list of pages to rebuild from;
        // an empty list would write a document with none.
        let all_refs = self.source.all_page_refs()?;

        let staged_pages: Option<(u32, Option<Object>)> = if let Some(pages_ref) = pages_ref {
            let pages_obj = self.source.load_object(pages_ref).ok();
            let pages_dict = pages_obj.as_ref().and_then(|p| p.as_dict()).cloned();
            if let Some(mut new_pages_dict) = pages_dict {
                let mut kids: Vec<Object> = Vec::with_capacity(new_order.len());
                for &leaf_idx in &new_order {
                    if leaf_idx >= 0 {
                        let idx = leaf_idx as usize;
                        if idx < all_refs.len() {
                            kids.push(Object::Reference(all_refs[idx]));
                        }
                    }
                }
                new_pages_dict.insert("Count".to_string(), Object::Integer(kids.len() as i64));
                new_pages_dict.insert("Kids".to_string(), Object::Array(kids));
                let prior = self
                    .modified_objects
                    .insert(pages_ref.id, Object::Dictionary(new_pages_dict));
                Some((pages_ref.id, prior))
            } else {
                None
            }
        } else {
            None
        };

        let saved_order = std::mem::replace(&mut self.page_order, new_order);
        let saved_is_modified = std::mem::replace(&mut self.is_modified, true);

        let result = self.snapshot_bytes();

        // Always restore — even on Err — so the document is observably unchanged.
        self.page_order = saved_order;
        self.is_modified = saved_is_modified;
        if let Some((pages_id, prior)) = staged_pages {
            match prior {
                Some(prev_obj) => {
                    self.modified_objects.insert(pages_id, prev_obj);
                },
                None => {
                    self.modified_objects.remove(&pages_id);
                },
            }
        }

        result
    }

    /// Extract several non-overlapping page ranges in one call, returning the
    /// PDF bytes for each.
    ///
    /// `ranges` is a list of `(start, end)` tuples interpreted as `[start, end)`
    /// half-open ranges over current visible pages. `start` may equal `end`
    /// (empty range is rejected, matching `extract_pages_to_bytes`). Each output
    /// is independent; this call does not deduplicate work between ranges
    /// beyond the per-document caches that warm up after the first one.
    ///
    /// Mirrors the chunked workflow described in a 12k-page
    /// document split into 3000-page chunks for downstream processing.
    pub fn extract_page_ranges_to_bytes(
        &mut self,
        ranges: &[(usize, usize)],
    ) -> Result<Vec<Vec<u8>>> {
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(ranges.len());
        for &(start, end) in ranges {
            if end < start {
                return Err(Error::InvalidPdf(format!(
                    "Invalid page range: end ({}) < start ({})",
                    end, start
                )));
            }
            let pages: Vec<usize> = (start..end).collect();
            out.push(self.extract_pages_to_bytes(&pages)?);
        }
        Ok(out)
    }

    /// Restrict the document to the listed pages, in the order given. The
    /// pages not listed are dropped (in `page_order`); subsequent
    /// `save_to_bytes()` / `save()` will produce a PDF containing only the
    /// selected pages, with garbage-collected resources.
    ///
    /// This is the in-place analogue of `extract_pages_to_bytes`: it mutates
    /// the editor instead of returning bytes, so chained edits (e.g. add
    /// annotations, then save) work as expected. Equivalent to PyMuPDF's
    /// `doc.select(page_list)`.
    ///
    /// Each page may be listed once: a page listed twice is an error, since
    /// one page object cannot stand twice in the page tree (§7.7.3.2). To
    /// repeat a page, copy it with `duplicate_page`, or extract with
    /// `extract_pages_to_bytes`, which writes each repeat as a page of its own.
    pub fn select_pages(&mut self, pages: &[usize]) -> Result<()> {
        if pages.is_empty() {
            return Err(Error::InvalidPdf("pages list must not be empty".to_string()));
        }
        let page_count = self.page_count()?;
        // A page selected twice would be one page object listed twice under
        // `/Kids`; ISO 32000-1:2008 §7.7.3.2 gives each page one `/Parent`.
        // A page wanted twice is a copy (`duplicate_page`).
        let mut selected = vec![false; page_count];
        for &p in pages {
            if p >= page_count {
                return Err(Error::InvalidPdf(format!(
                    "Page index {} out of range (document has {} pages)",
                    p, page_count
                )));
            }
            if std::mem::replace(&mut selected[p], true) {
                return Err(Error::InvalidPdf(format!(
                    "Page index {p} is selected twice; a page appears once in the page tree, \
                     so duplicate it with duplicate_page to repeat it"
                )));
            }
        }
        if !self.merged_pages.is_empty() {
            return Err(Error::InvalidPdf(
                "select_pages does not yet support documents with pages added via merge_from"
                    .to_string(),
            ));
        }

        let visible: Vec<i32> = self
            .page_order
            .iter()
            .filter(|&&i| i >= 0)
            .copied()
            .collect();
        let new_order: Vec<i32> = pages.iter().map(|&i| visible[i]).collect();

        self.page_order = new_order;
        self.mark_modified();
        Ok(())
    }

    /// Overlay a PNG image onto an existing page at the given position.
    ///
    /// `page_index` is 0-based. `x`, `y`, `width`, `height` are in PDF points
    /// (1/72 inch), measured from the bottom-left of the page.
    ///
    /// The PNG bytes are decoded, then appended to the page's content stream as
    /// an XObject.  The page is saved back after the operation.
    pub fn add_image_bytes_to_page(
        &mut self,
        page_index: usize,
        png_bytes: &[u8],
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) -> Result<()> {
        use crate::elements::ImageContent;
        use crate::geometry::Rect;

        let image = ImageContent::from_bytes(Rect::new(x, y, width, height), png_bytes.to_vec())
            .map_err(|e| crate::error::Error::Image(e.to_string()))?;
        self.edit_page(page_index, |page| {
            page.add_image(image);
            Ok(())
        })
    }

    /// Merge pages from another PDF into this document.
    ///
    /// This appends all pages from the source PDF to the end of this document.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("main.pdf")?;
    /// editor.merge_from("appendix.pdf")?;
    /// editor.save("combined.pdf")?;
    /// ```
    #[cfg(not(target_arch = "wasm32"))]
    pub fn merge_from(&mut self, source_path: impl AsRef<Path>) -> Result<usize> {
        let data = std::fs::read(source_path.as_ref())?;
        self.merge_from_bytes(&data)
    }

    /// Merge another PDF (from raw bytes) into this document.
    ///
    /// Works in all environments including WebAssembly.
    ///
    /// # Arguments
    ///
    /// * `data` - Raw bytes of the PDF to merge
    ///
    /// # Returns
    ///
    /// Number of pages merged from the source PDF.
    pub fn merge_from_bytes(&mut self, data: &[u8]) -> Result<usize> {
        let mut source_doc = PdfDocument::from_bytes(data.to_vec())?;
        self.merge_from_document(&mut source_doc)
    }

    /// Merge every page of an open document into this one.
    ///
    /// Use this for an encrypted source: open it, authenticate it with its
    /// password, then merge. A source that is encrypted and not authenticated
    /// is refused — its strings and streams are ciphertext (§7.6.1), and copied
    /// as they are they would be unreadable in this document.
    ///
    /// Returns the number of pages merged.
    pub fn merge_from_document(&mut self, source_doc: &mut PdfDocument) -> Result<usize> {
        ensure_readable_source(source_doc)?;
        let source_page_count = source_doc.page_count()?;

        if source_page_count == 0 {
            return Ok(0);
        }

        // Import each page from the source document
        let skip = Self::source_page_ids(source_doc, source_page_count)?;
        for page_idx in 0..source_page_count {
            let page_data = self.import_page_from_document(source_doc, page_idx, &skip)?;
            self.merged_pages.push(page_data);
        }

        // Annex I.2: the saved version is the most recent of the original's
        // and the inserted file's, so pages that use the newer version's
        // features are not saved under an older header.
        let inserted = source_doc.version();
        if inserted > self.output_version.unwrap_or_else(|| self.version()) {
            self.output_version = Some(inserted);
        }

        self.mark_modified();
        Ok(source_page_count)
    }

    /// The object ids of every page of `source`, which an imported page must
    /// not pull in. Built once per merge: it depends on the source alone, not
    /// on the page being imported.
    fn source_page_ids(source: &PdfDocument, page_count: usize) -> Result<HashSet<u32>> {
        let mut ids: HashSet<u32> = HashSet::with_capacity(page_count);
        for i in 0..page_count {
            ids.insert(source.get_page_ref(i)?.id);
        }
        Ok(ids)
    }

    /// Import a single page and all its dependent objects from a source document.
    ///
    /// Performs a deep copy of the page object graph, remapping all indirect
    /// references to new object IDs allocated in this document.
    ///
    /// `skip` is the object ids of the source's pages
    /// ([`Self::source_page_ids`]). The source's other pages are not
    /// imported: an annotation's /P or a field's widget on another page would
    /// otherwise pull in that page, and through its /Parent the whole source
    /// page tree. A reference to one becomes null (§7.3.10). This page's own
    /// references (an annotation's /P) name the page as merged, whose number
    /// is given now.
    fn import_page_from_document(
        &mut self,
        source: &mut PdfDocument,
        page_index: usize,
        skip: &HashSet<u32>,
    ) -> Result<MergedPageData> {
        let page_ref = source.get_page_ref(page_index)?;
        let page_obj = source.load_object(page_ref)?;

        let page_id = self.allocate_object_id();

        // Strip /Parent (the writer sets it) and /StructParents: the source's
        // structure tree is not merged, so its parent-tree keys mean nothing
        // here (§14.7.4.4).
        let stripped_page = if let Object::Dictionary(mut dict) = page_obj {
            dict.remove("Parent");
            dict.remove("StructParents");
            Object::Dictionary(dict)
        } else {
            page_obj
        };

        // Map from source object ID -> new object ID in this document
        let mut id_map: HashMap<u32, u32> = HashMap::new();
        id_map.insert(page_ref.id, page_id);
        // Collected objects: new_id -> remapped object
        let mut collected: Vec<(u32, Object)> = Vec::new();

        // Deep-copy the page object, recursively importing all referenced objects
        let final_page = self.deep_import_object(
            source,
            &stripped_page,
            &mut id_map,
            &mut collected,
            &mut HashSet::new(),
            skip,
        )?;

        let form_fields = Self::merged_page_fields(&final_page, &mut collected);
        let layers = Self::merged_page_layers(source, &id_map);

        Ok(MergedPageData {
            page_object: final_page,
            objects: collected,
            page_id: Some(page_id),
            form_fields,
            layers,
        })
    }

    /// The source's optional content groups (§8.11.4) that an import brought
    /// along (`id_map`, source object number to new), each with whether the
    /// source's default configuration `/D` turns it off: listed in `/OFF`, or
    /// not in `/ON` under `/BaseState /OFF`.
    fn merged_page_layers(
        source: &PdfDocument,
        id_map: &HashMap<u32, u32>,
    ) -> Vec<(ObjectRef, bool)> {
        let resolve = |o: &Object| source.resolve_object(o).ok();
        let Some(oc) = source.catalog().ok().and_then(|c| {
            c.as_dict()
                .and_then(|d| d.get("OCProperties"))
                .and_then(resolve)
        }) else {
            return Vec::new();
        };
        let Some(oc) = oc.as_dict() else {
            return Vec::new();
        };
        let refs = |o: Option<&Object>| -> Vec<ObjectRef> {
            o.and_then(resolve)
                .and_then(|a| a.as_array().cloned())
                .map(|a| a.iter().filter_map(Object::as_reference).collect())
                .unwrap_or_default()
        };
        let d = oc
            .get("D")
            .and_then(resolve)
            .and_then(|d| d.as_dict().cloned())
            .unwrap_or_default();
        let base_off = d.get("BaseState").and_then(Object::as_name) == Some("OFF");
        let (on, off) = (refs(d.get("ON")), refs(d.get("OFF")));
        refs(oc.get("OCGs"))
            .into_iter()
            .filter_map(|g| {
                let new = id_map.get(&g.id)?;
                let is_off = if base_off {
                    !on.contains(&g)
                } else {
                    off.contains(&g)
                };
                Some((ObjectRef::new(*new, 0), is_off))
            })
            .collect()
    }

    /// The root fields of an imported page's widgets (§12.7.3.1), climbing
    /// each widget's `/Parent` through the imported objects. A field's kid
    /// widgets whose page was not imported (their `/P` now null) are taken
    /// out of its `/Kids`, so the merged field has only this page's widgets.
    fn merged_page_fields(page: &Object, collected: &mut [(u32, Object)]) -> Vec<ObjectRef> {
        let index: HashMap<u32, usize> = collected
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i))
            .collect();
        let dict_of = |collected: &[(u32, Object)], r: ObjectRef| {
            index
                .get(&r.id)
                .and_then(|&i| collected[i].1.as_dict().cloned())
        };
        let is_widget = |d: &HashMap<String, Object>| {
            d.get("Subtype").and_then(Object::as_name) == Some("Widget")
        };

        // Kid widgets left behind on pages that were not imported.
        for i in 0..collected.len() {
            let Some(Object::Array(kids)) = collected[i].1.as_dict().and_then(|d| d.get("Kids"))
            else {
                continue;
            };
            let kept: Vec<Object> = kids
                .iter()
                .filter(|k| {
                    !k.as_reference()
                        .and_then(|r| dict_of(collected, r))
                        .is_some_and(|d| is_widget(&d) && matches!(d.get("P"), Some(Object::Null)))
                })
                .cloned()
                .collect();
            if kept.len() != kids.len() {
                if let Object::Dictionary(d) = &mut collected[i].1 {
                    d.insert("Kids".to_string(), Object::Array(kept));
                }
            }
        }

        let annots: Vec<ObjectRef> = page
            .as_dict()
            .and_then(|d| d.get("Annots"))
            .and_then(Object::as_array)
            .map(|a| a.iter().filter_map(Object::as_reference).collect())
            .unwrap_or_default();
        let mut roots: Vec<ObjectRef> = Vec::new();
        for annot in annots {
            let Some(d) = dict_of(collected, annot) else {
                continue;
            };
            if !is_widget(&d) {
                continue;
            }
            let mut current = annot;
            for _ in 0..64 {
                match dict_of(collected, current)
                    .and_then(|d| d.get("Parent").and_then(Object::as_reference))
                {
                    Some(parent) if index.contains_key(&parent.id) => current = parent,
                    _ => break,
                }
            }
            if !roots.contains(&current) {
                roots.push(current);
            }
        }
        roots
    }

    /// Recursively import a PDF object, remapping all indirect references.
    ///
    /// When an `Object::Reference` is encountered, the referenced object is
    /// loaded from the source document, assigned a new ID, and recursively
    /// imported. The reference is rewritten to point to the new ID.
    fn deep_import_object(
        &mut self,
        source: &mut PdfDocument,
        obj: &Object,
        id_map: &mut HashMap<u32, u32>,
        collected: &mut Vec<(u32, Object)>,
        visiting: &mut HashSet<u32>,
        skip: &HashSet<u32>,
    ) -> Result<Object> {
        match obj {
            Object::Reference(obj_ref) => {
                // Check if we already remapped this reference
                if let Some(&new_id) = id_map.get(&obj_ref.id) {
                    return Ok(Object::Reference(ObjectRef::new(new_id, 0)));
                }
                // A page that is not imported, or a node of the source page
                // tree, is not brought along (§7.3.10: a reference to an
                // object that is not there is null).
                if skip.contains(&obj_ref.id) {
                    return Ok(Object::Null);
                }
                if let Ok(Object::Dictionary(d)) = source.load_object(*obj_ref) {
                    if d.get("Type").and_then(Object::as_name) == Some("Pages") {
                        return Ok(Object::Null);
                    }
                }

                // Cycle detection
                if !visiting.insert(obj_ref.id) {
                    // Already visiting this object (cycle) - allocate an ID
                    // and return a reference; the object will be filled later
                    let new_id = self.allocate_object_id();
                    id_map.insert(obj_ref.id, new_id);
                    return Ok(Object::Reference(ObjectRef::new(new_id, 0)));
                }

                // Allocate a new ID for this object
                let new_id = self.allocate_object_id();
                id_map.insert(obj_ref.id, new_id);

                // Load and recursively import the referenced object. An
                // encrypted source's stream data is ciphertext keyed to its
                // own object number; it is decrypted here, since the object
                // lands under a new number in a document with its own
                // encryption, or none.
                let loaded = source.load_object(*obj_ref)?;
                let loaded = source.decrypt_stream_for_copy(loaded, *obj_ref)?;
                let remapped =
                    self.deep_import_object(source, &loaded, id_map, collected, visiting, skip)?;

                visiting.remove(&obj_ref.id);

                // Store the imported object
                collected.push((new_id, remapped));

                Ok(Object::Reference(ObjectRef::new(new_id, 0)))
            },
            Object::Dictionary(dict) => {
                let mut new_dict = HashMap::with_capacity(dict.len());
                for (key, value) in entries_by_key(dict) {
                    // Keys into the source's structure parent tree, which is
                    // not merged (§14.7.4.4).
                    if key == "StructParent" || key == "StructParents" {
                        continue;
                    }
                    let new_value =
                        self.deep_import_object(source, value, id_map, collected, visiting, skip)?;
                    new_dict.insert(key.clone(), new_value);
                }
                Ok(Object::Dictionary(new_dict))
            },
            Object::Array(arr) => {
                let mut new_arr = Vec::with_capacity(arr.len());
                for item in arr {
                    let new_item =
                        self.deep_import_object(source, item, id_map, collected, visiting, skip)?;
                    new_arr.push(new_item);
                }
                Ok(Object::Array(new_arr))
            },
            Object::Stream { dict, data } => {
                let mut new_dict = HashMap::with_capacity(dict.len());
                for (key, value) in entries_by_key(dict) {
                    if key == "StructParent" || key == "StructParents" {
                        continue;
                    }
                    let new_value =
                        self.deep_import_object(source, value, id_map, collected, visiting, skip)?;
                    new_dict.insert(key.clone(), new_value);
                }
                Ok(Object::Stream {
                    dict: new_dict,
                    data: data.clone(),
                })
            },
            // Primitive types need no remapping
            _ => Ok(obj.clone()),
        }
    }

    /// Merge specific pages from another PDF into this document.
    ///
    /// # Arguments
    ///
    /// * `source_path` - Path to the PDF to merge from
    /// * `pages` - Indices of pages to merge (0-based)
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("main.pdf")?;
    /// editor.merge_pages_from("source.pdf", &[0, 2, 4])?;  // Merge pages 1, 3, 5
    /// editor.save("combined.pdf")?;
    /// ```
    #[cfg(not(target_arch = "wasm32"))]
    pub fn merge_pages_from(
        &mut self,
        source_path: impl AsRef<Path>,
        pages: &[usize],
    ) -> Result<usize> {
        let mut source_doc = PdfDocument::open(source_path.as_ref())?;
        self.merge_pages_from_document(&mut source_doc, pages)
    }

    /// Merge specific pages of an open document into this one.
    ///
    /// The counterpart of [`merge_pages_from`](Self::merge_pages_from) for a
    /// source already open — an encrypted one authenticated with its
    /// password. An encrypted source that is not authenticated is refused, as
    /// in [`merge_from_document`](Self::merge_from_document).
    ///
    /// Returns the number of pages merged.
    pub fn merge_pages_from_document(
        &mut self,
        source_doc: &mut PdfDocument,
        pages: &[usize],
    ) -> Result<usize> {
        ensure_readable_source(source_doc)?;
        let source_page_count = source_doc.page_count()?;

        // Validate page indices
        for &page in pages {
            if page >= source_page_count {
                return Err(Error::InvalidPdf(format!(
                    "Page index {} out of range (source has {} pages)",
                    page, source_page_count
                )));
            }
        }

        if pages.is_empty() {
            return Ok(0);
        }

        let skip = Self::source_page_ids(source_doc, source_page_count)?;
        for &page_idx in pages {
            let page_data = self.import_page_from_document(source_doc, page_idx, &skip)?;
            self.merged_pages.push(page_data);
        }

        self.mark_modified();
        Ok(pages.len())
    }

    // === Internal save helpers ===

    /// Read the original PDF file bytes.
    /// The bytes the source document was parsed from.
    ///
    /// An incremental update is appended to these and nothing else: its
    /// cross-reference offsets and `/Prev` (ISO 32000-1:2008 §7.5.6) were
    /// computed against them. Re-reading `source_path` failed for an editor
    /// opened from bytes, which has no file, and for one whose file changed on
    /// disk it appended the update to a different document.
    ///
    /// Bytes in memory are shared, not copied; a source read from a file is
    /// read whole, and refused when the file is no longer the one opened.
    fn read_source_bytes(&self) -> Result<std::sync::Arc<Vec<u8>>> {
        self.source.check_source_unchanged()?;
        let bytes = self.source.source_bytes()?;
        if bytes.is_empty() {
            return Err(Error::InvalidOperation(format!(
                "the source document's bytes are not held, so an incremental update \
                 has nothing to follow; save with a full rewrite{}",
                self.full_rewrite_hint()
            )));
        }
        Ok(bytes)
    }

    /// The pending edits `write_incremental` does not write.
    ///
    /// ISO 32000-1:2008 §7.5.6 lets an update carry any change; this path
    /// implements modified objects and `/Info` (and existing form fields'
    /// values, which it flushes into modified objects). The rest lives in
    /// state only the full rewrite reads.
    fn edits_an_incremental_update_cannot_write(&self) -> Vec<&'static str> {
        let mut dropped = Vec::new();
        let identity = self.page_order.len() == self.original_page_count
            && self
                .page_order
                .iter()
                .enumerate()
                .all(|(i, &p)| p == i as i32);
        if !identity {
            dropped.push("removed or reordered pages");
        }
        if !self.merged_pages.is_empty() {
            dropped.push("merged or duplicated pages");
        }
        if !self.modified_content.is_empty()
            || !self.patched_content.is_empty()
            || !self.overlay_additions.is_empty()
        {
            dropped.push("page content changes");
        }
        if !self.modified_annotations.is_empty() {
            dropped.push("annotation changes");
        }
        if self.outline_change.is_some() {
            dropped.push("outline changes");
        }
        if !self.modified_page_props.is_empty() {
            dropped.push("page rotation or box changes");
        }
        if !self.erase_regions.is_empty() {
            dropped.push("whiteout regions");
        }
        if !self.flatten_annotations_pages.is_empty() || !self.flatten_forms_pages.is_empty() {
            dropped.push("flattening");
        }
        if !self.apply_redactions_pages.is_empty()
            || !self.redaction_regions.is_empty()
            || !self.redacted_content.is_empty()
            || !self.redacted_orphan_ids.is_empty()
        {
            dropped.push("redactions");
        }
        if !self.image_modifications.is_empty() {
            dropped.push("image changes");
        }
        if self.remove_acroform {
            dropped.push("removing the form");
        }
        if !self.embedded_files.is_empty()
            || !self.page_associated_files.is_empty()
            || !self.object_associated_files.is_empty()
        {
            dropped.push("embedded files");
        }
        if self.modified_form_fields.values().any(|w| w.is_new()) {
            dropped.push("new form fields");
        }
        dropped
    }

    /// Build the Info dictionary object for the trailer.
    fn build_info_object(&self) -> Option<Object> {
        self.modified_info.as_ref().map(|info| info.to_object())
    }

    /// Write an incremental update to the PDF. The file is written once the
    /// whole update has been built, so a failure leaves it as it was.
    #[cfg(not(target_arch = "wasm32"))]
    fn write_incremental(&mut self, path: impl AsRef<Path>, object_streams: bool) -> Result<()> {
        let bytes = self.write_incremental_to_bytes(object_streams)?;
        // Through a temporary renamed into place, as a full rewrite is: a
        // failure part-way leaves the file as it was, and the file the source
        // reads keeps its bytes.
        self.write_output_file(path.as_ref(), &bytes)
    }

    /// The source's bytes followed by an incremental update (§7.5.6) holding
    /// this session's changes: the original bytes, and with them every
    /// signature's `/ByteRange`, are kept as they are.
    ///
    /// Like the full rewrite, a save does not mutate the editor: the state
    /// the update derives — appearance streams, the flushed fields, the
    /// synced metadata, the ids it allocates — is snapshotted and restored,
    /// so a second save of the same edits writes the same bytes, and a save
    /// that fails leaves nothing half-staged.
    ///
    /// With `object_streams` the update packs its objects into an object
    /// stream indexed by a cross-reference stream (§7.5.7, §7.5.8).
    fn write_incremental_to_bytes(&mut self, object_streams: bool) -> Result<Vec<u8>> {
        self.flatten_warnings.clear();
        let saved_next_object_id = self.next_object_id;
        let saved_modified_objects = self.modified_objects.clone();
        let saved_acroform_modified = self.acroform_modified;
        let result = (|| -> Result<Vec<u8>> {
            // The catalog's /Version is a change of the document, judged
            // with the caller's by the certification check.
            if object_streams {
                self.stage_version_for_object_streams()?;
            }
            self.check_certification()?;
            self.stamp_info_mod_date();
            self.write_incremental_to_bytes_inner(object_streams)
        })();
        self.next_object_id = saved_next_object_id;
        self.modified_objects = saved_modified_objects;
        self.acroform_modified = saved_acroform_modified;
        result
    }

    /// The body of [`Self::write_incremental_to_bytes`]; see there for why
    /// the derived state is snapshotted around this call.
    fn write_incremental_to_bytes_inner(&mut self, object_streams: bool) -> Result<Vec<u8>> {
        self.stage_xmp_sync()?;
        // An encrypted source is updated in its own encryption. The
        // added trailer repeats `/Encrypt` and `/ID` (§7.5.6, carried below
        // with the other entries), so a reader decrypts every appended object
        // with the document's file key and that object's number (§7.6.2
        // Algorithm 1); written in the clear, they read as noise.
        // `None` when they are written plain: an unencrypted document, or one
        // whose streams and strings use the `/Identity` crypt filter. An
        // encrypted source that was never authenticated has no key and fails
        // here rather than append plaintext.
        let encryption = self.source.appended_object_encryption()?;
        // The `/Encrypt` dictionary is never encrypted itself (§7.6.1).
        let encrypt_dict_id = self
            .source
            .trailer()
            .as_dict()
            .and_then(|t| t.get("Encrypt"))
            .and_then(|e| e.as_reference())
            .map(|r| r.id);

        // Everything below writes modified objects and /Info and nothing
        // else; any other pending edit would be dropped while the save
        // reported success — for a destructive redaction, with the content
        // still in the output. Refuse and name it.
        let dropped = self.edits_an_incremental_update_cannot_write();
        if !dropped.is_empty() {
            return Err(Error::InvalidOperation(format!(
                "an incremental save cannot write {}; save with a full rewrite{}",
                dropped.join(", "),
                self.full_rewrite_hint()
            )));
        }

        // The update's trailer must name the catalog (Table 15); without one
        // in the source's trailer there is nothing to carry, so refuse before
        // writing anything.
        let root_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|t| t.get("Root"))
            .cloned()
            .ok_or_else(|| {
                Error::InvalidPdf(format!(
                    "the source trailer has no /Root for an incremental update to carry; \
                     save with a full rewrite{}",
                    self.full_rewrite_hint()
                ))
            })?;

        // Read original file
        let original_bytes = self.read_source_bytes()?;
        let original_len = original_bytes.len();

        let mut output = std::io::Cursor::new(Vec::with_capacity(original_len + 4096));
        let writer = &mut output;

        // Write original content. The update starts on a line of its own:
        // the source's last line holds only `%%EOF` (§7.5.5), and a source
        // ending without an end-of-line marker would otherwise run it into
        // the first appended object.
        writer.write_all(&original_bytes)?;
        if !original_bytes.ends_with(b"\n") && !original_bytes.ends_with(b"\r") {
            writer.write_all(b"\n")?;
        }

        // Start incremental update section
        let update_start = writer.stream_position()?;

        // Sync form field changes into modified_objects before writing
        if self.acroform_modified {
            self.flush_form_fields_to_modified_objects()?;
        }

        // Track new xref entries
        let mut xref_entries: Vec<(u32, u64, u16)> = Vec::new();
        let serializer = ObjectSerializer::compact();

        // Write modified objects, in id order: `modified_objects` is a
        // HashMap, and iterating it appended the update's objects in a
        // different order on every save of the same edit — valid updates,
        // not the same bytes.
        let serialize = |id: u32, obj: &Object| -> Result<Vec<u8>> {
            let plain = Some(id) == encrypt_dict_id || {
                // `/EncryptMetadata false` leaves the XMP stream readable.
                let metadata = matches!(obj, Object::Stream { dict, .. }
                    if dict.get("Type").and_then(|t| t.as_name()) == Some("Metadata"));
                metadata && encryption.as_ref().is_some_and(|h| !h.encrypt_metadata())
            };
            // §7.5.6: an updated object keeps its number and generation —
            // and its generation is part of its encryption key (§7.6.2).
            let gen = self.source.object_generation(id);
            match encryption.as_ref() {
                Some(handler) if !plain => {
                    serializer.serialize_indirect_encrypted(id, gen, obj, handler)
                },
                _ => Ok(serializer.try_serialize_indirect(id, gen, obj)?),
            }
        };
        if object_streams {
            return self.write_packed_update(
                output.into_inner(),
                &original_bytes,
                &root_ref,
                encrypt_dict_id,
                &|id, _generation, obj| serialize(id, obj),
            );
        }
        let mut modified: Vec<(&u32, &Object)> = self.modified_objects.iter().collect();
        modified.sort_unstable_by_key(|(id, _)| **id);
        for (&obj_id, obj) in modified {
            let offset = writer.stream_position()?;
            writer.write_all(&serialize(obj_id, obj)?)?;
            xref_entries.push((obj_id, offset, self.source.object_generation(obj_id)));
        }

        // Write new Info object if metadata was modified
        let mut info_written: Option<u32> = None;
        if let Some(info_obj) = self.build_info_object() {
            let info_id = self.next_object_id;
            let offset = writer.stream_position()?;
            writer.write_all(&serialize(info_id, &info_obj)?)?;
            xref_entries.push((info_id, offset, 0));
            info_written = Some(info_id);
        }

        // §7.5.6: the update's `/Prev` is the offset of the previous
        // cross-reference section. A source whose table was rebuilt by
        // scanning has none to point at, so this section lists every object
        // itself — the source's at the offsets the scan found, which the
        // unchanged original bytes keep — and has no `/Prev`.
        let prev = self.readable_prev_xref(&original_bytes);
        if prev.is_none() {
            let table = self.source.xref_table();
            for id in table.all_object_numbers() {
                let Some(entry) = table.get(id) else { continue };
                if !entry.in_use || xref_entries.iter().any(|(obj, _, _)| *obj == id) {
                    continue;
                }
                if entry.entry_type != crate::xref::XRefEntryType::Uncompressed {
                    return Err(Error::InvalidPdf(format!(
                        "object {id} of this document lies in an object stream and its \
                         cross-reference table had to be rebuilt, so an incremental update \
                         cannot list it; save a full rewrite instead{}",
                        self.full_rewrite_hint()
                    )));
                }
                xref_entries.push((id, entry.offset, entry.generation));
            }
        }

        // Write new xref section
        let xref_offset = writer.stream_position()?;
        write!(writer, "xref\n")?;

        // Sort entries by object ID
        xref_entries.sort_by_key(|(id, _, _)| *id);
        if prev.is_none() {
            // A table with no predecessor begins the free list (§7.5.4).
            write!(writer, "0 1\n0000000000 65535 f \n")?;
        }

        // Write xref subsections
        // For simplicity, write each entry as its own subsection
        for (obj_id, offset, gen) in &xref_entries {
            write!(writer, "{} 1\n", obj_id)?;
            write!(writer, "{:010} {:05} n \n", offset, gen)?;
        }

        // Write trailer
        write!(writer, "trailer\n")?;
        write!(writer, "<<\n")?;
        // Table 15: one past the highest object number — the next free
        // number, or one past the Info object this update just wrote there.
        let size = info_written.map_or(self.next_object_id, |id| id + 1);
        write!(writer, "  /Size {}\n", size.max(self.next_object_id))?;
        if let Some(prev) = prev {
            write!(writer, "  /Prev {prev}\n")?;
        }

        // Table 15: /Root is required in every trailer, carried from the
        // source's (§7.5.6); `root_ref` was taken before anything was written.
        write!(writer, "  /Root ")?;
        writer.write_all(&serializer.try_serialize(&root_ref)?)?;
        write!(writer, "\n")?;

        // /Info: the one this update wrote, or else the previous trailer's,
        // carried like the other entries (§7.5.6). A reader that reads only
        // the last trailer otherwise loses the document information.
        if self.modified_info.is_some() {
            write!(writer, "  /Info {} 0 R\n", self.next_object_id)?;
        } else if let Some(info) = self.source.trailer().as_dict().and_then(|t| t.get("Info")) {
            write!(writer, "  /Info ")?;
            writer.write_all(&serializer.try_serialize(info)?)?;
            write!(writer, "\n")?;
        }

        // ISO 32000-1:2008 §7.5.6 (`docs/spec/pdf.md:3639`): "The added trailer
        // shall contain all the entries except the Prev entry (if present) from
        // the previous trailer, whether modified or not."
        //
        // Only /Size, /Prev, /Root and /Info were being written, so every other
        // entry the original trailer carried was dropped — /ID most notably,
        // whose absence "might prevent the file from functioning in some
        // workflows that depend on files being uniquely identified" (Table 15
        // NOTE 2). Carry the rest across verbatim.
        //
        // The four handled above are skipped: /Size and /Prev are recomputed
        // for this update by definition, /Root is written from the source
        // trailer just above, and /Info is either rewritten or carried there. /Encrypt and /ID are carried like the rest:
        // they are what tells a reader to decrypt the objects appended above
        // with the document's key, which is the key they were encrypted with.
        if let Some(trailer) = self.source.trailer().as_dict() {
            let mut carried: Vec<&String> = trailer
                .keys()
                .filter(|k| incremental_trailer_carries(k))
                .collect();
            // Deterministic output: a HashMap's order is not stable, and two
            // saves of one document must produce the same bytes.
            carried.sort();
            for key in carried {
                if let Some(value) = trailer.get(key) {
                    write!(writer, "  /{key} ")?;
                    writer.write_all(&serializer.try_serialize(value)?)?;
                    write!(writer, "\n")?;
                }
            }
        }

        // §14.4: an update keeps the permanent identifier — for an encrypted
        // document it is part of the key — and changes the second, which
        // "shall be a changing identifier"; carrying the old one claimed the
        // file unchanged. The new half is a digest of what this update wrote.
        let mut layout = Vec::new();
        for (id, offset, gen) in &xref_entries {
            layout.extend_from_slice(&id.to_be_bytes());
            layout.extend_from_slice(&offset.to_be_bytes());
            layout.extend_from_slice(&gen.to_be_bytes());
        }
        let changing = crate::writer::file_identifier(&[&layout]).to_vec();
        let permanent = self
            .source
            .file_identifier()
            .map(|(permanent, _)| permanent)
            .unwrap_or_else(|| changing.clone());
        write!(writer, "  /ID ")?;
        writer.write_all(&serializer.try_serialize(&Object::Array(vec![
            Object::String(permanent),
            Object::String(changing),
        ]))?)?;
        write!(writer, "\n")?;

        write!(writer, ">>\n")?;
        write!(writer, "startxref\n")?;
        write!(writer, "{}\n", xref_offset)?;
        write!(writer, "%%EOF\n")?;

        Ok(output.into_inner())
    }

    /// The update of [`Self::write_incremental_to_bytes_inner`] with its
    /// objects packed (§7.5.7): the changed objects and the information
    /// dictionary appended to `out` (the source's bytes), those that may be
    /// in one packed into an object stream, then a cross-reference stream
    /// (§7.5.8) that lists them and carries the trailer — `/Prev`, `/Root`,
    /// `/Info`, every other entry of the previous trailer (§7.5.6) and a new
    /// changing half of `/ID` (§14.4). The object stream and the
    /// cross-reference stream are always deflated: packing exists to make
    /// the update smaller. An encrypted document's object stream is
    /// encrypted with the document's key like any stream it appends, the
    /// objects inside it not separately (§7.6.2).
    fn write_packed_update(
        &self,
        mut out: Vec<u8>,
        original_bytes: &[u8],
        root_ref: &Object,
        encrypt_dict_id: Option<u32>,
        write_indirect: &dyn Fn(u32, u16, &Object) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        use crate::writer::object_streams::{
            write_cross_reference_stream, write_objects_packed, XrefEntry,
        };
        let mut update: Vec<(u32, u16, Object)> = self
            .modified_objects
            .iter()
            .map(|(&id, obj)| (id, self.source.object_generation(id), obj.clone()))
            .collect();
        update.sort_unstable_by_key(|(id, _, _)| *id);
        let info_written = self.build_info_object().map(|info| {
            update.push((self.next_object_id, 0, info));
            self.next_object_id
        });
        let mut next = info_written.map_or(self.next_object_id, |id| id + 1);
        let mut entries = write_objects_packed(
            &mut out,
            &update,
            &|id| Some(id) == encrypt_dict_id,
            &mut next,
            true,
            write_indirect,
        )?;

        // As in the table form: a source whose table was rebuilt by scanning
        // has no section to point back to, so this one lists every object.
        let prev = self.readable_prev_xref(original_bytes);
        if prev.is_none() {
            let table = self.source.xref_table();
            for id in table.all_object_numbers() {
                let Some(entry) = table.get(id) else { continue };
                if !entry.in_use || entries.contains_key(&id) {
                    continue;
                }
                if entry.entry_type != crate::xref::XRefEntryType::Uncompressed {
                    return Err(Error::InvalidPdf(format!(
                        "object {id} of this document lies in an object stream and its \
                         cross-reference table had to be rebuilt, so an incremental update \
                         cannot list it; save a full rewrite instead{}",
                        self.full_rewrite_hint()
                    )));
                }
                entries.insert(
                    id,
                    XrefEntry::Offset {
                        offset: entry.offset,
                        generation: entry.generation,
                    },
                );
            }
            // A section with no predecessor begins the free list (§7.5.4).
            entries.entry(0).or_insert(XrefEntry::Free {
                next: 0,
                generation: 65535,
            });
        }

        let mut trailer: Vec<(&str, Object)> = vec![("Root", root_ref.clone())];
        if let Some(prev) = prev {
            trailer.push(("Prev", Object::Integer(prev as i64)));
        }
        if let Some(id) = info_written {
            trailer.push(("Info", Object::Reference(ObjectRef::new(id, 0))));
        } else if let Some(info) = self.source.trailer().as_dict().and_then(|t| t.get("Info")) {
            trailer.push(("Info", info.clone()));
        }
        if let Some(previous) = self.source.trailer().as_dict() {
            let mut carried: Vec<&String> = previous
                .keys()
                .filter(|k| incremental_trailer_carries(k))
                .collect();
            carried.sort();
            for key in carried {
                trailer.push((key.as_str(), previous[key].clone()));
            }
        }
        let mut layout = Vec::new();
        for (id, entry) in &entries {
            layout.extend_from_slice(&id.to_be_bytes());
            layout.extend_from_slice(format!("{entry:?}").as_bytes());
        }
        let changing = crate::writer::file_identifier(&[&layout]).to_vec();
        let permanent = self
            .source
            .file_identifier()
            .map(|(permanent, _)| permanent)
            .unwrap_or_else(|| changing.clone());
        trailer
            .push(("ID", Object::Array(vec![Object::String(permanent), Object::String(changing)])));
        let xref_id = next;
        write_cross_reference_stream(&mut out, &mut entries, xref_id, xref_id + 1, trailer, true)?;
        Ok(out)
    }

    /// Before an update packed into object streams, which need PDF 1.5: on
    /// an older document, declare 1.5 in the catalog's `/Version`, the entry
    /// §7.7.2 gives an incremental update for raising the version.
    fn stage_version_for_object_streams(&mut self) -> Result<()> {
        let catalog_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|t| t.get("Root"))
            .and_then(|r| r.as_reference())
            .ok_or_else(|| Error::InvalidPdf("Missing catalog reference".to_string()))?;
        let mut catalog = match self.modified_objects.get(&catalog_ref.id) {
            Some(c) => c.clone(),
            None => self.source.load_object(catalog_ref)?,
        };
        let declared = catalog
            .as_dict()
            .and_then(|d| d.get("Version"))
            .and_then(|v| v.as_name())
            .and_then(|v| {
                let (major, minor) = v.split_once('.')?;
                Some((major.parse::<u8>().ok()?, minor.parse::<u8>().ok()?))
            });
        let effective = declared.map_or(self.version(), |d| d.max(self.version()));
        if effective >= (1, 5) {
            return Ok(());
        }
        // A certified document's catalog is not among the changes its
        // certification permits (§12.8.2.2, Table 254).
        if !self.certification_override && self.source.certification().doc_mdp.is_some() {
            return Err(Error::InvalidOperation(format!(
                "object streams need PDF 1.5, which an incremental update of this PDF {}.{} \
                 document declares in its catalog; the document is certified, and the \
                 certification does not permit that change. Save without object_streams",
                effective.0, effective.1
            )));
        }
        let Object::Dictionary(dict) = &mut catalog else {
            return Err(Error::InvalidPdf("the catalog is not a dictionary".to_string()));
        };
        dict.insert("Version".to_string(), Object::Name("1.5".to_string()));
        self.modified_objects.insert(catalog_ref.id, catalog);
        Ok(())
    }

    /// Sync modified form fields into `modified_objects` for incremental save.
    ///
    /// Build the `/AP /N` form XObject for a text widget showing `value`.
    ///
    /// The appearance is a Form XObject whose `/BBox` is the widget's `/Rect`
    /// translated to the origin, per §12.5.5: "the appearance's bounding box
    /// … shall be mapped to the annotation's rectangle". It follows the
    /// variable-text rules of §12.7.3.3 and §12.7.4.3 (see
    /// `FormAppearanceGenerator::variable_text_appearance`) with the field's
    /// `/DA`, `/Q`, `/Ff` and `/MaxLen` — the widget's own where it gives
    /// them, else the field's, which `field` carries already inherited. An
    /// empty value still gets an appearance, so the previous text is not
    /// left showing.
    ///
    /// The value is written in the codes of the `/DA` font found in `/DR`
    /// (§12.7.3.3: the appearance uses the default appearance string's font
    /// and size), one byte each for a simple font, two for a `Type0` font
    /// with an Identity CMap (§9.7.6.2); a `/DA` size of 0 is fitted to the
    /// box (§12.7.3.3: "a zero value for size means that the font shall be
    /// auto-sized"); and a widget's `/MK /R` rotation (Table 189) turns the
    /// appearance with a `/Matrix`.
    ///
    /// Returns `Ok(None)` when there is nowhere to draw: no rectangle, or a
    /// degenerate one. A value with a character the `/DA` font has no code
    /// for is an error naming it: written as a substitute (`?`) it would show
    /// other text, so the caller draws no appearance and reports it.
    fn build_text_field_appearance(
        &self,
        widget: &std::collections::HashMap<String, Object>,
        value: &Object,
        field: Option<&crate::extractors::forms::FormField>,
    ) -> Result<Option<Object>> {
        let text = match value {
            Object::String(bytes) => crate::text_string::decode_text_string(bytes),
            _ => String::new(),
        };

        let Some(rect) = widget.get("Rect").and_then(|o| o.as_array()) else {
            return Ok(None);
        };
        if rect.len() < 4 {
            return Ok(None);
        }
        let num = |o: &Object| -> Option<f32> {
            match o {
                Object::Integer(i) => Some(*i as f32),
                Object::Real(r) => Some(*r as f32),
                _ => None,
            }
        };
        let (Some(x0), Some(y0), Some(x1), Some(y1)) =
            (num(&rect[0]), num(&rect[1]), num(&rect[2]), num(&rect[3]))
        else {
            return Ok(None);
        };
        // §7.9.5: either diagonal may be given.
        let (w, h) = ((x1 - x0).abs(), (y1 - y0).abs());
        if w <= 0.0 || h <= 0.0 {
            return Ok(None);
        }

        // Table 189: /MK /R turns the appearance counter-clockwise by a
        // multiple of 90 degrees. The text is laid out in the turned box —
        // along the widget's height for 90 and 270 — and /Matrix turns it
        // back onto the rectangle (§12.5.5).
        let rotation = widget
            .get("MK")
            .map(|mk| self.resolve_obj(mk))
            .and_then(|mk| mk.as_dict().and_then(|d| d.get("R")).cloned())
            .and_then(|r| r.as_integer())
            .map(|r| r.rem_euclid(360))
            .filter(|r| r % 90 == 0)
            .unwrap_or(0);
        let (lw, lh) = if rotation == 90 || rotation == 270 {
            (h, w)
        } else {
            (w, h)
        };
        let matrix: Option<[f32; 6]> = match rotation {
            90 => Some([0.0, 1.0, -1.0, 0.0, lh, 0.0]),
            180 => Some([-1.0, 0.0, 0.0, -1.0, lw, lh]),
            270 => Some([0.0, -1.0, 1.0, 0.0, 0.0, lw]),
            _ => None,
        };

        // §12.7.3.3: /DA is inheritable — the widget's own, the field's (with
        // the AcroForm default already applied), else the AcroForm's.
        let da = widget
            .get("DA")
            .and_then(|o| match o {
                Object::String(b) => Some(String::from_utf8_lossy(b).to_string()),
                _ => None,
            })
            .or_else(|| field.and_then(|f| f.default_appearance.clone()))
            .or_else(|| {
                let cat = self.source.catalog().ok()?;
                let af = self.resolve_obj(cat.as_dict()?.get("AcroForm")?);
                match af.as_dict()?.get("DA") {
                    Some(Object::String(b)) => Some(String::from_utf8_lossy(b).to_string()),
                    _ => None,
                }
            })
            .unwrap_or_default();
        let (font_name, da_size, _) = Self::parse_da(&da);
        let color_op = Self::da_colour_operator(&da);

        // Table 222 (/Q) and Tables 226 and 228 (/Ff, /MaxLen).
        let quadding = widget
            .get("Q")
            .and_then(|q| q.as_integer())
            .map(|q| q as u32)
            .or_else(|| field.and_then(|f| f.alignment))
            .unwrap_or(0)
            .min(2) as u8;
        let flags = field.and_then(|f| f.flags).unwrap_or(0);
        let multiline = flags & (1 << 12) != 0;
        let password = flags & (1 << 13) != 0;
        let file_select = flags & (1 << 20) != 0;
        let comb = (flags & (1 << 24) != 0 && !multiline && !password && !file_select)
            .then(|| field.and_then(|f| f.max_length))
            .flatten();
        let layout = crate::writer::form_fields::VariableText {
            quadding,
            comb,
            multiline,
            password,
            color_op: &color_op,
        };

        // The characters the field shows, in the /DA font's codes, and their
        // widths from the same font.
        let shown: String = if password {
            "*".repeat(text.chars().count())
        } else {
            text.clone()
        };
        let font = self.default_resource_font(&font_name);
        let codes = da_font_codes(font.as_ref(), &shown).map_err(|reason| {
            Error::InvalidOperation(format!(
                "form field {:?}: the value cannot be drawn in its /DA font {font_name}: \
                 {reason}",
                field.map(|f| f.full_name.as_str()).unwrap_or_default()
            ))
        })?;
        let advance = |c: char| -> f32 {
            match (&font, codes.code(c)) {
                (Some(font), Some(code)) => font.get_glyph_width(code),
                (None, Some(code)) => stand_in_font_width(code),
                _ => 500.0,
            }
        };
        let show = |s: &str| codes.operand(s);

        // §12.7.3.3: size 0 is auto: the font size that fits the box — the
        // single line's width, a comb cell's, or the height alone for
        // multiline text.
        const PADDING: f32 = 2.0;
        let font_size = if da_size > 0.0 {
            da_size
        } else {
            let by_height = (lh * 0.66).max(1.0);
            let em = |s: &str| s.chars().map(advance).sum::<f32>() / 1000.0;
            let by_width = if multiline {
                None
            } else if let Some(cells) = comb.filter(|&c| c > 0) {
                let widest = shown.chars().map(advance).fold(0.0f32, f32::max) / 1000.0;
                (widest > 0.0).then(|| (lw / cells as f32 - PADDING) / widest)
            } else {
                let line = em(&shown);
                (line > 0.0).then(|| (lw - 2.0 * PADDING) / line)
            };
            by_width.map_or(by_height, |s| by_height.min(s)).max(0.1)
        };

        let gen = crate::writer::form_fields::FormAppearanceGenerator::new();
        let body = gen
            .variable_text_appearance_with(
                crate::geometry::Rect::new(0.0, 0.0, lw, lh),
                &text,
                &font_name,
                font_size,
                &layout,
                &advance,
                &show,
            )
            .ok_or_else(|| {
                Error::InvalidOperation(format!(
                    "form field {:?}: the value has a character its /DA font {font_name} \
                     has no code for",
                    field.map(|f| f.full_name.as_str()).unwrap_or_default()
                ))
            })?;

        let mut dict = std::collections::HashMap::new();
        dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
        dict.insert("Subtype".to_string(), Object::Name("Form".to_string()));
        dict.insert(
            "BBox".to_string(),
            Object::Array(vec![
                Object::Real(0.0),
                Object::Real(0.0),
                Object::Real(lw as f64),
                Object::Real(lh as f64),
            ]),
        );
        if let Some(m) = matrix {
            dict.insert(
                "Matrix".to_string(),
                Object::Array(m.iter().map(|v| Object::Real(f64::from(*v))).collect()),
            );
        }
        // The appearance names a font, so it needs the resource. Point it at
        // the AcroForm's /DR, which §12.7.3.3 says is where /DA's names are
        // resolved from, so the two cannot disagree.
        if let Some(dr) = self.acroform_default_resources() {
            dict.insert("Resources".to_string(), dr);
        }
        dict.insert("Length".to_string(), Object::Integer(body.len() as i64));
        Ok(Some(Object::Stream {
            dict,
            data: bytes::Bytes::from(body.into_bytes()),
        }))
    }

    /// A field value its `/DA` font cannot show is saved with no appearance,
    /// for the reader to build (§12.7.3.3), and reported: in
    /// [`Self::flatten_warnings`] and as a `Font` structured warning on the
    /// source document. A signed document is refused instead — the reader's
    /// rebuilt appearance would be a change the signatures do not cover —
    /// with `reason` as the error.
    fn report_appearance_left_to_the_reader(&mut self, reason: Error) -> Result<()> {
        if self.source.attesting_signature_count() > 0 {
            return Err(Error::InvalidOperation(format!(
                "{reason}; the document is signed, so the field is not left for the reader to \
                 draw"
            )));
        }
        let message = format!(
            "{reason}; the field is saved with no appearance and /NeedAppearances set, for \
             the reader to draw"
        );
        self.source
            .push_structured_warning(crate::extractors::warnings::Warning {
                category: crate::extractors::warnings::WarningCategory::Font,
                page: None,
                message: message.clone(),
                spec_section: Some("12.7.3.3"),
            });
        self.flatten_warnings.push(message);
        Ok(())
    }

    /// Store appearance stream `ap` as a new object and return the `/AP`
    /// dictionary naming it as the normal appearance.
    fn add_appearance_object(&mut self, ap: Object) -> Object {
        let ap_id = self.allocate_object_id();
        self.modified_objects.insert(ap_id, ap);
        let mut ap_dict = std::collections::HashMap::new();
        ap_dict.insert("N".to_string(), Object::Reference(ObjectRef::new(ap_id, 0)));
        Object::Dictionary(ap_dict)
    }

    /// The font `/DA` names (`/Helv`), read from the AcroForm's `/DR`.
    fn default_resource_font(&self, name: &str) -> Option<crate::fonts::FontInfo> {
        let dr = self.acroform_default_resources()?;
        let fonts = self.resolve_obj(dr.as_dict()?.get("Font")?);
        let font = self.resolve_obj(fonts.as_dict()?.get(name.trim_start_matches('/'))?);
        crate::fonts::FontInfo::from_dict(&font, &self.source).ok()
    }

    /// The font a value is measured in when its appearance is built through
    /// [`Self::build_text_appearance_resources`]: the `/DR` font when the appearance
    /// carries it (a self-contained simple font), and `None` otherwise -- the
    /// appearance then draws in a Helvetica stand-in, and the value's widths and
    /// codes are Helvetica's, not those of a font that is not on the page.
    fn appearance_resource_font(&self, name: &str) -> Option<crate::fonts::FontInfo> {
        let dr = self.acroform_default_resources()?;
        let fonts = self.resolve_obj(dr.as_dict()?.get("Font")?);
        let font = self.resolve_obj(fonts.as_dict()?.get(name.trim_start_matches('/'))?);
        if !Self::is_self_contained_simple_font(&font) {
            return None;
        }
        crate::fonts::FontInfo::from_dict(&font, &self.source).ok()
    }

    /// The `/DR` font `/DA` names, when a flattened text value can be drawn in it
    /// as the document declares it (§12.7.3.3: the `/DA` font "shall" be one of
    /// `/DR`): a simple font (Type 1, MMType1 or TrueType, embedded or not) or a
    /// composite font with an Identity CMap, whose codes [`da_font_codes`] can read
    /// from its own encoding. The font dictionary is carried into the appearance
    /// as it is; the objects it refers to (its descriptor and program) are in the
    /// same document. `None` for a Type 3 font, a font that does not parse, or a
    /// name `/DR` does not define.
    fn declared_value_font(&self, name: &str) -> Option<(Object, crate::fonts::FontInfo)> {
        let dr = self.acroform_default_resources()?;
        let fonts = self.resolve_obj(dr.as_dict()?.get("Font")?);
        let font = self.resolve_obj(fonts.as_dict()?.get(name.trim_start_matches('/'))?);
        let subtype = font.as_dict()?.get("Subtype").and_then(|s| s.as_name())?;
        if !matches!(subtype, "Type1" | "MMType1" | "TrueType" | "Type0") {
            return None;
        }
        let info = crate::fonts::FontInfo::from_dict(&font, &self.source).ok()?;
        Some((font, info))
    }

    /// The colour operator of a `/DA` string with its operands, as written
    /// (`1 0 0 rg`, `0.5 g`, `0 0 0 1 k`): the last one, as it is the one in
    /// effect. Empty when there is none.
    fn da_colour_operator(da: &str) -> String {
        let toks: Vec<&str> = da.split_whitespace().collect();
        for i in (0..toks.len()).rev() {
            let arity = match toks[i] {
                "g" => 1,
                "rg" => 3,
                "k" => 4,
                _ => continue,
            };
            if i >= arity && toks[i - arity..i].iter().all(|t| t.parse::<f32>().is_ok()) {
                return toks[i - arity..=i].join(" ");
            }
        }
        String::new()
    }

    /// The widget dictionaries of the button field `field`, as this session
    /// has them: its kids, or the field itself when field and widget are one
    /// dictionary (§12.7.3.1). One entry per `/Kids` entry, in order — Table
    /// 227 ties `/Opt` to the kids by index — so a kid that cannot be read
    /// keeps its place as an empty dictionary (no states, nothing to set).
    fn button_widgets(
        &self,
        field: &HashMap<String, Object>,
    ) -> Vec<(Option<u32>, HashMap<String, Object>)> {
        let kids = field
            .get("Kids")
            .and_then(|k| self.current_resolved(k))
            .and_then(|k| k.as_array().cloned());
        match kids {
            Some(kids) => kids
                .iter()
                .map(|k| match k {
                    Object::Reference(r) => (
                        Some(r.id),
                        self.current_object(*r)
                            .and_then(|o| o.as_dict().cloned())
                            .unwrap_or_default(),
                    ),
                    _ => (None, HashMap::new()),
                })
                .collect(),
            None => vec![(None, field.clone())],
        }
    }

    /// The appearance-state names of a widget other than `Off`: its on
    /// states (§12.7.4.2.3), read from `/AP /N` and `/AP /D`.
    fn widget_on_states(&self, widget: &HashMap<String, Object>) -> Vec<String> {
        let mut names = Vec::new();
        let Some(ap) = widget
            .get("AP")
            .and_then(|a| self.source.resolve_object(a).ok())
        else {
            return names;
        };
        for key in ["N", "D"] {
            let states = ap
                .as_dict()
                .and_then(|d| d.get(key))
                .and_then(|s| self.source.resolve_object(s).ok());
            if let Some(states) = states.as_ref().and_then(Object::as_dict) {
                let mut keys: Vec<&String> = states.keys().filter(|k| *k != "Off").collect();
                keys.sort();
                for k in keys {
                    if !names.contains(k) {
                        names.push(k.clone());
                    }
                }
            }
        }
        names
    }

    /// The appearance state a value selects in the button field `field`,
    /// which is what its `/V` is written as (§12.7.4.2.3–4).
    ///
    /// - `false`, no value, or `Off`: `Off`.
    /// - `true`: the one on state its widgets have; `Yes`, the name
    ///   §12.7.4.2.3 recommends, when no widget has an appearance. A radio
    ///   group with several on states is refused: `true` does not say which.
    /// - A name: an on state of one of the widgets, as given. Otherwise an
    ///   export value: Table 227, `/Opt` is "an array containing one entry
    ///   for each widget annotation in the Kids array of the radio button or
    ///   check box field. Each entry shall be a text string representing the
    ///   on state of the corresponding widget annotation", so the value at
    ///   index *i* selects the on state of widget *i*.
    ///
    /// A name that is neither, on a field whose widgets declare their
    /// states, is refused: written as `/V` it would select no widget.
    fn button_state_for(
        &self,
        field: &HashMap<String, Object>,
        value: &crate::editor::form_fields::FormFieldValue,
    ) -> Result<String> {
        use crate::editor::form_fields::FormFieldValue;
        let field_name = field
            .get("T")
            .and_then(|t| t.as_string())
            .map(crate::text_string::decode_text_string)
            .unwrap_or_default();
        // Each widget's on state, in /Kids order: its first appearance name
        // other than Off.
        let on_states: Vec<Option<String>> = self
            .button_widgets(field)
            .iter()
            .map(|(_, w)| self.widget_on_states(w).into_iter().next())
            .collect();
        let mut distinct: Vec<&String> = Vec::new();
        for state in on_states.iter().flatten() {
            if !distinct.contains(&state) {
                distinct.push(state);
            }
        }
        let requested = match value {
            FormFieldValue::None | FormFieldValue::Boolean(false) => return Ok("Off".to_string()),
            FormFieldValue::Boolean(true) => {
                return match distinct.as_slice() {
                    [] => Ok("Yes".to_string()),
                    [one] => Ok((*one).clone()),
                    several => Err(Error::InvalidPdf(format!(
                        "button field {field_name:?} has several on states ({}); true does not \
                         say which to select, so name one",
                        several
                            .iter()
                            .map(|s| s.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))),
                };
            },
            FormFieldValue::Text(s) | FormFieldValue::Choice(s) => s.clone(),
            FormFieldValue::MultiChoice(_) => {
                return Err(Error::InvalidPdf(format!(
                    "button field {field_name:?} takes one value, not a list"
                )))
            },
        };
        if requested == "Off" {
            return Ok(requested);
        }
        // No widget declares its states: there is nothing to check against.
        if distinct.is_empty() || distinct.iter().any(|s| **s == requested) {
            return Ok(requested);
        }
        let opt: Vec<String> = field
            .get("Opt")
            .map(|o| self.resolve_obj(o))
            .and_then(|o| o.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .map(|o| match self.resolve_obj(o) {
                Object::String(b) => crate::text_string::decode_text_string(&b),
                _ => String::new(),
            })
            .collect();
        if let Some(index) = opt.iter().position(|o| *o == requested) {
            if let Some(Some(state)) = on_states.get(index) {
                return Ok(state.clone());
            }
        }
        Err(Error::InvalidPdf(format!(
            "button field {field_name:?}: {requested:?} is neither an on state of its widgets \
             ({}) nor an export value in its /Opt, and would select no widget",
            distinct
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )))
    }

    /// Set /AS on every widget of a button field to `value` where the widget
    /// has that appearance state and to `Off` elsewhere (§12.7.4.2.4). A
    /// merged field/widget dictionary is updated in place; kids are written
    /// as modified objects.
    fn set_button_appearance_states(
        &mut self,
        field: &mut HashMap<String, Object>,
        value: &str,
    ) -> Result<()> {
        for (id, mut widget) in self.button_widgets(field) {
            // A kid that could not be read is a placeholder: nothing to set.
            if widget.is_empty() {
                continue;
            }
            let state = if self.widget_on_states(&widget).iter().any(|s| s == value) {
                value
            } else {
                "Off"
            };
            match id {
                None => {
                    field.insert("AS".to_string(), Object::Name(state.to_string()));
                },
                Some(id) => {
                    widget.insert("AS".to_string(), Object::Name(state.to_string()));
                    self.modified_objects.insert(id, Object::Dictionary(widget));
                },
            }
        }
        Ok(())
    }

    /// For each modified field wrapper, loads the original PDF annotation object,
    /// updates its `/V` entry (and `/AS` for checkboxes/radios), and inserts the
    /// updated object into `modified_objects`. Writes each changed text
    /// field's appearance, and sets `/NeedAppearances true` in the AcroForm
    /// dictionary only when a changed field is left with a widget that has
    /// none, so the reader builds it.
    /// Table 218: the form's `/CO` lists the fields whose calculation actions
    /// run "when the value of any field changes". This library runs no
    /// JavaScript, so a value change leaves them as they were: reported in
    /// [`Self::flatten_warnings`] and the log, naming each such field the
    /// caller did not set itself.
    fn report_calculations_not_run(&mut self) -> Result<()> {
        let Some(order) = self
            .source
            .catalog()
            .ok()
            .and_then(|c| c.as_dict()?.get("AcroForm").cloned())
            .map(|f| self.resolve_obj(&f))
            .and_then(|f| f.as_dict()?.get("CO").cloned())
            .map(|co| self.resolve_obj(&co))
            .and_then(|co| co.as_array().cloned())
        else {
            return Ok(());
        };
        if order.is_empty() {
            return Ok(());
        }
        let fields = crate::extractors::forms::FormExtractor::extract_fields(&self.source)?;
        let names: Vec<String> = order
            .iter()
            .map(|entry| {
                let id = entry.as_reference().map(|r| r.id);
                fields
                    .iter()
                    .find(|f| f.object_ref.map(|r| r.id) == id && id.is_some())
                    .map_or_else(
                        || match id {
                            Some(id) => format!("object {id}"),
                            None => "a field given inline".to_string(),
                        },
                        |f| f.full_name.clone(),
                    )
            })
            .filter(|name| {
                !self
                    .modified_form_fields
                    .get(name)
                    .is_some_and(|w| w.modified_value.is_some())
            })
            .collect();
        if names.is_empty() {
            return Ok(());
        }
        let message = format!(
            "the form's calculation order (/CO) names {}, computed by calculation actions this \
             library does not run; their values were not recomputed after the fill",
            names.join(", ")
        );
        log::warn!("{message}");
        self.flatten_warnings.push(message);
        Ok(())
    }

    fn flush_form_fields_to_modified_objects(&mut self) -> Result<()> {
        use crate::extractors::forms::FieldType;

        // Collect field data we need before mutating self: each changed field
        // the document already has, with its new value (if the value changed)
        // and its wrapper, which holds the property edits.
        let fields_to_flush: Vec<(
            ObjectRef,
            Option<Object>,
            bool,
            Option<crate::extractors::forms::FormField>,
            FormFieldWrapper,
        )> = {
            let mut result = Vec::new();
            #[expect(
                clippy::iter_over_hash_type,
                reason = "`result` is sorted by object id before its ids are allocated"
            )]
            for wrapper in self.modified_form_fields.values() {
                if !wrapper.is_modified() || wrapper.is_new() {
                    continue;
                }
                let obj_ref = match wrapper.object_ref() {
                    Some(r) => r,
                    None => continue,
                };

                // Build the new /V value from the modified value
                let new_value: Option<Object> = wrapper.modified_value.as_ref().map(Into::into);

                let is_button = wrapper
                    .field_type()
                    .map(|ft| *ft == FieldType::Button)
                    .unwrap_or(false);

                result.push((
                    obj_ref,
                    new_value,
                    is_button,
                    wrapper.original().cloned(),
                    wrapper.clone(),
                ));
            }
            // The loop below allocates each field's appearance stream an
            // object id, so the fields go in object-id order: in the hash
            // order of `modified_form_fields` two saves of one fill numbered
            // the streams differently (§7.3.7, entries are unordered).
            result.sort_unstable_by_key(|(r, ..)| (r.id, r.gen));
            result
        };

        if fields_to_flush.iter().any(|(_, value, ..)| value.is_some()) {
            self.report_calculations_not_run()?;
        }

        // Whether some changed field is left without an appearance.
        let mut reader_builds_appearances = false;

        // Now load and update each field object
        for (obj_ref, new_value, is_button, field, wrapper) in &fields_to_flush {
            let obj_ref = *obj_ref;
            let original = match self.modified_objects.get(&obj_ref.id) {
                Some(o) => o.clone(),
                None => self.source.load_object(obj_ref)?,
            };

            let dict = match original.as_dict() {
                Some(d) => d.clone(),
                None => continue,
            };

            let mut new_dict = dict;
            // §12.7.3.1: flags, tooltip, MaxLen, Q and DA belong to the field.
            wrapper.apply_field_properties(&mut new_dict);

            // A field whose widgets are separate kid dictionaries (§12.7.3.1)
            // has no rectangle of its own; each kid is a widget.
            let kids: Vec<ObjectRef> = new_dict
                .get("Kids")
                .map(|k| self.resolve_obj(k))
                .and_then(|k| k.as_array().cloned())
                .map(|k| k.iter().filter_map(Object::as_reference).collect())
                .unwrap_or_default();

            // Rect, /MK and /BS belong to the widget: the field itself when it
            // is its own widget, else each kid. One rectangle cannot be given
            // to several widgets.
            if wrapper.has_widget_properties() {
                if kids.is_empty() {
                    let (mk, bs) = self.widget_mk_bs(&new_dict);
                    wrapper.apply_widget_properties(&mut new_dict, mk, bs);
                } else {
                    if wrapper.modified_rect.is_some() && kids.len() > 1 {
                        return Err(Error::InvalidPdf(format!(
                            "form field {} has {} widgets; one rectangle cannot be set for all \
                             of them",
                            wrapper.name(),
                            kids.len()
                        )));
                    }
                    for kid_ref in &kids {
                        let kid = match self.modified_objects.get(&kid_ref.id) {
                            Some(o) => o.clone(),
                            None => self.source.load_object(*kid_ref)?,
                        };
                        let Some(mut kid) = kid.as_dict().cloned() else {
                            continue;
                        };
                        let (mk, bs) = self.widget_mk_bs(&kid);
                        wrapper.apply_widget_properties(&mut kid, mk, bs);
                        self.modified_objects
                            .insert(kid_ref.id, Object::Dictionary(kid));
                    }
                }
            }

            let new_value = match (new_value, wrapper.modified_value.as_ref()) {
                (Some(_), Some(requested)) if *is_button => {
                    // §12.7.4.2.3–4: a button's value is a name — the widget's
                    // own on-state, not a fixed `Yes` — and every widget's /AS
                    // shows it when the widget has that appearance, `Off`
                    // otherwise.
                    let value = self.button_state_for(&new_dict, requested)?;
                    self.set_button_appearance_states(&mut new_dict, &value)?;
                    Some(Object::Name(value))
                },
                (new_value, _) => new_value.clone(),
            };
            if let Some(ref v) = new_value {
                new_dict.insert("V".to_string(), v.clone());
                // §12.7.4.4, Table 231: a choice field's /I lists the indices
                // into /Opt of the options /V selects; a stale one selects
                // other options in a reader that honours it.
                let is_choice = field
                    .as_ref()
                    .is_some_and(|f| f.field_type == FieldType::Choice);
                if is_choice {
                    let opt = new_dict
                        .get("Opt")
                        .map(|o| self.resolve_obj(o))
                        .and_then(|o| o.as_array().cloned())
                        .unwrap_or_default();
                    let opt: Vec<Object> = opt.iter().map(|o| self.resolve_obj(o)).collect();
                    let indices = choice_option_indices(&opt, v);
                    if indices.is_empty() {
                        new_dict.remove("I");
                    } else {
                        new_dict.insert(
                            "I".to_string(),
                            Object::Array(indices.into_iter().map(Object::Integer).collect()),
                        );
                    }
                }
            }

            // Write the appearance for the value we just set, or for the
            // current value when a property it is drawn with changed.
            //
            // ISO 32000-1:2008 §12.5.5 (`docs/spec/pdf.md:26229`): a widget's
            // `/AP` holds its appearance streams, and §12.7.3.1 makes
            // `/NeedAppearances` a request that the *reader* build them from
            // `/DA`, `/DR` and `/V`. Setting the flag and writing no `/AP` is
            // legal, but it makes the file's visible content depend entirely on
            // the reader — and this crate's own renderer is one that does not
            // synthesise. Editing a field here and rendering the result there
            // lost the value.
            //
            // Writing the appearance is the smaller of the two ways to make the
            // halves agree, and it makes the saved file self-contained for
            // every reader rather than only for this one. The flag is set below
            // only when a changed field is left with a widget that has no
            // appearance.
            let drawn_value = match new_value {
                Some(v) => Some(v),
                None if wrapper.changes_appearance() => new_dict.get("V").cloned(),
                None => None,
            };
            let changed = drawn_value.is_some();
            if let (false, Some(value)) = (*is_button, drawn_value) {
                if kids.is_empty() {
                    match self.build_text_field_appearance(&new_dict, &value, field.as_ref()) {
                        Ok(Some(ap)) => {
                            let ap_ref = self.add_appearance_object(ap);
                            new_dict.insert("AP".to_string(), ap_ref);
                        },
                        Ok(None) => {},
                        Err(reason) => {
                            // No substitute is drawn: the old appearance goes,
                            // and /NeedAppearances (set below) asks the reader
                            // to build one from /V (§12.7.3.3).
                            self.report_appearance_left_to_the_reader(reason)?;
                            new_dict.remove("AP");
                        },
                    }
                }
                for &kid_ref in &kids {
                    let kid = match self.modified_objects.get(&kid_ref.id) {
                        Some(o) => o.clone(),
                        None => self.source.load_object(kid_ref)?,
                    };
                    let Some(mut kid) = kid.as_dict().cloned() else {
                        continue;
                    };
                    match self.build_text_field_appearance(&kid, &value, field.as_ref()) {
                        Ok(Some(ap)) => {
                            let ap_ref = self.add_appearance_object(ap);
                            kid.insert("AP".to_string(), ap_ref);
                            self.modified_objects
                                .insert(kid_ref.id, Object::Dictionary(kid));
                        },
                        Ok(None) => {},
                        Err(reason) => {
                            self.report_appearance_left_to_the_reader(reason)?;
                            kid.remove("AP");
                            self.modified_objects
                                .insert(kid_ref.id, Object::Dictionary(kid));
                        },
                    }
                }
            }

            // A changed field one of whose widgets has no appearance needs
            // the reader to build it (§12.7.3.1, /NeedAppearances); one whose
            // widgets all show the value does not.
            if changed {
                let widgets: Vec<HashMap<String, Object>> = if kids.is_empty() {
                    vec![new_dict.clone()]
                } else {
                    kids.iter()
                        .filter_map(|k| self.current_object(*k))
                        .filter_map(|k| k.as_dict().cloned())
                        .collect()
                };
                if widgets.iter().any(|w| !w.contains_key("AP")) {
                    reader_builds_appearances = true;
                }
            }

            self.modified_objects
                .insert(obj_ref.id, Object::Dictionary(new_dict));
        }

        // Set /NeedAppearances true in the AcroForm dictionary. §12.7.2,
        // Table 218: the document has one interactive form dictionary, so the
        // flag is set on the form and catalog as this session has them — a
        // field removed or an open action taken out earlier stays so — not
        // on the source file's copies. It is set only when a changed field is
        // left without an appearance: a reader that honours it rebuilds every
        // field's appearance, which in a signed document is a change of its
        // own.
        if reader_builds_appearances {
            let catalog = match self
                .source
                .trailer()
                .as_dict()
                .and_then(|d| d.get("Root"))
                .and_then(Object::as_reference)
            {
                Some(root) => self
                    .current_object(root)
                    .ok_or_else(|| Error::InvalidPdf("the catalog cannot be read".to_string()))?,
                None => self.source.catalog()?,
            };
            let catalog_dict = catalog
                .as_dict()
                .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))?;

            if let Some(acroform_obj) = catalog_dict.get("AcroForm") {
                if let Some(acroform_ref) = acroform_obj.as_reference() {
                    // AcroForm is an indirect reference — load, modify, and write back
                    let acroform = match self.current_object(acroform_ref) {
                        Some(o) => o,
                        None => self.source.load_object(acroform_ref)?,
                    };
                    if let Some(af_dict) = acroform.as_dict() {
                        let mut new_af = af_dict.clone();
                        new_af.insert("NeedAppearances".to_string(), Object::Boolean(true));
                        self.modified_objects
                            .insert(acroform_ref.id, Object::Dictionary(new_af));
                    }
                } else if let Some(af_dict) = acroform_obj.as_dict() {
                    // AcroForm is an inline dictionary in the catalog — modify catalog
                    let mut new_af = af_dict.clone();
                    new_af.insert("NeedAppearances".to_string(), Object::Boolean(true));
                    let mut new_catalog = catalog_dict.clone();
                    new_catalog.insert("AcroForm".to_string(), Object::Dictionary(new_af));

                    // Get catalog object ID from trailer /Root reference
                    if let Some(trailer_dict) = self.source.trailer().as_dict() {
                        if let Some(root_ref) =
                            trailer_dict.get("Root").and_then(|r| r.as_reference())
                        {
                            self.modified_objects
                                .insert(root_ref.id, Object::Dictionary(new_catalog));
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// The document's interactive form dictionary as this session has it:
    /// the catalog's `/AcroForm`, inline or indirect, with staged edits.
    fn current_acroform(&self) -> Option<HashMap<String, Object>> {
        let catalog_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())?;
        let catalog = match self.modified_objects.get(&catalog_ref.id) {
            Some(o) => o.clone(),
            None => self.source.catalog().ok()?,
        };
        match catalog.as_dict()?.get("AcroForm")? {
            Object::Reference(r) => match self.modified_objects.get(&r.id) {
                Some(o) => o.as_dict().cloned(),
                None => self.resolve_obj(&Object::Reference(*r)).as_dict().cloned(),
            },
            other => other.as_dict().cloned(),
        }
    }

    /// Append the content stream `overlay` to `page`'s `/Contents` (§7.7.3.3,
    /// Table 30): as its only stream when the page has none, into the array
    /// of streams `/Contents` refers to when it refers to one, else after the
    /// stream or array it holds.
    fn append_page_contents(&self, page: &mut HashMap<String, Object>, overlay: ObjectRef) {
        let overlay = Object::Reference(overlay);
        let contents = match page.get("Contents").cloned() {
            None | Some(Object::Null) => overlay,
            Some(Object::Array(mut streams)) => {
                streams.push(overlay);
                Object::Array(streams)
            },
            Some(Object::Reference(r)) => {
                let target = match self.modified_objects.get(&r.id) {
                    Some(o) => Some(o.clone()),
                    None => self.load_for_save(r),
                };
                match target {
                    Some(Object::Array(mut streams)) => {
                        streams.push(overlay);
                        Object::Array(streams)
                    },
                    _ => Object::Array(vec![Object::Reference(r), overlay]),
                }
            },
            Some(other) => Object::Array(vec![other, overlay]),
        };
        page.insert("Contents".to_string(), contents);
    }

    /// `o` resolved one level through this session's objects.
    fn current_resolved(&self, o: &Object) -> Option<Object> {
        match o {
            Object::Reference(r) => self.current_object(*r),
            other => Some(other.clone()),
        }
    }

    /// The page an explicit destination (§12.3.2.2), a destination
    /// dictionary's `/D`, or a GoTo action (§12.6.4.2) leads to. Named
    /// destinations are looked up in `named`.
    fn destination_page(
        &self,
        dest: &Object,
        named: &HashMap<Vec<u8>, ObjectRef>,
        depth: usize,
    ) -> Option<ObjectRef> {
        if depth > 8 {
            return None;
        }
        match self.current_resolved(dest)? {
            Object::Array(a) => a.first().and_then(Object::as_reference),
            Object::String(name) => named.get(&name).copied(),
            Object::Name(name) => named.get(name.as_bytes()).copied(),
            Object::Dictionary(d) => {
                if let Some(inner) = d.get("D") {
                    return self.destination_page(inner, named, depth + 1);
                }
                None
            },
            _ => None,
        }
    }

    /// The page an action leads to, when it is a GoTo (§12.6.4.2).
    fn action_page(
        &self,
        action: &Object,
        named: &HashMap<Vec<u8>, ObjectRef>,
    ) -> Option<ObjectRef> {
        let a = self.current_resolved(action)?;
        let d = a.as_dict()?;
        if d.get("S").and_then(Object::as_name) != Some("GoTo") {
            return None;
        }
        self.destination_page(d.get("D")?, named, 0)
    }

    /// Take out of the catalog everything that leads to a page in `removed`
    /// (ISO 32000-1 §12.3.3 outline items, §12.3.2.3 named destinations,
    /// §12.6 the open action, §14.7.4.4 structure elements and their
    /// parent-tree entries), and re-key `/PageLabels` (§12.4.2) to the pages
    /// that remain. Staged in `modified_objects` for the save.
    fn prune_removed_page_references(&mut self, removed: &HashSet<u32>) -> Result<()> {
        let Some(catalog_ref) = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
        else {
            return Ok(());
        };
        let Some(mut catalog) = self
            .current_object(catalog_ref)
            .and_then(|c| c.as_dict().cloned())
        else {
            return Ok(());
        };
        let gone = |r: Option<ObjectRef>| r.is_some_and(|r| removed.contains(&r.id));

        // Named destinations: the /Dests name tree and the older /Dests
        // dictionary. Their targets are read before they are pruned, so an
        // outline item naming one can be judged.
        let mut named: HashMap<Vec<u8>, ObjectRef> = HashMap::new();
        let names_entry = catalog.get("Names").cloned();
        let mut names = names_entry
            .as_ref()
            .and_then(|n| self.current_resolved(n))
            .and_then(|n| n.as_dict().cloned());
        if let Some(root) = names.as_ref().and_then(|n| n.get("Dests")).cloned() {
            let mut pending = vec![(root, 0usize)];
            let mut seen = HashSet::new();
            while let Some((node, depth)) = pending.pop() {
                if depth > 32 {
                    continue;
                }
                if let Object::Reference(r) = &node {
                    if !seen.insert(r.id) {
                        continue;
                    }
                }
                let Some(d) = self
                    .current_resolved(&node)
                    .and_then(|n| n.as_dict().cloned())
                else {
                    continue;
                };
                if let Some(Object::Array(kids)) =
                    d.get("Kids").and_then(|k| self.current_resolved(k))
                {
                    pending.extend(kids.into_iter().map(|k| (k, depth + 1)));
                }
                if let Some(Object::Array(pairs)) =
                    d.get("Names").and_then(|n| self.current_resolved(n))
                {
                    for pair in pairs.chunks(2) {
                        if let [Object::String(name), value] = pair {
                            if let Some(page) = self.destination_page(value, &HashMap::new(), 0) {
                                named.insert(name.clone(), page);
                            }
                        }
                    }
                }
            }
        }
        if let Some(Object::Dictionary(dests)) =
            catalog.get("Dests").and_then(|d| self.current_resolved(d))
        {
            #[expect(
                clippy::iter_over_hash_type,
                reason = "entries are collected into a map or set; the order they are visited in is not observable"
            )]
            for (name, value) in &dests {
                if let Some(page) = self.destination_page(value, &HashMap::new(), 0) {
                    named.insert(name.as_bytes().to_vec(), page);
                }
            }
        }

        // The open action.
        if let Some(open) = catalog.get("OpenAction").cloned() {
            let page = self
                .destination_page(&open, &named, 0)
                .or_else(|| self.action_page(&open, &named));
            if gone(page) {
                catalog.remove("OpenAction");
            }
        }

        // The /Dests name tree's leaves, and the older /Dests dictionary.
        if let Some(root) = names.as_ref().and_then(|n| n.get("Dests")).cloned() {
            let mut pending = vec![(root, 0usize)];
            let mut seen = HashSet::new();
            while let Some((node, depth)) = pending.pop() {
                if depth > 32 {
                    continue;
                }
                let node_ref = node.as_reference();
                if let Some(r) = node_ref {
                    if !seen.insert(r.id) {
                        continue;
                    }
                }
                let Some(mut d) = self
                    .current_resolved(&node)
                    .and_then(|n| n.as_dict().cloned())
                else {
                    continue;
                };
                if let Some(Object::Array(kids)) =
                    d.get("Kids").and_then(|k| self.current_resolved(k))
                {
                    pending.extend(kids.into_iter().map(|k| (k, depth + 1)));
                }
                let Some(Object::Array(pairs)) =
                    d.get("Names").and_then(|n| self.current_resolved(n))
                else {
                    continue;
                };
                let kept: Vec<Object> = pairs
                    .chunks(2)
                    .filter(|pair| {
                        pair.get(1)
                            .is_none_or(|v| !gone(self.destination_page(v, &named, 0)))
                    })
                    .flatten()
                    .cloned()
                    .collect();
                if kept.len() == pairs.len() {
                    continue;
                }
                d.insert("Names".to_string(), Object::Array(kept));
                match node_ref {
                    Some(r) => {
                        self.modified_objects.insert(r.id, Object::Dictionary(d));
                    },
                    None => {
                        // The root, given directly in the name dictionary.
                        if let Some(n) = names.as_mut() {
                            n.insert("Dests".to_string(), Object::Dictionary(d));
                        }
                    },
                }
            }
            if let (Some(n), Some(entry)) = (names.clone(), names_entry.as_ref()) {
                match entry {
                    Object::Reference(r) => {
                        self.modified_objects.insert(r.id, Object::Dictionary(n));
                    },
                    _ => {
                        catalog.insert("Names".to_string(), Object::Dictionary(n));
                    },
                }
            }
        }
        if let Some(entry) = catalog.get("Dests").cloned() {
            if let Some(Object::Dictionary(mut dests)) = self.current_resolved(&entry) {
                let before = dests.len();
                dests.retain(|_, v| !gone(self.destination_page(v, &named, 0)));
                if dests.len() != before {
                    match entry {
                        Object::Reference(r) => {
                            self.modified_objects
                                .insert(r.id, Object::Dictionary(dests));
                        },
                        _ => {
                            catalog.insert("Dests".to_string(), Object::Dictionary(dests));
                        },
                    }
                }
            }
        }

        // The outline.
        if let Some(Object::Reference(outlines_ref)) = catalog.get("Outlines").cloned() {
            let mut visited = HashSet::new();
            self.prune_outline(outlines_ref, removed, &named, 0, &mut visited)?;
        }

        // The structure tree.
        if let Some(root_ref) = catalog.get("StructTreeRoot").and_then(Object::as_reference) {
            self.prune_structure_tree(root_ref, removed)?;
        }

        // Page labels, re-keyed to the pages that remain.
        if catalog.contains_key("PageLabels") {
            if let Some(labels) = self.rekeyed_page_labels()? {
                catalog.insert("PageLabels".to_string(), labels);
            }
        }

        self.modified_objects
            .insert(catalog_ref.id, Object::Dictionary(catalog));
        Ok(())
    }

    /// Unlink the outline items under `node` that lead to a removed page
    /// (§12.3.3, Table 153). An item with children keeps them and loses
    /// only its destination. `/First`, `/Last`, `/Prev`, `/Next` and
    /// `/Count` are rewritten where the list changed. Returns the number of
    /// items visible under `node` when it is open. Each item is visited
    /// once however many times the tree names it (`visited`), so a crafted
    /// outline that names one subtree from many places costs no more than
    /// its own size.
    fn prune_outline(
        &mut self,
        node: ObjectRef,
        removed: &HashSet<u32>,
        named: &HashMap<Vec<u8>, ObjectRef>,
        depth: usize,
        visited: &mut HashSet<u32>,
    ) -> Result<usize> {
        const MAX_OUTLINE_ITEMS: usize = 1_000_000;
        if depth > 64 || visited.len() >= MAX_OUTLINE_ITEMS || !visited.insert(node.id) {
            return Ok(0);
        }
        let Some(mut dict) = self.current_object(node).and_then(|n| n.as_dict().cloned()) else {
            return Ok(0);
        };
        // The children, in order.
        let mut kids: Vec<ObjectRef> = Vec::new();
        let mut next = dict.get("First").and_then(Object::as_reference);
        let mut seen = HashSet::new();
        while let Some(k) = next {
            if !seen.insert(k.id) || kids.len() > 100_000 {
                break;
            }
            kids.push(k);
            next = self.current_object(k).and_then(|o| {
                o.as_dict()
                    .and_then(|d| d.get("Next"))
                    .and_then(Object::as_reference)
            });
        }

        let mut kept: Vec<ObjectRef> = Vec::new();
        let mut visible = 0usize;
        for k in kids.iter().copied() {
            let Some(mut kd) = self.current_object(k).and_then(|o| o.as_dict().cloned()) else {
                continue;
            };
            let page = kd
                .get("Dest")
                .and_then(|d| self.destination_page(d, named, 0))
                .or_else(|| kd.get("A").and_then(|a| self.action_page(a, named)));
            let leads_to_removed = page.is_some_and(|p| removed.contains(&p.id));
            let has_children = kd.contains_key("First");
            if leads_to_removed && !has_children {
                continue;
            }
            if leads_to_removed {
                kd.remove("Dest");
                kd.remove("A");
                self.modified_objects.insert(k.id, Object::Dictionary(kd));
            }
            let below = self.prune_outline(k, removed, named, depth + 1, visited)?;
            let open = self
                .current_object(k)
                .and_then(|o| {
                    o.as_dict()
                        .and_then(|d| d.get("Count"))
                        .and_then(Object::as_integer)
                })
                .is_some_and(|c| c > 0);
            visible += 1 + if open { below } else { 0 };
            kept.push(k);
        }

        if kept.len() != kids.len() {
            for (i, k) in kept.iter().enumerate() {
                let Some(mut kd) = self.current_object(*k).and_then(|o| o.as_dict().cloned())
                else {
                    continue;
                };
                match i.checked_sub(1).map(|p| kept[p]) {
                    Some(prev) => kd.insert("Prev".to_string(), Object::Reference(prev)),
                    None => kd.remove("Prev"),
                };
                match kept.get(i + 1) {
                    Some(next) => kd.insert("Next".to_string(), Object::Reference(*next)),
                    None => kd.remove("Next"),
                };
                self.modified_objects.insert(k.id, Object::Dictionary(kd));
            }
            match (kept.first(), kept.last()) {
                (Some(first), Some(last)) => {
                    dict.insert("First".to_string(), Object::Reference(*first));
                    dict.insert("Last".to_string(), Object::Reference(*last));
                },
                _ => {
                    dict.remove("First");
                    dict.remove("Last");
                },
            }
        }
        // /Count: positive (open) or negative (closed) for an item, the
        // visible total for the outline root; absent with no children.
        let closed = dict
            .get("Count")
            .and_then(Object::as_integer)
            .is_some_and(|c| c < 0);
        if kept.is_empty() {
            dict.remove("Count");
        } else {
            let n = i64::try_from(visible).unwrap_or(i64::MAX);
            dict.insert("Count".to_string(), Object::Integer(if closed { -n } else { n }));
        }
        self.modified_objects
            .insert(node.id, Object::Dictionary(dict));
        Ok(visible)
    }

    /// Take out of the structure tree what is on a removed page (§14.7.4.4):
    /// marked-content and object references whose page is removed, then
    /// elements left with no kids; and the parent-tree entries of the
    /// removed pages' `/StructParents` keys.
    fn prune_structure_tree(&mut self, root: ObjectRef, removed: &HashSet<u32>) -> Result<()> {
        let Some(mut root_dict) = self.current_object(root).and_then(|o| o.as_dict().cloned())
        else {
            return Ok(());
        };
        if let Some(k) = root_dict.get("K").cloned() {
            let mut budget = 1_000_000usize;
            if let Some(k) = self.prune_struct_kids(&k, None, removed, &mut budget, 0) {
                root_dict.insert("K".to_string(), k);
            } else {
                root_dict.remove("K");
            }
        }

        // The removed pages' parent-tree keys.
        let mut keys: HashSet<i64> = HashSet::new();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "entries are collected into a map or set; the order they are visited in is not observable"
        )]
        for page in removed {
            if let Some(k) = self
                .source
                .load_object(ObjectRef::new(*page, 0))
                .ok()
                .and_then(|p| {
                    p.as_dict()
                        .and_then(|d| d.get("StructParents"))
                        .and_then(Object::as_integer)
                })
            {
                keys.insert(k);
            }
        }
        if !keys.is_empty() {
            if let Some(tree) = root_dict.get("ParentTree").cloned() {
                let mut visited = HashSet::new();
                self.prune_number_tree(
                    &tree,
                    &keys,
                    &mut root_dict,
                    "ParentTree",
                    0,
                    &mut visited,
                )?;
            }
        }
        self.modified_objects
            .insert(root.id, Object::Dictionary(root_dict));
        Ok(())
    }

    /// The structure kids `k` (one kid or an array) with what is on a
    /// removed page taken out; `None` when nothing is left. `page` is the
    /// page the enclosing element names, which an MCID kid is on.
    fn prune_struct_kids(
        &mut self,
        k: &Object,
        page: Option<ObjectRef>,
        removed: &HashSet<u32>,
        budget: &mut usize,
        depth: usize,
    ) -> Option<Object> {
        if depth > 256 || *budget == 0 {
            return Some(k.clone());
        }
        // One unit per kid examined: a tree that names one element from many
        // places is bounded by the budget, not by how often it is named.
        *budget -= 1;
        let on_removed = |p: Option<ObjectRef>| p.is_some_and(|p| removed.contains(&p.id));
        match k {
            Object::Array(items) => {
                let kept: Vec<Object> = items
                    .iter()
                    .filter_map(|i| self.prune_struct_kids(i, page, removed, budget, depth + 1))
                    .collect();
                (!kept.is_empty()).then_some(Object::Array(kept))
            },
            Object::Integer(_) => (!on_removed(page)).then(|| k.clone()),
            Object::Dictionary(d) => {
                // A marked-content or object reference given directly.
                let pg = d.get("Pg").and_then(Object::as_reference).or(page);
                (!on_removed(pg)).then(|| k.clone())
            },
            Object::Reference(r) => {
                let obj = self.current_object(*r)?;
                let Some(mut d) = obj.as_dict().cloned() else {
                    return Some(k.clone());
                };
                let pg = d.get("Pg").and_then(Object::as_reference).or(page);
                match d.get("Type").and_then(Object::as_name) {
                    Some("MCR") | Some("OBJR") => (!on_removed(pg)).then(|| k.clone()),
                    _ => {
                        let Some(kids) = d.get("K").cloned() else {
                            // An element with no content keeps its place
                            // unless its page is gone.
                            return (!on_removed(pg)).then(|| k.clone());
                        };
                        match self.prune_struct_kids(&kids, pg, removed, budget, depth + 1) {
                            Some(new_kids) => {
                                if new_kids != kids {
                                    d.insert("K".to_string(), new_kids);
                                    self.modified_objects.insert(r.id, Object::Dictionary(d));
                                }
                                Some(k.clone())
                            },
                            None => None,
                        }
                    },
                }
            },
            _ => Some(k.clone()),
        }
    }

    /// Take the entries with keys in `keys` out of the number tree `tree`
    /// (§7.9.7), staging changed nodes; a direct root is written back into
    /// `owner[key]`. Each node is visited once (`visited`).
    fn prune_number_tree(
        &mut self,
        tree: &Object,
        keys: &HashSet<i64>,
        owner: &mut HashMap<String, Object>,
        key: &str,
        depth: usize,
        visited: &mut HashSet<u32>,
    ) -> Result<()> {
        if depth > 32 {
            return Ok(());
        }
        if let Object::Reference(r) = tree {
            if !visited.insert(r.id) {
                return Ok(());
            }
        }
        let Some(mut d) = self
            .current_resolved(tree)
            .and_then(|t| t.as_dict().cloned())
        else {
            return Ok(());
        };
        if let Some(Object::Array(kids)) = d.get("Kids").and_then(|k| self.current_resolved(k)) {
            for kid in kids {
                let mut unused = HashMap::new();
                self.prune_number_tree(&kid, keys, &mut unused, key, depth + 1, visited)?;
            }
        }
        if let Some(Object::Array(nums)) = d.get("Nums").and_then(|n| self.current_resolved(n)) {
            let kept: Vec<Object> = nums
                .chunks(2)
                .filter(|pair| {
                    !pair
                        .first()
                        .and_then(Object::as_integer)
                        .is_some_and(|k| keys.contains(&k))
                })
                .flatten()
                .cloned()
                .collect();
            if kept.len() != nums.len() {
                d.insert("Nums".to_string(), Object::Array(kept));
                match tree {
                    Object::Reference(r) => {
                        self.modified_objects.insert(r.id, Object::Dictionary(d));
                    },
                    _ => {
                        owner.insert(key.to_string(), Object::Dictionary(d));
                    },
                }
            }
        }
        Ok(())
    }

    /// `/PageLabels` for the pages this session writes, in output order:
    /// each kept page keeps the label it had (§12.4.2), and a page from
    /// another document numbers on in decimal. `None` when the source has
    /// no readable labels.
    fn rekeyed_page_labels(&self) -> Result<Option<Object>> {
        use crate::extractors::page_labels::{PageLabelExtractor, PageLabelStyle};
        let Ok(ranges) = PageLabelExtractor::extract(&self.source) else {
            return Ok(None);
        };
        if ranges.is_empty() {
            return Ok(None);
        }
        // (style, prefix, numeric value) of each page written.
        let mut labels: Vec<(PageLabelStyle, Option<String>, u64)> = Vec::new();
        for s in self.output_source_indices() {
            match ranges.iter().rev().find(|r| r.start_page <= s) {
                Some(r) => labels.push((
                    r.style,
                    r.prefix.clone(),
                    r.start_value.saturating_add((s - r.start_page) as u64),
                )),
                None => labels.push((PageLabelStyle::Decimal, None, s as u64 + 1)),
            }
        }
        for _ in 0..self.merged_pages.len() {
            let next = labels
                .last()
                .filter(|l| l.0 == PageLabelStyle::Decimal && l.1.is_none())
                .map_or(1, |l| l.2 + 1);
            labels.push((PageLabelStyle::Decimal, None, next));
        }
        let mut nums = Vec::new();
        for (j, label) in labels.iter().enumerate() {
            let continues = j > 0 && {
                let prev = &labels[j - 1];
                prev.0 == label.0 && prev.1 == label.1 && prev.2 + 1 == label.2
            };
            if continues {
                continue;
            }
            let mut range = HashMap::new();
            if let Some(name) = label.0.to_name() {
                range.insert("S".to_string(), Object::Name(name.to_string()));
            }
            if let Some(ref prefix) = label.1 {
                range.insert("P".to_string(), Object::text_string(prefix));
            }
            if label.2 != 1 {
                range.insert(
                    "St".to_string(),
                    Object::Integer(i64::try_from(label.2).unwrap_or(i64::MAX)),
                );
            }
            nums.push(Object::Integer(j as i64));
            nums.push(Object::Dictionary(range));
        }
        Ok(Some(Object::Dictionary(HashMap::from([(
            "Nums".to_string(),
            Object::Array(nums),
        )]))))
    }

    /// §14.3.2: an edited document information dictionary carries the time
    /// it was modified. Unless the caller set `/ModDate` itself, the first
    /// save after a metadata edit stamps it; later saves of the same edit
    /// keep that stamp, so they write the same bytes.
    fn stamp_info_mod_date(&mut self) {
        // §14.5, Table 317: a page whose contents change while it carries
        // /PieceInfo is dated, and /ModDate is then required.
        if self.modified_info.is_none() && self.edits_a_page_with_piece_info() {
            self.modified_info = Some(self.get_info().unwrap_or_default());
        }
        let Some(info) = self.modified_info.as_mut() else {
            return;
        };
        let original = self.source.document_info().ok().and_then(|i| i.mod_date);
        if info.mod_date == original {
            info.mod_date = Some(crate::pdf_date::format_pdf_date_utc());
        }
    }

    /// Whether a page whose contents this session changes carries
    /// `/PieceInfo` (§14.5).
    fn edits_a_page_with_piece_info(&self) -> bool {
        let edited: HashSet<usize> = self
            .modified_content
            .keys()
            .chain(self.overlay_additions.keys())
            .chain(self.erase_regions.keys())
            .chain(self.redaction_regions.keys())
            .chain(self.redacted_content.keys())
            .chain(self.patched_content.keys())
            .chain(self.image_modifications.keys())
            .chain(self.flatten_annotations_pages.iter())
            .chain(self.flatten_forms_pages.iter())
            .chain(self.apply_redactions_pages.iter())
            .copied()
            .collect();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "any() over the set; the order it is visited in is not observable"
        )]
        for page in edited {
            let has = self
                .source
                .get_page_ref(page)
                .and_then(|r| self.source.load_object(r))
                .is_ok_and(|p| p.as_dict().is_some_and(|d| d.contains_key("PieceInfo")));
            if has {
                return true;
            }
        }
        false
    }

    /// A page whose content [`Self::set_page_content`] replaced is written
    /// with a new content stream whose marked-content ids are not the ones
    /// the structure tree names. ISO 32000-1 §14.7.4.2: a marked-content
    /// reference's "MCID ... identifies the marked-content sequence within
    /// its content stream", and nothing rebuilds the tree, so the tree would
    /// point at content that is no longer there. The document is written
    /// untagged instead: `/StructTreeRoot` is dropped and `/MarkInfo /Marked`
    /// set to false (§14.7.1, Table 321), as the content no longer follows
    /// the tagged conventions it declared. Staged in `modified_objects`.
    fn stage_untag_replaced_content(&mut self) -> Result<()> {
        if !self.structure_modified || self.modified_content.is_empty() {
            return Ok(());
        }
        let Some(catalog_ref) = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
        else {
            return Ok(());
        };
        let Some(mut catalog) = self
            .current_object(catalog_ref)
            .and_then(|c| c.as_dict().cloned())
        else {
            return Ok(());
        };
        let had_tree = catalog.remove("StructTreeRoot").is_some();
        let mark_info = catalog
            .get("MarkInfo")
            .and_then(|m| self.current_resolved(m))
            .and_then(|m| m.as_dict().cloned());
        let marked = mark_info
            .as_ref()
            .and_then(|m| m.get("Marked"))
            .is_some_and(|v| matches!(v, Object::Boolean(true)));
        if !had_tree && !marked {
            return Ok(());
        }
        if let Some(mut mark_info) = mark_info {
            mark_info.insert("Marked".to_string(), Object::Boolean(false));
            catalog.insert("MarkInfo".to_string(), Object::Dictionary(mark_info));
        }
        // PDF/UA (ISO 14289-1 §5) and PDF/A level A (ISO 19005-1 §6.8)
        // require a tagged file. A packet that still claims either now
        // claims something the file is not; the claim is the caller's to
        // withdraw, so it is reported rather than edited.
        if let Some(claims) = self.xmp_tagged_conformance_claims(&catalog) {
            self.source
                .push_structured_warning(crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::SpecViolation,
                    page: None,
                    message: format!(
                        "page content replaced through set_page_content is saved untagged, but \
                         the XMP metadata still claims {claims}, which requires a tagged file"
                    ),
                    spec_section: Some("14.8"),
                });
        }
        self.modified_objects
            .insert(catalog_ref.id, Object::Dictionary(catalog));
        Ok(())
    }

    /// The conformance claims of the catalog's XMP packet that need a tagged
    /// file: PDF/UA (`pdfuaid:part`) and PDF/A level A
    /// (`pdfaid:conformance` `A`), as the packet writes them with the usual
    /// prefixes; `None` when it makes neither.
    fn xmp_tagged_conformance_claims(&self, catalog: &HashMap<String, Object>) -> Option<String> {
        let packet = catalog
            .get("Metadata")
            .and_then(|m| self.current_resolved(m))
            .and_then(|m| m.decode_stream_data().ok())?;
        let xml = String::from_utf8_lossy(&packet);
        let mut claims = Vec::new();
        if xml.contains("pdfuaid:part") {
            claims.push("PDF/UA (pdfuaid:part)");
        }
        let level_a = ["=\"A\"", "='A'", ">A<", "=\"a\"", "='a'", ">a<"];
        if xml.match_indices("pdfaid:conformance").any(|(at, name)| {
            let rest = &xml[at + name.len()..];
            let rest = rest.trim_start();
            level_a.iter().any(|v| rest.starts_with(v))
        }) {
            claims.push("PDF/A level A (pdfaid:conformance A)");
        }
        (!claims.is_empty()).then(|| claims.join(" and "))
    }

    /// §14.3.2: when the document has an XMP packet as well as `/Info`, the
    /// edited `/Info` values and modification date are carried into it, so
    /// the two agree; the packet is edited in place and keeps every other
    /// property. Staged in `modified_objects`. An encrypted source's packet
    /// is left as it is, as the edited `/Info`'s later `/ModDate` already
    /// makes it the more recent of the two.
    fn stage_xmp_sync(&mut self) -> Result<()> {
        let Some(info) = self.modified_info.clone() else {
            return Ok(());
        };
        if self.source.is_encrypted() {
            return Ok(());
        }
        let Some(catalog_ref) = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
        else {
            return Ok(());
        };
        let Some(meta_ref) = self.current_object(catalog_ref).and_then(|c| {
            c.as_dict()
                .and_then(|d| d.get("Metadata"))
                .and_then(Object::as_reference)
        }) else {
            return Ok(());
        };
        let Some(stream) = self.current_object(meta_ref) else {
            return Ok(());
        };
        let Object::Stream { dict, .. } = &stream else {
            return Ok(());
        };
        let Ok(bytes) = stream.decode_stream_data() else {
            return Ok(());
        };
        let Ok(xml) = String::from_utf8(bytes) else {
            return Ok(());
        };
        let date = crate::pdf_date::iso_utc_from_unix_secs(
            info.parsed_mod_date()
                .map_or_else(crate::pdf_date::now_unix_secs, |d| d.unix_timestamp()),
        );
        let Some(synced) = crate::editor::xmp_sync::try_sync_xmp(
            &xml,
            &crate::editor::xmp_sync::XmpUpdate {
                title: info.title.as_deref(),
                author: info.author.as_deref(),
                subject: info.subject.as_deref(),
                keywords: info.keywords.as_deref(),
                creator: info.creator.as_deref(),
                producer: info.producer.as_deref(),
                date: &date,
            },
        ) else {
            self.source
                .push_structured_warning(crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::SpecViolation,
                    page: None,
                    message: "the XMP metadata packet's markup could not be read, so it is \
                              left as it was and no longer agrees with the edited /Info"
                        .to_string(),
                    spec_section: Some("14.3.2"),
                });
            return Ok(());
        };
        if synced == xml {
            return Ok(());
        }
        // §14.3.2 recommends the packet be left uncompressed, so it is
        // written without the filters it may have had.
        let mut dict = dict.clone();
        for key in ["Filter", "DecodeParms", "Length", "DL"] {
            dict.remove(key);
        }
        dict.insert("Type".to_string(), Object::Name("Metadata".to_string()));
        dict.insert("Subtype".to_string(), Object::Name("XML".to_string()));
        self.modified_objects.insert(
            meta_ref.id,
            Object::Stream {
                dict,
                data: synced.into_bytes().into(),
            },
        );
        Ok(())
    }

    /// A widget's `/MK` and `/BS` dictionaries, resolved (Tables 168, 189).
    fn widget_mk_bs(
        &self,
        widget: &HashMap<String, Object>,
    ) -> (Option<HashMap<String, Object>>, Option<HashMap<String, Object>>) {
        let entry = |key: &str| {
            widget
                .get(key)
                .map(|o| self.resolve_obj(o))
                .and_then(|o| o.as_dict().cloned())
        };
        (entry("MK"), entry("BS"))
    }

    /// Find the offset of the previous xref table in the original PDF.
    /// The offset of the original's last cross-reference section, when
    /// `startxref` leads to one: a table (`xref`) or a stream (an indirect
    /// object). `None` when the original's own table could not be read.
    fn readable_prev_xref(&self, bytes: &[u8]) -> Option<u64> {
        // A source whose table was rebuilt by scanning was not read through
        // its last section, however much that section looks like a table:
        // its trailer keyword may be damaged, which the update's own trailer
        // would then end, so the update must not chain to it.
        if self.source.structured_warnings().iter().any(|w| {
            matches!(w.category, crate::extractors::warnings::WarningCategory::XrefRecovery)
        }) {
            return None;
        }
        let offset = self.find_prev_xref_offset(bytes).ok()?;
        let at = bytes.get(usize::try_from(offset).ok()?..)?;
        let at = &at[at.iter().take_while(|b| b.is_ascii_whitespace()).count()..];
        let header = at
            .split(|b| *b == b'\n' || *b == b'\r')
            .next()
            .unwrap_or_default();
        let words: Vec<&[u8]> = header
            .split(u8::is_ascii_whitespace)
            .filter(|w| !w.is_empty())
            .collect();
        let is_table = at.starts_with(b"xref");
        let is_stream = words.len() >= 3
            && words[0].iter().all(u8::is_ascii_digit)
            && words[1].iter().all(u8::is_ascii_digit)
            && words[2].starts_with(b"obj");
        (is_table || is_stream).then_some(offset)
    }

    fn find_prev_xref_offset(&self, bytes: &[u8]) -> Result<u64> {
        // Search backwards from the end for "startxref"
        let search = b"startxref";
        let end = bytes.len();
        let mut pos = if end >= search.len() {
            end - search.len()
        } else {
            0
        };

        while pos > 0 {
            if bytes[pos..].starts_with(search) {
                // Found it - parse the offset that follows
                let after_keyword = pos + search.len();
                let remaining = &bytes[after_keyword..];

                // Skip whitespace and parse number
                let offset_str: String = remaining
                    .iter()
                    .skip_while(|&&b| b == b' ' || b == b'\n' || b == b'\r')
                    .take_while(|&&b| b.is_ascii_digit())
                    .map(|&b| b as char)
                    .collect();

                if let Ok(offset) = offset_str.parse::<u64>() {
                    return Ok(offset);
                }
            }
            pos = pos.saturating_sub(1);
        }

        Err(Error::InvalidPdf("Could not find startxref in original PDF".to_string()))
    }

    /// Write a full rewrite of the PDF.
    #[cfg(not(target_arch = "wasm32"))]
    fn write_full(&mut self, path: impl AsRef<Path>, options: &SaveOptions) -> Result<()> {
        self.write_file_through_temporary(path.as_ref(), |editor, writer| {
            editor.write_full_to_writer(writer, options)
        })
    }

    /// Write `bytes` as the file at `path`, as [`Self::write_full`] writes
    /// a full rewrite: through a temporary renamed into place.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn write_output_file(&mut self, path: &Path, bytes: &[u8]) -> Result<()> {
        self.write_file_through_temporary(path, |_, writer| Ok(writer.write_all(bytes)?))
    }

    /// Write the file at `path` with `write`, through a temporary beside it.
    #[cfg(not(target_arch = "wasm32"))]
    fn write_file_through_temporary(
        &mut self,
        path: &Path,
        write: impl FnOnce(&mut Self, &mut BufWriter<File>) -> Result<()>,
    ) -> Result<()> {
        // Write to a temporary beside the destination and rename it into place,
        // as qpdf does for `--replace-input`.
        //
        // `File::create` on the destination truncates it immediately, before
        // anything is known about whether the write will succeed. A failure
        // part-way — an unreadable source stream, a full disk — therefore left
        // the caller with a truncated file and no original. Saving over the
        // file you opened is the common case, so the file destroyed is usually
        // the only copy.
        //
        // The temporary is created in the destination's own directory so the
        // rename stays within one filesystem, where it is atomic; a temporary
        // under `/tmp` could land on a different device and degrade to a
        // copy-then-delete with the same truncation window it is meant to close.
        //
        // On Unix the rename leaves the source — and any other document open
        // on the file — reading the file it opened, which stays readable
        // under its open handle. Elsewhere a rename over a file held open is
        // not assured, so the source reads from memory when the destination
        // is its own file.
        #[cfg(not(unix))]
        self.source.detach_from_file_at(path)?;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let stem = path.file_name().and_then(|n| n.to_str()).unwrap_or("out");
        let tmp = dir.join(format!(".{stem}.{}.tmp", std::process::id()));

        let write_result = (|| -> Result<()> {
            let file = File::create(&tmp)?;
            let mut writer = BufWriter::new(file);
            write(self, &mut writer)?;
            // The rename must not outrun the bytes: a BufWriter dropped without
            // flushing discards its tail, and `into_inner` reports that as an
            // error rather than swallowing it.
            let file = writer
                .into_inner()
                .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
            file.sync_all()?;
            Ok(())
        })();

        if let Err(e) = write_result {
            // Leave no debris behind, and leave the destination as it was.
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }

        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            Error::Io(e)
        })
    }

    /// The source pages the edit removed: those whose index no longer
    /// appears in `page_order`.
    fn removed_source_pages(&self) -> Result<Vec<ObjectRef>> {
        let kept: std::collections::HashSet<usize> = self
            .page_order
            .iter()
            .filter_map(|&i| usize::try_from(i).ok())
            .collect();
        if kept.len() == self.page_order.len() {
            return Ok(Vec::new());
        }
        Ok(self
            .source
            .all_page_refs()?
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !kept.contains(i))
            .map(|(_, r)| r)
            .collect())
    }

    /// Everything the removed pages reach going down: their content,
    /// resources and annotations — never back up through a `/Parent` or an
    /// annotation's `/P`, which lead to the rest of the document.
    fn reached_from_removed_pages(&self, pages: &[ObjectRef]) -> std::collections::HashSet<u32> {
        let roots: Vec<Object> = pages.iter().map(|r| Object::Reference(*r)).collect();
        self.reached_downward(&roots)
    }

    /// Every source object `roots` reach going down — never back up through
    /// a `/Parent` or an annotation's `/P`.
    fn reached_downward(&self, roots: &[Object]) -> std::collections::HashSet<u32> {
        self.reached_from(roots, false)
    }

    /// Every source object `roots` reach; through `/Parent` and `/P` too
    /// when `upward`, as a save writing them follows every reference.
    fn reached_from(&self, roots: &[Object], upward: bool) -> std::collections::HashSet<u32> {
        use std::collections::{HashSet, VecDeque};
        fn traverse(obj: &Object, upward: bool, queue: &mut VecDeque<u32>) {
            let follow = |k: &String| upward || (k.as_str() != "Parent" && k.as_str() != "P");
            match obj {
                Object::Reference(r) => queue.push_back(r.id),
                Object::Array(arr) => arr.iter().for_each(|o| traverse(o, upward, queue)),
                Object::Dictionary(d) | Object::Stream { dict: d, .. } => d
                    .iter()
                    .filter(|(k, _)| follow(k))
                    .for_each(|(_, o)| traverse(o, upward, queue)),
                _ => {},
            }
        }
        let mut seen: HashSet<u32> = HashSet::new();
        let mut queue: VecDeque<u32> = VecDeque::new();
        roots.iter().for_each(|o| traverse(o, upward, &mut queue));
        while let Some(id) = queue.pop_front() {
            if !seen.insert(id) {
                continue;
            }
            if let Ok(obj) = self.source.load_object(ObjectRef { id, gen: 0 }) {
                traverse(&obj, upward, &mut queue);
            }
        }
        seen
    }

    /// Collect all object IDs reachable from the catalog root via BFS.
    ///
    /// Used by garbage collection: any source-document object not in this set is
    /// an orphan and can be omitted from the output.  Modified objects are
    /// consulted first so that references introduced by edits are honoured.
    fn collect_reachable_ids(&self) -> std::collections::HashSet<u32> {
        self.collect_reachable_ids_blocking(&std::collections::HashSet::new())
    }

    /// [`Self::collect_reachable_ids`], with `cut` taken out of the graph:
    /// nothing in it is reached, and nothing is reached only through it.
    fn collect_reachable_ids_blocking(
        &self,
        cut: &std::collections::HashSet<u32>,
    ) -> std::collections::HashSet<u32> {
        self.collect_reachable_ids_blocking_from(cut, &[])
    }

    /// [`Self::collect_reachable_ids_blocking`], with what `extra` references
    /// reached too, as if each were an object of the document.
    fn collect_reachable_ids_blocking_from(
        &self,
        cut: &std::collections::HashSet<u32>,
        extra: &[Object],
    ) -> std::collections::HashSet<u32> {
        use std::collections::{HashSet, VecDeque};

        fn traverse(obj: &Object, queue: &mut VecDeque<u32>) {
            match obj {
                Object::Reference(r) => queue.push_back(r.id),
                Object::Array(arr) => arr.iter().for_each(|o| traverse(o, queue)),
                Object::Dictionary(d) => d.values().for_each(|o| traverse(o, queue)),
                Object::Stream { dict, .. } => dict.values().for_each(|o| traverse(o, queue)),
                _ => {},
            }
        }

        let mut reachable: HashSet<u32> = HashSet::new();
        let mut queue: VecDeque<u32> = VecDeque::new();
        // A removed page is still in the source page tree this walk follows;
        // it is not in the one the save writes, so nothing is reached through it.
        let blocked: HashSet<u32> = self
            .removed_source_pages()
            .unwrap_or_default()
            .iter()
            .map(|r| r.id)
            .chain(cut.iter().copied())
            .collect();

        if let Some(r) = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|v| v.as_reference())
        {
            queue.push_back(r.id);
        }
        if let Some(r) = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Info"))
            .and_then(|v| v.as_reference())
        {
            queue.push_back(r.id);
        }
        for obj in extra {
            traverse(obj, &mut queue);
        }

        while let Some(id) = queue.pop_front() {
            if blocked.contains(&id) || !reachable.insert(id) {
                continue;
            }
            let obj = if let Some(m) = self.modified_objects.get(&id) {
                Some(m.clone())
            } else {
                self.source.load_object(ObjectRef { id, gen: 0 }).ok()
            };
            if let Some(obj) = obj {
                traverse(&obj, &mut queue);
            }
        }

        reachable
    }

    /// Load an object from `self.source` for copying into the output file,
    /// decrypting its stream data (if any) so it survives into an output
    /// with no `/Encrypt` dictionary of its own. A no-op beyond the
    /// plain load when the source isn't encrypted. Every `self.source.load_object`
    /// call in `write_full_to_writer` whose result can reach the output
    /// writer goes through this instead of the raw accessor — the one
    /// exception is `collect_reachable_ids`'s graph walk just above, which
    /// only inspects references and never emits bytes.
    fn load_source_object(&self, r: ObjectRef) -> Result<Object> {
        // A reference made from an object number alone names generation 0.
        // Strings and streams of an encrypted file are keyed with the
        // object's own generation (§7.6.2, Algorithm 1), so the object is
        // read under the generation the file gives it.
        let r = if r.gen == 0 {
            ObjectRef::new(r.id, self.source.object_generation(r.id))
        } else {
            r
        };
        let obj = self.source.load_object(r)?;
        self.source.decrypt_stream_for_copy(obj, r)
    }

    /// The page's effective `/Resources`, resolved to a dictionary, for
    /// merging new resources into. ISO 32000-1 §7.7.3.4: an inheritable
    /// attribute "may be omitted from a page object, in which case its value
    /// shall be inherited from the nearest ancestor", and a page's own entry
    /// replaces the inherited one, so a page given a dictionary of the new
    /// resources alone would lose every inherited font and image. Empty when
    /// neither the page nor an ancestor has one.
    fn effective_page_resources(&self, page: &HashMap<String, Object>) -> HashMap<String, Object> {
        let resolve = |o: &Object| match o {
            Object::Dictionary(d) => d.clone(),
            Object::Reference(r) => self
                .load_source_object(*r)
                .ok()
                .and_then(|o| o.as_dict().cloned())
                .unwrap_or_default(),
            _ => HashMap::new(),
        };
        if let Some(res) = page.get("Resources") {
            return resolve(res);
        }
        let mut node = page.get("Parent").and_then(Object::as_reference);
        let mut seen = HashSet::new();
        while let Some(r) = node {
            // A /Parent cycle, or a tree deeper than any real one.
            if !seen.insert(r.id) || seen.len() > 64 {
                break;
            }
            let Some(dict) = self.current_object(r).and_then(|o| o.as_dict().cloned()) else {
                break;
            };
            if let Some(res) = dict.get("Resources") {
                return resolve(res);
            }
            node = dict.get("Parent").and_then(Object::as_reference);
        }
        HashMap::new()
    }

    /// A source object a save copies or draws on, or `None`, reported, when it
    /// cannot be loaded: references to it resolve to null (§7.3.10), so what
    /// used it loses it. A staged modification is used in place of the source.
    fn load_for_save(&self, r: ObjectRef) -> Option<Object> {
        // A staged modification (a file associated with a form XObject, say)
        // takes the place of the source object, as in the sweep.
        if let Some(staged) = self.modified_objects.get(&r.id) {
            return Some(staged.clone());
        }
        self.load_source_object(r)
            .inspect_err(|e| {
                let message =
                    format!("object {} {} could not be loaded for the save: {e}", r.id, r.gen);
                log::warn!("{message}");
                crate::extractors::warnings::push_global_warning(
                    crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                        page: None,
                        message,
                        spec_section: Some("7.3.10"),
                    },
                );
            })
            .ok()
            // A number the file does not define reads as null: there is no
            // object to write, and a reference to it reads as null as before.
            .filter(|o| !matches!(o, Object::Null))
    }

    /// Write a full rewrite of the PDF to a generic writer.
    fn write_full_to_writer(
        &mut self,
        writer: &mut (impl Write + Seek),
        options: &SaveOptions,
    ) -> Result<()> {
        refuse_unwritable_layout(options)?;
        // The warnings describe *this* save. They were never cleared, so a
        // second save appended a second copy of every warning the first had
        // already recorded — the count doubled, and an empty vec could not be
        // told apart from "never saved". Clearing here makes `flatten_warnings`
        // mean "what the most recent save reported", which is the only reading
        // under which it is useful. This is one of the save-drift sources an earlier report
        // names.
        self.flatten_warnings.clear();
        // Before the save stamps its own /ModDate, which is not the caller's
        // change.
        self.check_certification()?;

        // A save must not mutate the editor, or saving twice with no
        // intervening edit produces two different files.
        //
        // The writer allocates object ids as it goes — for erase overlays,
        // redaction content, flattened appearances — and `next_object_id` kept
        // climbing across calls, so a second save numbered the same objects
        // differently: an overlay written as `7 0 obj` the first time came back
        // as `8 0 obj`, with `/Size` and the xref table shifted to match. Those
        // files are equally valid and not byte-equal, and a caller computing a
        // checksum with `save_to_bytes` before writing with `save` would get
        // two different documents with no indication.
        //
        // The staged state stays exactly as the caller left it — consuming it
        // would make the first and second save differ *silently*, which is
        // worse than the drift it fixes. Instead the derived state the writer
        // builds is snapshotted here and restored at the end, so every save
        // starts from identical inputs and recomputes the same answer. Applying
        // twice is a repeat of one computation rather than a second mutation.
        self.stamp_info_mod_date();
        let saved_next_object_id = self.next_object_id;
        let saved_modified_objects = self.modified_objects.clone();
        let result = self
            .stage_xmp_sync()
            .and_then(|()| self.stage_untag_replaced_content())
            .and_then(|()| self.stage_annotation_edits())
            .and_then(|()| self.stage_outline_change())
            .and_then(|()| self.stage_suspect_untagged_imports())
            .and_then(|()| self.write_full_layout(writer, options));
        self.next_object_id = saved_next_object_id;
        self.modified_objects = saved_modified_objects;
        result
    }

    /// The encryption a full rewrite with `config` writes: a new file
    /// identifier, the encryption dictionary (§7.6.1), and the handler that
    /// encrypts with the file key the dictionary was built with.
    fn save_encryption(
        config: &EncryptionConfig,
    ) -> Result<(
        (Vec<u8>, Vec<u8>),
        crate::encryption::EncryptDict,
        crate::encryption::EncryptionWriteHandler,
    )> {
        use crate::encryption::{
            generate_file_id, Algorithm, EncryptDictBuilder, EncryptionWriteHandler,
        };
        let (id1, id2) = generate_file_id();

        // Convert EncryptionAlgorithm to encryption::Algorithm
        let algorithm = match config.algorithm {
            EncryptionAlgorithm::Rc4_40 => Algorithm::RC4_40,
            EncryptionAlgorithm::Rc4_128 => Algorithm::Rc4_128,
            EncryptionAlgorithm::Aes128 => Algorithm::Aes128,
            EncryptionAlgorithm::Aes256 => Algorithm::Aes256,
        };

        // Build the encryption dictionary, keeping the file
        // encryption key it wrapped into /UE and /OE.
        let (encrypt_dict, file_key) = EncryptDictBuilder::new(algorithm)
            .user_password(config.user_password.as_bytes())
            .owner_password(config.owner_password.as_bytes())
            .permissions(config.permissions.to_bits())
            .encrypt_metadata(config.encrypt_metadata)
            .build_with_key(&id1)?;

        // Create encryption handler.
        //
        // For AES-256 (R6) the key is the one just wrapped into /UE —
        // ISO 32000-2 Algorithm 8 generates exactly one, and there is
        // nothing to re-derive. Deriving separately here produced a
        // second random key, so the file authenticated and then
        // decrypted every stream to noise. For R<=4 the key *is* a
        // derivation from the password, owner hash, permissions and
        // file id, and the handler recomputes it.
        let handler = match file_key {
            Some(key) => {
                EncryptionWriteHandler::with_file_key(key, algorithm, config.encrypt_metadata)
            },
            None => EncryptionWriteHandler::new(
                config.user_password.as_bytes(),
                &encrypt_dict.owner_password,
                encrypt_dict.permissions,
                &id1,
                algorithm,
                config.encrypt_metadata,
            )?,
        };

        Ok(((id1, id2), encrypt_dict, handler))
    }

    /// The body of [`Self::write_full_to_writer`] for the layout `options`
    /// asks for. The classic layout is written directly. For object streams
    /// or a linearized file the document is first written in the classic
    /// layout without encryption, read back, and re-laid out from its
    /// objects — encrypted then, since an object's encryption depends on
    /// where it ends up (§7.6.2: inside an object stream it is not encrypted
    /// on its own; linearized, it has a new number).
    fn write_full_layout(
        &mut self,
        writer: &mut (impl Write + Seek),
        options: &SaveOptions,
    ) -> Result<()> {
        if !options.object_streams && !options.linearize {
            return self.write_full_to_writer_inner(writer, options);
        }
        let classic = SaveOptions {
            encryption: None,
            object_streams: false,
            linearize: false,
            ..options.clone()
        };
        let mut plain = std::io::Cursor::new(Vec::new());
        self.write_full_to_writer_inner(&mut plain, &classic)?;
        let mut doc = whole_document(plain.into_inner())?;
        // The classic pass was not encrypted, so it did not declare AES-256's
        // extension level in the catalog; declare it here, as it does.
        if options
            .encryption
            .as_ref()
            .is_some_and(|c| matches!(c.algorithm, EncryptionAlgorithm::Aes256))
            && doc.version < (2, 0)
        {
            declare_aes256_extension(&mut doc)?;
        }
        let encryption = match options.encryption.as_ref() {
            Some(config) => {
                let (id, dict, handler) = Self::save_encryption(config)?;
                Some(crate::writer::whole_file::SaveEncryption {
                    dict: dict.to_object(),
                    handler,
                    id,
                })
            },
            None => None,
        };
        let bytes = if options.linearize {
            crate::writer::linearized::write_linearized(
                &doc,
                encryption.as_ref(),
                options.compress,
            )?
        } else {
            crate::writer::whole_file::write_with_object_streams(
                &doc,
                encryption.as_ref(),
                options.compress,
            )?
        };
        writer.write_all(&bytes)?;
        writer.flush()?;
        Ok(())
    }

    /// The body of [`Self::write_full_to_writer`]; see there for why the
    /// derived state is snapshotted around this call.
    fn write_full_to_writer_inner(
        &mut self,
        writer: &mut (impl Write + Seek),
        options: &SaveOptions,
    ) -> Result<()> {
        use crate::encryption::EncryptionWriteHandler;
        use flate2::{write::ZlibEncoder, Compression};

        // Fail closed rather than silently copying unreadable ciphertext
        //every stream object read from `self.source` below goes
        // through `load_source_object` to decrypt it, but that requires an
        // authenticated encryption handler. An encrypted-but-unauthenticated
        // source has no key to decrypt with at all — refuse rather than
        // write out raw source ciphertext with no /Encrypt dict, which
        // silently produces a structurally valid but unreadable PDF.
        if self.source.is_encrypted() && !self.source.is_authenticated() {
            return Err(Error::EncryptedPdf);
        }

        /// Compress a stream object with FlateDecode if it has no filter yet.
        fn compress_stream_if_raw(obj: Object) -> Object {
            match obj {
                Object::Stream { mut dict, data } => {
                    // An XMP metadata stream stays as it is: PDF/A forbids a
                    // filter on it (ISO 19005-1 §6.7.3, 19005-2 §6.6.2.1), and
                    // readers that scan a file's bytes for the packet expect
                    // it plain.
                    let metadata = dict.get("Type").and_then(|t| t.as_name()) == Some("Metadata");
                    if dict.contains_key("Filter") || metadata {
                        return Object::Stream { dict, data };
                    }
                    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
                    if std::io::Write::write_all(&mut enc, &data).is_err() {
                        return Object::Stream { dict, data };
                    }
                    match enc.finish() {
                        Ok(compressed) => {
                            dict.insert(
                                "Filter".to_string(),
                                Object::Name("FlateDecode".to_string()),
                            );
                            dict.insert(
                                "Length".to_string(),
                                Object::Integer(compressed.len() as i64),
                            );
                            Object::Stream {
                                dict,
                                data: compressed.into(),
                            }
                        },
                        Err(_) => Object::Stream { dict, data },
                    }
                },
                other => other,
            }
        }

        // Write PDF header
        let (major, minor) = self.output_version.unwrap_or_else(|| self.version());
        write!(writer, "%PDF-{}.{}\n", major, minor)?;
        // Binary marker per spec (bytes > 127 to indicate binary content)
        writer.write_all(b"%\x80\x81\x82\x83\n")?;

        let serializer = ObjectSerializer::compact();

        // Set up encryption if configured
        let (file_id, encrypt_dict, encryption_handler) = match options.encryption.as_ref() {
            Some(config) => {
                let (id, encrypt_dict, handler) = Self::save_encryption(config)?;
                (Some(id), Some(encrypt_dict), Some(handler))
            },
            None => (None, None, None),
        };

        // The generation each source object is written under. A reference
        // copied from the source (`7 2 R`) names the object by number *and*
        // generation (§7.3.10), so the definition and the cross-reference
        // entry keep the generation the source gave it; objects this save
        // adds are generation 0.
        let source_generations: HashMap<u32, u16> = self
            .source
            .all_object_ids()
            .into_iter()
            .filter_map(|id| {
                let gen = self.source.object_generation(id);
                (gen != 0).then_some((id, gen))
            })
            .collect();

        // Helper to serialize with or without encryption
        let serialize_obj = |s: &ObjectSerializer,
                             id: u32,
                             gen: u16,
                             obj: &Object,
                             handler: &Option<EncryptionWriteHandler>|
         -> Result<Vec<u8>> {
            let gen = if gen == 0 {
                source_generations.get(&id).copied().unwrap_or(0)
            } else {
                gen
            };
            // `/EncryptMetadata false` leaves the XMP metadata stream readable
            // (ISO 32000-1 Table 20).
            let clear_metadata = matches!(obj, Object::Stream { dict, .. }
                if dict.get("Type").and_then(|t| t.as_name()) == Some("Metadata"));
            if let Some(h) = handler
                .as_ref()
                .filter(|h| h.encrypt_metadata() || !clear_metadata)
            {
                s.serialize_indirect_encrypted(id, gen, obj, h)
            } else {
                Ok(s.try_serialize_indirect(id, gen, obj)?)
            }
        };

        let mut xref_entries: Vec<(u32, u64, u16, bool)> = Vec::new(); // (id, offset, gen, in_use)
        let mut written_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();

        // Object 0 is always free
        xref_entries.push((0, 65535, 65535, false));

        // Collect all objects we need to write
        let mut objects_to_write: Vec<(u32, Object)> = Vec::new();

        // Get catalog and traverse to collect all referenced objects
        let catalog = self.source.catalog()?;
        let catalog_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
            .ok_or_else(|| Error::InvalidPdf("Missing catalog reference".to_string()))?;

        // For now, do a simple copy of essential objects
        // Full implementation would do complete object traversal

        // Write encryption dictionary if encrypting (must not be encrypted itself)
        let encrypt_obj_id = if let Some(ref enc_dict) = encrypt_dict {
            let enc_id = self.allocate_object_id();
            let enc_obj = enc_dict.to_object();
            let offset = writer.stream_position()?;
            // Encryption dict is NOT encrypted
            let bytes = serializer.try_serialize_indirect(enc_id, 0, &enc_obj)?;
            writer.write_all(&bytes)?;
            xref_entries.push((enc_id, offset, 0, true));
            Some(enc_id)
        } else {
            None
        };

        // A removed page takes its form fields out of the form, and nothing
        // that only it reaches — its content, its annotations — is written:
        // the sweep below writes every source object it is not told to skip.
        let removed_pages = self.removed_source_pages()?;
        // Nor is anything left that leads to it: outline items, named
        // destinations, the open action, structure elements; and page labels
        // follow the pages that remain.
        if !removed_pages.is_empty() {
            let removed: HashSet<u32> = removed_pages.iter().map(|r| r.id).collect();
            self.prune_removed_page_references(&removed)?;
        }
        let mut removed_page_orphans: HashSet<u32> = HashSet::new();
        // The intermediate `/Pages` nodes of a multi-level source tree: the
        // rewritten tree is flat, so they are in no `/Kids` array.
        let mut flattened_page_nodes: HashSet<u32> = HashSet::new();
        // The source outline's items when the caller replaced or removed it:
        // nothing leads to them, so they are not written.
        let replaced_outline: HashSet<u32> = if self.outline_change.is_some() {
            self.source_outline_ids()
        } else {
            HashSet::new()
        };
        if !removed_pages.is_empty() {
            let mut widgets = Vec::new();
            for page in &removed_pages {
                let Ok(page_obj) = self.source.load_object(*page) else {
                    continue;
                };
                let annots = match page_obj.as_dict().and_then(|d| d.get("Annots")) {
                    Some(Object::Array(a)) => a.clone(),
                    Some(Object::Reference(r)) => self
                        .source
                        .load_object(*r)?
                        .as_array()
                        .cloned()
                        .unwrap_or_default(),
                    _ => Vec::new(),
                };
                for annot in annots {
                    let Some(r) = annot.as_reference() else {
                        continue;
                    };
                    let Ok(obj) = self.source.load_object(r) else {
                        continue;
                    };
                    let Some(d) = obj.as_dict() else {
                        continue;
                    };
                    if d.get("Subtype").and_then(|t| t.as_name()) == Some("Widget") {
                        // A widget with a /T of its own is a field, still
                        // listed in its parent's /Kids (§12.7.3.1).
                        let parent = d.get("Parent").and_then(|p| p.as_reference());
                        widgets.push((r, parent));
                    }
                }
            }
            let leaving = self.remove_widgets_from_form(&widgets)?;
            removed_page_orphans.extend(leaving.iter().map(|r| r.id));
            let kept = self.collect_reachable_ids();
            removed_page_orphans.extend(
                self.reached_from_removed_pages(&removed_pages)
                    .into_iter()
                    .filter(|id| !kept.contains(id)),
            );
        }

        // Write catalog (possibly modified)
        let mut catalog_obj = self
            .modified_objects
            .get(&catalog_ref.id)
            .cloned()
            .unwrap_or(catalog);

        // Remove or rebuild AcroForm after form flattening
        if self.remove_acroform {
            // All pages flattened — drop the entire AcroForm
            if let Some(catalog_dict) = catalog_obj.as_dict() {
                let mut new_catalog = catalog_dict.clone();
                new_catalog.remove("AcroForm");
                catalog_obj = Object::Dictionary(new_catalog);
            }
        } else if !self.flatten_forms_pages.is_empty() {
            // Partial flatten — rebuild AcroForm keeping only fields whose widgets
            // remain on non-flattened pages (ISO 32000-1 §12.7.2).
            if let Some(catalog_dict) = catalog_obj.as_dict() {
                if let Some(rebuilt) = self.rebuild_partial_acroform(catalog_dict)? {
                    let mut new_catalog = catalog_dict.clone();
                    new_catalog.insert("AcroForm".to_string(), rebuilt);
                    catalog_obj = Object::Dictionary(new_catalog);
                }
            }
        }

        // Pre-allocate form field IDs and build AcroForm if we have form field changes
        // Stores: (page_index, object_id, wrapper, is_root_field)
        let mut all_form_field_data: Vec<(usize, u32, FormFieldWrapper, bool)> = Vec::new();
        // Map field name -> allocated ObjectRef (for parent/child linking)
        let mut field_name_to_ref: HashMap<String, ObjectRef> = HashMap::new();

        if self.acroform_modified && !self.remove_acroform {
            // Existing (already-in-document) modified fields are updated IN
            // PLACE: load the original field/widget object, override /V (and
            // /AS for buttons), and stage it in `modified_objects` so the graph
            // copy re-emits it with its full dictionary intact. This is
            // essential for a *merged* field+widget — where the field dict IS
            // the widget annotation (ISO 32000-1 §12.7.4.1): allocating a fresh
            // object for it instead would strand a bare `<< /FT /V >>` (no
            // /T, /Subtype, /Rect) and leave the real widget with an empty
            // value, and sets /NeedAppearances where a widget is left without /AP.
            self.flush_form_fields_to_modified_objects()?;

            // For an *inline* AcroForm the flush above sets
            // /NeedAppearances true by re-writing the catalog into
            // `modified_objects`, but `catalog_obj` was snapshotted before the
            // flush — so without this the patch is silently dropped and viewers
            // honour the field's pre-existing empty /AP /N over /DA, rendering
            // the field blank (ISO 32000-1 §12.7.3.3, Table 226 — AP takes
            // precedence over DA). Re-adopt the patched catalog. Guarded to the
            // pure-fill case: the flatten branches above already rebuild the
            // catalog's AcroForm in-place (and must not be clobbered), and the
            // new-fields branch below emits an AcroForm with NeedAppearances via
            // AcroFormBuilder.
            if !self.remove_acroform && self.flatten_forms_pages.is_empty() {
                if let Some(patched) = self.modified_objects.get(&catalog_ref.id) {
                    catalog_obj = patched.clone();
                }
            }

            // Only genuinely NEW fields need freshly-allocated objects plus
            // /Fields and /Annots entries. Existing fields keep their object
            // ids and their place in /Fields/Annots (updated in place above).
            let mut all_wrappers: Vec<_> = self
                .modified_form_fields
                .values()
                .filter(|w| w.is_new())
                .cloned()
                .collect();

            // Sort: parent-only fields first, then terminal fields
            // This ensures parents get IDs before children that reference them
            all_wrappers.sort_by(|a, b| {
                let a_parent = a.is_parent_only();
                let b_parent = b.is_parent_only();
                // Parents first, then by name for deterministic ordering
                match (a_parent, b_parent) {
                    (true, false) => std::cmp::Ordering::Less,
                    (false, true) => std::cmp::Ordering::Greater,
                    _ => a.name().cmp(b.name()),
                }
            });

            // First pass: allocate IDs for all fields
            for wrapper in &all_wrappers {
                let field_id = self.allocate_object_id();
                let field_ref = ObjectRef::new(field_id, 0);
                field_name_to_ref.insert(wrapper.name().to_string(), field_ref);
            }

            // Second pass: build field data with parent/child references resolved
            for mut wrapper in all_wrappers {
                let field_id = field_name_to_ref
                    .get(wrapper.name())
                    .map(|r| r.id)
                    .unwrap_or_else(|| self.allocate_object_id());

                // Set parent reference if this is a child field
                if let Some(parent_name) = wrapper.parent_name() {
                    if let Some(&parent_ref) = field_name_to_ref.get(parent_name) {
                        wrapper.set_parent_ref(parent_ref);
                    }
                }

                // Determine if this is a root field (no parent, goes in AcroForm /Fields)
                let is_root = wrapper.parent_name().is_none();

                all_form_field_data.push((wrapper.page_index(), field_id, wrapper, is_root));
            }

            // Update parent wrappers with child references
            // Build a map of parent -> children
            let mut parent_children: HashMap<String, Vec<ObjectRef>> = HashMap::new();
            for (_, field_id, wrapper, _) in &all_form_field_data {
                if let Some(parent_name) = wrapper.parent_name() {
                    parent_children
                        .entry(parent_name.to_string())
                        .or_default()
                        .push(ObjectRef::new(*field_id, 0));
                }
            }

            // Add child refs to parent wrappers
            for (_, _, wrapper, _) in &mut all_form_field_data {
                if let Some(children) = parent_children.get(wrapper.name()) {
                    for &child_ref in children {
                        wrapper.add_child_ref(child_ref);
                    }
                }
            }

            // Build AcroForm dictionary if we have fields
            if !all_form_field_data.is_empty() {
                use crate::writer::AcroFormBuilder;

                // §12.7.2, Table 218: the document's own form dictionary is
                // kept, with every entry it has (/SigFlags, /CO, /XFA, /Q,
                // /DA, …), whether it is inline or an object of its own; the
                // new root fields join its /Fields, and the fonts the new
                // fields need join its /DR next to the fonts the existing
                // fields' /DA strings name.
                let mut acroform = self.current_acroform().unwrap_or_default();
                let mut fields: Vec<Object> = acroform
                    .get("Fields")
                    .map(|f| self.resolve_obj(f))
                    .and_then(|f| f.as_array().cloned())
                    .unwrap_or_default();
                for (_, field_id, _, is_root) in &all_form_field_data {
                    if *is_root {
                        fields.push(Object::Reference(ObjectRef::new(*field_id, 0)));
                    }
                }
                acroform.insert("Fields".to_string(), Object::Array(fields));

                let mut defaults = AcroFormBuilder::new().build_with_resources();
                let mut dr = acroform
                    .get("DR")
                    .map(|d| self.resolve_obj(d))
                    .and_then(|d| d.as_dict().cloned())
                    .unwrap_or_default();
                if let Some(Object::Dictionary(new_dr)) = defaults.remove("DR") {
                    #[expect(
                        clippy::iter_over_hash_type,
                        reason = "entries are inserted into a map; the order they are visited in is not observable"
                    )]
                    for (category, entries) in new_dr {
                        let Object::Dictionary(entries) = entries else {
                            continue;
                        };
                        let mut merged = dr
                            .get(&category)
                            .map(|c| self.resolve_obj(c))
                            .and_then(|c| c.as_dict().cloned())
                            .unwrap_or_default();
                        #[expect(
                            clippy::iter_over_hash_type,
                            reason = "entries are inserted into a map; the order they are visited in is not observable"
                        )]
                        for (name, value) in entries {
                            merged.entry(name).or_insert(value);
                        }
                        dr.insert(category, Object::Dictionary(merged));
                    }
                }
                acroform.insert("DR".to_string(), Object::Dictionary(dr));
                #[expect(
                    clippy::iter_over_hash_type,
                    reason = "entries are inserted into a map; the order they are visited in is not observable"
                )]
                for (key, value) in defaults {
                    if key != "Fields" {
                        acroform.entry(key).or_insert(value);
                    }
                }
                // The new fields have no appearance streams yet.
                acroform.insert("NeedAppearances".to_string(), Object::Boolean(true));

                // Update catalog to include AcroForm
                if let Some(catalog_dict) = catalog_obj.as_dict() {
                    let mut new_catalog = catalog_dict.clone();
                    new_catalog.insert("AcroForm".to_string(), Object::Dictionary(acroform));
                    catalog_obj = Object::Dictionary(new_catalog);
                }
            }
        }

        // Write embedded files and update catalog if any files are pending
        let mut embedded_file_refs: Vec<(String, ObjectRef)> = Vec::new();
        // Saving leaves the queue as it is: a second save writes the files
        // again.
        let mut embedded_files = self.embedded_files.clone();
        // Files tied to a page are written with the document's and follow
        // them: only the first `document_file_count` go in the name tree and
        // the catalog's /AF.
        let document_file_count = embedded_files.len();
        // A file tied to a page that has since left the document has no page
        // to list it, and embedding it would leave it unreachable: skipped.
        let kept_pages = self.output_source_indices();
        let page_files: Vec<(usize, crate::writer::EmbeddedFile)> = self
            .page_associated_files
            .iter()
            .filter(|(page, file)| {
                let kept = kept_pages.contains(page);
                if !kept {
                    log::warn!(
                        "file '{}' was associated with source page {}, which is no longer in \
                         the document; it is not embedded",
                        file.name,
                        page
                    );
                }
                kept
            })
            .cloned()
            .collect();
        let page_file_targets: Vec<usize> = page_files.iter().map(|(p, _)| *p).collect();
        embedded_files.extend(page_files.into_iter().map(|(_, f)| f));
        // Files tied to other objects follow the page files.
        let object_file_targets: Vec<ObjectRef> = self
            .object_associated_files
            .iter()
            .map(|(target, _)| *target)
            .collect();
        embedded_files.extend(self.object_associated_files.iter().map(|(_, f)| f.clone()));
        if !embedded_files.is_empty() {
            for file in &embedded_files {
                // Allocate IDs for embedded file stream and filespec
                let stream_id = self.allocate_object_id();
                let filespec_id = self.allocate_object_id();

                // Build and write embedded file stream
                let stream_dict = file.build_stream_dict();
                let stream_obj = Object::Stream {
                    dict: stream_dict,
                    data: file.data.clone().into(),
                };
                let offset = writer.stream_position()?;
                let bytes =
                    serialize_obj(&serializer, stream_id, 0, &stream_obj, &encryption_handler)?;
                writer.write_all(&bytes)?;
                xref_entries.push((stream_id, offset, 0, true));

                // Build and write filespec dictionary
                let stream_ref = ObjectRef {
                    id: stream_id,
                    gen: 0,
                };
                let filespec_dict = file.build_filespec(stream_ref);
                let filespec_obj = Object::Dictionary(filespec_dict);
                let offset = writer.stream_position()?;
                let bytes =
                    serialize_obj(&serializer, filespec_id, 0, &filespec_obj, &encryption_handler)?;
                writer.write_all(&bytes)?;
                xref_entries.push((filespec_id, offset, 0, true));

                embedded_file_refs.push((
                    file.name.clone(),
                    ObjectRef {
                        id: filespec_id,
                        gen: 0,
                    },
                ));
            }

            // Update catalog with Names/EmbeddedFiles
            if let Some(catalog_dict) = catalog_obj.as_dict().filter(|_| document_file_count > 0) {
                let mut new_catalog = catalog_dict.clone();

                // The catalog's /Names holds every name tree of the document
                // (§7.7.4, Table 31) and is usually indirect: resolve it, so
                // /Dests, /JavaScript and the rest are kept, not replaced by a
                // dictionary holding the new files alone.
                let mut names_dict = match new_catalog.get("Names") {
                    Some(Object::Dictionary(d)) => d.clone(),
                    Some(Object::Reference(r)) => self
                        .source
                        .load_object(*r)
                        .ok()
                        .and_then(|o| o.as_dict().cloned())
                        .unwrap_or_default(),
                    _ => HashMap::new(),
                };

                // The files already embedded stay: the new ones join the
                // existing tree's entries (a new name replaces an old one of
                // the same name), sorted by key as a name tree is (§7.9.6).
                let mut entries: Vec<(Vec<u8>, Object)> = Vec::new();
                if let Some(tree) = names_dict.get("EmbeddedFiles") {
                    let mut visited = std::collections::HashSet::new();
                    Self::collect_name_tree(&self.source, tree, 0, &mut visited, &mut entries);
                }
                for (name, ref_) in embedded_file_refs.iter().take(document_file_count) {
                    // The file's name as a text string (§7.9.2.2), as
                    // readers show it, not its UTF-8 bytes.
                    let key = crate::object::encode_pdf_text_string(name);
                    entries.retain(|(k, _)| *k != key);
                    entries.push((key, Object::Reference(*ref_)));
                }
                entries.sort_by(|a, b| a.0.cmp(&b.0));
                let mut names_array = Vec::with_capacity(entries.len() * 2);
                for (key, value) in entries {
                    names_array.push(Object::String(key));
                    names_array.push(value);
                }

                let mut embedded_files_dict = HashMap::new();
                embedded_files_dict.insert("Names".to_string(), Object::Array(names_array));
                names_dict
                    .insert("EmbeddedFiles".to_string(), Object::Dictionary(embedded_files_dict));
                new_catalog.insert("Names".to_string(), Object::Dictionary(names_dict));

                // PDF 2.0 §14.13: a file is associated with the document by
                // the catalog's `/AF` array of file specifications, and its
                // `/AFRelationship` says how; the relationship alone
                // associates it with nothing.
                let associated: Vec<Object> = embedded_files
                    .iter()
                    .zip(&embedded_file_refs)
                    .take(document_file_count)
                    .filter(|(file, _)| file.af_relationship.is_some())
                    .map(|(_, (_, spec))| Object::Reference(*spec))
                    .collect();
                if !associated.is_empty() {
                    let mut af = match new_catalog.get("AF") {
                        Some(Object::Array(a)) => a.clone(),
                        Some(Object::Reference(r)) => match self.source.load_object(*r)? {
                            Object::Array(a) => a,
                            other => {
                                return Err(Error::InvalidPdf(format!(
                                    "the catalog's /AF is a {}, not an array",
                                    other.type_name()
                                )))
                            },
                        },
                        _ => Vec::new(),
                    };
                    af.extend(associated);
                    new_catalog.insert("AF".to_string(), Object::Array(af));
                }

                catalog_obj = Object::Dictionary(new_catalog);
            }
        }
        // The file specifications each page's /AF array gains.
        let mut page_af_refs: HashMap<usize, Vec<ObjectRef>> = HashMap::new();
        for (page, (_, spec)) in page_file_targets
            .iter()
            .zip(embedded_file_refs.iter().skip(document_file_count))
        {
            page_af_refs.entry(*page).or_default().push(*spec);
        }

        // The files tied to other objects: each object's /AF array gains the
        // file specifications, staged for the sweep that writes the source's
        // objects.
        let object_specs_start = document_file_count + page_file_targets.len();
        // A second save starts from the objects as they were before the first
        // one gave them their /AF entries.
        for target in &object_file_targets {
            match self.object_af_baseline.get(&target.id) {
                Some(Some(before)) => {
                    self.modified_objects.insert(target.id, before.clone());
                },
                Some(None) => {
                    self.modified_objects.remove(&target.id);
                },
                None => {
                    let before = self.modified_objects.get(&target.id).cloned();
                    self.object_af_baseline.insert(target.id, before);
                },
            }
        }
        for (target, (_, spec)) in object_file_targets
            .iter()
            .zip(embedded_file_refs.iter().skip(object_specs_start))
        {
            let Some(object) = self.current_object(*target) else {
                continue;
            };
            // The object may have been staged as something else since the
            // file was associated: the refusal is made again where the /AF
            // is written, so it cannot be bypassed.
            if let Some(dict) = match &object {
                Object::Dictionary(d) => Some(d),
                Object::Stream { dict, .. } => Some(dict),
                _ => None,
            } {
                if let Some(reason) = self.af_target_refusal(*target, dict) {
                    return Err(Error::InvalidOperation(format!(
                        "object {} {} R cannot take an /AF entry: {reason}",
                        target.id, target.gen
                    )));
                }
            }
            let existing_af = |dict: &HashMap<String, Object>| -> Result<Vec<Object>> {
                match dict.get("AF") {
                    Some(Object::Array(a)) => Ok(a.clone()),
                    Some(Object::Reference(r)) => match self.source.load_object(*r)? {
                        Object::Array(a) => Ok(a),
                        other => Err(Error::InvalidPdf(format!(
                            "the object's /AF is a {}, not an array",
                            other.type_name()
                        ))),
                    },
                    _ => Ok(Vec::new()),
                }
            };
            let updated = match object {
                Object::Dictionary(mut d) => {
                    let mut af = existing_af(&d)?;
                    af.push(Object::Reference(*spec));
                    d.insert("AF".to_string(), Object::Array(af));
                    Object::Dictionary(d)
                },
                Object::Stream { mut dict, data } => {
                    let mut af = existing_af(&dict)?;
                    af.push(Object::Reference(*spec));
                    dict.insert("AF".to_string(), Object::Array(af));
                    Object::Stream { dict, data }
                },
                _ => continue,
            };
            self.modified_objects.insert(target.id, updated);
        }

        // AES-256 (R6) is ISO 32000-2 encryption; a file declaring an
        // earlier version names it as Adobe's extension level 8 to
        // 1.7 (§7.12), as Acrobat and qpdf write it.
        let aes256 = options
            .encryption
            .as_ref()
            .is_some_and(|c| matches!(c.algorithm, EncryptionAlgorithm::Aes256));
        if aes256 && self.output_version.unwrap_or_else(|| self.version()) < (2, 0) {
            if let Some(catalog_dict) = catalog_obj.as_dict() {
                let mut new_catalog = catalog_dict.clone();
                let mut extensions = match new_catalog.get("Extensions") {
                    Some(e) => match self.source.resolve_object(e) {
                        Ok(Object::Dictionary(d)) => d,
                        _ => HashMap::new(),
                    },
                    None => HashMap::new(),
                };
                extensions.insert(
                    "ADBE".to_string(),
                    Object::Dictionary(HashMap::from([
                        ("BaseVersion".to_string(), Object::Name("1.7".to_string())),
                        ("ExtensionLevel".to_string(), Object::Integer(8)),
                    ])),
                );
                new_catalog.insert("Extensions".to_string(), Object::Dictionary(extensions));
                catalog_obj = Object::Dictionary(new_catalog);
            }
        }
        // §12.7.2: the fields of merged pages' widgets join the form, unless
        // the form is being removed.
        let merged_fields: Vec<Object> = self
            .merged_pages
            .iter()
            .flat_map(|p| p.form_fields.iter())
            .map(|r| Object::Reference(*r))
            .collect();
        if !merged_fields.is_empty() && !self.remove_acroform {
            if let Some(catalog_dict) = catalog_obj.as_dict() {
                let mut new_catalog = catalog_dict.clone();
                let mut acroform = match new_catalog.get("AcroForm") {
                    Some(Object::Reference(r)) => match self.modified_objects.get(&r.id) {
                        Some(o) => o.as_dict().cloned(),
                        None => self.resolve_obj(&Object::Reference(*r)).as_dict().cloned(),
                    },
                    Some(other) => other.as_dict().cloned(),
                    None => None,
                }
                .unwrap_or_default();
                let mut fields: Vec<Object> = acroform
                    .get("Fields")
                    .map(|f| self.resolve_obj(f))
                    .and_then(|f| f.as_array().cloned())
                    .unwrap_or_default();
                for field in merged_fields {
                    if !fields.contains(&field) {
                        fields.push(field);
                    }
                }
                acroform.insert("Fields".to_string(), Object::Array(fields));
                new_catalog.insert("AcroForm".to_string(), Object::Dictionary(acroform));
                catalog_obj = Object::Dictionary(new_catalog);
            }
        }
        // §8.11.4: the optional content groups merged pages brought along
        // join the document's, in its default configuration's state.
        let mut merged_layers: Vec<(ObjectRef, bool)> = Vec::new();
        for (layer, off) in self.merged_pages.iter().flat_map(|p| p.layers.iter()) {
            if !merged_layers.iter().any(|(l, _)| l == layer) {
                merged_layers.push((*layer, *off));
            }
        }
        if !merged_layers.is_empty() {
            if let Some(catalog_dict) = catalog_obj.as_dict() {
                let mut new_catalog = catalog_dict.clone();
                let resolved = |o: &Object| match o {
                    Object::Reference(r) => match self.modified_objects.get(&r.id) {
                        Some(m) => m.clone(),
                        None => self.resolve_obj(o),
                    },
                    other => other.clone(),
                };
                let mut oc = new_catalog
                    .get("OCProperties")
                    .map(resolved)
                    .and_then(|o| o.as_dict().cloned())
                    .unwrap_or_default();
                let mut ocgs: Vec<Object> = oc
                    .get("OCGs")
                    .map(resolved)
                    .and_then(|o| o.as_array().cloned())
                    .unwrap_or_default();
                let mut d = oc
                    .get("D")
                    .map(resolved)
                    .and_then(|o| o.as_dict().cloned())
                    .unwrap_or_default();
                let base_off = d.get("BaseState").and_then(Object::as_name) == Some("OFF");
                let array = |d: &HashMap<String, Object>, key: &str| -> Vec<Object> {
                    d.get(key)
                        .map(resolved)
                        .and_then(|o| o.as_array().cloned())
                        .unwrap_or_default()
                };
                let (mut on, mut off, mut order) =
                    (array(&d, "ON"), array(&d, "OFF"), array(&d, "Order"));
                for (layer, is_off) in merged_layers {
                    let r = Object::Reference(layer);
                    if ocgs.contains(&r) {
                        continue;
                    }
                    ocgs.push(r.clone());
                    order.push(r.clone());
                    match (base_off, is_off) {
                        (false, true) => off.push(r),
                        (true, false) => on.push(r),
                        _ => {},
                    }
                }
                oc.insert("OCGs".to_string(), Object::Array(ocgs));
                for (key, list) in [("ON", on), ("OFF", off), ("Order", order)] {
                    if !list.is_empty() {
                        d.insert(key.to_string(), Object::Array(list));
                    }
                }
                oc.insert("D".to_string(), Object::Dictionary(d));
                new_catalog.insert("OCProperties".to_string(), Object::Dictionary(oc));
                catalog_obj = Object::Dictionary(new_catalog);
            }
        }
        // After every other change to the catalog (a later step may re-adopt a
        // staged copy), so nothing puts the entries back.
        self.drop_usage_rights(&mut catalog_obj);
        let offset = writer.stream_position()?;
        let bytes =
            serialize_obj(&serializer, catalog_ref.id, 0, &catalog_obj, &encryption_handler)?;
        writer.write_all(&bytes)?;
        xref_entries.push((catalog_ref.id, offset, 0, true));

        // Pre-allocate IDs for merged pages so we can include them in the Pages tree
        let merged_page_count = self.merged_pages.len();
        let mut merged_page_ids: Vec<u32> = Vec::with_capacity(merged_page_count);
        for i in 0..merged_page_count {
            let id = match self.merged_pages[i].page_id {
                Some(id) => id,
                None => self.allocate_object_id(),
            };
            merged_page_ids.push(id);
        }

        // The marked-content wrappers of pages that came in without structure
        // (`stage_suspect_untagged_imports`): a prefix and a suffix stream.
        let tagged = self.document_claims_tagging();
        let mut suspect_wrappers: Vec<Option<(u32, u32)>> = Vec::with_capacity(merged_page_count);
        for i in 0..merged_page_count {
            suspect_wrappers.push(
                if tagged && self.merged_page_lacks_structure(&self.merged_pages[i]) {
                    Some((self.allocate_object_id(), self.allocate_object_id()))
                } else {
                    None
                },
            );
        }

        // Get and write pages tree
        if let Some(catalog_dict) = catalog_obj.as_dict() {
            if let Some(pages_ref) = catalog_dict.get("Pages").and_then(|p| p.as_reference()) {
                let pages_obj = self.load_source_object(pages_ref)?;

                // Rebuild Pages tree: filter by page_order, reorder, append merged pages
                // Source indices the tree counts but holds no page for.
                let mut dropped_slots: HashSet<usize> = HashSet::new();
                let final_pages_obj = if let Some(pages_dict) = pages_obj.as_dict() {
                    let mut new_pages_dict = pages_dict.clone();

                    // The slots of the tree as the reader numbers them: by
                    // `/Count`, as `get_page` does, so slot `i` here is the
                    // page `i` the reader serves. A slot the tree counts and
                    // holds nothing for is `None`. One walk.
                    let slots = self.source.page_ref_slots()?;
                    let named: HashSet<ObjectRef> = slots.iter().flatten().copied().collect();
                    // The pages a scan of the file finds, which is where the
                    // reader turns for a slot the tree cannot give; scanned
                    // once, and only when a slot needs it.
                    let mut scanned: Option<Vec<(ObjectRef, Object)>> = None;
                    let mut stale_slots = 0usize;

                    // Build visible kids in page_order sequence
                    // page_order contains original leaf-page indices; -1 means removed
                    let mut kids: Vec<Object> = Vec::new();
                    for &order in &self.page_order {
                        if order < 0 {
                            continue;
                        }
                        let idx = order as usize;
                        let Some(page_ref) = slots.get(idx).copied().flatten() else {
                            // The tree counts this slot and holds no page for
                            // it. The reader serves the page a scan finds for
                            // the index, if any. A page that is also written
                            // in another slot, or none at all, loses nothing
                            // when the slot is dropped, which repairs a stale
                            // `/Count`; a page written nowhere else would be
                            // lost, so the save refuses.
                            let found =
                                scanned.get_or_insert_with(|| self.source.pages_by_scanning(None));
                            if let Some((scanned_ref, _)) = found.get(idx) {
                                if !named.contains(scanned_ref) {
                                    return Err(Error::InvalidPdf(format!(
                                        "page {idx} opens as object {scanned_ref}, found by \
                                         scanning the file, which is not a page of the page \
                                         tree; the page tree cannot be written"
                                    )));
                                }
                            }
                            dropped_slots.insert(idx);
                            stale_slots += 1;
                            continue;
                        };
                        let kid = match self.modified_objects.get(&page_ref.id) {
                            Some(staged) => staged.clone(),
                            None => self.load_source_object(page_ref)?,
                        };
                        // A kid whose `/Type` names something other than
                        // `/Page` is not a page (Table 30); writing it as the
                        // page would save a different one.
                        if let Some(kind) = kid
                            .as_dict()
                            .and_then(|d| self.source.entry_name(d, "Type"))
                        {
                            if kind != "Page" {
                                return Err(Error::InvalidPdf(format!(
                                    "page {idx} of the page tree is object {page_ref}, a \
                                     /{kind}, which is not a page; the page tree cannot be \
                                     written"
                                )));
                            }
                        }
                        // The kid written must be the page the reader opens
                        // for this index. A source kid and that page agree on
                        // every entry of the kid, and the page has no entry
                        // the kid lacks but the four it inherits (§7.7.3.4).
                        // A kid that is not a dictionary (a missing object is
                        // null, §7.3.10) keeps its slot only while the reader
                        // opens nothing there. A staged kid carries this
                        // editor's own changes.
                        if !self.modified_objects.contains_key(&page_ref.id) {
                            if let Ok(read) = self.source.get_page(idx) {
                                let same = match (kid.as_dict(), read.as_dict()) {
                                    (Some(kid_dict), Some(read_dict)) => {
                                        kid_dict.iter().all(|(k, v)| read_dict.get(k) == Some(v))
                                            && read_dict.keys().all(|k| {
                                                kid_dict.contains_key(k)
                                                    || INHERITABLE_PAGE_KEYS.contains(&k.as_str())
                                            })
                                    },
                                    _ => false,
                                };
                                if !same {
                                    return Err(Error::InvalidPdf(format!(
                                        "page {idx} reads as a page other than the page tree's \
                                         kid {page_ref}, a {}; the page tree cannot be written",
                                        kid.type_name()
                                    )));
                                }
                            }
                        }
                        kids.push(Object::Reference(page_ref));
                    }
                    if stale_slots > 0 {
                        let first = dropped_slots.iter().min().copied().unwrap_or(0);
                        let message = format!(
                            "page tree counts {stale_slots} page slot(s) it holds no page for \
                             (the first at index {first}); the saved tree leaves them out"
                        );
                        log::warn!("{message}");
                        self.source
                            .push_structured_warning(crate::extractors::warnings::Warning {
                                category:
                                    crate::extractors::warnings::WarningCategory::SpecViolation,
                                page: Some(first),
                                message: message.clone(),
                                spec_section: Some("7.7.3.2"),
                            });
                        self.flatten_warnings.push(message);
                    }

                    // Append merged page refs
                    for &page_id in &merged_page_ids {
                        kids.push(Object::Reference(ObjectRef::new(page_id, 0)));
                    }

                    new_pages_dict.insert("Kids".to_string(), Object::Array(kids.clone()));
                    new_pages_dict.insert("Count".to_string(), Object::Integer(kids.len() as i64));

                    Object::Dictionary(new_pages_dict)
                } else {
                    // Written as found, a root that is not a dictionary is a
                    // file with no pages, though the reader may have reached
                    // some by scanning; the save refuses, as it does for a
                    // tree it cannot walk, rather than drop them.
                    return Err(Error::InvalidPdf(format!(
                        "the page tree root {pages_ref} is {}, not a dictionary; the page tree \
                         cannot be written",
                        pages_obj.type_name()
                    )));
                };

                let offset = writer.stream_position()?;
                let bytes = serialize_obj(
                    &serializer,
                    pages_ref.id,
                    0,
                    &final_pages_obj,
                    &encryption_handler,
                )?;
                writer.write_all(&bytes)?;
                xref_entries.push((pages_ref.id, offset, 0, true));

                // The leaves hang from the root in the tree written here. What
                // they inherited from the nodes between (§7.7.3.4) is written
                // onto them, and those nodes are not written.
                flattened_page_nodes = self.intermediate_page_nodes(pages_ref);
                let source_leaves: HashMap<u32, usize> = self
                    .source
                    .all_page_refs()?
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (r.id, i))
                    .collect();

                // Write individual pages (use final_pages_obj which includes merged pages)
                if let Some(pages_dict) = final_pages_obj.as_dict() {
                    if let Some(kids) = pages_dict.get("Kids").and_then(|k| k.as_array()) {
                        // Build a mapping: output loop position → original source page index.
                        // After select_pages() the page_order may differ from 0..n, so all
                        // per-page HashMaps (modified_content, modified_annotations, …) must
                        // be keyed by the original source index, not the output position.
                        let source_indices: Vec<usize> = self
                            .page_order
                            .iter()
                            .filter(|&&i| i >= 0)
                            .map(|&i| i as usize)
                            .filter(|i| !dropped_slots.contains(i))
                            .collect();
                        let source_page_count = source_indices.len();

                        let mut page_index = 0;
                        for kid in kids {
                            if let Some(page_ref) = kid.as_reference() {
                                // A staged page (a sanitize pass) wins over the
                                // source, as it does in the sweep below: the
                                // page is written here, and the sweep skips it.
                                let page_obj = match self.modified_objects.get(&page_ref.id) {
                                    Some(staged) => staged.clone(),
                                    None => self.load_source_object(page_ref)?,
                                };
                                let page_obj = match source_leaves.get(&page_ref.id) {
                                    Some(&leaf) => {
                                        self.attach_page_to_root(page_obj, leaf, pages_ref)?
                                    },
                                    None => page_obj,
                                };

                                // Resolve the original source page index for all HashMap lookups.
                                // Merged pages (appended after source pages) use the loop counter.
                                let source_page_index = if page_index < source_page_count {
                                    source_indices[page_index]
                                } else {
                                    page_index
                                };

                                // Check if we have erase overlays for this page
                                let has_erase_overlay =
                                    self.erase_regions.contains_key(&source_page_index);
                                let erase_overlay_id = if has_erase_overlay {
                                    Some(self.allocate_object_id())
                                } else {
                                    None
                                };

                                // Check if we have new annotations to add for this page
                                let new_annotation_count = self
                                    .modified_annotations
                                    .get(&source_page_index)
                                    .map(|anns| anns.iter().filter(|a| a.is_new()).count())
                                    .unwrap_or(0);
                                let new_annotation_ids: Vec<u32> = (0..new_annotation_count)
                                    .map(|_| self.allocate_object_id())
                                    .collect();
                                // Sound, movie, screen and 3D annotations, and a link
                                // that plays a sound, point at objects of their own
                                // (§12.5.6.16 to §12.5.6.18, §13.6.2): each gets ids.
                                let referenced_counts: Vec<usize> = self
                                    .modified_annotations
                                    .get(&source_page_index)
                                    .map(|anns| {
                                        anns.iter()
                                            .filter(|a| a.is_new())
                                            .map(|a| {
                                                a.writer_annotation()
                                                    .map_or(0, |w| w.referenced_object_count())
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                let referenced_ids: Vec<Vec<u32>> = referenced_counts
                                    .iter()
                                    .map(|&n| (0..n).map(|_| self.allocate_object_id()).collect())
                                    .collect();

                                // Get pre-allocated form field data for this page
                                // Only include terminal fields (not parent-only) that have widgets
                                let page_form_fields: Vec<(u32, FormFieldWrapper)> =
                                    all_form_field_data
                                        .iter()
                                        .filter(|(pg_idx, _, wrapper, _)| {
                                            *pg_idx == source_page_index
                                                && !wrapper.is_parent_only()
                                        })
                                        .map(|(_, id, wrapper, _)| (*id, wrapper.clone()))
                                        .collect();
                                let new_form_field_ids: Vec<u32> =
                                    page_form_fields.iter().map(|(id, _)| *id).collect();
                                let new_form_field_wrappers: Vec<FormFieldWrapper> =
                                    page_form_fields.iter().map(|(_, w)| w.clone()).collect();

                                // Check if we need to flatten annotations for this page
                                let should_flatten =
                                    self.flatten_annotations_pages.contains(&source_page_index);
                                // The `/Annots` positions flattening paints.
                                let mut flattened_slots = std::collections::HashSet::new();
                                let mut flattened_refs: std::collections::HashSet<ObjectRef> =
                                    std::collections::HashSet::new();
                                let flatten_data: Option<(
                                    Vec<AnnotationAppearance>,
                                    u32,
                                    Vec<(u32, String)>,
                                )> = if should_flatten {
                                    // Get annotation appearances
                                    let (appearances, painted) =
                                        self.get_annotation_appearances(source_page_index)?;
                                    // A reference repeated in /Annots is one
                                    // annotation: all its entries leave.
                                    let entry_refs = self.annotation_entry_refs(source_page_index);
                                    flattened_refs = painted
                                        .iter()
                                        .filter_map(|slot| entry_refs.get(*slot).copied().flatten())
                                        .collect();
                                    flattened_slots = painted;
                                    if !appearances.is_empty() {
                                        // Allocate object IDs for each XObject and one for the overlay
                                        let overlay_id = self.allocate_object_id();
                                        let xobj_ids: Vec<(u32, String)> = appearances
                                            .iter()
                                            .enumerate()
                                            .map(|(i, _)| {
                                                let id = self.allocate_object_id();
                                                let name = format!("FlatAnnot{}", i);
                                                (id, name)
                                            })
                                            .collect();
                                        Some((appearances, overlay_id, xobj_ids))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };

                                // Check if we need to apply redactions for this page
                                let should_apply_redactions =
                                    self.apply_redactions_pages.contains(&source_page_index);
                                // Destructive redaction: pre-computed
                                // replacement content for this page. Takes
                                // precedence over the legacy cosmetic overlay
                                // path; the bytes already include the opaque
                                // overlay and the secret is physically gone.
                                let destructive_redaction: Option<(Vec<u8>, u32)> = self
                                    .redacted_content
                                    .get(&source_page_index)
                                    .cloned()
                                    .map(|bytes| (bytes, self.allocate_object_id()));
                                // Text replaced in place
                                // ([`Self::replace_page_text`]): the page's own
                                // content with only the matched show strings
                                // changed. A destructive redaction of the same
                                // page already carries these bytes.
                                let patched_stream: Option<(Vec<u8>, u32)> =
                                    if destructive_redaction.is_none() {
                                        self.patched_content
                                            .get(&source_page_index)
                                            .cloned()
                                            .map(|bytes| (bytes, self.allocate_object_id()))
                                    } else {
                                        None
                                    };
                                // The redaction overlays that content invokes.
                                let overlay_count = if destructive_redaction.is_some() {
                                    self.redaction_overlays
                                        .get(&source_page_index)
                                        .map_or(0, Vec::len)
                                } else {
                                    0
                                };
                                let redaction_overlay_ids: Vec<u32> = (0..overlay_count)
                                    .map(|_| self.allocate_object_id())
                                    .collect();

                                let redaction_data: Option<(Vec<RedactionData>, u32)> =
                                    if destructive_redaction.is_some() {
                                        // Destructive path owns Contents/Annots; skip
                                        // the cosmetic overlay entirely.
                                        None
                                    } else if should_apply_redactions {
                                        let redactions =
                                            self.get_redaction_data(source_page_index)?;
                                        if !redactions.is_empty() {
                                            let overlay_id = self.allocate_object_id();
                                            Some((redactions, overlay_id))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };

                                // Check if we need to flatten form fields for this page
                                let should_flatten_forms =
                                    self.flatten_forms_pages.contains(&source_page_index);
                                let form_flatten_data: Option<(
                                    Vec<AnnotationAppearance>,
                                    u32,
                                    Vec<(u32, String)>,
                                )> = if should_flatten_forms {
                                    let appearances =
                                        self.get_widget_appearances(source_page_index)?;
                                    if !appearances.is_empty() {
                                        let overlay_id = self.allocate_object_id();
                                        let xobj_ids: Vec<(u32, String)> = appearances
                                            .iter()
                                            .enumerate()
                                            .map(|(i, _)| {
                                                let id = self.allocate_object_id();
                                                let name = format!("FlatForm{}", i);
                                                (id, name)
                                            })
                                            .collect();
                                        Some((appearances, overlay_id, xobj_ids))
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };

                                // Check if we have modified content for this page
                                let modified_content_id: Option<u32> = if self.structure_modified
                                    && self.modified_content.contains_key(&source_page_index)
                                {
                                    Some(self.allocate_object_id())
                                } else {
                                    None
                                };

                                // Check if we have overlay additions for this page
                                let overlay_additions_id: Option<u32> =
                                    if self.overlay_additions.contains_key(&source_page_index) {
                                        Some(self.allocate_object_id())
                                    } else {
                                        None
                                    };

                                // Every Standard-14 base-font name that the overlay content
                                // stream will actually emit via `Tf` needs a matching Font
                                // object registered in this page's `/Resources/Font`, else the
                                // resource name is dangling.
                                //
                                // The name to register is NOT the raw `font.name` the caller
                                // passed — it's the transformed name the writer emits, i.e.
                                // `map_base14_font_name(&font.name, is_bold)` (the same source
                                // of truth used by `ContentStreamBuilder::map_font_name`). Keying
                                // off the raw name diverges from the emitted `Tf` name for:
                                //   - bold/italic overlays (raw "Helvetica" + bold → emits
                                //     "/Helvetica-Bold");
                                //   - generic families ("Arial", "sans-serif" → "/Helvetica");
                                //   - Symbol/ZapfDingbats (routed to "/Helvetica").
                                // Registering the emitted name closes all three; only Standard-14
                                // names are ever emitted here (embedded fonts take the
                                // ShowEmbeddedText path and never reach this registration).
                                let mut overlay_font_ids: HashMap<String, u32> = HashMap::new();
                                if let Some(added) = self.overlay_additions.get(&source_page_index)
                                {
                                    let mut needed: Vec<String> = added
                                        .iter()
                                        .filter_map(|el| match el {
                                            ContentElement::Text(t) => {
                                                Some(crate::writer::map_base14_font_name(
                                                    &t.font.name,
                                                    t.is_bold(),
                                                ))
                                            },
                                            _ => None,
                                        })
                                        .collect();
                                    needed.sort();
                                    needed.dedup();
                                    for name in needed {
                                        overlay_font_ids.insert(name, self.allocate_object_id());
                                    }
                                }

                                // Apply page property modifications if any
                                let mut final_page_obj = if let Some(props) =
                                    self.modified_page_props.get(&source_page_index)
                                {
                                    self.apply_page_props_to_object(&page_obj, props)?
                                } else {
                                    page_obj.clone()
                                };

                                if let Some(specs) = page_af_refs.get(&source_page_index) {
                                    let mut dict =
                                        final_page_obj.as_dict().cloned().ok_or_else(|| {
                                            Error::InvalidPdf("Page is not a dictionary".into())
                                        })?;
                                    // The files the page already lists stay.
                                    let mut af = match dict.get("AF") {
                                        Some(Object::Array(a)) => a.clone(),
                                        Some(Object::Reference(r)) => {
                                            match self.source.load_object(*r)? {
                                                Object::Array(a) => a,
                                                other => {
                                                    return Err(Error::InvalidPdf(format!(
                                                        "the page's /AF is a {}, not an array",
                                                        other.type_name()
                                                    )))
                                                },
                                            }
                                        },
                                        _ => Vec::new(),
                                    };
                                    af.extend(specs.iter().map(|r| Object::Reference(*r)));
                                    dict.insert("AF".to_string(), Object::Array(af));
                                    final_page_obj = Object::Dictionary(dict);
                                }

                                // If we have an erase overlay, update Contents to include it
                                if let (Some(overlay_obj_id), Some(page_dict)) =
                                    (erase_overlay_id, final_page_obj.as_dict())
                                {
                                    let mut new_dict = page_dict.clone();
                                    // Get existing Contents reference
                                    self.append_page_contents(
                                        &mut new_dict,
                                        ObjectRef::new(overlay_obj_id, 0),
                                    );
                                    final_page_obj = Object::Dictionary(new_dict);
                                }

                                // If we have overlay additions (add_text on existing page), append
                                // a new stream after the original content rather than replacing it.
                                if let (Some(additions_id), Some(page_dict)) =
                                    (overlay_additions_id, final_page_obj.as_dict())
                                {
                                    let mut new_dict = page_dict.clone();
                                    self.append_page_contents(
                                        &mut new_dict,
                                        ObjectRef::new(additions_id, 0),
                                    );
                                    final_page_obj = Object::Dictionary(new_dict);
                                }

                                // Register any Base-14 fonts used by overlay_additions text
                                // into this page's /Resources/Font, so the `Tf` operator in the
                                // overlay stream resolves to a real font object instead of an
                                // undeclared resource name. /Resources (and /Resources/Font)
                                // are very commonly *indirect references* on a page loaded from
                                // an existing document, not inline dictionaries — both levels
                                // must be resolved via `self.source.load_object()` or the
                                // existing Font entries (e.g. /F1, /F3 used by the page's
                                // original content) are lost when /Resources is rebuilt below.
                                if !overlay_font_ids.is_empty() {
                                    if let Some(page_dict) = final_page_obj.as_dict() {
                                        let mut new_dict = page_dict.clone();

                                        let resolve_dict = |obj: &Object,
                                                             src: &PdfDocument|
                                         -> HashMap<String, Object> {
                                            match obj {
                                                Object::Dictionary(d) => d.clone(),
                                                Object::Reference(r) => src
                                                    .load_object(*r)
                                                    .ok()
                                                    .and_then(|o| o.as_dict().cloned())
                                                    .unwrap_or_default(),
                                                _ => HashMap::new(),
                                            }
                                        };

                                        // /Resources is an inheritable attribute (ISO 32000-1
                                        // §7.7.3.4): a page may omit its own and inherit an
                                        // ancestor's. An inherited attribute applies only when
                                        // the page omits it, and a page's own /Resources is
                                        // never merged with an ancestor's — so once the page is
                                        // given one, every resource it named through the
                                        // ancestor must be in it, /XObject, /ExtGState,
                                        // /Pattern and the rest, not /Font alone, or its images
                                        // and graphics states stop resolving.
                                        //
                                        // Copying the ancestor's dictionary makes nothing newly
                                        // reachable: the ancestor in the /Pages chain already
                                        // reaches every object in it.
                                        let mut resources_dict: HashMap<String, Object> =
                                            match new_dict.get("Resources") {
                                                Some(obj) => resolve_dict(obj, &self.source),
                                                None => {
                                                    let mut node = new_dict
                                                        .get("Parent")
                                                        .and_then(|p| p.as_reference())
                                                        .and_then(|r| {
                                                            self.load_source_object(r).ok()
                                                        });
                                                    let mut inherited: HashMap<String, Object> =
                                                        HashMap::new();
                                                    let mut guard = 0;
                                                    while let Some(obj) = node {
                                                        guard += 1;
                                                        if guard > 64 {
                                                            break; // cyclic /Parent — bail
                                                        }
                                                        let Some(dict) = obj.as_dict() else {
                                                            break;
                                                        };
                                                        if let Some(res) = dict.get("Resources") {
                                                            // The nearest ancestor's /Resources
                                                            // is the page's, every category.
                                                            inherited =
                                                                resolve_dict(res, &self.source);
                                                            break;
                                                        }
                                                        node = dict
                                                            .get("Parent")
                                                            .and_then(|p| p.as_reference())
                                                            .and_then(|r| {
                                                                self.load_source_object(r).ok()
                                                            });
                                                    }
                                                    inherited
                                                },
                                            };
                                        let mut font_dict: HashMap<String, Object> =
                                            match resources_dict.get("Font") {
                                                Some(obj) => resolve_dict(obj, &self.source),
                                                None => HashMap::new(),
                                            };
                                        #[expect(
                                            clippy::iter_over_hash_type,
                                            reason = "each font is inserted into a map under its own name"
                                        )]
                                        for (name, id) in &overlay_font_ids {
                                            font_dict.insert(
                                                name.clone(),
                                                Object::Reference(ObjectRef::new(*id, 0)),
                                            );
                                        }
                                        resources_dict.insert(
                                            "Font".to_string(),
                                            Object::Dictionary(font_dict),
                                        );
                                        new_dict.insert(
                                            "Resources".to_string(),
                                            Object::Dictionary(resources_dict),
                                        );
                                        final_page_obj = Object::Dictionary(new_dict);
                                    }
                                }

                                // If we're flattening annotations, update page dictionary
                                if let (
                                    Some((ref appearances, flatten_overlay_id, ref xobj_ids)),
                                    Some(page_dict),
                                ) = (&flatten_data, final_page_obj.as_dict())
                                {
                                    let mut new_dict = page_dict.clone();

                                    // Add flatten overlay to Contents
                                    self.append_page_contents(
                                        &mut new_dict,
                                        ObjectRef::new(*flatten_overlay_id, 0),
                                    );

                                    // Add XObjects to Resources
                                    // Merged into the page's effective resources: a page
                                    // that inherits them gets the inherited ones too.
                                    let mut resources_dict =
                                        self.effective_page_resources(&new_dict);

                                    // Get or create XObject subdictionary
                                    let mut xobject_dict = match resources_dict.get("XObject") {
                                        Some(Object::Dictionary(d)) => d.clone(),
                                        Some(Object::Reference(xobj_ref)) => {
                                            match self.load_source_object(*xobj_ref) {
                                                Ok(Object::Dictionary(d)) => d,
                                                _ => HashMap::new(),
                                            }
                                        },
                                        _ => HashMap::new(),
                                    };

                                    // Add our flattened annotation XObjects
                                    for (obj_id, name) in xobj_ids {
                                        xobject_dict.insert(
                                            name.clone(),
                                            Object::Reference(ObjectRef::new(*obj_id, 0)),
                                        );
                                    }

                                    resources_dict.insert(
                                        "XObject".to_string(),
                                        Object::Dictionary(xobject_dict),
                                    );
                                    new_dict.insert(
                                        "Resources".to_string(),
                                        Object::Dictionary(resources_dict),
                                    );

                                    // §12.5: only the annotations painted into the
                                    // page leave /Annots; one with no appearance to
                                    // paint stays, with its action.
                                    match self.annots_without(&new_dict, |slot, r, _| {
                                        flattened_slots.contains(&slot)
                                            || r.is_some_and(|r| flattened_refs.contains(&r))
                                    }) {
                                        Some(kept) => {
                                            new_dict.insert("Annots".to_string(), kept);
                                        },
                                        None => {
                                            new_dict.remove("Annots");
                                        },
                                    }

                                    final_page_obj = Object::Dictionary(new_dict);
                                }

                                // If we're applying redactions, update page dictionary
                                if let (
                                    Some((ref redactions, redact_overlay_id)),
                                    Some(page_dict),
                                ) = (&redaction_data, final_page_obj.as_dict())
                                {
                                    let mut new_dict = page_dict.clone();

                                    // Add redaction overlay to Contents
                                    self.append_page_contents(
                                        &mut new_dict,
                                        ObjectRef::new(*redact_overlay_id, 0),
                                    );

                                    // §12.5.6.23: applying a redaction removes its
                                    // Redact annotation and what lies under the
                                    // region; the page's other annotations stay.
                                    let regions: Vec<[f32; 4]> =
                                        redactions.iter().map(|r| r.rect).collect();
                                    match self.annots_without(&new_dict, |_, _, d| {
                                        d.get("Subtype").and_then(|s| s.as_name()) == Some("Redact")
                                            || annotation_rect(d).is_some_and(|a| {
                                                regions.iter().any(|r| {
                                                    a.x < r[2]
                                                        && r[0] < a.x + a.width
                                                        && a.y < r[3]
                                                        && r[1] < a.y + a.height
                                                })
                                            })
                                    }) {
                                        Some(kept) => {
                                            new_dict.insert("Annots".to_string(), kept);
                                        },
                                        None => {
                                            new_dict.remove("Annots");
                                        },
                                    }

                                    final_page_obj = Object::Dictionary(new_dict);
                                }

                                // Destructive redaction: REPLACE the
                                // page /Contents with the single rewritten
                                // stream (secret physically removed + opaque
                                // overlay). The old content object becomes
                                // unreferenced and is dropped by the
                                // garbage-collected full rewrite (no residual
                                // recoverable bytes, G6). /Redact annotations
                                // are removed (ISO 32000-1 §12.5.6.23).
                                if let (Some((_, redacted_id)), Some(page_dict)) =
                                    (&destructive_redaction, final_page_obj.as_dict())
                                {
                                    let mut new_dict = page_dict.clone();
                                    let redacted_ref =
                                        Object::Reference(ObjectRef::new(*redacted_id, 0));
                                    // If overlay-additions already appended a second stream to
                                    // Contents earlier in this save (DOM edits to a source page
                                    // via `save_page`, an earlier report), keep that addition but replace
                                    // *all* original content references with the single redacted
                                    // stream — not just entry 0. `redacted_ref` already carries
                                    // the fully redacted, concatenated content of every original
                                    // stream (`get_page_content_bytes` concatenates a multi-entry
                                    // `/Contents` array before redacting it), so any other
                                    // original entries left in the array would be pure
                                    // duplicates, and every one of them is dropped from the
                                    // output as an orphan (`redacted_orphan_ids`) regardless —
                                    // leaving them referenced here produces a dangling
                                    // `/Contents` entry that strict readers reject.
                                    // We know the addition's object id directly, so there's no
                                    // need to infer it positionally from the array.
                                    //
                                    // The same goes for the erase overlay: the erase
                                    // step above appended its reference to the *original*
                                    // `/Contents`, which this replacement discards, and its
                                    // stream is still written below — so without re-adding it
                                    // here the caller's white-out was serialised as an object
                                    // nothing referenced. Every stream this page owns is
                                    // re-listed here, in the order the non-destructive path
                                    // draws them: content, erase overlay, additions.
                                    let mut streams = vec![redacted_ref];
                                    streams.extend(
                                        erase_overlay_id
                                            .into_iter()
                                            .chain(overlay_additions_id)
                                            .map(|id| Object::Reference(ObjectRef::new(id, 0))),
                                    );
                                    let contents_value = if streams.len() == 1 {
                                        streams.remove(0)
                                    } else {
                                        Object::Array(streams)
                                    };
                                    new_dict.insert("Contents".to_string(), contents_value);
                                    if !redaction_overlay_ids.is_empty() {
                                        // Merged into the page's effective resources: a
                                        // page that inherits them gets the inherited ones.
                                        let mut resources_dict =
                                            self.effective_page_resources(&new_dict);
                                        let mut xobjects =
                                            match resources_dict.get("XObject").cloned() {
                                                Some(Object::Dictionary(d)) => d,
                                                Some(Object::Reference(r)) => {
                                                    match self.load_source_object(r) {
                                                        Ok(Object::Dictionary(d)) => d,
                                                        _ => HashMap::new(),
                                                    }
                                                },
                                                _ => HashMap::new(),
                                            };
                                        for (i, id) in redaction_overlay_ids.iter().enumerate() {
                                            xobjects.insert(
                                                format!("RedactOv{i}"),
                                                Object::Reference(ObjectRef::new(*id, 0)),
                                            );
                                        }
                                        resources_dict.insert(
                                            "XObject".to_string(),
                                            Object::Dictionary(xobjects),
                                        );
                                        new_dict.insert(
                                            "Resources".to_string(),
                                            Object::Dictionary(resources_dict),
                                        );
                                    }
                                    // §12.5.6.23: the Redact annotations and the
                                    // annotations under the regions (dropped as
                                    // redacted orphans) leave; the others stay.
                                    let orphans = self.redacted_orphan_ids.clone();
                                    let inline_gone = self
                                        .redacted_inline_annots
                                        .get(&source_page_index)
                                        .cloned()
                                        .unwrap_or_default();
                                    let inline_under = |d: &HashMap<String, Object>| {
                                        !matches!(
                                            d.get("Subtype").and_then(|s| s.as_name()),
                                            Some("Widget" | "Redact")
                                        ) && annotation_rect(d).is_some_and(|rect| {
                                            inline_gone
                                                .iter()
                                                .any(|(rs, pad)| rs.any_intersects(&rect, *pad))
                                        })
                                    };
                                    match self.annots_without(&new_dict, |_, r, d| {
                                        d.get("Subtype").and_then(|s| s.as_name()) == Some("Redact")
                                            || r.is_some_and(|r| orphans.contains(&r.id))
                                            || (r.is_none() && inline_under(d))
                                    }) {
                                        Some(kept) => {
                                            new_dict.insert("Annots".to_string(), kept);
                                        },
                                        None => {
                                            new_dict.remove("Annots");
                                        },
                                    }
                                    // The thumbnail is a raster of the page, the
                                    // redacted area included (§12.3.4); its stream
                                    // is recorded as a redacted orphan below.
                                    new_dict.remove("Thumb");
                                    // Page-piece data is an application's private
                                    // copy of the page (§14.5); its objects are
                                    // redacted orphans too.
                                    new_dict.remove("PieceInfo");
                                    final_page_obj = Object::Dictionary(new_dict);
                                }

                                // In-place text edit: the page's single content
                                // stream is the patched one, followed by the
                                // streams this page owns, in the order the
                                // unpatched path draws them.
                                if let (Some((_, patched_id)), Some(page_dict)) =
                                    (&patched_stream, final_page_obj.as_dict())
                                {
                                    let mut new_dict = page_dict.clone();
                                    let mut streams =
                                        vec![Object::Reference(ObjectRef::new(*patched_id, 0))];
                                    streams.extend(
                                        erase_overlay_id
                                            .into_iter()
                                            .chain(overlay_additions_id)
                                            .map(|id| Object::Reference(ObjectRef::new(id, 0))),
                                    );
                                    let contents_value = if streams.len() == 1 {
                                        streams.remove(0)
                                    } else {
                                        Object::Array(streams)
                                    };
                                    new_dict.insert("Contents".to_string(), contents_value);
                                    final_page_obj = Object::Dictionary(new_dict);
                                }

                                // If we're flattening form fields, update page dictionary
                                if let (
                                    Some((
                                        ref form_appearances,
                                        form_overlay_id,
                                        ref form_xobj_ids,
                                    )),
                                    Some(page_dict),
                                ) = (&form_flatten_data, final_page_obj.as_dict())
                                {
                                    let mut new_dict = page_dict.clone();

                                    // Add form flatten overlay to Contents
                                    self.append_page_contents(
                                        &mut new_dict,
                                        ObjectRef::new(*form_overlay_id, 0),
                                    );

                                    // Add XObjects to Resources
                                    // Merged into the page's effective resources: a page
                                    // that inherits them gets the inherited ones too.
                                    let mut resources_dict =
                                        self.effective_page_resources(&new_dict);

                                    // Get or create XObject subdictionary
                                    let mut xobject_dict = match resources_dict.get("XObject") {
                                        Some(Object::Dictionary(d)) => d.clone(),
                                        Some(Object::Reference(xobj_ref)) => {
                                            match self.load_source_object(*xobj_ref) {
                                                Ok(Object::Dictionary(d)) => d,
                                                _ => HashMap::new(),
                                            }
                                        },
                                        _ => HashMap::new(),
                                    };

                                    // Add flattened form XObjects
                                    for (obj_id, name) in form_xobj_ids {
                                        xobject_dict.insert(
                                            name.clone(),
                                            Object::Reference(ObjectRef::new(*obj_id, 0)),
                                        );
                                    }

                                    resources_dict.insert(
                                        "XObject".to_string(),
                                        Object::Dictionary(xobject_dict),
                                    );
                                    new_dict.insert(
                                        "Resources".to_string(),
                                        Object::Dictionary(resources_dict),
                                    );

                                    // Remove Widget annotations from /Annots array, preserving others
                                    if let Some(annots) = new_dict.get("Annots").cloned() {
                                        let annots_array = match annots {
                                            Object::Array(arr) => arr,
                                            Object::Reference(annots_ref) => {
                                                match self.load_source_object(annots_ref) {
                                                    Ok(Object::Array(arr)) => arr,
                                                    _ => vec![],
                                                }
                                            },
                                            _ => vec![],
                                        };

                                        // Filter out Widget annotations
                                        let mut filtered_annots = Vec::new();
                                        for annot_ref in annots_array {
                                            if let Some(ref_obj) = annot_ref.as_reference() {
                                                if let Ok(annot_obj) =
                                                    self.load_source_object(ref_obj)
                                                {
                                                    if let Some(annot_dict) = annot_obj.as_dict() {
                                                        let subtype = annot_dict
                                                            .get("Subtype")
                                                            .and_then(|s| s.as_name());
                                                        if subtype != Some("Widget") {
                                                            // Keep non-Widget annotations
                                                            filtered_annots.push(annot_ref);
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                        if filtered_annots.is_empty() {
                                            // All annotations were widgets, remove Annots entirely
                                            new_dict.remove("Annots");
                                        } else {
                                            // Keep remaining annotations
                                            new_dict.insert(
                                                "Annots".to_string(),
                                                Object::Array(filtered_annots),
                                            );
                                        }
                                    }

                                    final_page_obj = Object::Dictionary(new_dict);
                                }

                                // Annotations read from the file that the caller
                                // removed leave /Annots (§12.5.1, Table 30).
                                let removed_annotations =
                                    self.removed_annotation_refs(source_page_index, false);
                                if !removed_annotations.is_empty() {
                                    if let Some(page_dict) = final_page_obj.as_dict() {
                                        let mut new_dict = page_dict.clone();
                                        match self.annots_without(&new_dict, |_, r, _| {
                                            r.is_some_and(|r| removed_annotations.contains(&r))
                                        }) {
                                            Some(kept) => {
                                                new_dict.insert("Annots".to_string(), kept);
                                            },
                                            None => {
                                                new_dict.remove("Annots");
                                            },
                                        }
                                        final_page_obj = Object::Dictionary(new_dict);
                                    }
                                }

                                // Add new annotations and form fields to the page's /Annots array
                                if !new_annotation_ids.is_empty() || !new_form_field_ids.is_empty()
                                {
                                    if let Some(page_dict) = final_page_obj.as_dict() {
                                        let mut new_dict = page_dict.clone();

                                        // Get existing Annots array or create new one
                                        let mut annots_array = match new_dict.get("Annots").cloned()
                                        {
                                            Some(Object::Array(arr)) => arr,
                                            Some(Object::Reference(annots_ref)) => {
                                                match self.load_source_object(annots_ref) {
                                                    Ok(Object::Array(arr)) => arr,
                                                    _ => vec![],
                                                }
                                            },
                                            _ => vec![],
                                        };

                                        // Add references to new annotations
                                        for annot_id in &new_annotation_ids {
                                            annots_array.push(Object::Reference(ObjectRef::new(
                                                *annot_id, 0,
                                            )));
                                        }

                                        // Add references to new form fields (widget annotations)
                                        for field_id in &new_form_field_ids {
                                            annots_array.push(Object::Reference(ObjectRef::new(
                                                *field_id, 0,
                                            )));
                                        }

                                        new_dict.insert(
                                            "Annots".to_string(),
                                            Object::Array(annots_array),
                                        );
                                        final_page_obj = Object::Dictionary(new_dict);
                                    }
                                }

                                // Update page's /Contents reference if we have modified content
                                if let Some(new_content_id) = modified_content_id {
                                    if let Some(page_dict) = final_page_obj.as_dict() {
                                        let mut new_dict = page_dict.clone();
                                        // Replace the Contents reference with the new content stream
                                        new_dict.insert(
                                            "Contents".to_string(),
                                            Object::Reference(ObjectRef::new(new_content_id, 0)),
                                        );
                                        // The new stream's content is in no
                                        // structure tree (the tree is dropped
                                        // by `stage_untag_replaced_content`).
                                        new_dict.remove("StructParents");
                                        final_page_obj = Object::Dictionary(new_dict);
                                    }
                                }

                                // §14.5, Table 30: a page with page-piece data
                                // whose contents changed is dated, with the
                                // time the edit stamps /ModDate.
                                let contents_changed =
                                    final_page_obj.as_dict().and_then(|d| d.get("Contents"))
                                        != page_obj.as_dict().and_then(|d| d.get("Contents"));
                                if contents_changed {
                                    if let (Some(page_dict), Some(stamp)) = (
                                        final_page_obj.as_dict(),
                                        self.modified_info
                                            .as_ref()
                                            .and_then(|i| i.mod_date.clone()),
                                    ) {
                                        if page_dict.contains_key("PieceInfo") {
                                            let mut new_dict = page_dict.clone();
                                            new_dict.insert(
                                                "LastModified".to_string(),
                                                Object::String(stamp.into_bytes()),
                                            );
                                            final_page_obj = Object::Dictionary(new_dict);
                                        }
                                    }
                                }

                                // The page dictionary is written after its contents
                                // and resources are known: an inline /Resources
                                // takes the new image XObjects.

                                // Collect new XObject refs from content generation (for Resources update)
                                let mut new_xobject_refs: Vec<(String, ObjectRef)> = Vec::new();

                                // Write page contents if present
                                if let Some(page_dict) = page_obj.as_dict() {
                                    // Check if this page has modified content (structure rebuild)
                                    if self.structure_modified
                                        && self.modified_content.contains_key(&source_page_index)
                                    {
                                        // Generate new content stream from modified StructureElement
                                        if let Some(structure) =
                                            self.modified_content.get(&source_page_index)
                                        {
                                            let (content_bytes, pending_images) =
                                                self.generate_content_stream(structure)?;

                                            // Create XObject entries for pending images
                                            let mut xobject_refs: Vec<(String, ObjectRef)> =
                                                Vec::new();
                                            for pending_image in pending_images {
                                                let xobj_id = self.allocate_object_id();

                                                // Build XObject stream for the image
                                                let xobj_stream = Self::build_image_xobject(
                                                    &pending_image.image,
                                                )?;
                                                let offset = writer.stream_position()?;
                                                let bytes = serialize_obj(
                                                    &serializer,
                                                    xobj_id,
                                                    0,
                                                    &xobj_stream,
                                                    &encryption_handler,
                                                )?;
                                                writer.write_all(&bytes)?;
                                                xref_entries.push((xobj_id, offset, 0, true));

                                                xobject_refs.push((
                                                    pending_image.resource_id,
                                                    ObjectRef::new(xobj_id, 0),
                                                ));
                                            }

                                            // Create stream object for the content
                                            let content_stream_obj = Object::Stream {
                                                dict: HashMap::new(),
                                                data: content_bytes.into(),
                                            };

                                            // Use the pre-allocated content ID (page /Contents already updated)
                                            if let Some(content_id) = modified_content_id {
                                                let offset = writer.stream_position()?;
                                                let bytes = serialize_obj(
                                                    &serializer,
                                                    content_id,
                                                    0,
                                                    &content_stream_obj,
                                                    &encryption_handler,
                                                )?;
                                                writer.write_all(&bytes)?;
                                                xref_entries.push((content_id, offset, 0, true));
                                            }

                                            // Collect xobject refs for Resources/XObject update
                                            new_xobject_refs.extend(xobject_refs);
                                        }
                                    } else {
                                        // Check if we have image modifications for this page
                                        let has_image_mods = self
                                            .image_modifications
                                            .contains_key(&source_page_index);

                                        if has_image_mods {
                                            // Rewrite content stream with image modifications
                                            if let Some(contents) = page_dict.get("Contents") {
                                                match contents {
                                                    Object::Reference(contents_ref) => {
                                                        let contents_obj = self
                                                            .source
                                                            .load_object(*contents_ref)?;
                                                        if let Ok(content_data) = self
                                                            .source
                                                            .decode_stream_with_encryption(
                                                                &contents_obj,
                                                                *contents_ref,
                                                            )
                                                        {
                                                            let mods = self
                                                                .image_modifications
                                                                .get(&source_page_index)
                                                                .unwrap();
                                                            match self.rewrite_content_stream_with_image_mods(&content_data, mods) {
                                                                Ok(modified_content) => {
                                                                    let modified_stream = Object::Stream {
                                                                        dict: HashMap::new(),
                                                                        data: modified_content.into(),
                                                                    };
                                                                    let offset = writer.stream_position()?;
                                                                    let bytes = serialize_obj(&serializer,
                                                                        contents_ref.id,
                                                                        0,
                                                                        &modified_stream,
                                                                        &encryption_handler,
                                                                    )?;
                                                                    writer.write_all(&bytes)?;
                                                                    xref_entries.push((contents_ref.id, offset, 0, true));
                                                                }
                                                                Err(_) => {
                                                                    // Fallback to original content on error
                                                                    let offset = writer.stream_position()?;
                                                                    let bytes = serialize_obj(&serializer,
                                                                        contents_ref.id,
                                                                        0,
                                                                        &contents_obj,
                                                                        &encryption_handler,
                                                                    )?;
                                                                    writer.write_all(&bytes)?;
                                                                    xref_entries.push((contents_ref.id, offset, 0, true));
                                                                }
                                                            }
                                                        } else {
                                                            // Can't decode, write original
                                                            let offset =
                                                                writer.stream_position()?;
                                                            let bytes = serialize_obj(
                                                                &serializer,
                                                                contents_ref.id,
                                                                0,
                                                                &contents_obj,
                                                                &encryption_handler,
                                                            )?;
                                                            writer.write_all(&bytes)?;
                                                            xref_entries.push((
                                                                contents_ref.id,
                                                                offset,
                                                                0,
                                                                true,
                                                            ));
                                                        }
                                                    },
                                                    Object::Array(arr) => {
                                                        // Multiple content streams - apply modifications to all
                                                        let mods = self
                                                            .image_modifications
                                                            .get(&source_page_index)
                                                            .unwrap();
                                                        for item in arr {
                                                            if let Object::Reference(ref_obj) = item
                                                            {
                                                                let stream_obj = self
                                                                    .source
                                                                    .load_object(*ref_obj)?;
                                                                if let Ok(content_data) = self
                                                                    .source
                                                                    .decode_stream_with_encryption(
                                                                        &stream_obj,
                                                                        *ref_obj,
                                                                    )
                                                                {
                                                                    match self.rewrite_content_stream_with_image_mods(&content_data, mods) {
                                                                        Ok(modified_content) => {
                                                                            let modified_stream = Object::Stream {
                                                                                dict: HashMap::new(),
                                                                                data: modified_content.into(),
                                                                            };
                                                                            let offset = writer.stream_position()?;
                                                                            let bytes = serialize_obj(&serializer,
                                                                                ref_obj.id,
                                                                                0,
                                                                                &modified_stream,
                                                                                &encryption_handler,
                                                                            )?;
                                                                            writer.write_all(&bytes)?;
                                                                            xref_entries.push((ref_obj.id, offset, 0, true));
                                                                        }
                                                                        Err(_) => {
                                                                            let offset = writer.stream_position()?;
                                                                            let bytes = serialize_obj(&serializer,
                                                                                ref_obj.id,
                                                                                0,
                                                                                &stream_obj,
                                                                                &encryption_handler,
                                                                            )?;
                                                                            writer.write_all(&bytes)?;
                                                                            xref_entries.push((ref_obj.id, offset, 0, true));
                                                                        }
                                                                    }
                                                                } else {
                                                                    let offset =
                                                                        writer.stream_position()?;
                                                                    let bytes = serialize_obj(
                                                                        &serializer,
                                                                        ref_obj.id,
                                                                        0,
                                                                        &stream_obj,
                                                                        &encryption_handler,
                                                                    )?;
                                                                    writer.write_all(&bytes)?;
                                                                    xref_entries.push((
                                                                        ref_obj.id, offset, 0, true,
                                                                    ));
                                                                }
                                                            }
                                                        }
                                                    },
                                                    _ => {},
                                                }
                                            }
                                        } else if destructive_redaction.is_none() {
                                            // Use original contents — but NEVER when this
                                            // page was destructively redacted (G6):
                                            // the redacted replacement is written below
                                            // and the page /Contents now points to it;
                                            // emitting the original here would re-introduce
                                            // the secret bytes.
                                            if let Some(contents_ref) = page_dict
                                                .get("Contents")
                                                .and_then(|c| c.as_reference())
                                            {
                                                let contents_obj =
                                                    self.load_source_object(contents_ref)?;
                                                let offset = writer.stream_position()?;
                                                let bytes = serialize_obj(
                                                    &serializer,
                                                    contents_ref.id,
                                                    0,
                                                    &contents_obj,
                                                    &encryption_handler,
                                                )?;
                                                writer.write_all(&bytes)?;
                                                xref_entries.push((
                                                    contents_ref.id,
                                                    offset,
                                                    0,
                                                    true,
                                                ));
                                            }
                                        }
                                    }

                                    // Write resources if present (as reference)
                                    if let Some(resources_ref) =
                                        page_dict.get("Resources").and_then(|r| r.as_reference())
                                    {
                                        let mut resources_obj =
                                            self.load_source_object(resources_ref)?;

                                        // Inject new XObject refs into Resources dict
                                        if !new_xobject_refs.is_empty() {
                                            if let Some(res_dict) = resources_obj.as_dict() {
                                                let mut new_res = res_dict.clone();
                                                // Resolve existing XObject dict (may be inline or indirect ref)
                                                let mut xobj_entries = match new_res.get("XObject")
                                                {
                                                    Some(Object::Dictionary(d)) => d.clone(),
                                                    Some(Object::Reference(r)) => self
                                                        .source
                                                        .load_object(*r)
                                                        .ok()
                                                        .and_then(|o| o.as_dict().cloned())
                                                        .unwrap_or_default(),
                                                    _ => HashMap::new(),
                                                };
                                                for (name, obj_ref) in &new_xobject_refs {
                                                    xobj_entries.insert(
                                                        name.clone(),
                                                        Object::Reference(*obj_ref),
                                                    );
                                                }
                                                new_res.insert(
                                                    "XObject".to_string(),
                                                    Object::Dictionary(xobj_entries),
                                                );
                                                resources_obj = Object::Dictionary(new_res);
                                            }
                                        }

                                        let offset = writer.stream_position()?;
                                        let bytes = serialize_obj(
                                            &serializer,
                                            resources_ref.id,
                                            0,
                                            &resources_obj,
                                            &encryption_handler,
                                        )?;
                                        writer.write_all(&bytes)?;
                                        xref_entries.push((resources_ref.id, offset, 0, true));
                                    } else if !new_xobject_refs.is_empty() {
                                        // Resources is inline (or absent): the new image
                                        // XObjects go into the page dictionary itself, which
                                        // is written below.
                                        let mut page =
                                            final_page_obj.as_dict().cloned().unwrap_or_default();
                                        match page.get("Resources") {
                                            Some(Object::Dictionary(res)) => {
                                                let mut res = res.clone();
                                                let mut xobjects = match res.get("XObject") {
                                                    Some(Object::Dictionary(d)) => d.clone(),
                                                    Some(Object::Reference(r)) => self
                                                        .source
                                                        .load_object(*r)
                                                        .ok()
                                                        .and_then(|o| o.as_dict().cloned())
                                                        .unwrap_or_default(),
                                                    _ => HashMap::new(),
                                                };
                                                for (name, obj_ref) in &new_xobject_refs {
                                                    xobjects.insert(
                                                        name.clone(),
                                                        Object::Reference(*obj_ref),
                                                    );
                                                }
                                                res.insert(
                                                    "XObject".to_string(),
                                                    Object::Dictionary(xobjects),
                                                );
                                                page.insert(
                                                    "Resources".to_string(),
                                                    Object::Dictionary(res),
                                                );
                                                final_page_obj = Object::Dictionary(page);
                                            },
                                            _ => {
                                                return Err(Error::InvalidOperation(format!(
                                                    "page {page_index} has no resources of its own \
                                                     (inherited or missing); the {} new image(s) \
                                                     cannot be registered on it",
                                                    new_xobject_refs.len(),
                                                )));
                                            },
                                        }
                                    }

                                    // Write font objects referenced in Resources (handles inline Resources dict)
                                    if let Some(resources) = page_dict.get("Resources") {
                                        let resources_dict = match resources {
                                            Object::Dictionary(d) => Some(d.clone()),
                                            Object::Reference(r) => self
                                                .source
                                                .load_object(*r)
                                                .ok()
                                                .and_then(|o| o.as_dict().cloned()),
                                            _ => None,
                                        };
                                        if let Some(res_dict) = resources_dict {
                                            // Copy Font dictionary entries
                                            if let Some(fonts) = res_dict.get("Font") {
                                                let font_dict = match fonts {
                                                    Object::Dictionary(d) => Some(d.clone()),
                                                    Object::Reference(r) => self
                                                        .source
                                                        .load_object(*r)
                                                        .ok()
                                                        .and_then(|o| o.as_dict().cloned()),
                                                    _ => None,
                                                };
                                                if let Some(fdict) = font_dict {
                                                    // Rebuild written_ids for O(1) dedup lookups
                                                    written_ids.clear();
                                                    written_ids.extend(
                                                        xref_entries
                                                            .iter()
                                                            .map(|(id, _, _, _)| *id),
                                                    );
                                                    for font_ref in values_in_id_order(&fdict) {
                                                        if let Some(ref_obj) =
                                                            font_ref.as_reference()
                                                        {
                                                            // Check if we've already written this object
                                                            if !written_ids.contains(&ref_obj.id) {
                                                                // A staged modification over the source,
                                                                // and nothing for an undefined number.
                                                                if let Some(font_obj) =
                                                                    self.load_for_save(ref_obj)
                                                                {
                                                                    let offset =
                                                                        writer.stream_position()?;
                                                                    let bytes = serialize_obj(
                                                                        &serializer,
                                                                        ref_obj.id,
                                                                        0,
                                                                        &font_obj,
                                                                        &encryption_handler,
                                                                    )?;
                                                                    writer.write_all(&bytes)?;
                                                                    xref_entries.push((
                                                                        ref_obj.id, offset, 0, true,
                                                                    ));
                                                                    written_ids.insert(ref_obj.id);
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }

                                            // Copy XObject dictionary entries (images, forms, etc.)
                                            if let Some(xobjects) = res_dict.get("XObject") {
                                                let xobject_dict = match xobjects {
                                                    Object::Dictionary(d) => Some(d.clone()),
                                                    Object::Reference(r) => {
                                                        let loaded = self.load_for_save(*r);
                                                        if !written_ids.contains(&r.id) {
                                                            if let Some(ref obj) = loaded {
                                                                let offset =
                                                                    writer.stream_position()?;
                                                                let bytes = serialize_obj(
                                                                    &serializer,
                                                                    r.id,
                                                                    0,
                                                                    obj,
                                                                    &encryption_handler,
                                                                )?;
                                                                writer.write_all(&bytes)?;
                                                                xref_entries
                                                                    .push((r.id, offset, 0, true));
                                                                written_ids.insert(r.id);
                                                            }
                                                        }
                                                        loaded.and_then(|o| o.as_dict().cloned())
                                                    },
                                                    _ => None,
                                                };
                                                if let Some(xobj_dict) = xobject_dict {
                                                    for xobj_ref in values_in_id_order(&xobj_dict) {
                                                        if let Some(ref_obj) =
                                                            xobj_ref.as_reference()
                                                        {
                                                            if !written_ids.contains(&ref_obj.id) {
                                                                if let Some(xobj_obj) =
                                                                    self.load_for_save(ref_obj)
                                                                {
                                                                    let offset =
                                                                        writer.stream_position()?;
                                                                    let bytes = serialize_obj(
                                                                        &serializer,
                                                                        ref_obj.id,
                                                                        0,
                                                                        &xobj_obj,
                                                                        &encryption_handler,
                                                                    )?;
                                                                    writer.write_all(&bytes)?;
                                                                    xref_entries.push((
                                                                        ref_obj.id, offset, 0, true,
                                                                    ));
                                                                    written_ids.insert(ref_obj.id);
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }

                                            // Copy ExtGState dictionary entries
                                            if let Some(gs_obj) = res_dict.get("ExtGState") {
                                                let gs_dict = match gs_obj {
                                                    Object::Dictionary(d) => Some(d.clone()),
                                                    Object::Reference(r) => {
                                                        let loaded = self.load_for_save(*r);
                                                        if !written_ids.contains(&r.id) {
                                                            if let Some(ref obj) = loaded {
                                                                let offset =
                                                                    writer.stream_position()?;
                                                                let bytes = serialize_obj(
                                                                    &serializer,
                                                                    r.id,
                                                                    0,
                                                                    obj,
                                                                    &encryption_handler,
                                                                )?;
                                                                writer.write_all(&bytes)?;
                                                                xref_entries
                                                                    .push((r.id, offset, 0, true));
                                                                written_ids.insert(r.id);
                                                            }
                                                        }
                                                        loaded.and_then(|o| o.as_dict().cloned())
                                                    },
                                                    _ => None,
                                                };
                                                if let Some(gsd) = gs_dict {
                                                    for gs_ref in values_in_id_order(&gsd) {
                                                        if let Some(ref_obj) = gs_ref.as_reference()
                                                        {
                                                            if !written_ids.contains(&ref_obj.id) {
                                                                if let Some(obj) =
                                                                    self.load_for_save(ref_obj)
                                                                {
                                                                    let offset =
                                                                        writer.stream_position()?;
                                                                    let bytes = serialize_obj(
                                                                        &serializer,
                                                                        ref_obj.id,
                                                                        0,
                                                                        &obj,
                                                                        &encryption_handler,
                                                                    )?;
                                                                    writer.write_all(&bytes)?;
                                                                    xref_entries.push((
                                                                        ref_obj.id, offset, 0, true,
                                                                    ));
                                                                    written_ids.insert(ref_obj.id);
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // Write erase overlay content stream if present
                                if let Some(overlay_obj_id) = erase_overlay_id {
                                    if let Some(overlay_content) =
                                        self.generate_erase_overlay(source_page_index)
                                    {
                                        // Create stream object for the overlay
                                        let overlay_stream = Object::Stream {
                                            dict: HashMap::new(),
                                            data: overlay_content.into(),
                                        };
                                        let offset = writer.stream_position()?;
                                        let bytes = serialize_obj(
                                            &serializer,
                                            overlay_obj_id,
                                            0,
                                            &overlay_stream,
                                            &encryption_handler,
                                        )?;
                                        writer.write_all(&bytes)?;
                                        xref_entries.push((overlay_obj_id, offset, 0, true));
                                    }
                                }

                                // Write overlay additions stream (add_text on existing page)
                                if let Some(additions_id) = overlay_additions_id {
                                    if let Some(added) =
                                        self.overlay_additions.get(&source_page_index)
                                    {
                                        let wrapper = StructureElement {
                                            structure_type: "Document".to_string(),
                                            bbox: crate::geometry::Rect::new(0.0, 0.0, 0.0, 0.0),
                                            children: added.clone(),
                                            reading_order: None,
                                            alt_text: None,
                                            language: None,
                                        };
                                        if let Ok((content_bytes, _pending)) =
                                            self.generate_content_stream(&wrapper)
                                        {
                                            let additions_stream = Object::Stream {
                                                dict: HashMap::new(),
                                                data: content_bytes.into(),
                                            };
                                            let offset = writer.stream_position()?;
                                            let bytes = serialize_obj(
                                                &serializer,
                                                additions_id,
                                                0,
                                                &additions_stream,
                                                &encryption_handler,
                                            )?;
                                            writer.write_all(&bytes)?;
                                            xref_entries.push((additions_id, offset, 0, true));
                                        }
                                    }
                                }

                                // Write a minimal Type1 Font object for each Base-14 font
                                // referenced by overlay_additions text that wasn't already
                                // declared on this page.
                                // In id order: the map's iteration order would lay
                                // the font objects out differently on every save.
                                let mut overlay_fonts: Vec<(&String, &u32)> =
                                    overlay_font_ids.iter().collect();
                                overlay_fonts.sort_by_key(|(_, id)| **id);
                                for (name, font_id) in overlay_fonts {
                                    let mut font_obj_dict: HashMap<String, Object> = HashMap::new();
                                    font_obj_dict.insert(
                                        "Type".to_string(),
                                        Object::Name("Font".to_string()),
                                    );
                                    font_obj_dict.insert(
                                        "Subtype".to_string(),
                                        Object::Name("Type1".to_string()),
                                    );
                                    font_obj_dict
                                        .insert("BaseFont".to_string(), Object::Name(name.clone()));
                                    font_obj_dict.insert(
                                        "Encoding".to_string(),
                                        Object::Name("WinAnsiEncoding".to_string()),
                                    );
                                    let font_obj = Object::Dictionary(font_obj_dict);
                                    let offset = writer.stream_position()?;
                                    let bytes = serialize_obj(
                                        &serializer,
                                        *font_id,
                                        0,
                                        &font_obj,
                                        &encryption_handler,
                                    )?;
                                    writer.write_all(&bytes)?;
                                    xref_entries.push((*font_id, offset, 0, true));
                                }

                                // Write new annotation objects
                                if !new_annotation_ids.is_empty() {
                                    // Get page refs for building annotations (needed for link destinations)
                                    let page_refs = self.get_page_refs().unwrap_or_default();

                                    // Build the annotation dictionaries first, in
                                    // a scope that releases the `modified_annotations`
                                    // borrow before we allocate ids / mutate `self`.
                                    let mut built_annots: Vec<(
                                        u32,
                                        HashMap<String, Object>,
                                        Vec<(ObjectRef, Object)>,
                                    )> = Vec::new();
                                    if let Some(annotations) =
                                        self.modified_annotations.get(&source_page_index)
                                    {
                                        for ((annot_id, ids), annot_wrapper) in new_annotation_ids
                                            .iter()
                                            .zip(&referenced_ids)
                                            .zip(annotations.iter().filter(|a| a.is_new()))
                                        {
                                            let Some(wa) = annot_wrapper.writer_annotation() else {
                                                continue;
                                            };
                                            let mut annot_dict = wa.build(&page_refs);
                                            let ids: Vec<ObjectRef> =
                                                ids.iter().map(|&i| ObjectRef::new(i, 0)).collect();
                                            let referenced = wa.referenced_objects(
                                                &ids,
                                                ObjectRef::new(*annot_id, 0),
                                                &mut annot_dict,
                                            )?;
                                            built_annots.push((*annot_id, annot_dict, referenced));
                                        }
                                    }

                                    for (annot_id, mut annot_dict, referenced) in built_annots {
                                        // The streams and dictionaries the annotation
                                        // points at are written before it.
                                        for (object_ref, object) in referenced {
                                            let offset = writer.stream_position()?;
                                            let bytes = serialize_obj(
                                                &serializer,
                                                object_ref.id,
                                                0,
                                                &object,
                                                &encryption_handler,
                                            )?;
                                            writer.write_all(&bytes)?;
                                            xref_entries.push((object_ref.id, offset, 0, true));
                                        }
                                        // Hoist any inline appearance stream (e.g. a
                                        // watermark's `/AP /N`) into its own indirect
                                        // object; a stream may not be a direct dict value.
                                        let hoisted = hoist_appearance_streams(
                                            &mut annot_dict,
                                            &mut self.next_object_id,
                                        );
                                        for (stream_id, stream_obj) in hoisted {
                                            let offset = writer.stream_position()?;
                                            let bytes = serialize_obj(
                                                &serializer,
                                                stream_id,
                                                0,
                                                &stream_obj,
                                                &encryption_handler,
                                            )?;
                                            writer.write_all(&bytes)?;
                                            xref_entries.push((stream_id, offset, 0, true));
                                        }

                                        // Write the annotation object
                                        let offset = writer.stream_position()?;
                                        let bytes = serialize_obj(
                                            &serializer,
                                            annot_id,
                                            0,
                                            &Object::Dictionary(annot_dict),
                                            &encryption_handler,
                                        )?;
                                        writer.write_all(&bytes)?;
                                        xref_entries.push((annot_id, offset, 0, true));
                                    }
                                }

                                // Write new form field objects
                                if !new_form_field_ids.is_empty() {
                                    let page_ref_for_fields = page_ref;

                                    for (field_id, wrapper) in new_form_field_ids
                                        .iter()
                                        .zip(new_form_field_wrappers.iter())
                                    {
                                        // Build the form field dictionary
                                        let field_dict =
                                            wrapper.build_field_dict(page_ref_for_fields);

                                        // Write the form field object
                                        let offset = writer.stream_position()?;
                                        let bytes = serialize_obj(
                                            &serializer,
                                            *field_id,
                                            0,
                                            &Object::Dictionary(field_dict),
                                            &encryption_handler,
                                        )?;
                                        writer.write_all(&bytes)?;
                                        xref_entries.push((*field_id, offset, 0, true));
                                    }
                                }

                                // Write flatten annotation XObjects and overlay
                                if let Some((ref appearances, overlay_id, ref xobj_ids)) =
                                    flatten_data
                                {
                                    // Write each appearance as a Form XObject
                                    for ((obj_id, _name), appearance) in
                                        xobj_ids.iter().zip(appearances.iter())
                                    {
                                        // Build Form XObject dictionary
                                        let mut form_dict = HashMap::new();
                                        form_dict.insert(
                                            "Type".to_string(),
                                            Object::Name("XObject".to_string()),
                                        );
                                        form_dict.insert(
                                            "Subtype".to_string(),
                                            Object::Name("Form".to_string()),
                                        );
                                        form_dict
                                            .insert("FormType".to_string(), Object::Integer(1));
                                        form_dict.insert(
                                            "BBox".to_string(),
                                            Object::Array(vec![
                                                Object::Real(appearance.bbox[0] as f64),
                                                Object::Real(appearance.bbox[1] as f64),
                                                Object::Real(appearance.bbox[2] as f64),
                                                Object::Real(appearance.bbox[3] as f64),
                                            ]),
                                        );

                                        // Add matrix if present
                                        if let Some(m) = appearance.matrix {
                                            form_dict.insert(
                                                "Matrix".to_string(),
                                                Object::Array(vec![
                                                    Object::Real(m[0] as f64),
                                                    Object::Real(m[1] as f64),
                                                    Object::Real(m[2] as f64),
                                                    Object::Real(m[3] as f64),
                                                    Object::Real(m[4] as f64),
                                                    Object::Real(m[5] as f64),
                                                ]),
                                            );
                                        }

                                        // Add resources if present
                                        if let Some(ref resources) = appearance.resources {
                                            form_dict
                                                .insert("Resources".to_string(), resources.clone());
                                        }

                                        // Create stream object
                                        let form_stream = Object::Stream {
                                            dict: form_dict,
                                            data: appearance.content.clone().into(),
                                        };

                                        let offset = writer.stream_position()?;
                                        let bytes = serialize_obj(
                                            &serializer,
                                            *obj_id,
                                            0,
                                            &form_stream,
                                            &encryption_handler,
                                        )?;
                                        writer.write_all(&bytes)?;
                                        xref_entries.push((*obj_id, offset, 0, true));

                                        // Write any indirect objects this appearance depends
                                        // on (e.g. an embedded fallback-font graph).
                                        for (extra_id, extra_obj) in &appearance.extra_objects {
                                            let off = writer.stream_position()?;
                                            let b = serialize_obj(
                                                &serializer,
                                                *extra_id,
                                                0,
                                                extra_obj,
                                                &encryption_handler,
                                            )?;
                                            writer.write_all(&b)?;
                                            xref_entries.push((*extra_id, off, 0, true));
                                        }
                                    }

                                    // Write the overlay content stream that invokes the XObjects
                                    let xobj_names: Vec<String> =
                                        xobj_ids.iter().map(|(_, name)| name.clone()).collect();
                                    let overlay_content =
                                        self.generate_flatten_overlay(appearances, &xobj_names);

                                    let overlay_stream = Object::Stream {
                                        dict: HashMap::new(),
                                        data: overlay_content.into(),
                                    };

                                    let offset = writer.stream_position()?;
                                    let bytes = serialize_obj(
                                        &serializer,
                                        overlay_id,
                                        0,
                                        &overlay_stream,
                                        &encryption_handler,
                                    )?;
                                    writer.write_all(&bytes)?;
                                    xref_entries.push((overlay_id, offset, 0, true));
                                }

                                // Write redaction overlay content stream if present
                                if let Some((ref redactions, redact_overlay_id)) = redaction_data {
                                    let overlay_content =
                                        self.generate_redaction_overlay(redactions);

                                    let overlay_stream = Object::Stream {
                                        dict: HashMap::new(),
                                        data: overlay_content.into(),
                                    };

                                    let offset = writer.stream_position()?;
                                    let bytes = serialize_obj(
                                        &serializer,
                                        redact_overlay_id,
                                        0,
                                        &overlay_stream,
                                        &encryption_handler,
                                    )?;
                                    writer.write_all(&bytes)?;
                                    xref_entries.push((redact_overlay_id, offset, 0, true));
                                }

                                // Write the destructively-redacted replacement
                                // content stream. These bytes already
                                // contain the pruned content + opaque overlay;
                                // the page /Contents was repointed to this
                                // object above, orphaning the original.
                                if let Some((redacted_bytes, redacted_id)) = &destructive_redaction
                                {
                                    let redacted_stream = Object::Stream {
                                        dict: HashMap::new(),
                                        data: redacted_bytes.clone().into(),
                                    };
                                    let offset = writer.stream_position()?;
                                    let bytes = serialize_obj(
                                        &serializer,
                                        *redacted_id,
                                        0,
                                        &redacted_stream,
                                        &encryption_handler,
                                    )?;
                                    writer.write_all(&bytes)?;
                                    xref_entries.push((*redacted_id, offset, 0, true));
                                }
                                if let Some((patched_bytes, patched_id)) = &patched_stream {
                                    let patched_obj = Object::Stream {
                                        dict: HashMap::new(),
                                        data: patched_bytes.clone().into(),
                                    };
                                    let offset = writer.stream_position()?;
                                    let bytes = serialize_obj(
                                        &serializer,
                                        *patched_id,
                                        0,
                                        &patched_obj,
                                        &encryption_handler,
                                    )?;
                                    writer.write_all(&bytes)?;
                                    xref_entries.push((*patched_id, offset, 0, true));
                                }
                                // Table 192 overlays, as form XObjects.
                                let overlays: Vec<(u32, Object)> = redaction_overlay_ids
                                    .iter()
                                    .zip(
                                        self.redaction_overlays
                                            .get(&source_page_index)
                                            .map(Vec::as_slice)
                                            .unwrap_or_default(),
                                    )
                                    .map(|(id, ov)| {
                                        let dict = HashMap::from([
                                            (
                                                "Type".to_string(),
                                                Object::Name("XObject".to_string()),
                                            ),
                                            (
                                                "Subtype".to_string(),
                                                Object::Name("Form".to_string()),
                                            ),
                                            (
                                                "BBox".to_string(),
                                                Object::Array(
                                                    ov.bbox
                                                        .iter()
                                                        .map(|v| Object::Real(f64::from(*v)))
                                                        .collect(),
                                                ),
                                            ),
                                            (
                                                "Resources".to_string(),
                                                Object::Dictionary(ov.resources.clone()),
                                            ),
                                        ]);
                                        (
                                            *id,
                                            Object::Stream {
                                                dict,
                                                data: ov.content.clone().into(),
                                            },
                                        )
                                    })
                                    .collect();
                                for (id, form) in overlays {
                                    let offset = writer.stream_position()?;
                                    let bytes = serialize_obj(
                                        &serializer,
                                        id,
                                        0,
                                        &form,
                                        &encryption_handler,
                                    )?;
                                    writer.write_all(&bytes)?;
                                    xref_entries.push((id, offset, 0, true));
                                }

                                // Write form flatten XObjects and overlay if present
                                if let Some((
                                    ref form_appearances,
                                    form_overlay_id,
                                    ref form_xobj_ids,
                                )) = form_flatten_data
                                {
                                    // Write each form appearance as an XObject
                                    for ((obj_id, _), appearance) in
                                        form_xobj_ids.iter().zip(form_appearances.iter())
                                    {
                                        let mut form_dict: HashMap<String, Object> = HashMap::new();
                                        form_dict.insert(
                                            "Type".to_string(),
                                            Object::Name("XObject".to_string()),
                                        );
                                        form_dict.insert(
                                            "Subtype".to_string(),
                                            Object::Name("Form".to_string()),
                                        );
                                        form_dict
                                            .insert("FormType".to_string(), Object::Integer(1));
                                        form_dict.insert(
                                            "BBox".to_string(),
                                            Object::Array(vec![
                                                Object::Real(appearance.bbox[0] as f64),
                                                Object::Real(appearance.bbox[1] as f64),
                                                Object::Real(appearance.bbox[2] as f64),
                                                Object::Real(appearance.bbox[3] as f64),
                                            ]),
                                        );

                                        // Add matrix if present
                                        if let Some(m) = appearance.matrix {
                                            form_dict.insert(
                                                "Matrix".to_string(),
                                                Object::Array(vec![
                                                    Object::Real(m[0] as f64),
                                                    Object::Real(m[1] as f64),
                                                    Object::Real(m[2] as f64),
                                                    Object::Real(m[3] as f64),
                                                    Object::Real(m[4] as f64),
                                                    Object::Real(m[5] as f64),
                                                ]),
                                            );
                                        }

                                        // Add resources if present
                                        if let Some(ref resources) = appearance.resources {
                                            form_dict
                                                .insert("Resources".to_string(), resources.clone());
                                        }

                                        // Create stream object
                                        let form_stream = Object::Stream {
                                            dict: form_dict,
                                            data: appearance.content.clone().into(),
                                        };

                                        let offset = writer.stream_position()?;
                                        let bytes = serialize_obj(
                                            &serializer,
                                            *obj_id,
                                            0,
                                            &form_stream,
                                            &encryption_handler,
                                        )?;
                                        writer.write_all(&bytes)?;
                                        xref_entries.push((*obj_id, offset, 0, true));

                                        // Write any indirect objects this appearance depends
                                        // on (e.g. an embedded fallback-font graph).
                                        for (extra_id, extra_obj) in &appearance.extra_objects {
                                            let off = writer.stream_position()?;
                                            let b = serialize_obj(
                                                &serializer,
                                                *extra_id,
                                                0,
                                                extra_obj,
                                                &encryption_handler,
                                            )?;
                                            writer.write_all(&b)?;
                                            xref_entries.push((*extra_id, off, 0, true));
                                        }
                                    }

                                    // Write the overlay content stream that invokes the XObjects
                                    let xobj_names: Vec<String> = form_xobj_ids
                                        .iter()
                                        .map(|(_, name)| name.clone())
                                        .collect();
                                    let overlay_content = self
                                        .generate_flatten_overlay(form_appearances, &xobj_names);

                                    let overlay_stream = Object::Stream {
                                        dict: HashMap::new(),
                                        data: overlay_content.into(),
                                    };

                                    let offset = writer.stream_position()?;
                                    let bytes = serialize_obj(
                                        &serializer,
                                        form_overlay_id,
                                        0,
                                        &overlay_stream,
                                        &encryption_handler,
                                    )?;
                                    writer.write_all(&bytes)?;
                                    xref_entries.push((form_overlay_id, offset, 0, true));
                                }

                                let offset = writer.stream_position()?;
                                let bytes = serialize_obj(
                                    &serializer,
                                    page_ref.id,
                                    0,
                                    &final_page_obj,
                                    &encryption_handler,
                                )?;
                                writer.write_all(&bytes)?;
                                xref_entries.push((page_ref.id, offset, 0, true));

                                page_index += 1;
                            }
                        }
                    }
                }
            }
        }

        // Write merged pages and their dependent objects
        // Rebuild written_ids for O(1) dedup lookups in merged page loop
        written_ids.clear();
        written_ids.extend(xref_entries.iter().map(|(id, _, _, _)| *id));
        for ((page_data, &page_id), wrapper) in self
            .merged_pages
            .iter()
            .zip(merged_page_ids.iter())
            .zip(suspect_wrappers.iter())
        {
            // Set /Parent on the merged page to point to the Pages tree root
            let final_page_obj = if let Some(catalog_dict) = catalog_obj.as_dict() {
                if let Some(pages_ref) = catalog_dict.get("Pages").and_then(|p| p.as_reference()) {
                    if let Object::Dictionary(mut dict) = page_data.page_object.clone() {
                        dict.insert("Parent".to_string(), Object::Reference(pages_ref));
                        if let Some((prefix, suffix)) = wrapper {
                            let existing: Vec<Object> = match dict.get("Contents") {
                                Some(Object::Array(a)) => a.clone(),
                                Some(Object::Reference(r)) => {
                                    let target = page_data
                                        .objects
                                        .iter()
                                        .find(|(id, _)| *id == r.id)
                                        .map(|(_, o)| o.clone())
                                        .or_else(|| self.current_object(*r));
                                    match target {
                                        Some(Object::Array(a)) => a,
                                        _ => vec![Object::Reference(*r)],
                                    }
                                },
                                _ => Vec::new(),
                            };
                            let mut contents = vec![Object::Reference(ObjectRef::new(*prefix, 0))];
                            contents.extend(existing);
                            contents.push(Object::Reference(ObjectRef::new(*suffix, 0)));
                            dict.insert("Contents".to_string(), Object::Array(contents));
                        }
                        Object::Dictionary(dict)
                    } else {
                        page_data.page_object.clone()
                    }
                } else {
                    page_data.page_object.clone()
                }
            } else {
                page_data.page_object.clone()
            };

            // Write the page object
            let offset = writer.stream_position()?;
            let bytes =
                serialize_obj(&serializer, page_id, 0, &final_page_obj, &encryption_handler)?;
            writer.write_all(&bytes)?;
            xref_entries.push((page_id, offset, 0, true));
            written_ids.insert(page_id);

            // The marked-content sequence around the content of a page that
            // has no structure behind it (§14.8.2.3.1).
            if let Some((prefix, suffix)) = wrapper {
                for (id, text) in [
                    (*prefix, &b"/TagSuspect <</TagSuspect /Ordering>> BDC\n"[..]),
                    (*suffix, &b"\nEMC\n"[..]),
                ] {
                    let mut dict = HashMap::new();
                    dict.insert("Length".to_string(), Object::Integer(text.len() as i64));
                    let stream = Object::Stream {
                        dict,
                        data: text.to_vec().into(),
                    };
                    let offset = writer.stream_position()?;
                    let bytes = serialize_obj(&serializer, id, 0, &stream, &encryption_handler)?;
                    writer.write_all(&bytes)?;
                    xref_entries.push((id, offset, 0, true));
                    written_ids.insert(id);
                }
            }

            // Write all dependent objects for this page
            for (obj_id, obj) in &page_data.objects {
                // Skip if already written (dedup)
                if written_ids.contains(obj_id) {
                    continue;
                }
                let offset = writer.stream_position()?;
                let bytes = serialize_obj(&serializer, *obj_id, 0, obj, &encryption_handler)?;
                writer.write_all(&bytes)?;
                xref_entries.push((*obj_id, offset, 0, true));
                written_ids.insert(*obj_id);
            }
        }

        // Write parent-only form fields (non-terminal fields with no widget)
        // These don't belong to any specific page, so write them after page processing
        for (_, field_id, wrapper, _) in &all_form_field_data {
            if wrapper.is_parent_only() {
                // Build parent field dictionary (no widget entries)
                let field_dict = wrapper.build_parent_dict();

                // Write the parent field object
                let offset = writer.stream_position()?;
                let bytes = serialize_obj(
                    &serializer,
                    *field_id,
                    0,
                    &Object::Dictionary(field_dict),
                    &encryption_handler,
                )?;
                writer.write_all(&bytes)?;
                xref_entries.push((*field_id, offset, 0, true));
            }
        }

        // Write the document information dictionary — the caller's if they set
        // one, the document's own otherwise.
        //
        // This used to emit `/Info` **only** when metadata had been modified
        // during the session, so opening a document and saving it with no
        // metadata changes discarded the whole dictionary: Title, Author,
        // Creator, Producer, CreationDate and ModDate, on 26 of 26 documents
        // tested. `modified_info` means "the caller touched metadata" — every
        // setter populates it lazily from `get_info()` — and it was being read
        // as "the document has metadata".
        //
        // Table 15 (`docs/spec/pdf.md`:3578) makes `/Info` *optional*, so a
        // file without one conforms and this is not a `shall` violation. What
        // is wrong is that a save the caller has every reason to believe is
        // lossless silently destroys data.
        //
        // The original is re-serialised rather than its reference copied,
        // because the full rewrite renumbers every object: carrying the old
        // reference forward would name an object this file does not contain.
        let carried_info = if self.modified_info.is_none() {
            self.source
                .trailer()
                .as_dict()
                .and_then(|t| t.get("Info").and_then(|i| i.as_reference()))
                .and_then(|r| self.source.load_object(r).ok())
                .filter(|obj| obj.as_dict().is_some_and(|d| !d.is_empty()))
        } else {
            None
        };
        let info_obj = match (&self.modified_info, carried_info) {
            (Some(info), _) => Some(info.to_object()),
            (None, Some(original)) => Some(original),
            (None, None) => None,
        };
        let info_ref = if let Some(info_obj) = info_obj {
            let info_id = self.allocate_object_id();
            let offset = writer.stream_position()?;
            let bytes = serialize_obj(&serializer, info_id, 0, &info_obj, &encryption_handler)?;
            writer.write_all(&bytes)?;
            xref_entries.push((info_id, offset, 0, true));
            Some(ObjectRef::new(info_id, 0))
        } else {
            None
        };

        // ── Remaining-objects sweep ────────────────────────────────────────────
        //
        // The page-tree traversal above is deliberately shallow: it handles the
        // catalog, pages tree, page dicts, content streams, and the first level
        // of font/XObject resource references.  For documents built by
        // `DocumentBuilder` with embedded TrueType fonts, the full object graph
        // is deeper:
        //
        //   Type0 font dict  →  DescendantFonts  →  CIDFontType2 dict
        //                                         →  FontDescriptor dict
        //                                            → FontFile2 stream
        //                    →  ToUnicode CMap stream
        //
        // Any of these that were not reached above would produce dangling
        // cross-reference entries in the output, making the PDF unrenderable
        // even though it is structurally valid.  (an earlier report.)
        //
        // Solution: after the main traversal, enumerate every object ID in the
        // source document's xref table and write any that were not yet written.
        // This is safe — written_ids provides O(1) dedup, so already-written
        // objects are skipped; orphaned objects are harmless in a PDF reader.
        //
        // When garbage_collect=true, only reachable objects are written.
        // When compress=true, raw (unfiltered) streams are FlateDecode-compressed.
        //
        // NOTE: `written_ids` must be rebuilt from `xref_entries` here because
        // the merge-page and parent-field loops above push to `xref_entries`
        // without updating `written_ids`.
        written_ids.clear();
        written_ids.extend(xref_entries.iter().map(|(id, _, _, _)| *id));

        let reachable_ids = if options.garbage_collect {
            Some(self.collect_reachable_ids())
        } else {
            None
        };

        // The objects the save writes: the document's own (in-use entries and
        // recovered object-stream members), and any other number a written
        // object references that the reader resolves to an object — a free or
        // unlisted entry whose object the reader found in the file — so the
        // saved file keeps everything the reader shows. A number that resolves
        // to nothing is not written: a reference to it reads as null (§7.3.10).
        // Made with garbage collection off too: a number the table leaves
        // out altogether is found only by following the references to it.
        // The document's own objects are taken after the walk, which may run
        // the object-stream recovery, so they do not depend on what was read.
        let referenced = match &reachable_ids {
            Some(r) => r.clone(),
            None => self.collect_reachable_ids(),
        };
        let mut all_source_ids = self.source.save_object_ids();
        let listed: HashSet<u32> = all_source_ids.iter().copied().collect();
        let mut extra: Vec<u32> = referenced
            .into_iter()
            .filter(|id| *id != 0 && !listed.contains(id))
            .filter(|id| {
                self.modified_objects.contains_key(id)
                    || self
                        .source
                        .load_object(ObjectRef { id: *id, gen: 0 })
                        .is_ok_and(|o| !matches!(o, Object::Null))
            })
            .collect();
        extra.sort_unstable();
        all_source_ids.extend(extra);
        all_source_ids.sort_unstable();
        all_source_ids.dedup();
        for obj_id in all_source_ids {
            if obj_id == 0 || written_ids.contains(&obj_id) {
                continue;
            }
            // G6: never emit the original content stream of a
            // destructively-redacted page (it holds the secret bytes),
            // regardless of GC reachability.
            if self.redacted_orphan_ids.contains(&obj_id)
                || removed_page_orphans.contains(&obj_id)
                || flattened_page_nodes.contains(&obj_id)
                || replaced_outline.contains(&obj_id)
            {
                continue;
            }
            if let Some(ref reachable) = reachable_ids {
                if !reachable.contains(&obj_id) {
                    log::debug!("write_full_to_writer: GC dropping unreachable object {}", obj_id);
                    continue;
                }
            }
            // Prefer a staged modification over the original source object.
            let loaded = if let Some(m) = self.modified_objects.get(&obj_id) {
                Ok(m.clone())
            } else {
                self.load_source_object(ObjectRef { id: obj_id, gen: 0 })
            };
            match loaded {
                // A recovered body evicted from the cache past the pin bound
                // reads as null now: not written as an object in use.
                // (A recovered object whose body really is null is written.)
                Ok(Object::Null) if self.source.recovered_body_may_be_evicted(obj_id) => {
                    return Err(Error::InvalidPdf(format!(
                        "object {obj_id} recovered from an object stream could not be read \
                         again at the save; the document cannot be written without it"
                    )));
                },
                Ok(obj) => {
                    let obj = if options.compress {
                        compress_stream_if_raw(obj)
                    } else {
                        obj
                    };
                    // A page left outside the tree must not name a `/Pages`
                    // node that is not written.
                    let obj = match obj {
                        Object::Dictionary(mut d)
                            if d.get("Type").and_then(Object::as_name) == Some("Page")
                                && d.get("Parent")
                                    .and_then(Object::as_reference)
                                    .is_some_and(|p| flattened_page_nodes.contains(&p.id)) =>
                        {
                            d.remove("Parent");
                            Object::Dictionary(d)
                        },
                        other => other,
                    };
                    let offset = writer.stream_position()?;
                    let bytes = serialize_obj(&serializer, obj_id, 0, &obj, &encryption_handler)?;
                    writer.write_all(&bytes)?;
                    xref_entries.push((obj_id, offset, 0, true));
                    written_ids.insert(obj_id);
                },
                Err(e) => {
                    log::debug!(
                        "write_full_to_writer: skipping unloadable object {} during sweep: {}",
                        obj_id,
                        e
                    );
                },
            }
        }

        // Write any new objects from modified_objects whose IDs are not in the
        // original source xref (e.g. XMP streams allocated by the PDF/A converter).
        {
            let already_written: std::collections::HashSet<u32> =
                xref_entries.iter().map(|(id, _, _, _)| *id).collect();
            let new_objs: Vec<(u32, Object)> = self
                .modified_objects
                .iter()
                .filter(|(&id, _)| !already_written.contains(&id))
                .map(|(&id, obj)| (id, obj.clone()))
                .collect();
            // `modified_objects` is a HashMap; write in id order.
            let mut new_objs = new_objs;
            new_objs.sort_unstable_by_key(|(id, _)| *id);
            for (obj_id, obj) in new_objs {
                let offset = writer.stream_position()?;
                let bytes = serialize_obj(&serializer, obj_id, 0, &obj, &encryption_handler)?;
                writer.write_all(&bytes)?;
                xref_entries.push((obj_id, offset, 0, true));
            }
        }

        // Sort xref entries by object ID
        xref_entries.sort_by_key(|(id, _, _, _)| *id);

        // Write xref table
        let xref_offset = writer.stream_position()?;
        write!(writer, "xref\n")?;

        // Find max object ID
        let max_id = xref_entries
            .iter()
            .map(|(id, _, _, _)| *id)
            .max()
            .unwrap_or(0);
        write!(writer, "0 {}\n", max_id + 1)?;

        // Write entries (fill gaps with free entries)
        let mut entry_map: HashMap<u32, (u64, u16, bool)> = xref_entries
            .into_iter()
            .map(|(id, off, gen, used)| {
                let gen = if used && gen == 0 {
                    source_generations.get(&id).copied().unwrap_or(0)
                } else {
                    gen
                };
                (id, (off, gen, used))
            })
            .collect();

        // §7.5.4: the free entries form a linked list — entry 0 heads it,
        // each free entry holds the number of the next, and the last holds 0.
        // The entries are written in order, so the next free number is found
        // by a cursor that only moves forward through the free numbers: a
        // search from the start for each entry made the table quadratic in
        // the highest object number, which the file chooses.
        let is_free = |id: u32| !matches!(entry_map.get(&id), Some((_, _, true)));
        let free: Vec<u32> = (1..=max_id).filter(|&id| is_free(id)).collect();
        let mut after = 0usize;
        for id in 0..=max_id {
            while free.get(after).is_some_and(|&f| f <= id) {
                after += 1;
            }
            let next_free = free.get(after).copied().unwrap_or(0);
            match entry_map.get(&id) {
                Some((offset, gen, true)) => {
                    write!(writer, "{:010} {:05} n \n", offset, gen)?;
                },
                Some((_, gen, false)) => {
                    write!(writer, "{:010} {:05} f \n", next_free, gen)?;
                },
                // A gap: never reused (generation 65535).
                None => write!(writer, "{:010} 65535 f \n", next_free)?,
            }
        }

        // Write trailer
        write!(writer, "trailer\n")?;
        write!(writer, "<<\n")?;
        write!(writer, "  /Size {}\n", max_id + 1)?;
        write!(
            writer,
            "  /Root {} {} R\n",
            catalog_ref.id,
            source_generations
                .get(&catalog_ref.id)
                .copied()
                .unwrap_or(0)
        )?;

        if let Some(info_ref) = info_ref {
            write!(writer, "  /Info {} {} R\n", info_ref.id, info_ref.gen)?;
        }

        // Write encryption entries if encrypting
        if let Some(enc_id) = encrypt_obj_id {
            write!(writer, "  /Encrypt {} 0 R\n", enc_id)?;
        }

        // §14.4 file identifier. Encrypting, it is the one the key was made
        // with. Otherwise the source's permanent half is kept (a new one when
        // it had none) and the changing half is a digest of this version's
        // layout, so saving the same document twice gives the same bytes.
        let (id1, id2) = match file_id {
            Some(ids) => ids,
            None => {
                let mut layout = Vec::new();
                for id in 0..=max_id {
                    if let Some((offset, gen, _)) = entry_map.get(&id) {
                        layout.extend_from_slice(&id.to_be_bytes());
                        layout.extend_from_slice(&offset.to_be_bytes());
                        layout.extend_from_slice(&gen.to_be_bytes());
                    }
                }
                let changing = crate::writer::file_identifier(&[&layout]).to_vec();
                let permanent = self
                    .source
                    .file_identifier()
                    .map(|(permanent, _)| permanent)
                    .unwrap_or_else(|| changing.clone());
                (permanent, changing)
            },
        };
        let id1_hex: String = id1.iter().map(|b| format!("{:02X}", b)).collect();
        let id2_hex: String = id2.iter().map(|b| format!("{:02X}", b)).collect();
        write!(writer, "  /ID [<{}> <{}>]\n", id1_hex, id2_hex)?;

        write!(writer, ">>\n")?;
        write!(writer, "startxref\n")?;
        write!(writer, "{}\n", xref_offset)?;
        write!(writer, "%%EOF\n")?;

        writer.flush()?;
        self.is_modified = false;
        Ok(())
    }

    // === Content modification operations ===

    /// Extract hierarchical content from a page.
    ///
    /// Returns the page's hierarchical content structure with all children populated.
    /// For untagged PDFs, returns a synthetic hierarchy based on geometric analysis.
    ///
    /// # Arguments
    ///
    /// * `page_index` - The page to extract from (0-indexed)
    ///
    /// # Returns
    ///
    /// `Ok(Some(structure))` if structure is found or generated,
    /// `Ok(None)` if no structure is available,
    /// `Err` if an error occurs during extraction
    pub fn get_page_content(&mut self, page_index: usize) -> Result<Option<StructureElement>> {
        HierarchicalExtractor::extract_page(&self.source, page_index)
    }

    /// Replace the content of a page with a new structure.
    ///
    /// This replaces the page outright, and is the explicit way to do it. On
    /// save the page's content streams are discarded and one is generated from
    /// `content` alone: the page's paths, images, form XObjects, clipping and
    /// text state are not carried over, every font is written as a Standard 14
    /// face (a character without a WinAnsi code is written as `?`, with a
    /// warning), and the page's own fonts are not used. To change the text of
    /// an existing page and keep the rest, use [`Self::replace_page_text`] or
    /// [`Self::modify_structure`].
    ///
    /// On save the page gets a content stream generated from `content`. Its
    /// marked-content ids are new, and the structure tree is not rebuilt, so
    /// a tagged document is written untagged: the catalog's
    /// `/StructTreeRoot` is dropped, `/MarkInfo /Marked` is set to false, and
    /// the page loses its `/StructParents`.
    ///
    /// # Arguments
    ///
    /// * `page_index` - The page to modify (0-indexed)
    /// * `content` - The new hierarchical structure for the page
    ///
    /// # Returns
    ///
    /// `Err` if the page index is out of range
    pub fn set_page_content(&mut self, page_index: usize, content: StructureElement) -> Result<()> {
        let page_count = self.current_page_count();
        if page_index >= page_count {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of range (document has {} pages)",
                page_index, page_count
            )));
        }

        let source_index = self.source_page_of(page_index)?;
        if self.patched_content.contains_key(&source_index) {
            return Err(Error::InvalidOperation(
                "the page's text was edited in place with replace_page_text in this session; \
                 replacing the page's content now would discard those edits"
                    .to_string(),
            ));
        }
        // A destructive redaction of the page is pending as its content: a
        // replaced content would be written over it, and the redaction, with
        // any text edited in place after it, would be lost.
        if self.redacted_content.contains_key(&source_index) {
            return Err(Error::InvalidOperation(
                "the page has a destructive redaction pending in this session; replacing the \
                 page's content now would discard the redaction"
                    .to_string(),
            ));
        }
        self.modified_content.insert(source_index, content);
        self.structure_modified = true;
        self.mark_modified();
        Ok(())
    }

    /// Replace text in a page's own content stream, in place.
    ///
    /// Every occurrence of `find` shown by a text-showing operator of the
    /// page's content (`Tj`, `TJ`, `'`, `"`, ISO 32000-1 §9.4.3) is replaced
    /// by `replace`. Only the show strings change: the page's paths, images,
    /// form XObjects, clipping, marked content (so a tagged document stays
    /// tagged, §14.7.4), text state and text matrix are kept, and the new
    /// text is written in the font the run already uses, through that font's
    /// own encoding (§9.6.6, §9.7.5). Text that follows the edit in the same
    /// show operator moves with it by the glyph advances (§9.4.4); other lines
    /// are not re-flowed.
    ///
    /// Returns the number of occurrences replaced.
    ///
    /// # Errors
    ///
    /// The call changes nothing and fails when
    ///
    /// * `find` is empty, or is not shown by a text-showing operator of the
    ///   page content (it may be in a form XObject or an annotation, or be
    ///   drawn as outlines);
    /// * `find` is split across show operators, or cuts a glyph that stands
    ///   for several characters (a ligature);
    /// * a character of `replace` has no code in the font's existing
    ///   encoding ([`Error::Encode`]): a simple font offers its own codes
    ///   whose glyphs it declares, and a composite font the codes the page
    ///   already shows with it. Glyphs are never added to a font, and the
    ///   text is never written in a substitute font;
    /// * the font is one whose codes cannot be rebuilt (Type 3, vertical or
    ///   non-identity composite fonts: [`Error::Unsupported`]).
    ///
    /// Use [`Self::set_page_content`] to replace a page outright, and
    /// [`Self::replace_page_text_with`] to keep the text after an edit where it
    /// stands.
    pub fn replace_page_text(
        &mut self,
        page_index: usize,
        find: &str,
        replace: &str,
    ) -> Result<usize> {
        self.replace_page_text_with(page_index, find, replace, TextEditLayout::Flow)
    }

    /// [`Self::replace_page_text`], with the text that follows each edit in the
    /// same show operator placed as `layout` says: moved by the difference of
    /// the advances ([`TextEditLayout::Flow`], what `replace_page_text` does),
    /// or held where it stood by a `TJ` displacement of that difference
    /// ([`TextEditLayout::KeepFollowingText`], §9.4.3). Nothing else differs.
    pub fn replace_page_text_with(
        &mut self,
        page_index: usize,
        find: &str,
        replace: &str,
        layout: TextEditLayout,
    ) -> Result<usize> {
        let page_count = self.current_page_count();
        if page_index >= page_count {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of range (document has {} pages)",
                page_index, page_count
            )));
        }
        let source_index = self.source_page_of(page_index)?;
        if self.modified_content.contains_key(&source_index) {
            return Err(Error::InvalidOperation(
                "the page's content was replaced with set_page_content in this session, so \
                 there is no source content stream to edit in place"
                    .to_string(),
            ));
        }
        // A page with a pending destructive redaction edits that content.
        let redacted = self.redacted_content.contains_key(&source_index);
        let content = match self.redacted_content.get(&source_index) {
            Some(bytes) => bytes.clone(),
            None => self.get_page_content_bytes(source_index)?,
        };
        let fonts = self.build_page_font_metrics(source_index)?;
        let outcome = crate::editor::text_patch::replace_text_in_stream_with(
            &content,
            fonts.fonts(),
            find,
            replace,
            layout,
        )?;
        if redacted {
            self.redacted_content.insert(source_index, outcome.bytes);
        } else {
            self.patched_content.insert(source_index, outcome.bytes);
        }
        self.mark_modified();
        Ok(outcome.replacements)
    }

    /// Modify a page's text through a closure, in place.
    ///
    /// Extracts the page's structure, passes it to the closure, and applies
    /// the text the closure changed to the page's own content stream with
    /// [`Self::replace_page_text`]: each changed text element's old string is
    /// replaced by its new string, and nothing else of the page is rewritten.
    ///
    /// The extracted structure is a view of the page, not the page: a change
    /// to anything but a text string (adding, removing or moving elements,
    /// changing a font, a style, alternate text, a language) has no place in
    /// the content stream to be written to, and is refused with an error, as
    /// is a text element whose old string is not shown by one text-showing
    /// operator. Nothing is applied then. To replace a page's content with a
    /// new structure, use [`Self::set_page_content`] explicitly.
    ///
    /// # Arguments
    ///
    /// * `page_index` - The page to modify
    /// * `f` - Closure that modifies the structure
    ///
    /// # Example
    ///
    /// ```ignore
    /// editor.modify_structure(0, |structure| {
    ///     for child in &mut structure.children {
    ///         if let ContentElement::Text(t) = child {
    ///             t.text = t.text.replace("Draft", "Final");
    ///         }
    ///     }
    ///     Ok(())
    /// })?;
    /// ```
    pub fn modify_structure<F>(&mut self, page_index: usize, f: F) -> Result<()>
    where
        F: FnOnce(&mut StructureElement) -> Result<()>,
    {
        let original = self
            .get_page_content(page_index)?
            .ok_or_else(|| Error::InvalidPdf("No structure available for page".to_string()))?;
        let mut content = original.clone();
        f(&mut content)?;

        let edits = text_edits_between(&original, &content)?;
        if edits.is_empty() {
            return Ok(());
        }
        let source_index = self.source_page_of(page_index)?;
        let before_patched = self.patched_content.get(&source_index).cloned();
        let before_redacted = self.redacted_content.get(&source_index).cloned();
        let mut applied: Result<()> = Ok(());
        for (old, new, expected) in &edits {
            match self.replace_page_text(page_index, old, new) {
                Ok(n) if n == *expected => {},
                Ok(n) => {
                    // The page shows the text where the changed elements do not
                    // account for it: replacing it would change text the closure
                    // left alone.
                    applied = Err(Error::InvalidOperation(format!(
                        "changing {old:?} would rewrite {n} places on the page, but the \
                         changed elements account for {expected}; the other places are text \
                         the closure did not change"
                    )));
                    break;
                },
                Err(e) => {
                    applied = Err(e);
                    break;
                },
            }
        }
        if applied.is_err() {
            // All or none: put the page's content back as it was.
            match before_patched {
                Some(b) => {
                    self.patched_content.insert(source_index, b);
                },
                None => {
                    self.patched_content.remove(&source_index);
                },
            }
            if let Some(b) = before_redacted {
                self.redacted_content.insert(source_index, b);
            }
        }
        applied
    }

    /// Get the resource manager for allocating fonts, images, etc.
    ///
    /// Use this when manually constructing content elements that need resources.
    pub fn resource_manager_mut(&mut self) -> &mut ResourceManager {
        &mut self.resource_manager
    }

    /// Get a reference to the resource manager.
    pub fn resource_manager(&self) -> &ResourceManager {
        &self.resource_manager
    }

    /// Get a page for DOM-like editing.
    ///
    /// Returns a PdfPage that allows hierarchical navigation and querying
    /// of page content with a DOM-like API.
    pub fn get_page(&mut self, page_index: usize) -> Result<crate::editor::dom::PdfPage> {
        // Get the page info first
        let page_info = self.get_page_info(page_index)?;

        // A page whose content was replaced with `set_page_content` is that
        // structure, to be saved whole again: its source content is no longer
        // the page.
        let source_index = self.source_page_of(page_index)?;
        let replaced = self.modified_content.get(&source_index).cloned();
        let is_replaced = replaced.is_some();

        // Get or extract the page content
        let content = if let Some(structure) = replaced {
            structure
        } else if let Some(structure) = self.get_page_content(source_index)? {
            structure
        } else {
            // If no modified content, try to extract from original
            match HierarchicalExtractor::extract_page(&self.source, source_index)? {
                Some(structure) => structure,
                None => {
                    // Create empty structure if extraction fails
                    StructureElement {
                        structure_type: "Document".to_string(),
                        bbox: crate::geometry::Rect::new(
                            0.0,
                            0.0,
                            page_info.width,
                            page_info.height,
                        ),
                        children: Vec::new(),
                        reading_order: Some(0),
                        alt_text: None,
                        language: None,
                    }
                },
            }
        };

        // Load annotations from source document
        let read_annotations = self
            .source
            .get_annotations_with_slots(source_index)
            .unwrap_or_default();
        let entry_refs = self.annotation_entry_refs(source_index);
        let annotations: Vec<crate::editor::dom::AnnotationWrapper> = read_annotations
            .into_iter()
            .map(|(slot, annotation)| {
                crate::editor::dom::AnnotationWrapper::from_read(annotation)
                    .with_source_ref(entry_refs.get(slot).copied().flatten())
            })
            .collect();

        let page = crate::editor::dom::PdfPage::from_structure_with_annotations(
            page_index,
            content,
            page_info.width,
            page_info.height,
            annotations,
        );
        Ok(if is_replaced {
            page.as_replaced_content()
        } else {
            page
        })
    }

    /// Save a modified page back to the document.
    ///
    /// This saves both the page content and any modified annotations.
    pub fn save_page(&mut self, page: crate::editor::dom::PdfPage) -> Result<()> {
        let page_index = self.source_page_of(page.page_index)?;
        let annotations_modified = page.has_annotations_modified();

        // Extract annotations before moving root
        let annotations: Vec<crate::editor::dom::AnnotationWrapper> = if annotations_modified {
            page.annotations().to_vec()
        } else {
            Vec::new()
        };

        if page.is_loaded_from_source() {
            // Page was loaded from an existing PDF.  Use overlay approach: preserve the
            // original content stream and append only the newly added elements as a second
            // stream.  This avoids losing graphics/form-structure that the text-only
            // HierarchicalExtractor cannot round-trip.
            //
            // Always mark as modified so callers that check `is_modified()` after
            // `save_page()` continue to see the expected true value.
            self.mark_modified();
            let added: Vec<ContentElement> = page.added_children().to_vec();
            // `save_page()` can legitimately be called more than once for the same
            // page (e.g. one add_text() + save_page_from_editor() per inserted
            // element). `.insert()` here replaced any elements staged by a prior
            // call instead of accumulating them, silently dropping all but the
            // last call's additions. Extend the existing Vec instead.
            if !added.is_empty() {
                self.overlay_additions
                    .entry(page_index)
                    .or_default()
                    .extend(added);
            }

            // Pre-existing content that was edited/removed via the DOM can't be
            // captured by the overlay above (it was never "added" — see
            // `PdfPage::pending_erasures`), so destructively redact it from the
            // real content stream instead of silently dropping the edit.
            let erasures = page.pending_erasures().to_vec();
            if !erasures.is_empty() {
                let regions = self.redaction_regions.entry(page_index).or_default();
                for bbox in &erasures {
                    regions.push(crate::redaction::RedactionRegion::from_rect(
                        bbox.x,
                        bbox.y,
                        bbox.x + bbox.width,
                        bbox.y + bbox.height,
                        None,
                    ));
                }
                self.apply_redactions_destructive_for_page(
                    page_index,
                    &crate::redaction::RedactionOptions::default(),
                )?;
            }
        } else {
            // A freshly created page, or one whose content was replaced:
            // replace its entire content stream. `set_page_content` takes
            // the page's current index, not its source index.
            self.set_page_content(page.page_index, page.root)?;
        }

        // Save annotations if they were modified
        if annotations_modified {
            self.modified_annotations.insert(page_index, annotations);
            self.mark_modified();
        }

        Ok(())
    }

    /// Get the modified annotations for a page (if any).
    pub fn get_page_annotations(
        &self,
        page_index: usize,
    ) -> Option<&Vec<crate::editor::dom::AnnotationWrapper>> {
        self.modified_annotations.get(&page_index)
    }

    /// Check if a page has modified annotations.
    pub fn has_modified_annotations(&self, page_index: usize) -> bool {
        self.modified_annotations.contains_key(&page_index)
    }

    /// Edit a page with a closure, automatically saving changes.
    ///
    /// # Example
    ///
    /// ```ignore
    /// editor.edit_page(0, |page| {
    ///     let text_elements = page.find_text_containing("Hello");
    ///     for text in text_elements {
    ///         page.set_text(text.id(), "Hi")?;
    ///     }
    ///     Ok(())
    /// })?;
    /// ```
    pub fn edit_page<F>(&mut self, page_index: usize, f: F) -> Result<()>
    where
        F: FnOnce(&mut crate::editor::dom::PdfPage) -> Result<()>,
    {
        let mut page = self.get_page(page_index)?;
        f(&mut page)?;
        self.save_page(page)
    }

    /// Get a page editor for fluent/XMLDocument-style editing.
    ///
    /// # Example
    ///
    /// ```ignore
    /// editor.page_editor(0)?
    ///    .find_text_containing("Hello")?
    ///    .for_each(|mut text| {
    ///        text.set_text("Hi");
    ///        Ok(())
    ///    })?
    ///    .done()?;
    /// editor.save_page_editor_modified()?;
    /// ```
    pub fn page_editor(&mut self, page_index: usize) -> Result<crate::editor::dom::PageEditor> {
        let page = self.get_page(page_index)?;
        Ok(crate::editor::dom::PageEditor { page })
    }

    /// Save a page from the fluent editor back to the document.
    pub fn save_page_from_editor(&mut self, page: crate::editor::dom::PdfPage) -> Result<()> {
        self.save_page(page)
    }

    // =========================================================================
    // Page Properties: Rotation, Cropping
    // =========================================================================

    /// Get the rotation of a page in degrees (0, 90, 180, 270).
    ///
    /// Returns the effective rotation, considering any modifications.
    pub fn get_page_rotation(&mut self, index: usize) -> Result<i32> {
        if let Some(merged) = self.merged_page_dict(index) {
            // §7.7.3.3, Table 30: /Rotate is a multiple of 90, default 0.
            let r = merged
                .get("Rotate")
                .and_then(Object::as_integer)
                .unwrap_or(0);
            return Ok(i32::try_from(r.rem_euclid(360)).unwrap_or(0));
        }
        let source_index = self.output_to_source_index(index);
        // Check if we have a modified rotation
        if let Some(props) = self.modified_page_props.get(&source_index) {
            if let Some(rotation) = props.rotation {
                return Ok(rotation);
            }
        }

        // Otherwise get from original document
        let info = self.get_page_info(index)?;
        Ok(info.rotation)
    }

    /// Set the rotation of a page.
    ///
    /// Rotation must be 0, 90, 180, or 270 degrees.
    pub fn set_page_rotation(&mut self, index: usize, degrees: i32) -> Result<()> {
        // Validate rotation
        if ![0, 90, 180, 270].contains(&degrees) {
            return Err(Error::InvalidPdf(
                "Rotation must be 0, 90, 180, or 270 degrees".to_string(),
            ));
        }

        // Validate page index
        if index >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of range (document has {} pages)",
                index,
                self.current_page_count()
            )));
        }

        // A merged page has no source index: its own dictionary takes it.
        if let Some(slot) = self.merged_slot(index) {
            self.set_merged_page_entry(slot, "Rotate", Object::Integer(i64::from(degrees)));
            return Ok(());
        }
        // Store the modified rotation keyed by source index so serialization can find it.
        let source_index = self.output_to_source_index(index);
        let props = self.modified_page_props.entry(source_index).or_default();
        props.rotation = Some(degrees);

        self.mark_modified();
        Ok(())
    }

    /// Rotate a page by the given degrees (adds to current rotation).
    ///
    /// The result is normalized to 0, 90, 180, or 270.
    pub fn rotate_page_by(&mut self, index: usize, degrees: i32) -> Result<()> {
        let current = self.get_page_rotation(index)?;
        let new_rotation = ((current + degrees) % 360 + 360) % 360;

        // Normalize to valid PDF rotation
        let normalized = match new_rotation {
            0..=44 => 0,
            45..=134 => 90,
            135..=224 => 180,
            225..=314 => 270,
            _ => 0,
        };

        self.set_page_rotation(index, normalized)
    }

    /// Rotate all pages by the given degrees.
    pub fn rotate_all_pages(&mut self, degrees: i32) -> Result<()> {
        let count = self.current_page_count();
        for i in 0..count {
            self.rotate_page_by(i, degrees)?;
        }
        Ok(())
    }

    /// Get the MediaBox of a page (physical page size).
    ///
    /// Returns [llx, lly, urx, ury] (lower-left x, lower-left y, upper-right x, upper-right y).
    pub fn get_page_media_box(&mut self, index: usize) -> Result<[f32; 4]> {
        if index >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", index)));
        }
        if let Some(merged) = self.merged_page_dict(index) {
            return Ok(self.merged_media_box(&merged));
        }
        let source_index = self.output_to_source_index(index);
        // Check if we have a modified MediaBox
        if let Some(props) = self.modified_page_props.get(&source_index) {
            if let Some(media_box) = props.media_box {
                return Ok(media_box);
            }
        }
        // The source page's box, inherited from its ancestors where the leaf
        // does not carry one (§7.7.3.4).
        let (llx, lly, urx, ury) = self.source.get_page_media_box(source_index)?;
        Ok([llx, lly, urx, ury])
    }

    /// The page dictionary of output page `index` when it is a merged page
    /// (a duplicate or a page imported from another document), which has no
    /// object in the source.
    fn merged_page_dict(&self, index: usize) -> Option<HashMap<String, Object>> {
        let visible = self.page_order.iter().filter(|&&i| i >= 0).count();
        let merged = self.merged_pages.get(index.checked_sub(visible)?)?;
        merged.page_object.as_dict().cloned()
    }

    /// The position in `merged_pages` of output page `index`, when it is a
    /// merged page.
    fn merged_slot(&self, index: usize) -> Option<usize> {
        let visible = self.page_order.iter().filter(|&&i| i >= 0).count();
        index
            .checked_sub(visible)
            .filter(|&i| i < self.merged_pages.len())
    }

    /// The regions erased on each output page, as `(page, [llx, lly, urx,
    /// ury])` rectangles: the regions recorded for each page's source page,
    /// so a page moved, inserted before or deleted around keeps its own.
    /// A page count that cannot be read is an error, not "no regions".
    pub(crate) fn erase_regions_by_output_page(&mut self) -> Result<Vec<(usize, Vec<[f32; 4]>)>> {
        if self.erase_regions.is_empty() {
            return Ok(Vec::new());
        }
        let pages = self.page_count()?;
        Ok((0..pages)
            .filter_map(|page| {
                // A merged page has no source page and no regions of its own.
                let source = self.source_page_of(page).ok()?;
                let rects = self.erase_regions.get(&source)?;
                Some((page, rects.clone()))
            })
            .collect())
    }

    /// The source page of output page `page`. A page merged or duplicated in
    /// this session has none: an edit keyed by source page would land on
    /// whichever source page shares the number, so it is refused.
    fn source_page_of(&self, page: usize) -> Result<usize> {
        if self.merged_slot(page).is_some() {
            return Err(Error::InvalidOperation(format!(
                "page {page} was merged or duplicated in this session and has no source \
                 page; save and reopen the document to edit it this way"
            )));
        }
        Ok(self.output_to_source_index(page))
    }

    /// Set entry `key` of merged page `slot`'s own dictionary.
    fn set_merged_page_entry(&mut self, slot: usize, key: &str, value: Object) {
        if let Object::Dictionary(d) = &mut self.merged_pages[slot].page_object {
            d.insert(key.to_string(), value);
        }
        self.mark_modified();
    }

    /// A merged page's `/MediaBox`, as written into its own dictionary.
    fn merged_media_box(&self, dict: &HashMap<String, Object>) -> [f32; 4] {
        let num = |o: &Object| o.as_real().or_else(|| o.as_integer().map(|i| i as f64));
        match dict.get("MediaBox").and_then(|m| m.as_array()) {
            Some(a) if a.len() >= 4 => {
                let v: Vec<f32> = a
                    .iter()
                    .take(4)
                    .map(|o| num(o).unwrap_or(0.0) as f32)
                    .collect();
                [
                    v[0].min(v[2]),
                    v[1].min(v[3]),
                    v[0].max(v[2]),
                    v[1].max(v[3]),
                ]
            },
            _ => [0.0, 0.0, 612.0, 792.0],
        }
    }

    /// Set the MediaBox of a page.
    pub fn set_page_media_box(&mut self, index: usize, box_: [f32; 4]) -> Result<()> {
        if index >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", index)));
        }

        if let Some(slot) = self.merged_slot(index) {
            self.set_merged_page_entry(
                slot,
                "MediaBox",
                Object::Array(box_.iter().map(|&v| Object::Real(f64::from(v))).collect()),
            );
            return Ok(());
        }
        let source_index = self.output_to_source_index(index);
        let props = self.modified_page_props.entry(source_index).or_default();
        props.media_box = Some(box_);

        self.mark_modified();
        Ok(())
    }

    /// Get the CropBox of a page (visible/printable area).
    ///
    /// Returns None if no CropBox is set (defaults to MediaBox).
    pub fn get_page_crop_box(&mut self, index: usize) -> Result<Option<[f32; 4]>> {
        if let Some(merged) = self.merged_page_dict(index) {
            let num = |o: &Object| o.as_real().or_else(|| o.as_integer().map(|i| i as f64));
            return Ok(merged
                .get("CropBox")
                .and_then(Object::as_array)
                .filter(|a| a.len() >= 4)
                .map(|a| {
                    let v: Vec<f32> = a
                        .iter()
                        .take(4)
                        .map(|o| num(o).unwrap_or(0.0) as f32)
                        .collect();
                    [v[0], v[1], v[2], v[3]]
                }));
        }
        let source_index = self.output_to_source_index(index);
        // Check if we have a modified CropBox
        if let Some(props) = self.modified_page_props.get(&source_index) {
            if let Some(crop_box) = props.crop_box {
                return Ok(Some(crop_box));
            }
        }

        // Get from original document
        let page_refs = self.get_page_refs()?;
        if source_index >= page_refs.len() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", index)));
        }

        let page_ref = page_refs[source_index];
        let page_obj = self.source.load_object(page_ref)?;
        let page_dict = page_obj
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Page is not a dictionary".to_string()))?;

        if let Some(crop_box) = page_dict.get("CropBox").and_then(|c| c.as_array()) {
            if crop_box.len() >= 4 {
                let llx = crop_box[0]
                    .as_real()
                    .or_else(|| crop_box[0].as_integer().map(|i| i as f64))
                    .unwrap_or(0.0) as f32;
                let lly = crop_box[1]
                    .as_real()
                    .or_else(|| crop_box[1].as_integer().map(|i| i as f64))
                    .unwrap_or(0.0) as f32;
                let urx = crop_box[2]
                    .as_real()
                    .or_else(|| crop_box[2].as_integer().map(|i| i as f64))
                    .unwrap_or(612.0) as f32;
                let ury = crop_box[3]
                    .as_real()
                    .or_else(|| crop_box[3].as_integer().map(|i| i as f64))
                    .unwrap_or(792.0) as f32;
                return Ok(Some([llx, lly, urx, ury]));
            }
        }

        Ok(None)
    }

    /// Set the CropBox of a page.
    pub fn set_page_crop_box(&mut self, index: usize, box_: [f32; 4]) -> Result<()> {
        if index >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", index)));
        }

        if let Some(slot) = self.merged_slot(index) {
            self.set_merged_page_entry(
                slot,
                "CropBox",
                Object::Array(box_.iter().map(|&v| Object::Real(f64::from(v))).collect()),
            );
            return Ok(());
        }
        let source_index = self.output_to_source_index(index);
        let props = self.modified_page_props.entry(source_index).or_default();
        props.crop_box = Some(box_);

        self.mark_modified();
        Ok(())
    }

    /// The CropBox left on page `index` once the margins are taken off its
    /// MediaBox, each from its own side.
    ///
    /// Fails when the margins meet or cross — the box would enclose no area —
    /// or when a margin is not a finite number. The MediaBox is normalised
    /// first, since §7.9.5 lets a rectangle name its corners in either order.
    pub fn crop_box_from_margins(
        &mut self,
        index: usize,
        left: f32,
        right: f32,
        top: f32,
        bottom: f32,
    ) -> Result<[f32; 4]> {
        if ![left, right, top, bottom].iter().all(|m| m.is_finite()) {
            return Err(Error::InvalidOperation(format!(
                "crop margins must be finite numbers (left {left}, right {right}, top {top}, bottom {bottom})"
            )));
        }
        let m = self.get_page_media_box(index)?;
        let (llx, urx) = (m[0].min(m[2]), m[0].max(m[2]));
        let (lly, ury) = (m[1].min(m[3]), m[1].max(m[3]));
        let crop_box = [llx + left, lly + bottom, urx - right, ury - top];
        if crop_box[0] >= crop_box[2] || crop_box[1] >= crop_box[3] {
            return Err(Error::InvalidOperation(format!(
                "crop margins (left {left}, right {right}, top {top}, bottom {bottom}) leave no area \
                 on page {} (MediaBox {} x {})",
                index + 1,
                urx - llx,
                ury - lly
            )));
        }
        Ok(crop_box)
    }

    /// Crop margins from all pages.
    ///
    /// This sets the CropBox to be smaller than the MediaBox by the specified
    /// margins. Every page is checked before any is changed: margins that leave
    /// no area on some page fail the call and leave the document as it was.
    pub fn crop_margins(&mut self, left: f32, right: f32, top: f32, bottom: f32) -> Result<()> {
        let mut boxes = Vec::new();
        for i in 0..self.current_page_count() {
            boxes.push(self.crop_box_from_margins(i, left, right, top, bottom)?);
        }
        for (i, crop_box) in boxes.into_iter().enumerate() {
            self.set_page_crop_box(i, crop_box)?;
        }
        Ok(())
    }

    // =========================================================================
    // Content Erasing (Whiteout)
    // =========================================================================

    /// Erase a rectangular region on a page by covering it with white.
    ///
    /// This adds a white rectangle overlay that covers the specified region.
    /// The original content is not removed but hidden beneath the white overlay.
    ///
    /// # Arguments
    ///
    /// * `page` - Page index (0-based)
    /// * `rect` - Rectangle to erase [llx, lly, urx, ury]
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Erase a region in the upper-left corner
    /// editor.erase_region(0, [72.0, 700.0, 200.0, 792.0])?;
    /// editor.save("output.pdf")?;
    /// ```
    pub fn erase_region(&mut self, page: usize, rect: [f32; 4]) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }

        let source_page = self.source_page_of(page)?;
        // See `erase_regions` for why the map never holds an empty vec.
        self.erase_regions
            .entry(source_page)
            .or_default()
            .push(rect);

        self.mark_modified();
        Ok(())
    }

    /// Erase multiple rectangular regions on a page.
    pub fn erase_regions(&mut self, page: usize, rects: &[[f32; 4]]) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }

        // Erasing nothing is not the same as erasing an empty area, and the
        // difference used to escape into the file.
        //
        // `generate_erase_overlay` returns `None` for an empty region vec, so no
        // overlay stream is emitted; the save path gates on
        // `erase_regions.contains_key(page)`, which is **true for an empty
        // `Vec`**. It therefore allocated an object id and spliced it into the
        // page's `/Contents` — a reference to an object nothing ever writes.
        // §7.3.10 makes such a reference equivalent to null, so a lenient reader
        // skips it, but §7.5.4 wants the cross-reference table to describe what
        // the file contains and a strict reader may reject the page.
        //
        // `Some(vec![])` and `None` meant the same thing to one function and
        // different things to the other. Rather than add a second `is_empty()`
        // check at the save site — which would only move the agreement problem —
        // never create the entry: the map holds a page key only when that page
        // has at least one region, so the empty state cannot be represented.
        // `clear_erase_regions` removes the key for the same reason.
        if rects.is_empty() {
            return Ok(());
        }

        let source_page = self.source_page_of(page)?;
        self.erase_regions
            .entry(source_page)
            .or_default()
            .extend_from_slice(rects);

        self.mark_modified();
        Ok(())
    }

    /// Clear all pending erase operations for a page.
    pub fn clear_erase_regions(&mut self, page: usize) {
        let Ok(source_page) = self.source_page_of(page) else {
            return;
        };
        if self.erase_regions.remove(&source_page).is_some() {
            self.edit_generation += 1;
        }
    }

    /// Generate the content stream for erase overlays.
    ///
    /// Returns PDF operators that draw white rectangles over the specified regions.
    ///
    /// A whiteout covers content without removing it: the glyphs under it
    /// stay in the page's content stream, where search, copying and
    /// extraction find them. Removing them is redaction (ISO 32000-1
    /// §12.5.6.23), a separate step, so each page saved with a whiteout says
    /// so rather than letting the cover pass for removal.
    fn generate_erase_overlay(&self, page: usize) -> Option<Vec<u8>> {
        let regions = self.erase_regions.get(&page)?;
        if regions.is_empty() {
            return None;
        }
        crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::ContentChanged,
            page: Some(page),
            message: format!(
                "page {page}: {} whiteout region(s) cover content without removing it; the \
                 covered text remains in the file and is found by search and extraction \
                 (use destructive redaction to remove it)",
                regions.len()
            ),
            spec_section: Some("12.5.6.23"),
        });

        let mut content = Vec::new();

        // Save graphics state
        content.extend_from_slice(b"q\n");

        // Set fill color to white (RGB 1 1 1)
        content.extend_from_slice(b"1 1 1 rg\n");

        // Draw each rectangle
        for rect in regions {
            let x = rect[0];
            let y = rect[1];
            let width = rect[2] - rect[0];
            let height = rect[3] - rect[1];

            // Rectangle path and fill
            content.extend_from_slice(
                format!("{:.2} {:.2} {:.2} {:.2} re f\n", x, y, width, height).as_bytes(),
            );
        }

        // Restore graphics state
        content.extend_from_slice(b"Q\n");

        Some(content)
    }

    // ========================================================================
    // Annotation Flattening
    // ========================================================================

    /// Mark annotations on a page for flattening.
    ///
    /// When the document is saved, annotations on this page will be rendered
    /// into the page content and removed from the annotations array.
    ///
    /// # Arguments
    /// * `page` - The zero-based page index
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Flatten annotations on page 0
    /// editor.flatten_page_annotations(0)?;
    /// editor.save("output.pdf")?;
    /// ```
    pub fn flatten_page_annotations(&mut self, page: usize) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }

        let source_page = self.source_page_of(page)?;
        self.flatten_annotations_pages.insert(source_page);
        self.mark_modified();
        Ok(())
    }

    /// Mark all pages for annotation flattening.
    ///
    /// When the document is saved, all annotations will be rendered
    /// into the page content and removed.
    pub fn flatten_all_annotations(&mut self) -> Result<()> {
        // Marks are keyed by source page; output indices are not source
        // indices once pages have been removed or reordered.
        for page in self.output_source_indices() {
            self.flatten_annotations_pages.insert(page);
        }
        self.mark_modified();
        Ok(())
    }

    /// Check if a page has annotations marked for flattening.
    pub fn is_page_marked_for_flatten(&self, page: usize) -> bool {
        let Ok(source_page) = self.source_page_of(page) else {
            return false;
        };
        self.flatten_annotations_pages.contains(&source_page)
    }

    /// Clear the flatten annotation flag for a page.
    pub fn unmark_page_for_flatten(&mut self, page: usize) {
        let Ok(source_page) = self.source_page_of(page) else {
            return;
        };
        self.flatten_annotations_pages.remove(&source_page);
    }

    // ========================================================================
    // Form Flattening
    // ========================================================================

    /// Mark form fields on a specific page for flattening.
    ///
    /// When the document is saved, form fields (Widget annotations) on this page
    /// will be rendered into the page content. Only Widget annotations are flattened,
    /// other annotation types are preserved.
    ///
    /// # Arguments
    /// * `page` - The zero-based page index
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Flatten forms on page 0
    /// editor.flatten_forms_on_page(0)?;
    /// editor.save("flattened.pdf")?;
    /// ```
    pub fn flatten_forms_on_page(&mut self, page: usize) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }

        let source_page = self.source_page_of(page)?;
        self.flatten_forms_pages.insert(source_page);
        self.mark_modified();
        Ok(())
    }

    /// Mark all pages for form field flattening.
    ///
    /// When the document is saved, all form fields will be rendered into the page
    /// content and the AcroForm dictionary will be removed from the catalog.
    ///
    /// # Example
    ///
    /// ```ignore
    /// editor.flatten_forms()?;
    /// editor.save("flattened.pdf")?;
    /// ```
    pub fn flatten_forms(&mut self) -> Result<()> {
        // Marks are keyed by source page; output indices are not source
        // indices once pages have been removed or reordered.
        for page in self.output_source_indices() {
            self.flatten_forms_pages.insert(page);
        }
        self.remove_acroform = true;
        self.mark_modified();
        Ok(())
    }

    /// Check if a page has form fields marked for flattening.
    pub fn is_page_marked_for_form_flatten(&self, page: usize) -> bool {
        let Ok(source_page) = self.source_page_of(page) else {
            return false;
        };
        self.flatten_forms_pages.contains(&source_page)
    }

    /// Check if AcroForm will be removed on save.
    pub fn will_remove_acroform(&self) -> bool {
        self.remove_acroform
    }

    /// Warnings collected during the last save.
    ///
    /// An entry names a widget field that had no `/AP` appearance stream and
    /// could not have one generated — flattening it produces a blank
    /// rectangle — or a filled text field whose value its `/DA` font cannot
    /// show: that field is saved with no appearance and `/NeedAppearances`
    /// set, so a reader builds one, rather than with substitute characters;
    /// or a fill of a form whose calculated fields (`/CO`) were not
    /// recomputed.
    pub fn flatten_warnings(&self) -> &[String] {
        &self.flatten_warnings
    }

    /// Rebuild an AcroForm dict containing only root fields that still have at
    /// least one widget on a non-flattened page.
    ///
    /// Returns `None` if the original catalog has no AcroForm, or if the AcroForm
    /// contains `/XFA` (in which case we leave it untouched and emit a warning).
    fn rebuild_partial_acroform(
        &mut self,
        catalog_dict: &HashMap<String, Object>,
    ) -> Result<Option<Object>> {
        let acroform_obj = match catalog_dict.get("AcroForm") {
            Some(o) => o.clone(),
            None => return Ok(None),
        };

        let acroform_dict: HashMap<String, Object> = match acroform_obj {
            Object::Dictionary(d) => d,
            Object::Reference(r) => match self.source.load_object(r)? {
                Object::Dictionary(d) => d,
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };

        // XFA forms use a completely different field-addressing model; rebuilding
        // the /Fields array would break SOM expressions inside the XFA stream.
        // Leave the AcroForm as-is and warn the caller (ISO 32000-1 §12.7.8).
        if acroform_dict.contains_key("XFA") {
            self.flatten_warnings.push(
                "XFA form detected — AcroForm not rebuilt after partial flatten; \
                 XFA SOM expressions may reference flattened widgets"
                    .to_string(),
            );
            return Ok(None);
        }

        let fields_array = match acroform_dict.get("Fields") {
            Some(Object::Array(arr)) => arr.clone(),
            _ => return Ok(None),
        };

        // Build page-ref → page-index map in one tree walk
        // (per-index get_page_ref is O(n), looping it is O(n²)).
        let page_ref_to_index: HashMap<u32, usize> = self
            .source
            .all_page_refs()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .map(|(i, r)| (r.id, i))
            .collect();

        // Collect root field refs that survive the partial flatten
        let flattened = self.flatten_forms_pages.clone();
        let mut surviving: Vec<Object> = Vec::new();
        for field_entry in &fields_array {
            if let Object::Reference(field_ref) = field_entry {
                if self.field_has_surviving_widgets(field_ref, &flattened, &page_ref_to_index)? {
                    surviving.push(Object::Reference(*field_ref));
                }
            }
        }

        // Preserve all original top-level AcroForm keys; replace only /Fields.
        let mut new_acroform = acroform_dict.clone();
        new_acroform.insert("Fields".to_string(), Object::Array(surviving));
        Ok(Some(Object::Dictionary(new_acroform)))
    }

    /// Returns true if `field_ref` or any of its descendants has a widget whose
    /// `/P` page reference maps to a page that was NOT flattened.
    fn field_has_surviving_widgets(
        &mut self,
        field_ref: &ObjectRef,
        flattened_pages: &HashSet<usize>,
        page_ref_to_index: &HashMap<u32, usize>,
    ) -> Result<bool> {
        let field_obj = match self.source.load_object(*field_ref) {
            Ok(o) => o,
            Err(_) => return Ok(true), // can't load → keep to be safe
        };
        let dict = match field_obj.as_dict() {
            Some(d) => d.clone(),
            None => return Ok(true),
        };

        if let Some(Object::Array(kids)) = dict.get("Kids").cloned() {
            // Non-terminal field — recurse into kids
            for kid in &kids {
                if let Object::Reference(kid_ref) = kid {
                    if self.field_has_surviving_widgets(
                        kid_ref,
                        flattened_pages,
                        page_ref_to_index,
                    )? {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        } else {
            // Terminal field / merged field+widget — check /P (page ref)
            match dict.get("P") {
                Some(Object::Reference(page_ref)) => {
                    match page_ref_to_index.get(&page_ref.id) {
                        Some(idx) => Ok(!flattened_pages.contains(idx)),
                        // Page ref not in map — keep the field (unknown page)
                        None => Ok(true),
                    }
                },
                // No /P — keep the field
                _ => Ok(true),
            }
        }
    }

    // =========================================================================
    // File Attachments (Embedded Files)
    // =========================================================================

    /// Embed a file in the document.
    ///
    /// The file will be added to the document's EmbeddedFiles name tree
    /// when the document is saved.
    ///
    /// # Arguments
    ///
    /// * `name` - The file name (used as identifier and display name)
    /// * `data` - The file contents
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("input.pdf")?;
    /// editor.embed_file("data.csv", csv_bytes)?;
    /// editor.save("output.pdf")?;
    /// ```
    pub fn embed_file(&mut self, name: &str, data: Vec<u8>) -> Result<()> {
        let file = crate::writer::EmbeddedFile::new(name, data);
        self.embedded_files.push(file);
        self.mark_modified();
        Ok(())
    }

    /// Embed a file with additional metadata.
    ///
    /// # Arguments
    ///
    /// * `file` - The embedded file configuration
    pub fn embed_file_with_options(&mut self, file: crate::writer::EmbeddedFile) -> Result<()> {
        self.embedded_files.push(file);
        self.mark_modified();
        Ok(())
    }

    /// Associate a file with a page: the file is embedded on save and listed
    /// in the page's `/AF` array (PDF 2.0 §14.13), with its
    /// `/AFRelationship` when the file states one. A page added or merged in
    /// this session cannot carry one yet, and the call fails.
    pub fn associate_file_with_page(
        &mut self,
        index: usize,
        file: crate::writer::EmbeddedFile,
    ) -> Result<()> {
        if index >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", index)));
        }
        if self.merged_slot(index).is_some() {
            return Err(Error::InvalidPdf(format!(
                "page {index} was added in this session; a file cannot be associated with it"
            )));
        }
        let source_index = self.output_to_source_index(index);
        self.page_associated_files.push((source_index, file));
        self.mark_modified();
        Ok(())
    }

    /// Why `target` (as the dictionary `dict`) cannot take an `/AF` entry from
    /// [`Self::associate_file_with_object`], or `None` when it can.
    ///
    /// The document and each page have their own places for associated files,
    /// and a page-tree node has none. The decision is made on what the object
    /// is, not on a `/Type` a damaged file may have left off: the document's
    /// root (the trailer's `/Root`), the root of the page tree (the catalog's
    /// `/Pages`), and any dictionary with `/Kids` are refused.
    fn af_target_refusal(
        &self,
        target: ObjectRef,
        dict: &HashMap<String, Object>,
    ) -> Option<&'static str> {
        match dict.get("Type").and_then(Object::as_name) {
            Some("Page") => {
                return Some("a page's associated files are set with associate_file_with_page")
            },
            Some("Catalog") => {
                return Some("the document's associated files are set with embed_file_with_options")
            },
            Some("Pages") => {
                return Some(
                    "a page tree node has no /AF; a page's files are set with \
                     associate_file_with_page",
                )
            },
            _ => {},
        }
        let root = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(Object::as_reference);
        if root == Some(target) {
            return Some("the document's associated files are set with embed_file_with_options");
        }
        if dict.contains_key("Kids") {
            return Some(
                "a page tree node has no /AF; a page's files are set with \
                 associate_file_with_page",
            );
        }
        let tree_root = root
            .and_then(|r| self.current_object(r))
            .and_then(|catalog| {
                catalog
                    .as_dict()
                    .and_then(|d| d.get("Pages"))
                    .and_then(Object::as_reference)
            });
        if tree_root == Some(target) {
            return Some(
                "a page tree node has no /AF; a page's files are set with \
                 associate_file_with_page",
            );
        }
        None
    }

    /// Associate a file with an object other than the catalog and a page: an
    /// annotation, an XObject, a structure element (PDF 2.0 §14.13). The file
    /// is embedded on save and listed in the object's `/AF` array, after the
    /// files the object already lists, with its `/AFRelationship` when the
    /// file states one. [`AfOwner::Object`](crate::associated_files::AfOwner)
    /// reads them back.
    ///
    /// Fails when `target` is not a dictionary or a stream of the document,
    /// or is a page (use [`Self::associate_file_with_page`]).
    pub fn associate_file_with_object(
        &mut self,
        target: ObjectRef,
        file: crate::writer::EmbeddedFile,
    ) -> Result<()> {
        let object = self.current_object(target).ok_or_else(|| {
            Error::InvalidOperation(format!(
                "object {} {} R is not in the document, so a file cannot be associated with it",
                target.id, target.gen
            ))
        })?;
        let dict = match &object {
            Object::Dictionary(d) => d,
            Object::Stream { dict, .. } => dict,
            other => {
                return Err(Error::InvalidOperation(format!(
                    "object {} {} R is a {}, and only a dictionary or a stream has an /AF entry",
                    target.id,
                    target.gen,
                    other.type_name()
                )))
            },
        };
        if let Some(reason) = self.af_target_refusal(target, dict) {
            return Err(Error::InvalidOperation(reason.to_string()));
        }
        self.object_associated_files.push((target, file));
        self.mark_modified();
        Ok(())
    }

    /// Get the list of files that will be embedded on save.
    pub fn pending_embedded_files(&self) -> &[crate::writer::EmbeddedFile] {
        &self.embedded_files
    }

    /// Clear all pending embedded files.
    pub fn clear_embedded_files(&mut self) {
        self.embedded_files.clear();
    }

    // =========================================================================
    // XFA Forms Support
    // =========================================================================

    /// Check if this document contains XFA forms.
    ///
    /// XFA (XML Forms Architecture) is an XML-based form specification used
    /// in some PDFs, particularly government and financial forms.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    /// if editor.has_xfa()? {
    ///     println!("Document contains XFA forms");
    /// }
    /// ```
    pub fn has_xfa(&mut self) -> Result<bool> {
        crate::xfa::XfaExtractor::has_xfa(&mut self.source)
    }

    /// Analyze XFA forms in this document without converting.
    ///
    /// Returns information about the XFA form structure including
    /// field count, page count, and field types.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    /// let analysis = editor.analyze_xfa()?;
    ///
    /// if analysis.has_xfa {
    ///     println!("Found {} fields across {} pages",
    ///         analysis.field_count.unwrap_or(0),
    ///         analysis.page_count.unwrap_or(0));
    /// }
    /// ```
    pub fn analyze_xfa(&mut self) -> Result<crate::xfa::XfaAnalysis> {
        crate::xfa::analyze_xfa_document(&mut self.source)
    }

    /// Convert XFA forms to AcroForm and return new PDF bytes.
    ///
    /// This creates a new PDF document with the XFA forms converted to
    /// standard AcroForm fields. The original document is not modified.
    ///
    /// # Limitations
    ///
    /// This implementation supports **static conversion only**:
    /// - Extracts field definitions and current values
    /// - Converts fields to equivalent AcroForm types
    /// - Uses simple vertical stacking layout
    ///
    /// **NOT supported:**
    /// - Dynamic XFA features (scripts, calculations, conditional logic)
    /// - Complex layouts (tables, grids, repeating sections)
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("xfa_form.pdf")?;
    /// if editor.has_xfa()? {
    ///     let acroform_bytes = editor.convert_xfa_to_acroform(None)?;
    ///     std::fs::write("converted.pdf", acroform_bytes)?;
    /// }
    /// ```
    pub fn convert_xfa_to_acroform(
        &mut self,
        options: Option<crate::xfa::XfaConversionOptions>,
    ) -> Result<Vec<u8>> {
        crate::xfa::convert_xfa_document(&mut self.source, options)
    }

    // =========================================================================
    // Form Field Editing
    // =========================================================================

    /// Get all form fields from the document.
    ///
    /// Returns form fields from the document's AcroForm, including any modifications
    /// made during this editing session. Deleted fields are not included.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    /// let fields = editor.get_form_fields()?;
    ///
    /// for field in &fields {
    ///     println!("{}: {:?}", field.name(), field.value());
    /// }
    /// ```
    pub fn get_form_fields(&mut self) -> Result<Vec<FormFieldWrapper>> {
        use crate::extractors::forms::FormExtractor;

        // Extract fields from source document
        let source_fields = FormExtractor::extract_fields(&self.source)?;

        // Build page ref -> index map for resolving field page indices in
        // one tree walk (per-index get_page_ref is O(n), looping is O(n²)).
        let page_ref_map: HashMap<u32, usize> = self
            .source
            .all_page_refs()
            .unwrap_or_default()
            .into_iter()
            .enumerate()
            .map(|(i, r)| (r.id, i))
            .collect();

        let mut result = Vec::new();

        // Add original fields (wrapped), excluding deleted ones
        for field in source_fields {
            let full_name = field.full_name.clone();

            // Skip if deleted
            if self.deleted_form_fields.contains(&full_name) {
                continue;
            }

            // Check if we have a modified version
            if let Some(wrapper) = self.modified_form_fields.get(&full_name) {
                result.push(wrapper.clone());
            } else {
                // Determine page index from widget annotation's /P entry
                let page_index = field
                    .object_ref
                    .and_then(|obj_ref| self.source.load_object(obj_ref).ok())
                    .and_then(|obj| obj.as_dict().cloned())
                    .and_then(|dict| {
                        // Check /P on the field dict first (merged field+widget)
                        if let Some(page_ref) = dict.get("P").and_then(|p| p.as_reference()) {
                            return Some(page_ref);
                        }
                        // If no /P, follow /Kids to the first widget annotation
                        dict.get("Kids")
                            .and_then(|k| match k {
                                Object::Array(arr) => Some(arr.clone()),
                                Object::Reference(r) => self
                                    .source
                                    .load_object(*r)
                                    .ok()
                                    .and_then(|o| o.as_array().cloned()),
                                _ => None,
                            })
                            .and_then(|kids| kids.first().cloned())
                            .and_then(|kid_ref| {
                                kid_ref
                                    .as_reference()
                                    .and_then(|r| self.source.load_object(r).ok())
                            })
                            .and_then(|kid_obj| kid_obj.as_dict().cloned())
                            .and_then(|kid_dict| kid_dict.get("P").and_then(|p| p.as_reference()))
                    })
                    .and_then(|page_ref| page_ref_map.get(&page_ref.id).copied())
                    .unwrap_or(0);
                result.push(FormFieldWrapper::from_read(field, page_index, None));
            }
        }

        // Add new fields (not from original document), by name: the fields
        // are kept in a HashMap, and its order is not the caller's.
        let mut new_fields: Vec<(&String, &FormFieldWrapper)> = self
            .modified_form_fields
            .iter()
            .filter(|(name, w)| w.is_new() && !self.deleted_form_fields.contains(*name))
            .collect();
        new_fields.sort_by(|a, b| a.0.cmp(b.0));
        result.extend(new_fields.into_iter().map(|(_, w)| w.clone()));

        Ok(result)
    }

    /// Get the value of a specific form field by name.
    ///
    /// Returns the current value of the field, which may be the original value
    /// or a modified value if `set_form_field_value()` was called.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field (e.g., "form.section.field")
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    ///
    /// if let Some(value) = editor.get_form_field_value("email")? {
    ///     println!("Email: {:?}", value);
    /// }
    /// ```
    pub fn get_form_field_value(
        &mut self,
        name: &str,
    ) -> Result<Option<crate::editor::form_fields::FormFieldValue>> {
        use crate::editor::form_fields::FormFieldValue;
        use crate::extractors::forms::FormExtractor;

        // Check if deleted
        if self.deleted_form_fields.contains(name) {
            return Ok(None);
        }

        // Check modified fields first
        if let Some(wrapper) = self.modified_form_fields.get(name) {
            return Ok(Some(wrapper.value()));
        }

        // Look up in original document
        let source_fields = FormExtractor::extract_fields(&self.source)?;

        for field in source_fields {
            if field.full_name == name {
                return Ok(Some(FormFieldValue::of_field(&field)));
            }
        }

        Ok(None)
    }

    /// Check if a form field with the given name exists.
    ///
    /// Returns true if the field exists in the original document or was added
    /// during this editing session, and has not been deleted.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    ///
    /// if editor.has_form_field("email")? {
    ///     println!("Email field exists");
    /// }
    /// ```
    pub fn has_form_field(&mut self, name: &str) -> Result<bool> {
        use crate::extractors::forms::FormExtractor;

        // Check if deleted
        if self.deleted_form_fields.contains(name) {
            return Ok(false);
        }

        // Check modified fields (includes new fields)
        if self.modified_form_fields.contains_key(name) {
            return Ok(true);
        }

        // Look up in original document
        let source_fields = FormExtractor::extract_fields(&self.source)?;

        for field in source_fields {
            if field.full_name == name {
                return Ok(true);
            }
        }

        Ok(false)
    }

    /// Add a new form field to a page.
    ///
    /// Creates a new form field and widget annotation on the specified page.
    /// The field will be added to the document's AcroForm on save.
    ///
    /// # Arguments
    ///
    /// * `page` - The page index (0-based) where the field should appear
    /// * `widget` - A form field widget implementing `FormFieldWidget`
    ///
    /// # Returns
    ///
    /// The full qualified name of the added field, which may be modified if
    /// a field with the same name already exists.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    /// use pdf_oxide::writer::form_fields::TextFieldWidget;
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let mut editor = DocumentEditor::open("document.pdf")?;
    ///
    /// // Add a text field to page 0
    /// let name = editor.add_form_field(0,
    ///     TextFieldWidget::new("email", Rect::new(100.0, 700.0, 200.0, 20.0))
    ///         .with_value("user@example.com")
    /// )?;
    ///
    /// println!("Added field: {}", name);
    /// editor.save("output.pdf")?;
    /// ```
    pub fn add_form_field<W: crate::writer::form_fields::FormFieldWidget>(
        &mut self,
        page: usize,
        widget: W,
    ) -> Result<String> {
        // Validate page index
        let page_count = self.page_count()?;
        if page >= page_count {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of bounds (document has {} pages)",
                page, page_count
            )));
        }

        // Make name unique if it already exists
        let mut name = widget.field_name().to_string();
        let mut counter = 1;
        while self.has_form_field(&name)? {
            name = format!("{}_{}", widget.field_name(), counter);
            counter += 1;
        }

        // Create wrapper from widget
        let mut wrapper = FormFieldWrapper::from_widget(&widget, page);

        // Override name if it was modified for uniqueness
        if name != widget.field_name() {
            wrapper.name = name.clone();
        }

        // Mark document as modified
        self.mark_modified();
        self.acroform_modified = true;

        // Store in modified fields
        self.modified_form_fields.insert(name.clone(), wrapper);

        Ok(name)
    }

    /// Add a parent container field for hierarchical form fields.
    ///
    /// Parent fields are non-terminal fields that don't have a widget annotation
    /// but contain child fields via the `/Kids` array. They can be used to:
    /// - Group related fields (e.g., `address.street`, `address.city`)
    /// - Inherit properties to children (flags, field type, default appearance)
    ///
    /// # Arguments
    ///
    /// * `config` - Configuration for the parent field
    ///
    /// # Returns
    ///
    /// The full qualified name of the parent field.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::{DocumentEditor, ParentFieldConfig};
    ///
    /// let mut editor = DocumentEditor::open("document.pdf")?;
    ///
    /// // Create a parent field
    /// editor.add_parent_field(ParentFieldConfig::new("address"))?;
    ///
    /// // Add children under the parent
    /// editor.add_child_field("address", 0, TextFieldWidget::new("street", rect))?;
    /// editor.add_child_field("address", 0, TextFieldWidget::new("city", rect2))?;
    ///
    /// editor.save("output.pdf")?;
    /// ```
    pub fn add_parent_field(
        &mut self,
        config: crate::editor::form_fields::ParentFieldConfig,
    ) -> Result<String> {
        let name = config.full_name();

        // Check if parent already exists
        if self.has_form_field(&name)? {
            return Err(Error::InvalidPdf(format!("Parent field already exists: {}", name)));
        }

        // If this parent has a parent, verify it exists
        if let Some(ref parent_name) = config.parent_name {
            if !self.has_form_field(parent_name)? {
                return Err(Error::InvalidPdf(format!("Parent field not found: {}", parent_name)));
            }
        }

        // Create wrapper from config
        let wrapper = FormFieldWrapper::from_parent_config(&config);

        // Mark document as modified
        self.mark_modified();
        self.acroform_modified = true;

        // Store in modified fields
        self.modified_form_fields.insert(name.clone(), wrapper);

        Ok(name)
    }

    /// Add a form field as a child of an existing parent field.
    ///
    /// Creates a hierarchical relationship where the child field's partial name
    /// becomes the full name: `parent_name.widget_name`.
    ///
    /// # Arguments
    ///
    /// * `parent_name` - Name of the existing parent field
    /// * `page` - Page index where the widget appears (0-based)
    /// * `widget` - The form field widget to add
    ///
    /// # Returns
    ///
    /// The full qualified name of the child field.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::{DocumentEditor, ParentFieldConfig};
    /// use pdf_oxide::writer::form_fields::TextFieldWidget;
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let mut editor = DocumentEditor::open("document.pdf")?;
    ///
    /// // Create parent first
    /// editor.add_parent_field(ParentFieldConfig::new("contact"))?;
    ///
    /// // Add children
    /// let name = editor.add_child_field("contact", 0,
    ///     TextFieldWidget::new("email", Rect::new(100.0, 700.0, 200.0, 20.0))
    /// )?;
    /// assert_eq!(name, "contact.email");
    ///
    /// editor.save("output.pdf")?;
    /// ```
    pub fn add_child_field<W: crate::writer::form_fields::FormFieldWidget>(
        &mut self,
        parent_name: &str,
        page: usize,
        widget: W,
    ) -> Result<String> {
        // Validate page index
        let page_count = self.page_count()?;
        if page >= page_count {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of bounds (document has {} pages)",
                page, page_count
            )));
        }

        // Verify parent exists
        if !self.has_form_field(parent_name)? {
            return Err(Error::InvalidPdf(format!("Parent field not found: {}", parent_name)));
        }

        // Create wrapper with parent reference
        let wrapper = FormFieldWrapper::from_widget_with_parent(&widget, page, parent_name);
        let name = wrapper.name.clone();

        // Check for duplicate name
        if self.has_form_field(&name)? {
            return Err(Error::InvalidPdf(format!("Child field already exists: {}", name)));
        }

        // Mark document as modified
        self.mark_modified();
        self.acroform_modified = true;

        // Store in modified fields
        self.modified_form_fields.insert(name.clone(), wrapper);

        Ok(name)
    }

    /// Add a form field with automatic hierarchical parent creation.
    ///
    /// If the widget name contains dots (e.g., "address.street"), this method
    /// automatically creates any missing parent fields. This provides a convenient
    /// way to create hierarchical forms without manually managing parents.
    ///
    /// # Arguments
    ///
    /// * `page` - Page index where the widget appears (0-based)
    /// * `widget` - The form field widget to add
    ///
    /// # Returns
    ///
    /// The full qualified name of the added field.
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    /// use pdf_oxide::writer::form_fields::TextFieldWidget;
    /// use pdf_oxide::geometry::Rect;
    ///
    /// let mut editor = DocumentEditor::open("document.pdf")?;
    ///
    /// // Automatically creates "address" parent if needed
    /// editor.add_form_field_hierarchical(0,
    ///     TextFieldWidget::new("address.street", Rect::new(100.0, 700.0, 200.0, 20.0))
    /// )?;
    ///
    /// // Reuses existing "address" parent
    /// editor.add_form_field_hierarchical(0,
    ///     TextFieldWidget::new("address.city", Rect::new(100.0, 670.0, 200.0, 20.0))
    /// )?;
    ///
    /// // Creates nested hierarchy: "contact" -> "address" -> "zip"
    /// editor.add_form_field_hierarchical(0,
    ///     TextFieldWidget::new("contact.address.zip", Rect::new(100.0, 640.0, 100.0, 20.0))
    /// )?;
    ///
    /// editor.save("output.pdf")?;
    /// ```
    pub fn add_form_field_hierarchical<W: crate::writer::form_fields::FormFieldWidget>(
        &mut self,
        page: usize,
        widget: W,
    ) -> Result<String> {
        use crate::editor::form_fields::ParentFieldConfig;

        let full_name = widget.field_name().to_string();

        // If no dots, delegate to regular add_form_field
        if !full_name.contains('.') {
            return self.add_form_field(page, widget);
        }

        // Parse the hierarchy path
        let parts: Vec<&str> = full_name.split('.').collect();

        // Create parent fields as needed
        let mut current_parent = String::new();
        for i in 0..(parts.len() - 1) {
            let part = parts[i];
            let parent_name = if current_parent.is_empty() {
                part.to_string()
            } else {
                format!("{}.{}", current_parent, part)
            };

            // Create parent if it doesn't exist
            if !self.has_form_field(&parent_name)? {
                let mut config = ParentFieldConfig::new(part);
                if !current_parent.is_empty() {
                    config = config.with_parent(&current_parent);
                }
                self.add_parent_field(config)?;
            }

            current_parent = parent_name;
        }

        // Add the terminal field as a child
        self.add_child_field(&current_parent, page, widget)
    }

    /// Set the value of an existing form field.
    ///
    /// Modifies the value of a form field. The field must exist in the document
    /// (either from the original PDF or added via `add_form_field`).
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `value` - The new value for the field
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    ///
    /// editor.set_form_field_value("name", FormFieldValue::Text("John Doe".into()))?;
    /// editor.set_form_field_value("subscribe", FormFieldValue::Boolean(true))?;
    ///
    /// editor.save("updated.pdf")?;
    /// ```
    ///
    /// A field with the ReadOnly flag (Table 221) is set too, and keeps its
    /// flag: the user the flag means is the person filling the form in a
    /// viewer, and its values are "computed or imported from a database",
    /// which is what a program setting them does. To have the flag enforced,
    /// call [`set_form_field_value_unless_read_only`](Self::set_form_field_value_unless_read_only).
    pub fn set_form_field_value(
        &mut self,
        name: &str,
        value: crate::editor::form_fields::FormFieldValue,
    ) -> Result<()> {
        self.set_form_field_value_with(name, value, &mut None, false)
    }

    /// [`set_form_field_value`](Self::set_form_field_value), refusing a field
    /// whose `/Ff` (its own or inherited, Table 220) has the ReadOnly flag:
    /// the error names the flag, and the value is left as it was.
    pub fn set_form_field_value_unless_read_only(
        &mut self,
        name: &str,
        value: crate::editor::form_fields::FormFieldValue,
    ) -> Result<()> {
        self.set_form_field_value_with(name, value, &mut None, true)
    }

    /// [`set_form_field_value`](Self::set_form_field_value) reading the source
    /// document's fields into `source_fields` at most once, so a caller that sets
    /// many fields walks the form once, not once per field.
    fn set_form_field_value_with(
        &mut self,
        name: &str,
        value: crate::editor::form_fields::FormFieldValue,
        source_fields: &mut Option<Vec<crate::extractors::forms::FormField>>,
        honour_read_only: bool,
    ) -> Result<()> {
        use crate::extractors::forms::FormExtractor;
        // Table 221: a ReadOnly field is one "the user may not change the
        // value of". A program's fill and imported data (`honour_read_only`
        // false) are what such a field's value is made of, and set it; a
        // caller that asks for the flag (`honour_read_only`) is refused.
        let read_only = |name: &str| {
            Error::InvalidOperation(format!(
                "form field '{name}' is read-only (/Ff bit 1); set_form_field_value \
                 sets it and keeps the flag"
            ))
        };

        // Check if deleted
        if self.deleted_form_fields.contains(name) {
            return Err(Error::InvalidPdf(format!("Cannot set value on deleted field: {}", name)));
        }
        self.check_field_change(name)?;

        // Check if we already have a wrapper for this field
        if let Some(wrapper) = self.modified_form_fields.get(name) {
            if honour_read_only && !wrapper.is_new() && wrapper.is_readonly() {
                return Err(read_only(name));
            }
            self.check_button_value(wrapper, &value)?;
            if let Some(wrapper) = self.modified_form_fields.get_mut(name) {
                wrapper.set_value(value);
            }
            self.mark_modified();
            self.acroform_modified = true;
            return Ok(());
        }

        // Look up in original document and create wrapper
        if source_fields.is_none() {
            *source_fields = Some(FormExtractor::extract_fields(&self.source)?);
        }
        let found = source_fields
            .as_ref()
            .and_then(|fields| fields.iter().find(|f| f.full_name == name))
            .cloned();

        if let Some(field) = found {
            if honour_read_only
                && field.flags.unwrap_or(0) & crate::extractors::forms::field_flags::READ_ONLY != 0
            {
                return Err(read_only(name));
            }
            // Create wrapper and set value
            let obj_ref = field.object_ref;
            let mut wrapper = FormFieldWrapper::from_read(field, 0, obj_ref);
            self.check_button_value(&wrapper, &value)?;
            wrapper.set_value(value);

            self.modified_form_fields.insert(name.to_string(), wrapper);
            self.mark_modified();
            self.acroform_modified = true;
            return Ok(());
        }

        Err(Error::InvalidPdf(format!("Form field not found: {}", name)))
    }

    /// Refuse, before it is staged, a value that selects no widget of the
    /// existing button field `wrapper` (see [`Self::button_state_for`]).
    fn check_button_value(
        &self,
        wrapper: &FormFieldWrapper,
        value: &crate::editor::form_fields::FormFieldValue,
    ) -> Result<()> {
        use crate::extractors::forms::FieldType;
        if wrapper.is_new() || wrapper.field_type() != Some(&FieldType::Button) {
            return Ok(());
        }
        let Some(field) = wrapper
            .object_ref()
            .and_then(|r| self.current_object(r))
            .and_then(|o| o.as_dict().cloned())
        else {
            return Ok(());
        };
        self.button_state_for(&field, value).map(|_| ())
    }

    /// Remove a form field from the document.
    ///
    /// Marks a form field for removal. The field will be removed from the
    /// document's AcroForm and its widget annotation will be removed from
    /// the page when the document is saved.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field to remove
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    ///
    /// editor.remove_form_field("obsolete_field")?;
    ///
    /// editor.save("cleaned.pdf")?;
    /// ```
    pub fn remove_form_field(&mut self, name: &str) -> Result<()> {
        // Check if field exists
        if !self.has_form_field(name)? {
            return Err(Error::InvalidPdf(format!("Form field not found: {}", name)));
        }
        self.check_field_change(name)?;

        // Remove from modified fields if present
        let was_new = self
            .modified_form_fields
            .remove(name)
            .is_some_and(|w| w.is_new());

        // A field the document already has is taken out of the form and its
        // widgets off their pages now, in `modified_objects`, so the full
        // and the incremental save both carry the removal.
        if !was_new {
            use crate::extractors::forms::FormExtractor;
            let field_ref = FormExtractor::extract_fields(&self.source)?
                .into_iter()
                .find(|f| f.full_name == name)
                .and_then(|f| f.object_ref);
            match field_ref {
                Some(field_ref) => self.stage_field_removal(field_ref)?,
                None => {
                    return Err(Error::InvalidPdf(format!(
                        "Form field {name} has no object of its own to remove"
                    )))
                },
            }
        }

        // Add to deleted set
        self.deleted_form_fields.insert(name.to_string());

        self.mark_modified();
        self.acroform_modified = true;

        Ok(())
    }

    // ========== Form Field Property Modification APIs ==========

    /// Set a form field to read-only.
    ///
    /// A read-only field cannot be edited by the user in a PDF viewer.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `readonly` - Whether the field should be read-only
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("form.pdf")?;
    /// editor.set_form_field_readonly("signature_field", true)?;
    /// editor.save("readonly.pdf")?;
    /// ```
    pub fn set_form_field_readonly(&mut self, name: &str, readonly: bool) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_readonly(readonly);
        })
    }

    /// Set a form field as required.
    ///
    /// A required field must have a value when the form is submitted/exported.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `required` - Whether the field should be required
    pub fn set_form_field_required(&mut self, name: &str, required: bool) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_required(required);
        })
    }

    /// Set a form field's tooltip/description.
    ///
    /// The tooltip is displayed when the user hovers over the field.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `tooltip` - The tooltip text
    pub fn set_form_field_tooltip(&mut self, name: &str, tooltip: impl Into<String>) -> Result<()> {
        let tooltip_str = tooltip.into();
        self.modify_form_field(name, |wrapper| {
            wrapper.set_tooltip(tooltip_str);
        })
    }

    /// Set a form field's bounding rectangle.
    ///
    /// This changes the position and size of the field on the page.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `rect` - The new bounding rectangle
    pub fn set_form_field_rect(&mut self, name: &str, rect: Rect) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_rect(rect);
        })
    }

    /// Set a form field's maximum text length.
    ///
    /// Only applicable to text fields.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `max_len` - The maximum number of characters
    pub fn set_form_field_max_length(&mut self, name: &str, max_len: u32) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_max_length(max_len);
        })
    }

    /// Set a form field's text alignment.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `alignment` - 0 = left, 1 = center, 2 = right
    pub fn set_form_field_alignment(&mut self, name: &str, alignment: u32) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_alignment(alignment);
        })
    }

    /// Set a form field's background color.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `color` - RGB color values (0.0 to 1.0)
    pub fn set_form_field_background_color(&mut self, name: &str, color: [f32; 3]) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_background_color(color);
        })
    }

    /// Set a form field's border color.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `color` - RGB color values (0.0 to 1.0)
    pub fn set_form_field_border_color(&mut self, name: &str, color: [f32; 3]) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_border_color(color);
        })
    }

    /// Set a form field's border width.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `width` - Border width in points
    pub fn set_form_field_border_width(&mut self, name: &str, width: f32) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_border_width(width);
        })
    }

    /// Set a form field's default appearance string.
    ///
    /// The DA string specifies font, size, and color for field content.
    /// Example: "/Helv 12 Tf 0 g" for 12pt Helvetica in black.
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `da` - The default appearance string
    pub fn set_form_field_default_appearance(
        &mut self,
        name: &str,
        da: impl Into<String>,
    ) -> Result<()> {
        let da_str = da.into();
        self.modify_form_field(name, |wrapper| {
            wrapper.set_default_appearance(da_str);
        })
    }

    /// Set form field flags directly.
    ///
    /// Use this for setting custom flag combinations. Common flags:
    /// - Bit 1 (0x01): ReadOnly
    /// - Bit 2 (0x02): Required
    /// - Bit 3 (0x04): NoExport
    ///
    /// # Arguments
    ///
    /// * `name` - The full qualified name of the field
    /// * `flags` - The field flag bits
    pub fn set_form_field_flags(&mut self, name: &str, flags: u32) -> Result<()> {
        self.modify_form_field(name, |wrapper| {
            wrapper.set_flags(flags);
        })
    }

    /// Internal helper to modify a form field.
    ///
    /// Gets or creates a wrapper for the field and applies the modification.
    fn modify_form_field<F>(&mut self, name: &str, modify_fn: F) -> Result<()>
    where
        F: FnOnce(&mut FormFieldWrapper),
    {
        use crate::extractors::forms::FormExtractor;

        // Check if deleted
        if self.deleted_form_fields.contains(name) {
            return Err(Error::InvalidPdf(format!("Cannot modify deleted field: {}", name)));
        }

        // Check if we already have a wrapper for this field
        if let Some(wrapper) = self.modified_form_fields.get_mut(name) {
            modify_fn(wrapper);
            self.mark_modified();
            self.acroform_modified = true;
            return Ok(());
        }

        // Look up in original document and create wrapper
        let source_fields = FormExtractor::extract_fields(&self.source)?;

        for field in source_fields {
            if field.full_name == name {
                // Get object ref from the field
                let object_ref = field.object_ref;

                // Create wrapper
                let mut wrapper = FormFieldWrapper::from_read(field, 0, object_ref);
                modify_fn(&mut wrapper);

                self.modified_form_fields.insert(name.to_string(), wrapper);
                self.mark_modified();
                self.acroform_modified = true;
                return Ok(());
            }
        }

        Err(Error::InvalidPdf(format!("Form field not found: {}", name)))
    }

    // ========== Form Data Export APIs ==========

    /// Export form field data to FDF format.
    ///
    /// Writes all form field data (original and modified) to an FDF file.
    /// This is useful for data extraction, backup, or batch processing.
    ///
    /// # Arguments
    ///
    /// * `output_path` - Path to write the FDF file
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("filled_form.pdf")?;
    /// editor.export_form_data_fdf("form_data.fdf")?;
    /// ```
    pub fn export_form_data_fdf(&mut self, output_path: impl AsRef<std::path::Path>) -> Result<()> {
        std::fs::write(output_path, self.export_form_data_fdf_bytes()?)?;
        Ok(())
    }

    /// Export form field data to XFDF format.
    ///
    /// Writes all form field data (original and modified) to an XFDF (XML) file.
    /// XFDF is useful for web integration and human-readable data exchange.
    ///
    /// # Arguments
    ///
    /// * `output_path` - Path to write the XFDF file
    ///
    /// # Example
    ///
    /// ```ignore
    /// use pdf_oxide::editor::DocumentEditor;
    ///
    /// let mut editor = DocumentEditor::open("filled_form.pdf")?;
    /// editor.export_form_data_xfdf("form_data.xfdf")?;
    /// ```
    pub fn export_form_data_xfdf(
        &mut self,
        output_path: impl AsRef<std::path::Path>,
    ) -> Result<()> {
        std::fs::write(output_path, self.export_form_data_xfdf_bytes()?)?;
        Ok(())
    }

    /// Form field data as FDF bytes, built in memory — for targets with no
    /// filesystem, such as WebAssembly.
    pub fn export_form_data_fdf_bytes(&mut self) -> Result<Vec<u8>> {
        crate::extractors::forms::FormExtractor::fdf_bytes(&self.document_as_edited()?)
    }

    /// Form field data as XFDF bytes, built in memory.
    pub fn export_form_data_xfdf_bytes(&mut self) -> Result<Vec<u8>> {
        crate::extractors::forms::FormExtractor::xfdf_bytes(&self.document_as_edited()?)
    }

    /// Fill form fields from FDF bytes (ISO 32000-1 §12.7.7).
    ///
    /// Each entry of the file's `/Fields` is applied with
    /// [`set_form_field_value`](Self::set_form_field_value). A field the file
    /// names that the document does not have is not an error: it is reported in
    /// [`FormDataImport::unmatched`], the way a partial form-data file is
    /// normally used. A value the field refuses is an error, and the entries
    /// before it stay applied.
    pub fn import_form_data_fdf_bytes(&mut self, data: &[u8]) -> Result<FormDataImport> {
        let entries = crate::fdf::read_fdf(data)?;
        self.apply_form_data(entries)
    }

    /// Fill form fields from XFDF bytes; see
    /// [`import_form_data_fdf_bytes`](Self::import_form_data_fdf_bytes).
    pub fn import_form_data_xfdf_bytes(&mut self, data: &[u8]) -> Result<FormDataImport> {
        let entries = crate::fdf::read_xfdf(data)?;
        self.apply_form_data(entries)
    }

    fn apply_form_data(&mut self, entries: Vec<crate::fdf::FdfEntry>) -> Result<FormDataImport> {
        use crate::editor::form_fields::FormFieldValue;
        use crate::fdf::FdfValue;
        let mut report = FormDataImport::default();
        // The source document's fields are read once for the whole import.
        let mut source_fields = None;
        for entry in entries {
            let known = !self.deleted_form_fields.contains(&entry.name)
                && (self.modified_form_fields.contains_key(&entry.name) || {
                    if source_fields.is_none() {
                        source_fields = Some(
                            crate::extractors::forms::FormExtractor::extract_fields(&self.source)?,
                        );
                    }
                    source_fields
                        .as_ref()
                        .is_some_and(|fields| fields.iter().any(|f| f.full_name == entry.name))
                });
            if !known {
                report.unmatched.push(entry.name);
                continue;
            }
            let value = match entry.value {
                FdfValue::Text(text) => FormFieldValue::Text(text),
                FdfValue::Boolean(on) => FormFieldValue::Boolean(on),
                FdfValue::Name(name) => FormFieldValue::Choice(name),
                FdfValue::Array(items) => FormFieldValue::MultiChoice(items),
                FdfValue::None => continue,
            };
            self.set_form_field_value_with(&entry.name, value, &mut source_fields, false)?;
            report.applied += 1;
        }
        Ok(report)
    }

    /// The document as it would be saved now. A value set with
    /// `set_form_field_value`, a field added or deleted, waits in the editor
    /// until save; reading the source alone misses it. (`is_modified` cannot
    /// tell: a save clears it while the edits stay staged.)
    fn document_as_edited(&mut self) -> Result<PdfDocument> {
        PdfDocument::from_bytes(self.snapshot_bytes()?)
    }

    /// Get widget annotation appearances for form flattening.
    ///
    /// Returns appearance data for Widget annotations only.
    /// Generates appearance streams for widgets that don't have them.
    fn get_widget_appearances(&mut self, page: usize) -> Result<Vec<AnnotationAppearance>> {
        use crate::annotation_types::AnnotationSubtype;

        let annotations = self.source.get_annotations(page)?;
        let mut appearances = Vec::new();

        for annotation in annotations {
            // Only process Widget annotations (form fields)
            if annotation.subtype_enum != AnnotationSubtype::Widget {
                continue;
            }
            // Table 165: a Hidden widget is not shown, so it is not
            // flattened.
            if annotation.flags.suppresses(annotation.subtype.as_deref()) {
                continue;
            }

            // Skip annotations without a raw dictionary
            let raw_dict = match &annotation.raw_dict {
                Some(dict) => dict,
                None => continue,
            };

            // If this widget's value was changed via set_form_field_value, the
            // document's stored /AP is stale — it still renders the original
            // value or the empty placeholder the form writer never refreshed.
            // Regenerate the appearance from the new value so the flattened page
            // shows what was set, instead of baking the blank placeholder.
            let modified = match self.modified_widget_text(&annotation) {
                Some(text) if self.widget_value_can_be_shown(&annotation, &text) => Some(text),
                _ => None,
            };
            if let Some(text) = modified {
                // Values with CJK/emoji glyphs the /DA font cannot render are
                // regenerated with an embedded fallback font; pure-Latin values
                // return None here and fall through to the plain /DA path.
                if let Some(app) = self.regenerate_text_appearance_embedded(&annotation, &text)? {
                    appearances.push(app);
                    continue;
                }
                let mut updated = annotation.clone();
                match updated.field_type {
                    Some(crate::annotation_types::WidgetFieldType::Choice {
                        ref options, ..
                    }) => {
                        let options = options.clone();
                        updated.field_type =
                            Some(crate::annotation_types::WidgetFieldType::Choice {
                                options,
                                selected: Some(text),
                            });
                    },
                    _ => {
                        updated.field_value = Some(text);
                    },
                }
                if let Some(generated) = self.generate_widget_appearance(&updated)? {
                    appearances.push(generated);
                    continue;
                }
            }

            // Try to get appearance from AP dictionary
            let appearance_result = self.extract_widget_appearance(&annotation, raw_dict);

            match appearance_result {
                Ok(Some(appearance)) => appearances.push(appearance),
                Ok(None) => {
                    // No appearance stream - try to generate one
                    if let Some(generated) = self.generate_widget_appearance(&annotation)? {
                        appearances.push(generated);
                    } else {
                        // Widget has neither /AP nor a generatable appearance — flattening
                        // it produces a blank rectangle. Record field name as a warning.
                        let field_name = annotation
                            .raw_dict
                            .as_ref()
                            .and_then(|d| d.get("T"))
                            .and_then(|t| match t {
                                Object::String(s) => String::from_utf8(s.clone()).ok(),
                                _ => None,
                            })
                            .unwrap_or_else(|| format!("widget@page{}", page));
                        self.flatten_warnings.push(format!(
                            "field '{}' has no /AP appearance stream — flattening produces blank rectangle",
                            field_name
                        ));
                    }
                },
                Err(_) => continue,
            }
        }

        Ok(appearances)
    }

    /// Look up the value set via `set_form_field_value` for the field that owns
    /// `annotation`, if it was modified in this editing session. Used by the
    /// flattener to regenerate a stale `/AP` from the new value.
    fn modified_widget_text(&self, annotation: &crate::annotations::Annotation) -> Option<String> {
        use crate::editor::form_fields::FormFieldValue;
        let field_name = annotation.field_name.as_deref()?;
        // The widget's /T is the partial name; match the modified field by exact
        // name first, then by trailing segment for hierarchical fields.
        let wrapper = self.modified_form_fields.get(field_name).or_else(|| {
            self.modified_form_fields
                .iter()
                .find(|(full, _)| full.rsplit('.').next() == Some(field_name))
                .map(|(_, w)| w)
        })?;
        match wrapper.value() {
            FormFieldValue::Text(s) | FormFieldValue::Choice(s) => Some(s),
            _ => None,
        }
    }

    /// Resolve an object one level of indirection deep against the source. A
    /// reference that cannot be loaded resolves to null (§7.3.10) and is
    /// reported, since what the save draws from it is then a fallback.
    fn resolve_obj(&self, o: &Object) -> Object {
        match o {
            Object::Reference(r) => self.load_for_save(*r).unwrap_or(Object::Null),
            other => other.clone(),
        }
    }

    /// The interactive form's default resource dictionary (`/DR`), resolved.
    fn acroform_default_resources(&self) -> Option<Object> {
        let cat = self.source.catalog().ok()?;
        let af = self.resolve_obj(cat.as_dict()?.get("AcroForm")?);
        let dr = af.as_dict()?.get("DR")?.clone();
        Some(self.resolve_obj(&dr))
    }

    /// The field's effective default-appearance string: the widget's own `/DA`,
    /// else the document-wide AcroForm `/DA` (ISO 32000-1 §12.7.3.3, inheritable).
    fn effective_da(&self, annotation: &crate::annotations::Annotation) -> Option<String> {
        if let Some(Object::String(s)) = annotation.raw_dict.as_ref().and_then(|d| d.get("DA")) {
            return Some(String::from_utf8_lossy(s).into_owned());
        }
        let cat = self.source.catalog().ok()?;
        let af = self.resolve_obj(cat.as_dict()?.get("AcroForm")?);
        match af.as_dict()?.get("DA") {
            Some(Object::String(s)) => Some(String::from_utf8_lossy(s).into_owned()),
            _ => None,
        }
    }

    /// Parse a `/DA` string into `(font resource name incl. '/', size, rgb)`.
    /// A size of 0 means auto-size; colour defaults to black.
    fn parse_da(da: &str) -> (String, f32, (f32, f32, f32)) {
        let toks: Vec<&str> = da.split_whitespace().collect();
        let mut font = "/Helv".to_string();
        let mut size = 0.0f32;
        let mut color = (0.0, 0.0, 0.0);
        for i in 0..toks.len() {
            match toks[i] {
                "Tf" if i >= 2 => {
                    if toks[i - 2].starts_with('/') {
                        font = toks[i - 2].to_string();
                    }
                    if let Ok(s) = toks[i - 1].parse::<f32>() {
                        size = s;
                    }
                },
                "g" if i >= 1 => {
                    if let Ok(v) = toks[i - 1].parse::<f32>() {
                        color = (v, v, v);
                    }
                },
                "rg" if i >= 3 => {
                    if let (Ok(r), Ok(g), Ok(b)) = (
                        toks[i - 3].parse::<f32>(),
                        toks[i - 2].parse::<f32>(),
                        toks[i - 1].parse::<f32>(),
                    ) {
                        color = (r, g, b);
                    }
                },
                _ => {},
            }
        }
        (font, size, color)
    }

    /// A self-contained standard-14 Helvetica font dictionary (no external
    /// dependencies, so it survives the garbage-collected full rewrite).
    fn helvetica_font_dict() -> Object {
        let mut d = HashMap::new();
        d.insert("Type".to_string(), Object::Name("Font".to_string()));
        d.insert("Subtype".to_string(), Object::Name("Type1".to_string()));
        d.insert("BaseFont".to_string(), Object::Name("Helvetica".to_string()));
        d.insert("Encoding".to_string(), Object::Name("WinAnsiEncoding".to_string()));
        Object::Dictionary(d)
    }

    /// Build the `/Resources` dict for a regenerated text appearance so the
    /// `/DA` font name resolves inside the flattened form XObject.
    ///
    /// The form's `/DR` fonts are referenced from the AcroForm, which is dropped
    /// when flattening (so its font objects are garbage-collected). We therefore
    /// *inline* a self-contained font dict under the `/DA` name: the document's
    /// own font when it is a standard-14 Type1 (no embedded program), otherwise
    /// a Helvetica stand-in. Non-Latin fonts that need an embedded program are
    /// handled by the fallback-embedding path.
    fn build_text_appearance_resources(&self, da_font_name: &str) -> Object {
        let name = da_font_name.trim_start_matches('/').to_string();

        let font_dict = self
            .acroform_default_resources()
            .and_then(|dr| dr.as_dict()?.get("Font").map(|f| self.resolve_obj(f)))
            .and_then(|fonts| fonts.as_dict()?.get(&name).map(|f| self.resolve_obj(f)))
            .filter(Self::is_self_contained_simple_font)
            .unwrap_or_else(Self::helvetica_font_dict);

        let mut fonts = HashMap::new();
        fonts.insert(name, font_dict);
        let mut res = HashMap::new();
        res.insert("Font".to_string(), Object::Dictionary(fonts));
        Object::Dictionary(res)
    }

    /// True for a standard-14 Type1 font dict with no embedded font program,
    /// i.e. one that can be inlined verbatim and stay self-contained.
    fn is_self_contained_simple_font(font: &Object) -> bool {
        let Some(d) = font.as_dict() else {
            return false;
        };
        if d.get("Subtype").and_then(|s| s.as_name()) != Some("Type1") {
            return false;
        }
        // A FontDescriptor implies an embedded program / extra object graph.
        !d.contains_key("FontDescriptor")
    }

    /// Extract appearance stream from a widget annotation.
    fn extract_widget_appearance(
        &mut self,
        annotation: &crate::annotations::Annotation,
        raw_dict: &HashMap<String, Object>,
    ) -> Result<Option<AnnotationAppearance>> {
        // Get the /AP (appearance) dictionary
        let ap_dict = match raw_dict.get("AP") {
            Some(Object::Dictionary(d)) => d.clone(),
            Some(Object::Reference(ap_ref)) => match self.source.load_object(*ap_ref)? {
                Object::Dictionary(d) => d,
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };

        // Get the /N (normal appearance) entry
        let normal_appearance = match ap_dict.get("N") {
            Some(obj) => obj.clone(),
            None => return Ok(None),
        };

        // Handle appearance states (e.g., /Yes and /Off for checkboxes)
        let (appearance_obj, appearance_ref) = match normal_appearance {
            Object::Reference(ref_obj) => {
                let obj = self.source.load_object(ref_obj)?;
                (obj, Some(ref_obj))
            },
            Object::Dictionary(ref dict) => {
                // Check if this is a Form XObject or a state dictionary
                if dict.get("Type").and_then(|t| t.as_name()) == Some("XObject") {
                    (Object::Dictionary(dict.clone()), None)
                } else {
                    // This is a state dictionary - get the current appearance state
                    let state = annotation.appearance_state.as_deref().unwrap_or("Off");
                    match dict.get(state) {
                        Some(Object::Reference(ref_obj)) => {
                            let obj = self.source.load_object(*ref_obj)?;
                            (obj, Some(*ref_obj))
                        },
                        Some(obj) => (obj.clone(), None),
                        None => {
                            // Try "Yes" as fallback for checkboxes
                            if state == "Off" {
                                return Ok(None); // Off state - skip
                            }
                            match dict.get("Yes") {
                                Some(Object::Reference(ref_obj)) => {
                                    let obj = self.source.load_object(*ref_obj)?;
                                    (obj, Some(*ref_obj))
                                },
                                Some(obj) => (obj.clone(), None),
                                None => return Ok(None),
                            }
                        },
                    }
                }
            },
            _ => return Ok(None),
        };

        // Extract Form XObject properties
        let form_dict = match appearance_obj.as_dict() {
            Some(d) => d,
            None => return Ok(None),
        };

        // Get BBox
        let bbox = match form_dict.get("BBox") {
            Some(Object::Array(arr)) if arr.len() >= 4 => {
                let values: Vec<f64> = arr
                    .iter()
                    .filter_map(|o| o.as_real().or_else(|| o.as_integer().map(|i| i as f64)))
                    .collect();
                if values.len() >= 4 {
                    [
                        values[0] as f32,
                        values[1] as f32,
                        values[2] as f32,
                        values[3] as f32,
                    ]
                } else {
                    return Ok(None);
                }
            },
            _ => return Ok(None),
        };

        // Get Matrix (optional)
        let matrix = match form_dict.get("Matrix") {
            Some(Object::Array(arr)) if arr.len() >= 6 => {
                let values: Vec<f64> = arr
                    .iter()
                    .filter_map(|o| o.as_real().or_else(|| o.as_integer().map(|i| i as f64)))
                    .collect();
                if values.len() >= 6 {
                    Some([
                        values[0] as f32,
                        values[1] as f32,
                        values[2] as f32,
                        values[3] as f32,
                        values[4] as f32,
                        values[5] as f32,
                    ])
                } else {
                    None
                }
            },
            _ => None,
        };

        // Get Resources
        let resources = form_dict.get("Resources").cloned();

        // Get the annotation's Rect
        let annot_rect = annotation.rect.unwrap_or([0.0, 0.0, 0.0, 0.0]);
        let annot_rect = [
            annot_rect[0] as f32,
            annot_rect[1] as f32,
            annot_rect[2] as f32,
            annot_rect[3] as f32,
        ];

        // Get content stream bytes
        let content_bytes = if let Some(ref_obj) = appearance_ref {
            let stream_obj = self.source.load_object(ref_obj)?;
            match self
                .source
                .decode_stream_with_encryption(&stream_obj, ref_obj)
            {
                Ok(data) => data,
                Err(_) => return Ok(None),
            }
        } else {
            match appearance_obj.decode_stream_data() {
                Ok(data) => data,
                Err(_) => return Ok(None),
            }
        };

        Ok(Some(AnnotationAppearance {
            content: content_bytes.to_vec(),
            bbox,
            annot_rect,
            matrix,
            resources,
            extra_objects: Vec::new(),
        }))
    }

    /// Escape a string for a PDF literal `(...)` text operand.
    fn escape_pdf_literal(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            match c {
                '\\' => out.push_str("\\\\"),
                '(' => out.push_str("\\("),
                ')' => out.push_str("\\)"),
                '\r' => out.push_str("\\r"),
                '\n' => out.push_str("\\n"),
                _ => out.push(c),
            }
        }
        out
    }

    /// Whether a new value for a text-bearing widget can be drawn: every
    /// character is one the `/DA` font shows with a WinAnsi code or one a
    /// bundled face covers. When one is neither, baking the value would paint
    /// `?` or an empty box over the field, so the field keeps the appearance it
    /// has and the save says why (§12.7.3.3).
    fn widget_value_can_be_shown(
        &mut self,
        annotation: &crate::annotations::Annotation,
        text: &str,
    ) -> bool {
        use crate::annotation_types::WidgetFieldType;
        use crate::fonts::form_fallback;
        if !matches!(
            annotation.field_type,
            Some(WidgetFieldType::Text)
                | Some(WidgetFieldType::Choice { .. })
                | Some(WidgetFieldType::Button)
        ) {
            return true;
        }
        // A character the `/DA` font has a code for is shown by it: its code
        // is the one the font's own encoding gives (§9.10.2), not WinAnsi's,
        // so a `/Differences` array that puts a bullet at 0x80 leaves a euro
        // sign without one. Any other goes to a bundled face, which the
        // flatten can embed only under `cjk-form-fonts`.
        let (da_font, _, _) = Self::parse_da(&self.effective_da(annotation).unwrap_or_default());
        // The value is drawn in the declared font when that font has a code for
        // every character of it; otherwise in the stand-in.
        let declared = self.declared_value_font(&da_font);
        if declared
            .as_ref()
            .is_some_and(|(_, info)| da_font_codes(Some(info), text).is_ok())
        {
            return true;
        }
        // A declared font is never replaced by the stand-in. The fallback faces
        // may show the characters it lacks only when the appearance carries the
        // font as it is (a standard font): the fallback path sets the rest of
        // the value in the appearance's own font, which for any other declared
        // font is the stand-in.
        let carried = declared
            .as_ref()
            .is_none_or(|(dict, _)| Self::is_self_contained_simple_font(dict));
        let font = match declared {
            Some((_, info)) => Some(info),
            None => self.appearance_resource_font(&da_font),
        };
        // One reading of the font's codes for the whole value.
        let covered = da_font_coverage(font.as_ref(), text)
            .map(|(codes, _)| codes)
            .ok();
        let distinct: std::collections::BTreeSet<char> = text.chars().collect();
        let missing = distinct.into_iter().find(|&c| {
            if matches!(c, '\r' | '\n') || covered.as_ref().is_some_and(|k| k.code(c).is_some()) {
                return false;
            }
            !carried || form_fallback::classify(c).is_none() || form_fallback::face_for(c).is_none()
        });
        let Some(missing) = missing else {
            return true;
        };
        self.flatten_warnings.push(format!(
            "field value contains U+{:04X}, which neither the /DA font's encoding nor a \
             fallback face the flatten can embed shows; the field keeps its previous appearance",
            missing as u32
        ));
        false
    }

    /// Regenerate a *text* widget appearance whose value contains non-Latin or
    /// emoji characters by embedding bundled fallback fonts and emitting
    /// CID-keyed text (ISO 32000-1 §12.7.3.3 + §9.7 composite fonts).
    ///
    /// Returns `Ok(None)` when no fallback is needed (pure Latin-1) or available
    /// (the `cjk-form-fonts` feature is off, or a font fails to parse/embed), so
    /// the caller falls back to the plain `/DA` appearance path.
    fn regenerate_text_appearance_embedded(
        &mut self,
        annotation: &crate::annotations::Annotation,
        text: &str,
    ) -> Result<Option<AnnotationAppearance>> {
        use crate::annotation_types::WidgetFieldType;
        use crate::fonts::form_fallback;

        match annotation.field_type {
            Some(WidgetFieldType::Text)
            | Some(WidgetFieldType::Choice { .. })
            | Some(WidgetFieldType::Button) => {},
            _ => return Ok(None),
        }
        if text.is_empty() || !text.chars().any(|c| form_fallback::classify(c).is_some()) {
            return Ok(None);
        }

        #[cfg(not(feature = "cjk-form-fonts"))]
        {
            self.flatten_warnings.push(
                "field value contains non-Latin/emoji characters the /DA font cannot render; \
                 rebuild with the `cjk-form-fonts` feature to embed a fallback font when flattening"
                    .to_string(),
            );
            Ok(None)
        }

        #[cfg(feature = "cjk-form-fonts")]
        {
            self.embed_fallback_text_appearance(annotation, text)
        }
    }

    /// The `cjk-form-fonts`-gated body of [`Self::regenerate_text_appearance_embedded`].
    #[cfg(feature = "cjk-form-fonts")]
    fn embed_fallback_text_appearance(
        &mut self,
        annotation: &crate::annotations::Annotation,
        text: &str,
    ) -> Result<Option<AnnotationAppearance>> {
        use crate::fonts::form_fallback::{self, Fallback};
        use crate::writer::{build_embedded_font_objects, EmbeddedFont};
        use std::collections::BTreeMap;

        let rect = match annotation.rect {
            Some(r) => r,
            None => return Ok(None),
        };
        let width = (rect[2] - rect[0]) as f32;
        let height = (rect[3] - rect[1]) as f32;

        let (da_font, da_size, da_color) =
            Self::parse_da(&self.effective_da(annotation).unwrap_or_default());
        let font_size = if da_size > 0.0 {
            da_size
        } else {
            (height * 0.7).clamp(6.0, 12.0)
        };

        // Resource dict seeded with the /DA font (used for any Latin runs).
        let mut font_res: HashMap<String, Object> = HashMap::new();
        if let Object::Dictionary(res) = self.build_text_appearance_resources(&da_font) {
            if let Some(Object::Dictionary(f)) = res.get("Font") {
                font_res = f.clone();
            }
        }

        // Parse the value into runs, and build one EmbeddedFont per fallback
        // kind present, recording the glyphs each run uses.
        let runs = form_fallback::split_runs(text);
        let mut fonts: BTreeMap<Fallback, EmbeddedFont> = BTreeMap::new();
        for run in &runs {
            if let Some(kind) = run.fallback {
                if let std::collections::btree_map::Entry::Vacant(slot) = fonts.entry(kind) {
                    match EmbeddedFont::from_data(None, form_fallback::font_bytes(kind).to_vec()) {
                        Ok(f) => {
                            slot.insert(f);
                        },
                        // A font that won't parse → give up, use the /DA path.
                        Err(_) => return Ok(None),
                    }
                }
            }
        }
        // Per run, the original-face glyph IDs (for fallback runs).
        let mut run_gids: Vec<Vec<u16>> = Vec::with_capacity(runs.len());
        for run in &runs {
            match run.fallback {
                Some(kind) => {
                    let gids = fonts
                        .get_mut(&kind)
                        .expect("font present")
                        .encode_string(&run.text);
                    run_gids.push(gids);
                },
                None => run_gids.push(Vec::new()),
            }
        }

        // Build the embedded-font object graph for each kind and remember the
        // subset remapper + the resource name we registered it under.
        let mut extra_objects: Vec<(u32, Object)> = Vec::new();
        let mut placed: BTreeMap<Fallback, (String, crate::fonts::GlyphRemapper)> = BTreeMap::new();
        for (kind, font) in fonts.iter_mut() {
            let (ids, objs, remapper) =
                build_embedded_font_objects(font, || self.allocate_object_id())?;
            let res_name = match kind {
                Fallback::Cjk => "FbCJK",
                Fallback::Emoji => "FbEmoji",
            };
            font_res.insert(res_name.to_string(), Object::Reference(ObjectRef::new(ids.type0, 0)));
            extra_objects.extend(objs);
            placed.insert(*kind, (res_name.to_string(), remapper));
        }

        // Emit the appearance content per ISO 32000-1 §12.7.3.3.
        let mut content = String::new();
        content.push_str("/Tx BMC\nq\nBT\n");
        let (r, g, b) = da_color;
        content.push_str(&format!("{} {} {} rg\n", r, g, b));
        let y = ((height - font_size) / 2.0).max(2.0);
        content.push_str(&format!("2 {} Td\n", y));

        for (run, gids) in runs.iter().zip(run_gids.iter()) {
            match run.fallback {
                None => {
                    content.push_str(&format!("{} {} Tf\n", da_font, font_size));
                    content.push_str(&format!("({}) Tj\n", Self::escape_pdf_literal(&run.text)));
                },
                Some(kind) => {
                    let (res_name, remapper) = placed.get(&kind).expect("placed font");
                    content.push_str(&format!(
                        "{} {} Tf\n",
                        crate::lexer::name_token(res_name),
                        font_size
                    ));
                    content.push('<');
                    for &orig in gids {
                        let sub = remapper.get(orig).unwrap_or(orig);
                        content.push_str(&format!("{:04X}", sub));
                    }
                    content.push_str("> Tj\n");
                },
            }
        }
        content.push_str("ET\nQ\nEMC\n");

        let mut res = HashMap::new();
        res.insert("Font".to_string(), Object::Dictionary(font_res));

        Ok(Some(AnnotationAppearance {
            content: content.into_bytes(),
            bbox: [0.0, 0.0, width, height],
            annot_rect: [
                rect[0] as f32,
                rect[1] as f32,
                rect[2] as f32,
                rect[3] as f32,
            ],
            matrix: None,
            resources: Some(Object::Dictionary(res)),
            extra_objects,
        }))
    }

    /// Generate appearance stream for a widget without one.
    fn generate_widget_appearance(
        &self,
        annotation: &crate::annotations::Annotation,
    ) -> Result<Option<AnnotationAppearance>> {
        use crate::annotation_types::WidgetFieldType;
        use crate::geometry::Rect;
        use crate::writer::FormAppearanceGenerator;

        let rect = match annotation.rect {
            Some(r) => r,
            None => return Ok(None),
        };

        let annot_rect = [
            rect[0] as f32,
            rect[1] as f32,
            rect[2] as f32,
            rect[3] as f32,
        ];
        let width = annot_rect[2] - annot_rect[0];
        let height = annot_rect[3] - annot_rect[1];
        let geom_rect = Rect::new(0.0, 0.0, width, height);

        // Text-bearing fields regenerate per ISO 32000-1 §12.7.3.3: the font
        // name, size, and colour come from the field's /DA, and the appearance
        // /Resources are built from the form's /DR. A text-only generator (no
        // opaque background or border) avoids painting over page content the
        // field rect may overlap.
        let field_type = annotation.field_type.as_ref();
        let shape_generator = FormAppearanceGenerator::new()
            .with_background(1.0, 1.0, 1.0)
            .with_border(1.0, 0.0, 0.0, 0.0);
        let text_generator = FormAppearanceGenerator::new();

        let (da_font, da_size, da_color) =
            Self::parse_da(&self.effective_da(annotation).unwrap_or_default());
        // Auto-size (/DA size 0) → fit the annotation height with padding.
        let font_size = if da_size > 0.0 {
            da_size
        } else {
            (height * 0.7).clamp(6.0, 12.0)
        };

        // §12.7.3.3, §12.7.4.3: variable text is laid out by /Q and the
        // field flags, in the /DA colour, with the /DR font's widths.
        let raw = annotation.raw_dict.as_ref();
        let flags = annotation.field_flags.unwrap_or(0);
        let multiline = flags & (1 << 12) != 0;
        let password = flags & (1 << 13) != 0;
        let max_len = raw
            .and_then(|d| d.get("MaxLen"))
            .and_then(|m| m.as_integer())
            .and_then(|m| u32::try_from(m).ok());
        let da_string = self.effective_da(annotation).unwrap_or_default();
        let color_op = Self::da_colour_operator(&da_string);
        let layout = crate::writer::form_fields::VariableText {
            quadding: raw
                .and_then(|d| d.get("Q"))
                .and_then(|q| q.as_integer())
                .unwrap_or(0)
                .clamp(0, 2) as u8,
            comb: (flags & (1 << 24) != 0 && !multiline && !password)
                .then_some(max_len)
                .flatten(),
            multiline,
            password,
            color_op: &color_op,
        };
        let font = self.appearance_resource_font(&da_font);
        let advance = |c: char| -> f32 {
            let code = crate::fonts::encoding::unicode_to_winansi(u32::from(c));
            match (&font, code) {
                (Some(font), Some(code)) => font.get_glyph_width(u16::from(code)),
                (None, Some(code)) => stand_in_font_width(u16::from(code)),
                _ => 500.0,
            }
        };

        let mut text_resources: Option<Object> = None;
        let content_str = match field_type {
            Some(WidgetFieldType::Text) => {
                let text = annotation.field_value.as_deref().unwrap_or("");
                // The declared /DR font, when it has a code for every character
                // of the value: the value is drawn in it, by reference to the
                // document's font, in its codes and widths.
                let declared = self.declared_value_font(&da_font).and_then(|(dict, info)| {
                    let codes = da_font_codes(Some(&info), text).ok()?;
                    let code_advance =
                        |c: char| codes.code(c).map_or(0.0, |code| info.get_glyph_width(code));
                    let content = text_generator.variable_text_appearance_with(
                        geom_rect,
                        text,
                        &da_font,
                        font_size,
                        &layout,
                        &code_advance,
                        &|s| codes.operand(s),
                    )?;
                    Some((content, dict))
                });
                if let Some((content, dict)) = declared {
                    let mut fonts = HashMap::new();
                    fonts.insert(da_font.trim_start_matches('/').to_string(), dict);
                    let mut res = HashMap::new();
                    res.insert("Font".to_string(), Object::Dictionary(fonts));
                    text_resources = Some(Object::Dictionary(res));
                    content
                } else {
                    text_resources = Some(self.build_text_appearance_resources(&da_font));
                    // The value in the codes of the /DA font, and its advances:
                    // `winansi` stands for the font only when the font is WinAnsi.
                    let coded = da_font_codes(font.as_ref(), text).ok().and_then(|codes| {
                        let code_advance = |c: char| -> f32 {
                            match (&font, codes.code(c)) {
                                (Some(font), Some(code)) => font.get_glyph_width(code),
                                (None, Some(code)) => stand_in_font_width(code),
                                _ => 500.0,
                            }
                        };
                        text_generator.variable_text_appearance_with(
                            geom_rect,
                            text,
                            &da_font,
                            font_size,
                            &layout,
                            &code_advance,
                            &|s| codes.operand(s),
                        )
                    });
                    coded.unwrap_or_else(|| {
                        text_generator.variable_text_appearance(
                            geom_rect, text, &da_font, font_size, &layout, &advance,
                        )
                    })
                }
            },
            Some(WidgetFieldType::Checkbox { checked }) => {
                if *checked {
                    shape_generator.checkbox_on_appearance(geom_rect, (0.0, 0.0, 0.0))
                } else {
                    shape_generator.checkbox_off_appearance(geom_rect)
                }
            },
            Some(WidgetFieldType::Radio { selected }) => {
                if selected.is_some() {
                    shape_generator.radio_on_appearance(geom_rect, (0.0, 0.0, 0.0))
                } else {
                    shape_generator.radio_off_appearance(geom_rect)
                }
            },
            Some(WidgetFieldType::Button) => {
                let caption = annotation.field_value.as_deref().unwrap_or("");
                text_resources = Some(self.build_text_appearance_resources(&da_font));
                text_generator.button_appearance(geom_rect, caption, &da_font, font_size, da_color)
            },
            Some(WidgetFieldType::Choice { selected, .. }) => {
                let text = selected.as_deref().unwrap_or("");
                text_resources = Some(self.build_text_appearance_resources(&da_font));
                text_generator.text_field_appearance(geom_rect, text, &da_font, font_size, da_color)
            },
            Some(WidgetFieldType::Signature) | Some(WidgetFieldType::Unknown) | None => {
                return Ok(None);
            },
        };

        let content_bytes = content_str.into_bytes();
        let bbox = [0.0, 0.0, width, height];

        Ok(Some(AnnotationAppearance {
            content: content_bytes,
            bbox,
            annot_rect,
            matrix: None,
            resources: text_resources,
            extra_objects: Vec::new(),
        }))
    }

    /// Get annotation appearance stream data for flattening.
    ///
    /// Returns a list of (content_bytes, bbox, resources) for each annotation
    /// that has an appearance stream.
    /// The normal appearances of the page's annotations that flattening can
    /// paint, and the `/Annots` positions of those annotations.
    fn get_annotation_appearances(
        &mut self,
        page: usize,
    ) -> Result<(Vec<AnnotationAppearance>, std::collections::HashSet<usize>)> {
        let annotations = self.source.get_annotations_with_slots(page)?;
        let mut appearances = Vec::new();
        let mut painted = std::collections::HashSet::new();
        // An annotation a destructive redaction took is not painted back into
        // the page: an indirect one is a redacted orphan, an inline one lies
        // under the page's recorded regions.
        let entries: Vec<Object> = match self
            .source
            .get_page(page)
            .ok()
            .and_then(|p| p.as_dict().and_then(|d| d.get("Annots").cloned()))
        {
            Some(Object::Array(a)) => a,
            Some(Object::Reference(r)) => self
                .source
                .load_object(r)
                .ok()
                .and_then(|o| o.as_array().cloned())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        let inline_regions = self
            .redacted_inline_annots
            .get(&page)
            .cloned()
            .unwrap_or_default();
        let redacted = |slot: usize| match entries.get(slot) {
            Some(Object::Reference(r)) => self.redacted_orphan_ids.contains(&r.id),
            Some(Object::Dictionary(d)) => annotation_rect(d).is_some_and(|rect| {
                inline_regions
                    .iter()
                    .any(|(rs, pad)| rs.any_intersects(&rect, *pad))
            }),
            _ => false,
        };
        let taken: std::collections::HashSet<usize> = annotations
            .iter()
            .map(|(slot, _)| *slot)
            .filter(|&slot| redacted(slot))
            .collect();

        for (slot, annotation) in annotations {
            if taken.contains(&slot) {
                continue;
            }
            // Table 165: a Hidden annotation, or an Invisible one of a type
            // that is not standard, is not shown, so it is not flattened.
            if annotation.flags.suppresses(annotation.subtype.as_deref()) {
                continue;
            }

            // Skip annotations without a raw dictionary
            let raw_dict = match &annotation.raw_dict {
                Some(dict) => dict,
                None => continue,
            };

            // Get the /AP (appearance) dictionary
            let ap_dict = match raw_dict.get("AP") {
                Some(Object::Dictionary(d)) => d.clone(),
                Some(Object::Reference(ap_ref)) => match self.source.load_object(*ap_ref)? {
                    Object::Dictionary(d) => d,
                    _ => continue,
                },
                _ => continue,
            };

            // Get the /N (normal appearance) entry
            let normal_appearance = match ap_dict.get("N") {
                Some(obj) => obj.clone(),
                None => continue,
            };

            // The normal appearance can be:
            // 1. A reference to a Form XObject
            // 2. A dictionary of appearance states (e.g., for checkboxes: /Yes, /Off)
            let (appearance_obj, appearance_ref) = match normal_appearance {
                Object::Reference(ref_obj) => {
                    let obj = self.source.load_object(ref_obj)?;
                    (obj, Some(ref_obj))
                },
                Object::Dictionary(ref dict) => {
                    // Check if this is a Form XObject or a state dictionary
                    if dict.get("Type").and_then(|t| t.as_name()) == Some("XObject") {
                        (Object::Dictionary(dict.clone()), None)
                    } else {
                        // This is a state dictionary - get the current appearance state
                        let state = annotation.appearance_state.as_deref().unwrap_or("Off");
                        match dict.get(state) {
                            Some(Object::Reference(ref_obj)) => {
                                let obj = self.source.load_object(*ref_obj)?;
                                (obj, Some(*ref_obj))
                            },
                            Some(obj) => (obj.clone(), None),
                            None => continue,
                        }
                    }
                },
                _ => continue,
            };

            // Extract the Form XObject properties
            let form_dict = match appearance_obj.as_dict() {
                Some(d) => d,
                None => continue,
            };

            // Get BBox
            let bbox = match form_dict.get("BBox") {
                Some(Object::Array(arr)) if arr.len() >= 4 => {
                    let values: Vec<f64> = arr
                        .iter()
                        .filter_map(|o| o.as_real().or_else(|| o.as_integer().map(|i| i as f64)))
                        .collect();
                    if values.len() >= 4 {
                        [
                            values[0] as f32,
                            values[1] as f32,
                            values[2] as f32,
                            values[3] as f32,
                        ]
                    } else {
                        continue;
                    }
                },
                _ => continue,
            };

            // Get Matrix (optional, defaults to identity)
            let matrix = match form_dict.get("Matrix") {
                Some(Object::Array(arr)) if arr.len() >= 6 => {
                    let values: Vec<f64> = arr
                        .iter()
                        .filter_map(|o| o.as_real().or_else(|| o.as_integer().map(|i| i as f64)))
                        .collect();
                    if values.len() >= 6 {
                        Some([
                            values[0] as f32,
                            values[1] as f32,
                            values[2] as f32,
                            values[3] as f32,
                            values[4] as f32,
                            values[5] as f32,
                        ])
                    } else {
                        None
                    }
                },
                _ => None,
            };

            // Get Resources (optional)
            let resources = form_dict.get("Resources").cloned();

            // Get the annotation's Rect (position on page)
            let annot_rect = annotation.rect.unwrap_or([0.0, 0.0, 0.0, 0.0]);
            let annot_rect = [
                annot_rect[0] as f32,
                annot_rect[1] as f32,
                annot_rect[2] as f32,
                annot_rect[3] as f32,
            ];

            // Get the content stream bytes
            let content_bytes = if let Some(ref_obj) = appearance_ref {
                // Load the object and decode its stream data
                let stream_obj = match self.source.load_object(ref_obj) {
                    Ok(obj) => obj,
                    Err(_) => continue,
                };
                match self
                    .source
                    .decode_stream_with_encryption(&stream_obj, ref_obj)
                {
                    Ok(data) => data,
                    Err(_) => continue,
                }
            } else {
                // Inline stream - try to decode directly
                match appearance_obj.decode_stream_data() {
                    Ok(data) => data,
                    Err(_) => continue,
                }
            };

            appearances.push(AnnotationAppearance {
                content: content_bytes,
                bbox,
                annot_rect,
                matrix,
                resources,
                extra_objects: Vec::new(),
            });
            painted.insert(slot);
        }

        Ok((appearances, painted))
    }

    /// Replace the document outline (bookmarks, §12.3.3) with `outline` when
    /// the document is saved. The outline the file has is not written. An
    /// item that goes to a page the saved document does not have fails the
    /// save. A full rewrite writes it; an incremental update refuses it.
    pub fn set_outline(&mut self, outline: crate::writer::OutlineBuilder) {
        self.outline_change = Some(Some(outline));
        self.mark_modified();
    }

    /// Remove the document outline when the document is saved: the catalog
    /// has no `/Outlines` and the outline's items are not written.
    pub fn clear_outline(&mut self) {
        self.outline_change = Some(None);
        self.mark_modified();
    }

    /// The object numbers of the source's outline root, its items, and what
    /// only they lead to: an item's action, an indirect destination, a file
    /// specification. An object the rest of the saved document reaches (a
    /// page, a structure element) is not among them.
    fn source_outline_ids(&self) -> HashSet<u32> {
        const MAX_ITEMS: usize = 1_000_000;
        let root = self
            .source
            .catalog()
            .ok()
            .and_then(|c| c.as_dict().and_then(|d| d.get("Outlines").cloned()))
            .and_then(|o| o.as_reference());
        // The document as it will be saved, reached without the outline:
        // the catalog staged for the save no longer names the old root.
        let kept = self.collect_reachable_ids();
        let mut ids: HashSet<u32> = HashSet::new();
        let mut stack: Vec<ObjectRef> = root.into_iter().collect();
        while let Some(node) = stack.pop() {
            if ids.len() >= MAX_ITEMS || kept.contains(&node.id) || !ids.insert(node.id) {
                continue;
            }
            let Ok(object) = self
                .source
                .load_object(ObjectRef::new(node.id, self.source.object_generation(node.id)))
            else {
                continue;
            };
            fn references(object: &Object, out: &mut Vec<ObjectRef>) {
                match object {
                    Object::Reference(r) => out.push(*r),
                    Object::Array(a) => a.iter().for_each(|o| references(o, out)),
                    Object::Dictionary(d) => d.values().for_each(|o| references(o, out)),
                    Object::Stream { dict, .. } => dict.values().for_each(|o| references(o, out)),
                    _ => {},
                }
            }
            references(&object, &mut stack);
        }
        ids
    }

    /// Stage the catalog's `/Outlines` and the outline's objects for
    /// [`Self::set_outline`] / [`Self::clear_outline`].
    fn stage_outline_change(&mut self) -> Result<()> {
        use crate::writer::{OutlineDestination, OutlineItem};
        let Some(change) = self.outline_change.take() else {
            return Ok(());
        };
        let result = (|| -> Result<()> {
            let catalog_ref = self
                .source
                .trailer()
                .as_dict()
                .and_then(|d| d.get("Root"))
                .and_then(|r| r.as_reference())
                .ok_or_else(|| Error::InvalidPdf("Missing catalog reference".to_string()))?;
            let mut catalog = self
                .current_object(catalog_ref)
                .and_then(|c| c.as_dict().cloned())
                .ok_or_else(|| Error::InvalidPdf("the catalog is not a dictionary".to_string()))?;
            let built = match change.as_ref() {
                Some(outline) if !outline.is_empty() => {
                    // The pages the saved tree lists, in order.
                    let source_refs = self.source.all_page_refs()?;
                    let mut refs: Vec<ObjectRef> = self
                        .page_order
                        .iter()
                        .filter(|&&i| i >= 0)
                        .filter_map(|&i| source_refs.get(i as usize).copied())
                        .collect();
                    for merged in &self.merged_pages {
                        let id = merged.page_id.ok_or_else(|| {
                            Error::InvalidOperation(
                                "a merged page has no object number to name in the outline"
                                    .to_string(),
                            )
                        })?;
                        refs.push(ObjectRef::new(id, 0));
                    }
                    fn check(items: &[OutlineItem], pages: usize) -> Result<()> {
                        for item in items {
                            let page = match &item.destination {
                                OutlineDestination::Page(p) => Some(*p),
                                OutlineDestination::PageFit { page, .. } => Some(*page),
                                _ => None,
                            };
                            if let Some(p) = page.filter(|&p| p >= pages) {
                                return Err(Error::InvalidOperation(format!(
                                    "outline item \"{}\" goes to page {p}, but the saved \
                                     document has {pages} pages that can be named",
                                    item.title
                                )));
                            }
                            check(&item.children, pages)?;
                        }
                        Ok(())
                    }
                    check(outline.items(), refs.len())?;
                    // §12.3.3, Table 153: /SE is an indirect reference to a
                    // structure element of this document.
                    for (title, element) in outline.structure_elements() {
                        let is_element = self
                            .current_object(element)
                            .as_ref()
                            .and_then(Object::as_dict)
                            .is_some_and(|d| {
                                d.contains_key("S")
                                    && d.get("Type")
                                        .is_none_or(|t| t.as_name() == Some("StructElem"))
                            });
                        if !is_element {
                            return Err(Error::InvalidOperation(format!(
                                "outline item \"{title}\" names {} {} R as its structure \
                                 element (/SE), which is not a structure element of the \
                                 document",
                                element.id, element.gen
                            )));
                        }
                    }
                    outline.build(&refs, self.next_object_id)
                },
                _ => None,
            };
            match built {
                Some(built) => {
                    self.next_object_id = built.next_obj_id;
                    let mut objects: Vec<(u32, Object)> = built.objects.into_iter().collect();
                    objects.sort_by_key(|(id, _)| *id);
                    for (id, object) in objects {
                        self.modified_objects.insert(id, object);
                    }
                    catalog.insert("Outlines".to_string(), Object::Reference(built.root_ref));
                },
                None => {
                    catalog.remove("Outlines");
                },
            }
            self.modified_objects
                .insert(catalog_ref.id, Object::Dictionary(catalog));
            Ok(())
        })();
        self.outline_change = Some(change);
        result
    }

    /// Whether the catalog's `/MarkInfo` claims the document is tagged
    /// (§14.8.1, Table 321).
    fn document_claims_tagging(&self) -> bool {
        self.source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(Object::as_reference)
            .and_then(|r| self.current_object(r))
            .and_then(|c| c.as_dict().and_then(|d| d.get("MarkInfo").cloned()))
            .and_then(|m| self.current_resolved(&m))
            .and_then(|m| m.as_dict().map(|d| d.get("Marked").cloned()))
            .flatten()
            == Some(Object::Boolean(true))
    }

    /// A page that came into the document (imported, or copied) without any
    /// structure behind its content: no `/StructParents`, and content to
    /// have one.
    fn merged_page_lacks_structure(&self, page: &MergedPageData) -> bool {
        page.page_object.as_dict().is_some_and(|d| {
            !d.contains_key("StructParents")
                && d.get("Contents")
                    .is_some_and(|c| !self.page_content_is_empty(page, c, 0))
        })
    }

    /// Whether a page's `/Contents` entry holds no content: nothing, an
    /// array of such, or a stream with no data.
    fn page_content_is_empty(
        &self,
        page: &MergedPageData,
        contents: &Object,
        depth: usize,
    ) -> bool {
        match contents {
            Object::Null => true,
            Object::Array(items) => {
                depth < 4
                    && items
                        .iter()
                        .all(|item| self.page_content_is_empty(page, item, depth + 1))
            },
            Object::Reference(r) => {
                // An imported page's objects travel with it.
                let target = page
                    .objects
                    .iter()
                    .find(|(id, _)| *id == r.id)
                    .map(|(_, object)| object.clone())
                    .or_else(|| self.current_object(*r));
                match target {
                    Some(Object::Stream { data, .. }) => data.is_empty(),
                    Some(other) => depth < 4 && self.page_content_is_empty(page, &other, depth + 1),
                    None => true,
                }
            },
            Object::Stream { data, .. } => data.is_empty(),
            _ => false,
        }
    }

    /// In a document that claims to be tagged, a page that came in without
    /// structure is written with its content in marked content tagged
    /// `TagSuspect` with the value `Ordering` (§14.8.2.3.1), and `/MarkInfo`
    /// then carries `/Suspects true`, which that section requires of a
    /// document with such content. `/Marked` is left as it is: the pages the
    /// document already had are still tagged.
    fn stage_suspect_untagged_imports(&mut self) -> Result<()> {
        if !self.document_claims_tagging()
            || !self
                .merged_pages
                .iter()
                .any(|page| self.merged_page_lacks_structure(page))
        {
            return Ok(());
        }
        let Some(catalog_ref) = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
        else {
            return Ok(());
        };
        let Some(mut catalog) = self
            .current_object(catalog_ref)
            .and_then(|c| c.as_dict().cloned())
        else {
            return Ok(());
        };
        let Some(mut mark_info) = catalog
            .get("MarkInfo")
            .and_then(|m| self.current_resolved(m))
            .and_then(|m| m.as_dict().cloned())
        else {
            return Ok(());
        };
        if !matches!(mark_info.get("Suspects"), Some(Object::Boolean(true))) {
            mark_info.insert("Suspects".to_string(), Object::Boolean(true));
            catalog.insert("MarkInfo".to_string(), Object::Dictionary(mark_info));
            self.modified_objects
                .insert(catalog_ref.id, Object::Dictionary(catalog));
        }
        self.source
            .push_structured_warning(crate::extractors::warnings::Warning {
                category: crate::extractors::warnings::WarningCategory::SpecViolation,
                page: None,
                message: "pages that came into this tagged document have no structure elements; \
                          their content is saved as TagSuspect marked content and /MarkInfo has \
                          /Suspects true"
                    .to_string(),
                spec_section: Some("14.8.2.3"),
            });
        Ok(())
    }

    /// The `/Pages` nodes between the root and the leaves of the source's
    /// page tree. Empty for a flat tree.
    fn intermediate_page_nodes(&self, root: ObjectRef) -> HashSet<u32> {
        let mut nodes = HashSet::new();
        let mut stack: Vec<(ObjectRef, usize)> = vec![(root, 0)];
        while let Some((node, depth)) = stack.pop() {
            let Ok(Object::Dictionary(dict)) = self.source.load_object(node) else {
                continue;
            };
            let Some(Object::Array(kids)) = dict.get("Kids") else {
                continue;
            };
            for kid in kids.iter().filter_map(Object::as_reference) {
                let is_node = self
                    .source
                    .load_object(kid)
                    .ok()
                    .and_then(|o| o.as_dict().map(|d| d.contains_key("Kids")))
                    .unwrap_or(false);
                if is_node && depth < crate::document::MAX_PAGE_TREE_DEPTH && nodes.insert(kid.id) {
                    stack.push((kid, depth + 1));
                }
            }
        }
        nodes
    }

    /// A source leaf page written under the root `/Pages` node: a page that
    /// hung from a deeper node gets that node's inheritable entries
    /// (§7.7.3.4: `/Resources`, `/MediaBox`, `/CropBox`, `/Rotate`) it does not
    /// set itself, and its `/Parent` names the root (§7.7.3.2, Table 29).
    fn attach_page_to_root(&self, page: Object, leaf: usize, root: ObjectRef) -> Result<Object> {
        let Object::Dictionary(mut dict) = page else {
            return Ok(page);
        };
        // The leaf's place is its position in the tree, which `get_page`
        // walks; its own `/Parent` entry may name any node, or none.
        let inherited = self.source.get_page(leaf)?;
        if let Some(inherited) = inherited.as_dict() {
            for key in ["Resources", "MediaBox", "CropBox", "Rotate"] {
                if !dict.contains_key(key) {
                    if let Some(value) = inherited.get(key) {
                        dict.insert(key.to_string(), value.clone());
                    }
                }
            }
        }
        dict.insert("Parent".to_string(), Object::Reference(root));
        Ok(Object::Dictionary(dict))
    }

    /// The object each entry of the source page's `/Annots` array is, by
    /// position; `None` for an entry written inline.
    fn annotation_entry_refs(&self, page_index: usize) -> Vec<Option<ObjectRef>> {
        let Ok(page) = self.source.get_page(page_index) else {
            return Vec::new();
        };
        let entries = match page.as_dict().and_then(|d| d.get("Annots")) {
            Some(Object::Array(a)) => a.clone(),
            Some(Object::Reference(r)) => self
                .source
                .load_object(*r)
                .ok()
                .and_then(|o| o.as_array().cloned())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        entries.iter().map(Object::as_reference).collect()
    }

    /// The annotations of a source page that its saved annotation list no
    /// longer holds: they were read from the file and the caller removed them.
    ///
    /// Empty when the list cannot be matched to the file's annotations (an
    /// entry written inline has no object to match), which is reported: a
    /// removal is never guessed.
    ///
    /// `report` raises the structured warnings; the save asks for them once
    /// and every later call for the same page is silent.
    fn removed_annotation_refs(&self, page_index: usize, report: bool) -> HashSet<ObjectRef> {
        let Some(wrappers) = self.modified_annotations.get(&page_index) else {
            return HashSet::new();
        };
        let Ok(readable) = self.source.get_annotations_with_slots(page_index) else {
            return HashSet::new();
        };
        let entry_refs = self.annotation_entry_refs(page_index);
        let inline = readable
            .iter()
            .filter(|(slot, _)| entry_refs.get(*slot).copied().flatten().is_none())
            .count();
        let untracked = wrappers
            .iter()
            .filter(|w| !w.is_new() && w.source_ref().is_none())
            .count();
        if inline > 0 && report {
            self.source
                .push_structured_warning(crate::extractors::warnings::Warning {
                    category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                    page: Some(page_index),
                    message: "an annotation written inline in /Annots cannot be removed or \
                              edited; it is kept as it is"
                        .to_string(),
                    spec_section: Some("12.5.2"),
                });
        }
        if untracked > inline {
            if report {
                self.source
                    .push_structured_warning(crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                        page: Some(page_index),
                        message: "the saved annotation list cannot be matched to the annotations \
                                  in the file; none is removed from /Annots"
                            .to_string(),
                        spec_section: Some("12.5.2"),
                    });
            }
            return HashSet::new();
        }
        let kept: HashSet<ObjectRef> = wrappers.iter().filter_map(|w| w.source_ref()).collect();
        readable
            .iter()
            .filter_map(|(slot, _)| entry_refs.get(*slot).copied().flatten())
            .filter(|r| !kept.contains(r))
            .collect()
    }

    /// Stage the edits made to annotations read from the file: each changed
    /// entry is written into the annotation's own dictionary (§12.5.2,
    /// Table 164) and every other entry is left as it was. Removals are
    /// applied to the page's `/Annots` when the page is written.
    fn stage_annotation_edits(&mut self) -> Result<()> {
        let mut patches: Vec<(ObjectRef, HashMap<String, Object>)> = Vec::new();
        let mut edited_pages: Vec<usize> = self.modified_annotations.keys().copied().collect();
        edited_pages.sort_unstable();
        for wrappers in edited_pages
            .iter()
            .filter_map(|page| self.modified_annotations.get(page))
        {
            for wrapper in wrappers {
                if wrapper.is_new() || !wrapper.is_modified() {
                    continue;
                }
                let (Some(r), Some(original)) = (wrapper.source_ref(), wrapper.original()) else {
                    self.source
                        .push_structured_warning(crate::extractors::warnings::Warning {
                            category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                            page: None,
                            message: "an edited annotation has no object in the file to \
                                      change; its edits are not saved"
                                .to_string(),
                            spec_section: Some("12.5.2"),
                        });
                    continue;
                };
                let mut dict = self
                    .current_object(r)
                    .and_then(|o| o.as_dict().cloned())
                    .ok_or_else(|| {
                        Error::InvalidPdf(format!(
                            "annotation {} {} R is not a dictionary and cannot be edited",
                            r.id, r.gen
                        ))
                    })?;
                let edits = wrapper.edits();
                // The appearance (§12.5.5) is dropped when the edit may be
                // drawn by it: a viewer then makes a fresh one. The default is
                // to drop it, because a stale appearance keeps showing the old
                // text or colour; it is kept for the subtypes known never to
                // draw the entry. /Contents is alternate or popup text for
                // most of them (Table 164); a Line draws it as its caption
                // only when /Cap is true. /C is the colour of the
                // background, border or line that a viewer rebuilds for most
                // subtypes; it is no part of a stamp's artwork, a widget's
                // field appearance or a movie, screen or 3D poster. A
                // watermark, printer's mark, trap network and rich media
                // annotation (§12.5.6.20-22) have their appearance as the
                // only description of what they show; so does a subtype
                // this library does not know (a PDF 2.0 projection, a
                // private one), which a viewer shows from its appearance
                // unless its Invisible flag is set (Table 165). It is never
                // dropped.
                {
                    use crate::annotation_types::AnnotationSubtype as Kind;
                    let kind = original.subtype_enum;
                    let appearance_only = matches!(
                        kind,
                        Kind::Watermark
                            | Kind::PrinterMark
                            | Kind::TrapNet
                            | Kind::RichMedia
                            | Kind::Unknown
                    );
                    let never_draws_contents = appearance_only
                        || matches!(
                            kind,
                            Kind::Text
                                | Kind::Popup
                                | Kind::FileAttachment
                                | Kind::Sound
                                | Kind::Movie
                                | Kind::Screen
                                | Kind::ThreeD
                                | Kind::Stamp
                                | Kind::Widget
                                | Kind::Link
                        )
                        || (kind == Kind::Line
                            && !matches!(
                                original.subtype_entries,
                                Some(crate::annotations::SubtypeEntries::Line {
                                    caption: true,
                                    ..
                                })
                            ));
                    let never_draws_colour = appearance_only
                        || matches!(
                            kind,
                            Kind::Stamp | Kind::Movie | Kind::Screen | Kind::ThreeD | Kind::Widget
                        );
                    if (edits.contents && !never_draws_contents)
                        || (edits.color && !never_draws_colour)
                    {
                        dict.remove("AP");
                    }
                }
                if edits.contents {
                    // /RC is the rich-text form of /Contents (Table 170); left
                    // behind it would show the old text.
                    dict.remove("RC");
                }
                if edits.contents {
                    match &original.contents {
                        Some(text) => {
                            dict.insert("Contents".to_string(), Object::text_string(text))
                        },
                        None => dict.remove("Contents"),
                    };
                }
                if edits.rect {
                    if let Some(rect) = original.rect {
                        dict.insert(
                            "Rect".to_string(),
                            Object::Array(rect.iter().map(|v| Object::Real(*v)).collect()),
                        );
                    }
                }
                if edits.color {
                    match &original.color {
                        Some(color) => {
                            dict.insert(
                                "C".to_string(),
                                Object::Array(color.iter().map(|v| Object::Real(*v)).collect()),
                            );
                        },
                        // A cleared colour: no /C (Table 164: transparent).
                        None => {
                            dict.remove("C");
                        },
                    }
                }
                patches.push((r, dict));
            }
        }
        for (r, dict) in patches {
            self.modified_objects.insert(r.id, Object::Dictionary(dict));
        }

        // A removed widget is no longer a field of the form (§12.7.3.1), and
        // a structure element's object reference to a removed annotation
        // (§14.7.4.4) has nothing to name.
        let pages = edited_pages;
        let tagged = self.document_has_structure_tree();
        let mut widgets: Vec<(ObjectRef, Option<ObjectRef>)> = Vec::new();
        for page in pages {
            let mut removed_refs: Vec<ObjectRef> = self
                .removed_annotation_refs(page, true)
                .into_iter()
                .collect();
            removed_refs.sort_by_key(|r| (r.id, r.gen));
            for removed in removed_refs {
                let Some(dict) = self
                    .current_object(removed)
                    .and_then(|o| o.as_dict().cloned())
                else {
                    continue;
                };
                if dict.get("Subtype").and_then(Object::as_name) == Some("Widget") {
                    widgets.push((removed, dict.get("Parent").and_then(Object::as_reference)));
                }
                if tagged && dict.contains_key("StructParent") {
                    self.source
                        .push_structured_warning(crate::extractors::warnings::Warning {
                            category: crate::extractors::warnings::WarningCategory::SpecViolation,
                            page: Some(page),
                            message: format!(
                                "annotation {} {} R was removed but the structure tree may still \
                                 hold an object reference to it",
                                removed.id, removed.gen
                            ),
                            spec_section: Some("14.7.4.4"),
                        });
                }
            }
        }
        if !widgets.is_empty() {
            self.remove_widgets_from_form(&widgets)?;
        }
        Ok(())
    }

    /// Whether the catalog names a structure tree.
    fn document_has_structure_tree(&self) -> bool {
        self.source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(Object::as_reference)
            .and_then(|r| self.current_object(r))
            .and_then(|c| c.as_dict().map(|d| d.contains_key("StructTreeRoot")))
            .unwrap_or(false)
    }

    /// The page's `/Annots` without the entries `consumed` names, given each
    /// entry's position, reference (`None` when written inline) and
    /// dictionary; a Popup whose `/Parent` leaves goes with it (§12.5.6.14).
    /// `None` when no entry is left.
    fn annots_without(
        &self,
        page_dict: &HashMap<String, Object>,
        consumed: impl Fn(usize, Option<ObjectRef>, &HashMap<String, Object>) -> bool,
    ) -> Option<Object> {
        let entries: Vec<Object> = match page_dict.get("Annots") {
            Some(Object::Array(a)) => a.clone(),
            Some(Object::Reference(r)) => self
                .load_source_object(*r)
                .ok()
                .and_then(|o| o.as_array().cloned())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        let dicts: Vec<Option<HashMap<String, Object>>> = entries
            .iter()
            .map(|e| match e {
                Object::Reference(r) => self
                    .load_source_object(*r)
                    .ok()
                    .and_then(|o| o.as_dict().cloned()),
                Object::Dictionary(d) => Some(d.clone()),
                _ => None,
            })
            .collect();
        let mut leaving: Vec<bool> = entries
            .iter()
            .zip(&dicts)
            .enumerate()
            .map(|(slot, (e, d))| {
                d.as_ref()
                    .is_some_and(|d| consumed(slot, e.as_reference(), d))
            })
            .collect();
        let gone: std::collections::HashSet<ObjectRef> = entries
            .iter()
            .zip(&leaving)
            .filter(|(_, &l)| l)
            .filter_map(|(e, _)| e.as_reference())
            .collect();
        for (slot, d) in dicts.iter().enumerate() {
            let popup_of_gone = d.as_ref().is_some_and(|d| {
                d.get("Subtype").and_then(|s| s.as_name()) == Some("Popup")
                    && d.get("Parent")
                        .and_then(|p| p.as_reference())
                        .is_some_and(|p| gone.contains(&p))
            });
            if popup_of_gone {
                leaving[slot] = true;
            }
        }
        let kept: Vec<Object> = entries
            .into_iter()
            .zip(leaving)
            .filter(|(_, l)| !l)
            .map(|(e, _)| e)
            .collect();
        (!kept.is_empty()).then_some(Object::Array(kept))
    }

    /// Generate content stream to render flattened annotations.
    ///
    /// This creates PDF operators that invoke each annotation's appearance
    /// as a Form XObject at the correct position.
    fn generate_flatten_overlay(
        &self,
        appearances: &[AnnotationAppearance],
        xobject_names: &[String],
    ) -> Vec<u8> {
        let mut content = Vec::new();

        for (appearance, xobj_name) in appearances.iter().zip(xobject_names.iter()) {
            // Save graphics state
            content.extend_from_slice(b"q\n");

            // Calculate transformation to position the XObject
            // The appearance is defined in BBox coordinates and needs to be
            // positioned at annot_rect on the page.
            let bbox = appearance.bbox;
            let rect = appearance.annot_rect;

            // Calculate scale and translation
            let bbox_width = bbox[2] - bbox[0];
            let bbox_height = bbox[3] - bbox[1];
            let rect_width = rect[2] - rect[0];
            let rect_height = rect[3] - rect[1];

            // Avoid division by zero
            let sx = if bbox_width != 0.0 {
                rect_width / bbox_width
            } else {
                1.0
            };
            let sy = if bbox_height != 0.0 {
                rect_height / bbox_height
            } else {
                1.0
            };

            // Translation to position the XObject
            let tx = rect[0] - bbox[0] * sx;
            let ty = rect[1] - bbox[1] * sy;

            // Apply transformation matrix: [sx 0 0 sy tx ty]
            content.extend_from_slice(
                format!("{:.6} 0 0 {:.6} {:.6} {:.6} cm\n", sx, sy, tx, ty).as_bytes(),
            );

            // If the appearance has its own matrix, apply it
            if let Some(m) = appearance.matrix {
                content.extend_from_slice(
                    format!(
                        "{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} cm\n",
                        m[0], m[1], m[2], m[3], m[4], m[5]
                    )
                    .as_bytes(),
                );
            }

            // Invoke the XObject
            content.extend_from_slice(
                format!("{} Do\n", crate::lexer::name_token(xobj_name)).as_bytes(),
            );

            // Restore graphics state
            content.extend_from_slice(b"Q\n");
        }

        content
    }

    // ========================================================================
    // Redaction Application
    // ========================================================================

    /// Mark a page for redaction application.
    ///
    /// When the document is saved, redaction annotations on this page will be
    /// applied: content will be visually obscured and the redaction annotations
    /// removed.
    ///
    /// # Arguments
    /// * `page` - The zero-based page index
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Apply redactions on page 0
    /// editor.apply_page_redactions(0)?;
    /// editor.save("output.pdf")?;
    /// ```
    /// Queue an explicit rectangular redaction on `page` (zero-based,
    /// output order) in page user-space points `[x0, y0, x1, y1]`.
    ///
    /// The region is applied by [`apply_redactions_destructive`], which
    /// physically removes the underlying text — not a cosmetic overlay
    /// (ISO 32000-1:2008 §12.5.6.23). `fill` is the overlay colour
    /// (DeviceRGB); `None` uses the configured default.
    ///
    /// [`apply_redactions_destructive`]: DocumentEditor::apply_redactions_destructive
    ///
    /// # Errors
    /// [`Error::InvalidPdf`] if `page` is out of range.
    pub fn add_redaction(
        &mut self,
        page: usize,
        rect: [f32; 4],
        fill: Option<[f32; 3]>,
    ) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }
        let source_page = self.source_page_of(page)?;
        self.redaction_regions.entry(source_page).or_default().push(
            crate::redaction::RedactionRegion::from_rect(rect[0], rect[1], rect[2], rect[3], fill),
        );
        self.apply_redactions_pages.insert(source_page);
        self.mark_modified();
        Ok(())
    }

    /// Number of redaction regions queued for `page` (zero-based, output
    /// order): `/Redact` annotations in the source plus programmatic
    /// [`add_redaction`] rectangles.
    ///
    /// [`add_redaction`]: DocumentEditor::add_redaction
    ///
    /// # Errors
    /// [`Error::InvalidPdf`] if `page` is out of range.
    pub fn redaction_count(&mut self, page: usize) -> Result<usize> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }
        let Ok(source_page) = self.source_page_of(page) else {
            return Ok(0);
        };
        let annots = self.get_redaction_data(source_page)?.len();
        let prog = self
            .redaction_regions
            .get(&source_page)
            .map_or(0, |v| v.len());
        Ok(annots + prog)
    }

    /// The object references a source page's `/Contents` actually occupies.
    ///
    /// ISO 32000-1:2008 Table 30 types `/Contents` as *stream or array* with
    /// **no direct/indirect qualifier** — in pointed contrast to `/Parent` in
    /// the same table, which is explicitly "shall be an indirect reference".
    /// With §7.3.10 ("any object value may be a direct or an indirect
    /// reference; the semantics are equivalent") and §7.3.9 (null is equivalent
    /// to absent), five shapes are legal and all five must resolve:
    ///
    /// | shape | form |
    /// |---|---|
    /// | A | absent, or null |
    /// | B | reference to a stream |
    /// | C | direct array of references |
    /// | D | **reference to an array of references** |
    /// | E | an array carrying nulls or dangling references |
    ///
    /// Every site here resolved `/Contents` for itself, and each assumed a
    /// reference implies a stream, so shape D failed with
    /// `InvalidObjectType { expected: "Stream", found: "Array" }`. There was no
    /// shared resolver, which is how the sites drifted apart; this is that
    /// resolver, and routing all of them through it is what stops the shapes
    /// diverging again. `PdfDocument::cached_page_content` already gets this
    /// right and is the model.
    ///
    /// `container` is the array object's own reference on shape D — stale once
    /// the page is rewritten, and reported so the caller can drop it alongside
    /// the streams.
    fn page_contents_refs(&mut self, source_page: usize) -> Result<PageContentsRefs> {
        let page_ref = self.source.get_page_ref(source_page)?;
        let page_obj = self.source.load_object(page_ref)?;
        let page_dict = page_obj
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Page is not a dictionary".to_string()))?;

        let mut out = PageContentsRefs::default();
        // §7.3.9: null is equivalent to the entry being absent.
        let contents = match page_dict.get("Contents") {
            None | Some(Object::Null) => return Ok(out),
            Some(c) => c.clone(),
        };

        // A direct array needs no container; an indirect one may resolve to
        // either a stream (shape B) or an array (shape D).
        let array = match contents {
            Object::Array(arr) => Some(arr),
            Object::Reference(r) => {
                let loaded = match self.source.load_object(r) {
                    Ok(o) => o,
                    // A dangling /Contents is not a reason to fail: there is
                    // simply no content to read or to drop.
                    Err(_) => return Ok(out),
                };
                match loaded.as_array() {
                    Some(arr) => {
                        out.container = Some(r);
                        Some(arr.to_vec())
                    },
                    None => {
                        out.streams.push(r);
                        return Ok(out);
                    },
                }
            },
            _ => return Ok(out),
        };

        for item in array.into_iter().flatten() {
            // Skip nulls (§7.3.9 — some producers leave a hole after deleting
            // a stream) and anything that is not a reference.
            if let Object::Reference(r) = item {
                // A reference to nothing is skipped rather than fatal.
                if self.source.load_object(r).is_ok() {
                    out.streams.push(r);
                }
            }
        }
        Ok(out)
    }

    /// Decode a source page's `/Contents` to raw bytes (the `/Contents`
    /// array, if any, is the logical concatenation of its streams,
    /// ISO 32000-1:2008 §7.8.2). Empty if the page has no contents.
    fn get_page_content_bytes(&mut self, source_page: usize) -> Result<Vec<u8>> {
        if let Some(patched) = self.patched_content.get(&source_page) {
            return Ok(patched.clone());
        }
        let refs = self.page_contents_refs(source_page)?;
        let mut data = Vec::new();
        for r in refs.streams {
            // Read as extraction reads it: decrypted before its filters are
            // applied (§7.6.2). A stream that cannot be read fails the call:
            // the page's content is rewritten from what is read here, and a
            // stream left out would be dropped from the page.
            let obj = self.source.load_object(r)?;
            let bytes = self.source.decode_stream_with_encryption(&obj, r)?;
            data.extend_from_slice(&bytes);
            // §7.8.2: the streams are concatenated with intervening
            // whitespace, so a token cannot span the join.
            data.push(b'\n');
        }
        Ok(data)
    }

    /// Build the [`crate::redaction::FontInfoMetrics`] for a source page
    /// from its (possibly inherited) `/Resources/Font`. A font that fails
    /// to parse is simply omitted — the engine then reports it
    /// non-simple and *refuses* rather than under-redacting.
    fn build_page_font_metrics(
        &mut self,
        source_page: usize,
    ) -> Result<crate::redaction::FontInfoMetrics> {
        use std::collections::HashMap as Map;
        let mut map: Map<String, std::sync::Arc<crate::fonts::FontInfo>> = Map::new();

        // Resolve /Resources: the page's own, else inherited from the
        // /Pages chain (ISO 32000-1:2008 §7.7.3.4 inheritable attributes).
        // `rendering`-gated `get_page_resources` is unavailable in the
        // default build, so resolve it here. No resources ⇒ empty map ⇒
        // the engine reports unknown fonts non-simple and *refuses*
        // (fail closed, never under-redact).
        let page_ref = self.source.get_page_ref(source_page)?;
        let mut node = self.source.load_object(page_ref).ok();
        let mut resources = Object::Null;
        let mut guard = 0;
        while let Some(obj) = node {
            guard += 1;
            if guard > 64 {
                break; // cyclic /Parent — bail (fail closed)
            }
            let Some(dict) = obj.as_dict() else { break };
            if let Some(res) = dict.get("Resources") {
                resources = self.resolve_obj(res);
                break;
            }
            node = dict
                .get("Parent")
                .and_then(|p| p.as_reference())
                .and_then(|r| self.source.load_object(r).ok());
        }

        if let Some(res_dict) = resources.as_dict() {
            if let Some(font_obj) = res_dict.get("Font") {
                let font_dict_obj = match font_obj.as_reference() {
                    Some(r) => self.source.load_object(r)?,
                    None => font_obj.clone(),
                };
                if let Some(font_dict) = font_dict_obj.as_dict() {
                    #[expect(
                        clippy::iter_over_hash_type,
                        reason = "each font is inserted into a map under its own name"
                    )]
                    for (name, val) in font_dict {
                        let resolved = match val.as_reference() {
                            Some(r) => match self.source.load_object(r) {
                                Ok(o) => o,
                                Err(_) => continue,
                            },
                            None => val.clone(),
                        };
                        if let Ok(fi) = crate::fonts::FontInfo::from_dict(&resolved, &self.source) {
                            map.insert(name.clone(), std::sync::Arc::new(fi));
                        }
                    }
                }
            }
        }
        // The page's XObjects: where each one paints, so the engine can
        // tell a form drawn into a region from an image placed elsewhere.
        let mut xobjects: Map<String, crate::redaction::XObjectPlacement> = Map::new();
        if let Some(res_dict) = resources.as_dict() {
            let xobj_dict = match res_dict.get("XObject") {
                Some(Object::Reference(r)) => self.source.load_object(*r).ok(),
                Some(other) => Some(other.clone()),
                None => None,
            };
            if let Some(xobj_dict) = xobj_dict.as_ref().and_then(|o| o.as_dict()) {
                #[expect(
                    clippy::iter_over_hash_type,
                    reason = "each XObject is inserted into a map under its own name"
                )]
                for (name, val) in xobj_dict {
                    let resolved = match val.as_reference() {
                        Some(r) => self.source.load_object(r).ok(),
                        None => Some(val.clone()),
                    };
                    xobjects.insert(name.clone(), xobject_placement(resolved.as_ref()));
                }
            }
        }
        // Optional content hidden in the default configuration (§8.11.4.3):
        // the `/Properties` names and XObjects a hidden-layer policy removes.
        let off = crate::optional_content::default_off_groups(&self.source);
        let mut hidden_props = std::collections::HashSet::new();
        let mut hidden_xobjs = std::collections::HashSet::new();
        if !off.is_empty() {
            if let Some(res_dict) = resources.as_dict() {
                let props = match res_dict.get("Properties") {
                    Some(Object::Reference(r)) => self.source.load_object(*r).ok(),
                    Some(other) => Some(other.clone()),
                    None => None,
                };
                if let Some(props) = props.as_ref().and_then(|p| p.as_dict()) {
                    #[expect(clippy::iter_over_hash_type, reason = "inserts into a set")]
                    for name in props.keys() {
                        if crate::optional_content::resolve_and_check_ocg_excluded(
                            &Object::Name(name.clone()),
                            Some(&resources),
                            Some(&self.source),
                            &off,
                        ) {
                            hidden_props.insert(name.clone());
                        }
                    }
                }
                let xobjs = match res_dict.get("XObject") {
                    Some(Object::Reference(r)) => self.source.load_object(*r).ok(),
                    Some(other) => Some(other.clone()),
                    None => None,
                };
                if let Some(xobjs) = xobjs.as_ref().and_then(|x| x.as_dict()) {
                    #[expect(
                        clippy::iter_over_hash_type,
                        reason = "each XObject is inserted into a map under its own name"
                    )]
                    for (name, val) in xobjs {
                        let resolved = match val.as_reference() {
                            Some(r) => self.source.load_object(r).ok(),
                            None => Some(val.clone()),
                        };
                        let oc = match &resolved {
                            Some(Object::Stream { dict, .. }) => dict.get("OC").cloned(),
                            _ => None,
                        };
                        if let Some(oc) = oc {
                            if crate::optional_content::annotation_is_excluded(
                                &oc,
                                &self.source,
                                &off,
                            ) {
                                hidden_xobjs.insert(name.clone());
                            }
                        }
                    }
                }
            }
        }
        let paints = crate::redaction::PaintResources::from_resources(&resources, &|o| {
            o.as_reference()
                .and_then(|r| self.source.load_object(r).ok())
        });
        Ok(crate::redaction::FontInfoMetrics::new(map)
            .with_xobjects(xobjects)
            .with_hidden_content(hidden_props, hidden_xobjs)
            .with_paint_resources(paints))
    }

    /// Destructively apply every queued redaction (programmatic
    /// rectangles + source `/Redact` annotations): the underlying text
    /// is physically removed from the content stream and an opaque
    /// overlay drawn over the area (ISO 32000-1:2008 §12.5.6.23 — "remove
    /// all traces"). The redacted pages' content is rewritten so that a
    /// subsequent garbage-collected full-rewrite save (the default
    /// [`save_to_bytes`]/[`save`]) leaves no residual recoverable bytes
    /// (G6); the `/Redact` annotations are removed.
    ///
    /// Returns an aggregate [`crate::redaction::RedactionReport`].
    ///
    /// [`save_to_bytes`]: DocumentEditor::save_to_bytes
    /// [`save`]: DocumentEditor::save
    ///
    /// # Errors
    /// - [`Error::Unsupported`] if a redacted page shows text in a
    ///   composite/Type0/unknown font (refused rather than risk a silent
    ///   under-redaction — fail closed).
    /// - [`Error::InvalidPdf`]/[`Error::ParseError`] on an unreadable
    ///   page or content stream.
    pub fn apply_redactions_destructive(
        &mut self,
        opts: crate::redaction::RedactionOptions,
    ) -> Result<crate::redaction::RedactionReport> {
        // Redacting rewrites the page content and the overlay text from the
        // source: a source the editor cannot read is refused before any page
        // changes (its save would be refused anyway), with the encryption's
        // own error when it cannot be set up at all.
        self.source.require_authenticated()?;
        let mut pages: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        pages.extend(self.apply_redactions_pages.iter().copied());
        pages.extend(self.redaction_regions.keys().copied());

        // A page whose content was replaced is refused before any page is
        // redacted, so the call leaves every page as it was.
        let has_regions = |editor: &mut Self, p: usize| -> Result<bool> {
            Ok(editor
                .redaction_regions
                .get(&p)
                .is_some_and(|r| !r.is_empty())
                || !editor.get_redaction_data(p)?.is_empty())
        };
        let replaced: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|p| self.modified_content.contains_key(p))
            .collect();
        let mut replaced_with_regions = None;
        for p in replaced {
            if has_regions(self, p)? {
                replaced_with_regions = Some(p);
                break;
            }
        }
        if let Some(src) = replaced_with_regions {
            return Err(Error::InvalidOperation(format!(
                "page {src}'s content was replaced with set_page_content in this session; a \
                 destructive redaction of its source content would be discarded on save"
            )));
        }
        let mut total = crate::redaction::RedactionReport::default();
        for src in pages {
            let rep = self.apply_redactions_destructive_for_page(src, &opts)?;
            total.regions += rep.regions;
            total.glyphs_removed += rep.glyphs_removed;
            total.bytes_removed += rep.bytes_removed;
        }
        if opts.optional_content == crate::redaction::OcgPolicy::Flatten {
            self.discard_optional_content_configuration()?;
        }
        // The document-wide scrubs the options name run here too, as the
        // options document: a redaction called with the defaults kept the
        // `/Info` title, the document JavaScript and the embedded files, and
        // reported success, because only `sanitize_document` read them.
        if opts.scrub_metadata || opts.remove_javascript || opts.remove_embedded_files {
            let scrub = self.sanitize_document(opts)?;
            total.annotations_removed += scrub.annotations_removed;
            total.bytes_removed += scrub.bytes_removed;
        }
        self.mark_modified();
        Ok(total)
    }

    /// Remove the catalog's `/OCProperties`, so no reader offers the
    /// document's layers again (the `Flatten` policy: the default-visible
    /// content stays, the configuration that could reveal the rest goes;
    /// §8.11.4).
    fn discard_optional_content_configuration(&mut self) -> Result<()> {
        let catalog_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
            .ok_or_else(|| Error::InvalidPdf("Missing catalog reference".to_string()))?;
        let catalog = match self.modified_objects.get(&catalog_ref.id) {
            Some(obj) => obj.clone(),
            None => self.source.catalog()?,
        };
        let mut dict = catalog
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))?
            .clone();
        if dict.remove("OCProperties").is_some() {
            self.modified_objects
                .insert(catalog_ref.id, Object::Dictionary(dict));
        }
        Ok(())
    }

    /// Leave out of the output every annotation on page `src` that meets a
    /// redaction region, with what only it reaches, and the page's private
    /// data.
    ///
    /// An annotation's `/Contents`, `/RC`, appearance streams and popup are
    /// what it shows (§12.5.2), so one over the region shows what the region
    /// held; replies to it (`/IRT`, §12.5.6.4) and its popup go with it.
    /// `/PieceInfo` (§14.5) is an application's private copy of the page. The
    /// save drops the page's `/Annots` and `/PieceInfo`, but the objects stay
    /// reachable from the source trailer, so they are recorded as redacted
    /// orphans: these roots and everything that nothing else in the document
    /// still reaches. Widgets are taken out with their fields by
    /// [`Self::drop_form_fields_under`].
    fn drop_annotations_and_piece_data_under(
        &mut self,
        src: usize,
        regions: &crate::redaction::RegionSet,
        padding: f32,
    ) -> Result<Vec<u32>> {
        use std::collections::{HashSet, VecDeque};
        let page = self.source.get_page(src)?;
        let Some(page_dict) = page.as_dict() else {
            return Ok(Vec::new());
        };
        let mut roots: HashSet<u32> = HashSet::new();
        if let Some(piece) = page_dict.get("PieceInfo") {
            let mut ids = Vec::new();
            crate::redaction::sanitize::collect_ref_ids(piece, &mut ids);
            roots.extend(ids);
        }
        let annots = match page_dict.get("Annots") {
            Some(Object::Array(a)) => a.clone(),
            Some(Object::Reference(r)) => self
                .source
                .load_object(*r)?
                .as_array()
                .cloned()
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        let loaded: Vec<(ObjectRef, HashMap<String, Object>)> = annots
            .iter()
            .filter_map(|a| a.as_reference())
            .filter_map(|r| {
                let d = self.source.load_object(r).ok()?.as_dict()?.clone();
                Some((r, d))
            })
            // Widgets go with their fields; a redaction annotation is what
            // asked for the redaction, and its `/RO` form draws the overlay.
            .filter(|(_, d)| {
                !matches!(d.get("Subtype").and_then(|s| s.as_name()), Some("Widget" | "Redact"))
            })
            .collect();
        let mut hit: HashSet<u32> = loaded
            .iter()
            .filter(|(_, d)| {
                annotation_rect(d).is_some_and(|rect| regions.any_intersects(&rect, padding))
            })
            .map(|(r, _)| r.id)
            .collect();
        // An annotation written inline has no object number to drop it by:
        // the page's regions are recorded for the save to leave it out, and
        // the objects it alone reaches (its appearance streams, its popup) go
        // as orphans. What it references is only a candidate: an object another
        // annotation, another page or the rest of this page still reaches stays.
        let inline_hits: Vec<&HashMap<String, Object>> = annots
            .iter()
            .filter_map(|a| match a {
                Object::Dictionary(d) => Some(d),
                _ => None,
            })
            .filter(|d| {
                !matches!(d.get("Subtype").and_then(|s| s.as_name()), Some("Widget" | "Redact"))
            })
            .filter(|d| {
                annotation_rect(d).is_some_and(|rect| regions.any_intersects(&rect, padding))
            })
            .collect();
        let mut inline_candidates: Vec<u32> = Vec::new();
        for d in &inline_hits {
            // In key order, so the objects found do not depend on hashing.
            let mut keys: Vec<&String> = d.keys().collect();
            keys.sort();
            for key in keys {
                // Its page and the annotations it answers are not its own.
                if matches!(key.as_str(), "P" | "IRT" | "Parent") {
                    continue;
                }
                crate::redaction::sanitize::collect_ref_ids(&d[key], &mut inline_candidates);
            }
            // Its popup, listed in the page's `/Annots`, leaves the array with
            // it — unless the popup names another, kept annotation as its parent.
            if let Some(p) = d.get("Popup").and_then(|v| v.as_reference()) {
                // Another annotation's popup only when its `/Parent` is an
                // annotation of this page that the redaction keeps.
                let parent_elsewhere = loaded
                    .iter()
                    .find(|(r, _)| r.id == p.id)
                    .and_then(|(_, pd)| pd.get("Parent").and_then(|v| v.as_reference()))
                    .is_some_and(|parent| {
                        parent.id != p.id
                            && !hit.contains(&parent.id)
                            && loaded.iter().any(|(r, _)| r.id == parent.id)
                    });
                if !parent_elsewhere {
                    hit.insert(p.id);
                }
            }
        }
        // The page without the inline entries the redaction takes, as the
        // save will write it, to tell what the rest of the page still reaches.
        let page_kept = (!inline_hits.is_empty()).then(|| {
            let kept: Vec<Object> = annots
                .iter()
                .filter(|a| match a {
                    Object::Dictionary(d) => !inline_hits.contains(&d),
                    _ => true,
                })
                .cloned()
                .collect();
            let mut d = page_dict.clone();
            d.insert("Annots".to_string(), Object::Array(kept));
            Object::Dictionary(d)
        });
        // An indirect `/Annots` array holds the inline entries themselves; the
        // save writes the page a new array, so the old one is not written —
        // unless another page lists it too.
        let annots_array = page_dict
            .get("Annots")
            .and_then(|v| v.as_reference())
            .filter(|_| !inline_hits.is_empty());
        if !inline_hits.is_empty() {
            self.redacted_inline_annots
                .entry(src)
                .or_default()
                .push((regions.clone(), padding));
        }
        // Popups and replies of a hit annotation, and theirs in turn.
        loop {
            let before = hit.len();
            for (r, d) in &loaded {
                let tied = ["Parent", "IRT"].iter().any(|k| {
                    d.get(*k)
                        .and_then(|v| v.as_reference())
                        .is_some_and(|p| hit.contains(&p.id))
                });
                if tied {
                    hit.insert(r.id);
                }
                if hit.contains(&r.id) {
                    if let Some(p) = d.get("Popup").and_then(|v| v.as_reference()) {
                        hit.insert(p.id);
                    }
                }
            }
            if hit.len() == before {
                break;
            }
        }
        let mut annotations: Vec<u32> = hit.iter().copied().collect();
        annotations.sort_unstable();
        roots.extend(hit);
        let mut annots_array_shared = false;
        // What another page lists in its own `/Annots` or `/PieceInfo` is
        // shown there too: it stays.
        for other in 0..self.source.page_count().unwrap_or(0) {
            if other == src {
                continue;
            }
            let Some(d) = self
                .source
                .get_page(other)
                .ok()
                .and_then(|p| p.as_dict().cloned())
            else {
                continue;
            };
            let mut ids = Vec::new();
            for key in ["Annots", "PieceInfo"] {
                if let Some(v) = d.get(key) {
                    crate::redaction::sanitize::collect_ref_ids(v, &mut ids);
                    if let Some(Object::Array(a)) = v
                        .as_reference()
                        .and_then(|r| self.source.load_object(r).ok())
                    {
                        a.iter()
                            .for_each(|x| crate::redaction::sanitize::collect_ref_ids(x, &mut ids));
                    }
                }
            }
            for id in ids {
                roots.remove(&id);
                if annots_array.is_some_and(|a| a.id == id) {
                    annots_array_shared = true;
                }
            }
        }
        if let Some(a) = annots_array.filter(|_| !annots_array_shared) {
            self.redacted_orphan_ids.insert(a.id);
        }
        roots.remove(&0);
        annotations.retain(|id| roots.contains(id));
        if roots.is_empty() && inline_candidates.is_empty() {
            return Ok(annotations);
        }
        // With inline entries taken, the page is walked as the save writes
        // it: through its kept annotations only.
        let reachable = match &page_kept {
            Some(kept) => {
                let mut cut = roots.clone();
                if let Ok(r) = self.source.get_page_ref(src) {
                    cut.insert(r.id);
                }
                // An array another page lists stays, and that page still
                // reaches what it holds.
                if let Some(a) = annots_array.filter(|_| !annots_array_shared) {
                    cut.insert(a.id);
                }
                let mut reachable =
                    self.collect_reachable_ids_blocking_from(&cut, std::slice::from_ref(kept));
                // The page and its old array were cut only to walk the page as
                // it will be written; neither is a candidate to drop here (the
                // array's fate was decided above).
                reachable.extend(cut.difference(&roots).copied());
                reachable
            },
            None => self.collect_reachable_ids_blocking(&roots),
        };
        let mut queue: VecDeque<u32> = roots.into_iter().chain(inline_candidates).collect();
        let mut dropped: HashSet<u32> = HashSet::new();
        while let Some(id) = queue.pop_front() {
            if id == 0 || reachable.contains(&id) || !dropped.insert(id) {
                continue;
            }
            if let Ok(obj) = self.source.load_object(ObjectRef { id, gen: 0 }) {
                let mut ids = Vec::new();
                crate::redaction::sanitize::collect_ref_ids(&obj, &mut ids);
                queue.extend(ids);
            }
        }
        self.redacted_orphan_ids.extend(dropped);
        Ok(annotations)
    }

    /// Take out of the form every field whose widget on page `src` lies under
    /// a redaction region.
    ///
    /// A field's value is its `/V` and what it shows is its widget's appearance
    /// stream (§12.7.3, §12.5.5); the catalog's `/AcroForm /Fields` reaches
    /// both, so dropping the page's `/Annots` left them written out whole. The
    /// field is removed from `/Fields` (or its widget from its parent's
    /// `/Kids`, the parent following once it has none), and the field, the
    /// widget and everything the widget's `/AP` names are recorded as redacted
    /// orphans, never written.
    fn drop_form_fields_under(
        &mut self,
        src: usize,
        regions: &crate::redaction::RegionSet,
        padding: f32,
    ) -> Result<()> {
        let page = self.source.get_page(src)?;
        let annots = match page.as_dict().and_then(|d| d.get("Annots")) {
            Some(Object::Array(a)) => a.clone(),
            Some(Object::Reference(r)) => self
                .source
                .load_object(*r)?
                .as_array()
                .cloned()
                .unwrap_or_default(),
            _ => return Ok(()),
        };
        // (widget ref, the field it terminates, if a separate parent)
        let mut hits: Vec<(ObjectRef, Option<ObjectRef>)> = Vec::new();
        for entry in &annots {
            let Some(r) = entry.as_reference() else {
                continue;
            };
            let Ok(obj) = self.source.load_object(r) else {
                continue;
            };
            let Some(d) = obj.as_dict() else {
                continue;
            };
            if d.get("Subtype").and_then(|s| s.as_name()) != Some("Widget") {
                continue;
            }
            let Some(rect) = annotation_rect(d) else {
                continue;
            };
            if !regions.any_intersects(&rect, padding) {
                continue;
            }
            // A widget with a /T of its own is a field, still listed in its
            // parent's /Kids (§12.7.3.1): it leaves them too.
            let parent = d.get("Parent").and_then(|p| p.as_reference());
            hits.push((r, parent));
            self.redacted_orphan_ids.insert(r.id);
            let mut ap_refs = Vec::new();
            if let Some(ap) = d.get("AP") {
                fn refs(o: &Object, out: &mut Vec<u32>) {
                    match o {
                        Object::Reference(r) => out.push(r.id),
                        Object::Array(a) => a.iter().for_each(|x| refs(x, out)),
                        Object::Dictionary(d) => d.values().for_each(|x| refs(x, out)),
                        _ => {},
                    }
                }
                refs(ap, &mut ap_refs);
            }
            self.redacted_orphan_ids.extend(ap_refs);
        }
        if hits.is_empty() {
            return Ok(());
        }

        let leaving = self.remove_widgets_from_form(&hits)?;
        self.redacted_orphan_ids
            .extend(leaving.iter().map(|r| r.id));
        Ok(())
    }

    /// Take a field the document already has out of its form (§12.7.3.1):
    /// out of its parent's `/Kids`, or `/AcroForm /Fields` when it has no
    /// parent (a parent left with no kids follows it out), and its widgets,
    /// itself or its descendants, out of their pages' `/Annots`.
    fn stage_field_removal(&mut self, field_ref: ObjectRef) -> Result<()> {
        let load = |editor: &mut Self, r: ObjectRef| -> Result<Object> {
            match editor.modified_objects.get(&r.id) {
                Some(o) => Ok(o.clone()),
                None => editor.source.load_object(r),
            }
        };
        let field = load(self, field_ref)?;
        let parent = field
            .as_dict()
            .and_then(|d| d.get("Parent"))
            .and_then(|p| p.as_reference());

        // The field and every descendant, once each: those that are
        // widgets leave their pages.
        let mut members = std::collections::HashSet::new();
        let mut pending = vec![field_ref];
        while let Some(r) = pending.pop() {
            if !members.insert(r) || members.len() > 10_000 {
                continue;
            }
            if let Some(Object::Array(kids)) = load(self, r)?.as_dict().and_then(|d| d.get("Kids"))
            {
                pending.extend(kids.iter().filter_map(|k| k.as_reference()));
            }
        }

        self.remove_widgets_from_form(&[(field_ref, parent)])?;

        for index in 0..self.source.page_count()? {
            let page_ref = self.source.get_page_ref(index)?;
            let Some(mut page) = load(self, page_ref)?.as_dict().cloned() else {
                continue;
            };
            let (annots_ref, annots) = match page.get("Annots") {
                Some(Object::Reference(r)) => (Some(*r), load(self, *r)?),
                Some(other) => (None, other.clone()),
                None => continue,
            };
            let Object::Array(annots) = annots else {
                continue;
            };
            let kept: Vec<Object> = annots
                .iter()
                .filter(|a| !a.as_reference().is_some_and(|r| members.contains(&r)))
                .cloned()
                .collect();
            if kept.len() == annots.len() {
                continue;
            }
            match annots_ref {
                Some(r) => {
                    self.modified_objects.insert(r.id, Object::Array(kept));
                },
                None => {
                    page.insert("Annots".to_string(), Object::Array(kept));
                    self.modified_objects
                        .insert(page_ref.id, Object::Dictionary(page));
                },
            }
        }
        Ok(())
    }

    /// Take the given widgets out of the form: each leaves its parent's
    /// `/Kids`, a parent left with none leaves too, and every field that
    /// leaves is taken out of `/AcroForm /Fields`. `hits` pairs each widget
    /// with its parent field when the widget is not a field itself. Returns
    /// the widgets and fields that left, for the caller to keep out of the
    /// saved file.
    fn remove_widgets_from_form(
        &mut self,
        hits: &[(ObjectRef, Option<ObjectRef>)],
    ) -> Result<std::collections::HashSet<ObjectRef>> {
        // Each leaving node is taken out of its parent's /Kids, whether it is
        // a bare widget or a field with its own /T (§12.7.3.1: /Kids "shall"
        // refer to the field's immediate children, so none may name an
        // object that is no longer written). A parent left with no kids
        // follows them out of its own parent, up the field tree.
        let mut leaving: std::collections::HashSet<ObjectRef> =
            hits.iter().map(|(w, _)| *w).collect();
        let mut pending: Vec<(ObjectRef, ObjectRef)> = hits
            .iter()
            .filter_map(|(w, p)| p.map(|p| (*w, p)))
            .collect();
        let mut steps = 0usize;
        while let Some((child, parent)) = pending.pop() {
            steps += 1;
            if steps > 100_000 {
                break;
            }
            let current = match self.modified_objects.get(&parent.id) {
                Some(o) => o.clone(),
                None => self.source.load_object(parent)?,
            };
            let Some(mut pd) = current.as_dict().cloned() else {
                continue;
            };
            // /Kids is an array, direct or an object of its own (§7.3.10).
            let (kids_ref, kids) = match pd.get("Kids").cloned() {
                Some(Object::Array(kids)) => (None, Some(kids)),
                Some(Object::Reference(r)) => {
                    (Some(r), self.current_object(r).and_then(|o| o.as_array().cloned()))
                },
                _ => (None, None),
            };
            if let Some(kids) = kids {
                let kept: Vec<Object> = kids
                    .into_iter()
                    .filter(|k| k.as_reference() != Some(child))
                    .collect();
                if kept.is_empty() && leaving.insert(parent) {
                    if let Some(grandparent) = pd.get("Parent").and_then(Object::as_reference) {
                        pending.push((parent, grandparent));
                    }
                }
                match kids_ref {
                    Some(r) => {
                        self.modified_objects.insert(r.id, Object::Array(kept));
                    },
                    None => {
                        pd.insert("Kids".to_string(), Object::Array(kept));
                        self.modified_objects
                            .insert(parent.id, Object::Dictionary(pd));
                    },
                }
            }
        }

        // Take the leaving fields out of /AcroForm /Fields.
        let catalog_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
            .ok_or_else(|| Error::InvalidPdf("Missing catalog reference".to_string()))?;
        let catalog = match self.modified_objects.get(&catalog_ref.id) {
            Some(o) => o.clone(),
            None => self.source.catalog()?,
        };
        let Some(mut catalog) = catalog.as_dict().cloned() else {
            return Ok(leaving);
        };
        let (acroform_ref, acroform) = match catalog.get("AcroForm") {
            Some(Object::Reference(r)) => {
                let current = match self.modified_objects.get(&r.id) {
                    Some(o) => o.clone(),
                    None => self.source.load_object(*r)?,
                };
                (Some(*r), current.as_dict().cloned())
            },
            Some(Object::Dictionary(d)) => (None, Some(d.clone())),
            _ => (None, None),
        };
        let Some(mut acroform) = acroform else {
            return Ok(leaving);
        };
        // /Fields and the calculation order /CO (§12.7.3.1, Table 218) each
        // name the fields that leave; either is an array, direct or an object
        // of its own.
        let mut acroform_changed = false;
        for key in ["Fields", "CO"] {
            let (array_ref, items) = match acroform.get(key).cloned() {
                Some(Object::Array(items)) => (None, Some(items)),
                Some(Object::Reference(r)) => {
                    (Some(r), self.current_object(r).and_then(|o| o.as_array().cloned()))
                },
                _ => (None, None),
            };
            let Some(items) = items else {
                continue;
            };
            let kept: Vec<Object> = items
                .into_iter()
                .filter(|f| !f.as_reference().is_some_and(|r| leaving.contains(&r)))
                .collect();
            match array_ref {
                Some(r) => {
                    self.modified_objects.insert(r.id, Object::Array(kept));
                },
                None => {
                    acroform.insert(key.to_string(), Object::Array(kept));
                    acroform_changed = true;
                },
            }
        }
        if acroform_changed {
            match acroform_ref {
                Some(r) => {
                    self.modified_objects
                        .insert(r.id, Object::Dictionary(acroform));
                },
                None => {
                    catalog.insert("AcroForm".to_string(), Object::Dictionary(acroform));
                    self.modified_objects
                        .insert(catalog_ref.id, Object::Dictionary(catalog));
                },
            }
        }
        Ok(leaving)
    }

    /// Scrub the replacement text of marked content the redaction reached,
    /// outside the rewritten stream: the named `/Properties` resources that
    /// opened it (§14.6.2), and the structure elements that own its `/MCID`s
    /// on this page (§14.7.4). `/ActualText`, `/Alt` and `/E` (§14.9.3–5)
    /// would otherwise keep the redacted words in the file.
    fn scrub_touched_marks(
        &mut self,
        src: usize,
        marks: &crate::redaction::TouchedMarks,
    ) -> Result<()> {
        const REPLACEMENT_TEXT: [&str; 3] = ["ActualText", "Alt", "E"];
        let strip = |d: &mut HashMap<String, Object>| -> bool {
            let mut changed = false;
            for key in REPLACEMENT_TEXT {
                changed |= d.remove(key).is_some();
            }
            changed
        };
        let page_ref = self.source.get_page_ref(src)?;

        if !marks.property_names.is_empty() {
            let page = match self.modified_objects.get(&page_ref.id) {
                Some(o) => o.clone(),
                None => self.source.load_object(page_ref)?,
            };
            if let Some(mut page_dict) = page.as_dict().cloned() {
                let mut page_changed = false;
                // Resources may be inline or indirect, and so may /Properties
                // and each entry: the change is staged at the level that is an
                // object of its own.
                let (res_ref, res) = match page_dict.get("Resources") {
                    Some(Object::Reference(r)) => {
                        (Some(*r), self.source.load_object(*r)?.as_dict().cloned())
                    },
                    Some(Object::Dictionary(d)) => (None, Some(d.clone())),
                    _ => (None, None),
                };
                if let Some(mut res) = res {
                    let (props_ref, props) = match res.get("Properties") {
                        Some(Object::Reference(r)) => {
                            (Some(*r), self.source.load_object(*r)?.as_dict().cloned())
                        },
                        Some(Object::Dictionary(d)) => (None, Some(d.clone())),
                        _ => (None, None),
                    };
                    if let Some(mut props) = props {
                        let mut props_changed = false;
                        for name in &marks.property_names {
                            match props.get(name).cloned() {
                                Some(Object::Reference(r)) => {
                                    if let Some(mut d) =
                                        self.source.load_object(r)?.as_dict().cloned()
                                    {
                                        if strip(&mut d) {
                                            self.modified_objects
                                                .insert(r.id, Object::Dictionary(d));
                                        }
                                    }
                                },
                                Some(Object::Dictionary(mut d)) => {
                                    if strip(&mut d) {
                                        props.insert(name.clone(), Object::Dictionary(d));
                                        props_changed = true;
                                    }
                                },
                                _ => {},
                            }
                        }
                        if props_changed {
                            match props_ref {
                                Some(r) => {
                                    self.modified_objects
                                        .insert(r.id, Object::Dictionary(props));
                                },
                                None => {
                                    res.insert("Properties".to_string(), Object::Dictionary(props));
                                    match res_ref {
                                        Some(r) => {
                                            self.modified_objects
                                                .insert(r.id, Object::Dictionary(res));
                                        },
                                        None => {
                                            page_dict.insert(
                                                "Resources".to_string(),
                                                Object::Dictionary(res),
                                            );
                                            page_changed = true;
                                        },
                                    }
                                },
                            }
                        }
                    }
                }
                if page_changed {
                    self.modified_objects
                        .insert(page_ref.id, Object::Dictionary(page_dict));
                }
            }
        }

        if marks.mcids.is_empty() && marks.objects.is_empty() {
            return Ok(());
        }
        let catalog = self.source.catalog()?;
        let Some(root) = catalog
            .as_dict()
            .and_then(|c| c.get("StructTreeRoot"))
            .cloned()
        else {
            return Ok(());
        };
        // `/ActualText`, `/Alt` and `/E` stand for an element and everything
        // under it (§14.9.3-§14.9.5), so they go from every element on the
        // way from a touched MCID up to the root. Each element visited is
        // filed with the index of its parent here.
        let mut nodes: Vec<(Option<ObjectRef>, Option<usize>)> = Vec::new();
        let mut to_strip: Vec<ObjectRef> = Vec::new();
        let mut marked: std::collections::HashSet<ObjectRef> = std::collections::HashSet::new();
        // (element, the /Pg in force above it, depth, its parent's index)
        let mut stack: Vec<(Object, Option<ObjectRef>, usize, Option<usize>)> =
            vec![(root, None, 0, None)];
        let mut visited: std::collections::HashSet<ObjectRef> = std::collections::HashSet::new();
        while let Some((node, inherited_pg, depth, parent)) = stack.pop() {
            if depth > 256 {
                continue;
            }
            let (node_ref, dict) = match node {
                Object::Reference(r) => {
                    if !visited.insert(r) {
                        continue;
                    }
                    let current = match self.modified_objects.get(&r.id) {
                        Some(o) => o.clone(),
                        None => match self.source.load_object(r) {
                            Ok(o) => o,
                            Err(_) => continue,
                        },
                    };
                    match current.as_dict() {
                        Some(d) => (Some(r), d.clone()),
                        None => continue,
                    }
                },
                Object::Dictionary(d) => (None, d),
                _ => continue,
            };
            let index = nodes.len();
            nodes.push((node_ref, parent));
            let pg = dict
                .get("Pg")
                .and_then(|p| p.as_reference())
                .or(inherited_pg);
            let kids: Vec<Object> = match dict.get("K") {
                Some(Object::Array(a)) => a.clone(),
                Some(other) => vec![other.clone()],
                None => Vec::new(),
            };
            let mut owns_touched = false;
            for kid in &kids {
                match kid {
                    Object::Integer(mcid) if pg == Some(page_ref) => {
                        owns_touched |= marks.mcids.contains(mcid);
                    },
                    // A reference to an annotation the redaction leaves out
                    // (§14.7.4.3): the element stood for what it showed.
                    Object::Dictionary(k)
                        if k.get("Type").and_then(|t| t.as_name()) == Some("OBJR") =>
                    {
                        if let Some(obj) = k.get("Obj").and_then(|o| o.as_reference()) {
                            owns_touched |= marks.objects.contains(&obj.id);
                        }
                    },
                    Object::Dictionary(k)
                        if k.get("Type").and_then(|t| t.as_name()) == Some("MCR") =>
                    {
                        let kid_pg = k.get("Pg").and_then(|p| p.as_reference()).or(pg);
                        if kid_pg == Some(page_ref) {
                            if let Some(mcid) = k.get("MCID").and_then(|m| m.as_integer()) {
                                owns_touched |= marks.mcids.contains(&mcid);
                            }
                        }
                    },
                    Object::Reference(_) | Object::Dictionary(_) => {
                        stack.push((kid.clone(), pg, depth + 1, Some(index)));
                    },
                    _ => {},
                }
            }
            if owns_touched {
                let mut at = Some(index);
                while let Some(i) = at {
                    let (r, up) = nodes[i];
                    if let Some(r) = r {
                        if !marked.insert(r) {
                            break;
                        }
                        to_strip.push(r);
                    }
                    at = up;
                }
            }
        }
        for r in to_strip {
            let current = match self.modified_objects.get(&r.id) {
                Some(o) => o.clone(),
                None => match self.source.load_object(r) {
                    Ok(o) => o,
                    Err(_) => continue,
                },
            };
            if let Some(mut d) = current.as_dict().cloned() {
                if strip(&mut d) {
                    self.modified_objects.insert(r.id, Object::Dictionary(d));
                }
            }
        }
        Ok(())
    }

    /// Destructively apply queued redactions (programmatic rectangles +
    /// source `/Redact` annotations) for a single source page. Shared by
    /// [`apply_redactions_destructive`] (all queued pages) and `save_page`
    /// (DOM edits to pre-existing content on one page).
    ///
    /// [`apply_redactions_destructive`]: DocumentEditor::apply_redactions_destructive
    fn apply_redactions_destructive_for_page(
        &mut self,
        src: usize,
        opts: &crate::redaction::RedactionOptions,
    ) -> Result<crate::redaction::RedactionReport> {
        use crate::redaction::{RedactionRegion, RegionSet};
        let mut rs = RegionSet::new(src);
        for rd in self.get_redaction_data(src)? {
            rs.push(match rd.quad {
                Some(quad) => RedactionRegion::from_quad(quad, Some(rd.color)),
                None => RedactionRegion::from_rect(
                    rd.rect[0],
                    rd.rect[1],
                    rd.rect[2],
                    rd.rect[3],
                    Some(rd.color),
                ),
            });
        }
        if let Some(progs) = self.redaction_regions.get(&src) {
            for r in progs {
                rs.push(*r);
            }
        }
        if rs.is_empty() {
            return Ok(crate::redaction::RedactionReport::default());
        }
        // A page whose content was replaced with `set_page_content` is
        // written from that content, not from the stream a redaction would
        // rewrite: the redaction would be lost on save.
        if self.modified_content.contains_key(&src) {
            return Err(Error::InvalidOperation(
                "the page's content was replaced with set_page_content in this session; a \
                 destructive redaction of its source content would be discarded on save"
                    .to_string(),
            ));
        }
        // The content is redacted first: a refusal leaves the editor as it
        // was. A page with no content is still rewritten, so the annotations
        // and private data over its regions go with it.
        let content = self.get_page_content_bytes(src)?;
        let fonts = self.build_page_font_metrics(src)?;
        let (mut bytes, rep, mut marks) =
            crate::redaction::redact_content_stream_with_marks(&content, &rs, opts, &fonts)?;
        self.drop_form_fields_under(src, &rs, opts.edge_padding)?;
        marks.objects = self.drop_annotations_and_piece_data_under(src, &rs, opts.edge_padding)?;
        // Table 192: over the filled region, the /RO form, else /OverlayText.
        let overlays = self.redaction_overlays_for(src)?;
        for i in 0..overlays.len() {
            bytes.extend_from_slice(format!("q /RedactOv{i} Do Q\n").as_bytes());
        }
        self.redaction_overlays.insert(src, overlays);
        self.scrub_touched_marks(src, &marks)?;
        // Record the original /Contents object ids so the save path
        // hard-drops them (G6) — the secret must not survive even as
        // an orphaned, GC-missed object.
        //
        // This must record the ids of the **streams**, and it has to go
        // through the same resolver as the read above or the two disagree
        // about what a page's content is. On an indirect array (Table 30
        // shape D) the previous code matched `Some(Object::Reference(r))`
        // and inserted the *array's* id, so the streams inside it were in
        // neither the orphan set nor the unreachable set.
        //
        // They are not dropped by reachability either, which is why
        // `redacted_orphan_ids` says "regardless of GC reachability":
        // `collect_reachable_ids` seeds from the **source** trailer, and the
        // rewritten page dictionary is a local value that never enters
        // `modified_objects`, so the walk still follows the original
        // `/Contents 4 0 R -> [5 0 R 7 0 R]` and marks 5 and 7 live. They
        // would have been written out verbatim, complete and xref-listed,
        // while the call returned Ok with a positive glyph count.
        //
        // The container is dropped too: the save path allocates a fresh
        // object for the replacement content and repoints the page at it, so
        // the original array is stale as well.
        if let Ok(refs) = self.page_contents_refs(src) {
            for r in &refs.streams {
                self.redacted_orphan_ids.insert(r.id);
            }
            if let Some(c) = refs.container {
                self.redacted_orphan_ids.insert(c.id);
            }
        }
        // The page's thumbnail pictures the redacted area too (§12.3.4): the
        // save drops it from the page, and its stream is never written.
        if let Some(thumb) = self.source.get_page(src).ok().and_then(|p| {
            p.as_dict()
                .and_then(|d| d.get("Thumb"))
                .and_then(|t| t.as_reference())
        }) {
            self.redacted_orphan_ids.insert(thumb.id);
        }
        self.redacted_content.insert(src, bytes);
        self.apply_redactions_pages.insert(src);
        self.mark_modified();
        Ok(rep)
    }

    /// Standalone document sanitization without geometric redaction
    /// (T10, feature plan §4.6 / §5.1).
    ///
    /// Strips document-level secrets that cosmetic redaction left behind:
    /// the `/Info` dictionary, the catalog XMP `/Metadata` stream,
    /// document JavaScript (`/OpenAction`, `/AA`, `/Names/JavaScript`)
    /// and `/Names/EmbeddedFiles`, subject to the
    /// [`crate::redaction::RedactionOptions`] toggles. The removed object
    /// subtrees are hard-excluded from the
    /// output (G6) so a secret cannot survive even as a GC-missed
    /// orphan, and `/Info` is replaced with an empty dictionary.
    ///
    /// Only those are removed. Other payload-carrying objects are left as
    /// they are — multimedia annotation streams, `/Names/Renditions`,
    /// annotation appearance streams — so the output is not clean of them.
    ///
    /// Returns a [`crate::redaction::RedactionReport`]; `bytes_removed`
    /// is a best-effort total of the dropped objects' sizes so callers
    /// can assert the scrub did real work.
    ///
    /// # Errors
    /// [`Error::InvalidPdf`] if the document has no resolvable catalog.
    pub fn sanitize_document(
        &mut self,
        opts: crate::redaction::RedactionOptions,
    ) -> Result<crate::redaction::RedactionReport> {
        use std::collections::{HashSet, VecDeque};

        let catalog_ref = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Root"))
            .and_then(|r| r.as_reference())
            .ok_or_else(|| Error::InvalidPdf("Missing catalog reference".to_string()))?;
        let info_root = self
            .source
            .trailer()
            .as_dict()
            .and_then(|d| d.get("Info"))
            .and_then(|r| r.as_reference())
            .map(|r| r.id);

        let catalog_dict = match self.modified_objects.get(&catalog_ref.id) {
            Some(obj) => obj.clone(),
            None => self.source.catalog()?,
        };
        let catalog_dict = catalog_dict
            .as_dict()
            .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))?
            .clone();

        let scrub = crate::redaction::sanitize_catalog(&catalog_dict, &opts, |id| {
            self.source.load_object(ObjectRef { id, gen: 0 }).ok()
        });
        let mut counts = scrub.counts;
        let mut removed_roots = scrub.removed_roots.clone();

        // Stage the scrubbed catalog and the cleared /Info first so the
        // post-scrub reachability set reflects them.
        self.modified_objects
            .insert(catalog_ref.id, Object::Dictionary(scrub.catalog));

        // The same scrubs on every page and its annotations: a file attached
        // to a page, a page or annotation script, and page metadata are not
        // the catalog's, and survived a catalog-only pass.
        for page_ref in self.get_page_refs()? {
            let page = match self.modified_objects.get(&page_ref.id) {
                Some(obj) => obj.clone(),
                None => self.source.load_object(page_ref)?,
            };
            let Some(page_dict) = page.as_dict() else {
                continue;
            };
            let page_scrub = crate::redaction::sanitize_page(page_dict, &opts, |id| {
                self.modified_objects
                    .get(&id)
                    .cloned()
                    .or_else(|| self.source.load_object(ObjectRef { id, gen: 0 }).ok())
            });
            if !page_scrub.changed {
                continue;
            }
            counts.metadata_streams += page_scrub.counts.metadata_streams;
            counts.javascript += page_scrub.counts.javascript;
            counts.embedded_files += page_scrub.counts.embedded_files;
            removed_roots.extend(page_scrub.removed_roots);
            for (id, obj) in page_scrub.replaced {
                self.modified_objects.insert(id, obj);
            }
            self.modified_objects
                .insert(page_ref.id, Object::Dictionary(page_scrub.page));
        }
        // JavaScript the passes above do not reach: a parent form field's
        // /AA, an outline item's /A, and a JavaScript action behind a /Next
        // chain (§12.6.2) — every owner of an action, walked once.
        if opts.remove_javascript {
            let catalog = self
                .current_object(catalog_ref)
                .and_then(|c| c.as_dict().cloned())
                .ok_or_else(|| Error::InvalidPdf("Catalog is not a dictionary".to_string()))?;
            let page_refs = self.get_page_refs()?;
            let found: Vec<_> = {
                let load = |r: ObjectRef| self.current_object(r);
                crate::actions::action_owners(&catalog, &page_refs, &load)
                    .into_iter()
                    .filter_map(|owner| {
                        let triggers =
                            crate::actions::triggers_reaching(&owner.dict, "JavaScript", &load);
                        (!triggers.is_empty()).then_some((owner.site, triggers))
                    })
                    .collect()
            };
            for (site, triggers) in found {
                counts.javascript += triggers.len();
                for action in self.remove_action_triggers(site, &triggers)? {
                    crate::redaction::sanitize::collect_ref_ids(&action, &mut removed_roots);
                }
            }
        }
        if opts.scrub_metadata {
            self.modified_info = Some(DocumentInfo::default());
        }

        let reachable = self.collect_reachable_ids();

        // Expand the catalog-derived roots → full subtree, excluding
        // anything still reachable after the scrub (a genuinely shared
        // object — e.g. a filespec also referenced by a file-attachment
        // annotation — must not be dropped).
        let mut to_drop: HashSet<u32> = HashSet::new();
        let mut queue: VecDeque<u32> = removed_roots.into_iter().collect();
        let mut bytes_removed: u64 = 0;
        let account = |obj: &Object, b: &mut u64| {
            *b += match obj {
                Object::Stream { data, .. } => data.len() as u64 + 64,
                _ => 48,
            };
        };
        while let Some(id) = queue.pop_front() {
            if id == 0 || reachable.contains(&id) || !to_drop.insert(id) {
                continue;
            }
            if let Ok(obj) = self.source.load_object(ObjectRef { id, gen: 0 }) {
                account(&obj, &mut bytes_removed);
                fn walk(o: &Object, q: &mut VecDeque<u32>) {
                    match o {
                        Object::Reference(r) => q.push_back(r.id),
                        Object::Array(a) => a.iter().for_each(|x| walk(x, q)),
                        Object::Dictionary(d) => d.values().for_each(|x| walk(x, q)),
                        Object::Stream { dict, .. } => dict.values().for_each(|x| walk(x, q)),
                        _ => {},
                    }
                }
                walk(&obj, &mut queue);
            }
        }

        // The original /Info object is *replaced* by an empty dict, so it
        // must be hard-excluded unconditionally — `collect_reachable_ids`
        // always seeds the source trailer /Info, so the reachable-subtract
        // guard above would wrongly protect the secret-bearing original
        // (same defense-in-depth as redacted content streams, G6).
        if opts.scrub_metadata {
            if let Some(id) = info_root {
                if to_drop.insert(id) {
                    if let Ok(obj) = self.source.load_object(ObjectRef { id, gen: 0 }) {
                        account(&obj, &mut bytes_removed);
                    }
                }
            }
        }

        self.redacted_orphan_ids.extend(to_drop.iter().copied());
        self.mark_modified();

        Ok(crate::redaction::RedactionReport {
            annotations_removed: counts.total(),
            bytes_removed,
            ..crate::redaction::RedactionReport::default()
        })
    }

    /// Mark a page for (legacy) redaction application.
    ///
    /// Historically this drew a cosmetic overlay only. Prefer
    /// [`add_redaction`] + [`apply_redactions_destructive`] for true
    /// content removal.
    ///
    /// [`add_redaction`]: DocumentEditor::add_redaction
    /// [`apply_redactions_destructive`]: DocumentEditor::apply_redactions_destructive
    ///
    /// # Errors
    /// [`Error::InvalidPdf`] if `page` is out of range.
    pub fn apply_page_redactions(&mut self, page: usize) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }

        let source_page = self.source_page_of(page)?;
        self.apply_redactions_pages.insert(source_page);
        self.mark_modified();
        Ok(())
    }

    /// Mark all pages for redaction application.
    pub fn apply_all_redactions(&mut self) -> Result<()> {
        // Marks are keyed by source page; output indices are not source
        // indices once pages have been removed or reordered.
        for page in self.output_source_indices() {
            self.apply_redactions_pages.insert(page);
        }
        self.mark_modified();
        Ok(())
    }

    /// Check if a page is marked for redaction application.
    pub fn is_page_marked_for_redaction(&self, page: usize) -> bool {
        let Ok(source_page) = self.source_page_of(page) else {
            return false;
        };
        self.apply_redactions_pages.contains(&source_page)
    }

    /// Clear the apply redactions flag for a page.
    pub fn unmark_page_for_redaction(&mut self, page: usize) {
        let Ok(source_page) = self.source_page_of(page) else {
            return;
        };
        self.apply_redactions_pages.remove(&source_page);
    }

    /// Get redaction annotation data for a page.
    ///
    /// Returns a list of redaction areas with their fill colors.
    /// The overlays of a source page's /Redact annotations (Table 192): the
    /// /RO form fitted to /Rect, else /OverlayText set in /DA (Helvetica),
    /// aligned by /Q and, with /Repeat, repeated to fill the region.
    fn redaction_overlays_for(&mut self, page: usize) -> Result<Vec<RedactionOverlay>> {
        use crate::annotation_types::AnnotationSubtype;
        use crate::annotations::SubtypeEntries;
        /// The bytes /Repeat may spend on a page's overlay text: an overlay
        /// is otherwise one line, linear in the text the file holds.
        const REPEAT_BUDGET: usize = 256 * 1024;
        /// Overlay text beyond this many characters is dropped.
        const MAX_OVERLAY_CHARS: usize = 1024;
        let mut out = Vec::new();
        let mut repeat_budget = REPEAT_BUDGET;
        // What the page's own content and resources reach: what the redaction
        // removes from or rewrites. An /RO form sharing any of it would carry
        // that content past the redaction.
        let page_reach = {
            // Its /Contents, and the /Resources of it and of every page-tree
            // node it inherits from (§7.7.3.4).
            let mut roots: Vec<Object> = Vec::new();
            let mut node = Some(self.source.get_page_ref(page)?);
            let mut visited = std::collections::HashSet::new();
            while let Some(r) = node.filter(|r| visited.insert(r.id)) {
                let Ok(Object::Dictionary(d)) = self.source.load_object(r) else {
                    break;
                };
                let keys: &[&str] = if visited.len() == 1 {
                    &["Contents", "Resources"]
                } else {
                    &["Resources"]
                };
                roots.extend(keys.iter().filter_map(|k| d.get(*k).cloned()));
                node = d.get("Parent").and_then(Object::as_reference);
            }
            self.reached_downward(&roots)
        };
        for annotation in self.source.get_annotations(page)? {
            if annotation.subtype_enum != AnnotationSubtype::Redact {
                continue;
            }
            let Some(r) = annotation.rect else { continue };
            let bbox = [
                r[0].min(r[2]) as f32,
                r[1].min(r[3]) as f32,
                r[0].max(r[2]) as f32,
                r[1].max(r[3]) as f32,
            ];
            let (w, h) = (bbox[2] - bbox[0], bbox[3] - bbox[1]);
            if w <= 0.0 || h <= 0.0 {
                continue;
            }
            let Some(SubtypeEntries::Redact {
                overlay,
                overlay_text,
                repeat,
                default_appearance,
                quadding,
            }) = annotation.subtype_entries
            else {
                continue;
            };
            let overlay = overlay.filter(|ro| {
                // Every reference counts, /P and /Parent included: the save
                // writes all the form reaches.
                let shared = self
                    .reached_from(&[Object::Reference(*ro)], true)
                    .iter()
                    .any(|id| page_reach.contains(id));
                if shared {
                    log::warn!(
                        "redaction /RO form shares objects with the redacted page's content; \
                         drawing /OverlayText instead"
                    );
                }
                !shared
            });
            if let Some(ro) = overlay {
                // §12.5.5: the form's /BBox is fitted to the region.
                let form = self.source.load_object(ro).ok();
                let fbox: Vec<f32> = form
                    .as_ref()
                    .and_then(|f| f.as_dict()?.get("BBox")?.as_array().cloned())
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|v| {
                        v.as_real()
                            .map(|r| r as f32)
                            .or_else(|| v.as_integer().map(|i| i as f32))
                    })
                    .collect();
                if let [x0, y0, x1, y1] = fbox[..] {
                    let (fw, fh) = ((x1 - x0).abs(), (y1 - y0).abs());
                    if fw > 0.0 && fh > 0.0 {
                        let (sx, sy) = (w / fw, h / fh);
                        let content = format!(
                            "q {sx} 0 0 {sy} {} {} cm /RO Do Q\n",
                            bbox[0] - x0.min(x1) * sx,
                            bbox[1] - y0.min(y1) * sy
                        );
                        let resources = HashMap::from([(
                            "XObject".to_string(),
                            Object::Dictionary(HashMap::from([(
                                "RO".to_string(),
                                Object::Reference(ro),
                            )])),
                        )]);
                        out.push(RedactionOverlay {
                            bbox,
                            content: content.into_bytes(),
                            resources,
                        });
                        continue;
                    }
                }
                log::warn!("redaction /RO form has no usable /BBox; drawing /OverlayText instead");
            }
            let Some(text) = overlay_text.filter(|t| !t.is_empty()) else {
                continue;
            };
            let (size, colour) =
                crate::annotations::parse_da(default_appearance.as_deref().unwrap_or(""));
            let size = if size > 0.0 && size.is_finite() {
                size
            } else {
                12.0
            };
            let text: String = text
                .chars()
                .filter(|c| (*c as u32) < 256)
                .take(MAX_OVERLAY_CHARS)
                .collect();
            let text_width: f32 = text
                .chars()
                .map(|c| {
                    crate::fonts::font_dict::standard14_width("Helvetica", c as u8).unwrap_or(556.0)
                })
                .sum::<f32>()
                * size
                / 1000.0;
            let escaped = text
                .replace('\\', "\\\\")
                .replace('(', "\\(")
                .replace(')', "\\)");
            let mut content =
                format!("q {} {} {} {} re W n BT /F0 {size} Tf {colour}\n", bbox[0], bbox[1], w, h);
            // Rows from the top; with /Repeat, as many as fit, each holding
            // as many copies as fit (bounded).
            let copy_bytes = escaped.len() + 1;
            let mut rows = if repeat {
                ((h / (size * 1.2)).floor() as usize).clamp(1, 200)
            } else {
                1
            };
            let mut per_row = if repeat && text_width > 0.0 {
                ((w / (text_width + size * 0.5)).floor() as usize).clamp(1, 200)
            } else {
                1
            };
            if rows * per_row > 1 {
                // Repeat within what the page's budget has left.
                let copies = (repeat_budget / copy_bytes).max(1);
                per_row = per_row.min(copies);
                rows = rows.min((copies / per_row).max(1));
                repeat_budget = repeat_budget.saturating_sub(rows * per_row * copy_bytes);
            }
            let line = vec![escaped.as_str(); per_row].join(" ");
            let line_width = text_width * per_row as f32 + size * 0.28 * (per_row as f32 - 1.0);
            let x = match quadding {
                1 => bbox[0] + (w - line_width) / 2.0,
                2 => bbox[2] - line_width,
                _ => bbox[0],
            };
            for row in 0..rows {
                let y = if repeat {
                    bbox[3] - size * (1.0 + 1.2 * row as f32)
                } else {
                    bbox[1] + (h - size * 0.72) / 2.0
                };
                content.push_str(&format!("1 0 0 1 {x} {y} Tm ({line}) Tj\n"));
            }
            content.push_str("ET Q\n");
            let font = HashMap::from([
                ("Type".to_string(), Object::Name("Font".to_string())),
                ("Subtype".to_string(), Object::Name("Type1".to_string())),
                ("BaseFont".to_string(), Object::Name("Helvetica".to_string())),
                ("Encoding".to_string(), Object::Name("WinAnsiEncoding".to_string())),
            ]);
            let resources = HashMap::from([(
                "Font".to_string(),
                Object::Dictionary(HashMap::from([("F0".to_string(), Object::Dictionary(font))])),
            )]);
            out.push(RedactionOverlay {
                bbox,
                content: content.into_bytes(),
                resources,
            });
        }
        Ok(out)
    }

    fn get_redaction_data(&mut self, page: usize) -> Result<Vec<RedactionData>> {
        use crate::annotation_types::AnnotationSubtype;

        // A redaction is found by its subtype and rectangle, which are not
        // encrypted: read with no string check, so a locked document still
        // counts its queued redactions (applying them needs its key, as any
        // edit does).
        let annotations: Vec<_> = self
            .source
            .get_annotations_with_slots(page)?
            .into_iter()
            .map(|(_, a)| a)
            .collect();
        let mut redactions = Vec::new();

        for annotation in annotations {
            // Only process Redact annotations
            if annotation.subtype_enum != AnnotationSubtype::Redact {
                continue;
            }

            // Get the redaction rectangle
            let rect = match annotation.rect {
                Some(r) => [r[0] as f32, r[1] as f32, r[2] as f32, r[3] as f32],
                None => continue,
            };

            // Get interior color (IC entry) - the fill color for the redaction
            // Default to black if not specified
            let color = match &annotation.interior_color {
                Some(color) if color.len() >= 3 => {
                    [color[0] as f32, color[1] as f32, color[2] as f32]
                },
                _ => [0.0, 0.0, 0.0], // Default to black
            };

            // Also handle QuadPoints if present (multiple redaction areas)
            if let Some(ref quad_points) = annotation.quad_points {
                for quad in quad_points {
                    // QuadPoints are 8 values: x1,y1,x2,y2,x3,y3,x4,y4
                    // representing corners in a specific order
                    // Convert to bounding box
                    let xs = [quad[0], quad[2], quad[4], quad[6]];
                    let ys = [quad[1], quad[3], quad[5], quad[7]];

                    let min_x = xs.iter().cloned().fold(f64::INFINITY, f64::min) as f32;
                    let max_x = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max) as f32;
                    let min_y = ys.iter().cloned().fold(f64::INFINITY, f64::min) as f32;
                    let max_y = ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max) as f32;

                    redactions.push(RedactionData {
                        rect: [min_x, min_y, max_x, max_y],
                        color,
                        quad: Some(quad.map(|v| v as f32)),
                    });
                }
            } else {
                // Just use the main Rect
                redactions.push(RedactionData {
                    rect,
                    color,
                    quad: None,
                });
            }
        }

        Ok(redactions)
    }

    /// Generate content stream to draw redaction overlays.
    fn generate_redaction_overlay(&self, redactions: &[RedactionData]) -> Vec<u8> {
        let mut content = Vec::new();

        for redaction in redactions {
            // Save graphics state
            content.extend_from_slice(b"q\n");

            // Set fill color (RGB)
            content.extend_from_slice(
                format!(
                    "{:.3} {:.3} {:.3} rg\n",
                    redaction.color[0], redaction.color[1], redaction.color[2]
                )
                .as_bytes(),
            );

            // Draw filled rectangle
            let x = redaction.rect[0];
            let y = redaction.rect[1];
            let width = redaction.rect[2] - redaction.rect[0];
            let height = redaction.rect[3] - redaction.rect[1];

            content.extend_from_slice(
                format!("{:.2} {:.2} {:.2} {:.2} re f\n", x, y, width, height).as_bytes(),
            );

            // Restore graphics state
            content.extend_from_slice(b"Q\n");
        }

        content
    }

    // ========================================================================
    // Image Repositioning & Resizing
    // ========================================================================

    /// Get information about images on a page.
    ///
    /// Returns a list of images with their names, positions, and sizes.
    ///
    /// # Arguments
    /// * `page` - The zero-based page index
    ///
    /// # Example
    ///
    /// ```ignore
    /// let images = editor.get_page_images(0)?;
    /// for img in images {
    ///     println!("Image {} at ({}, {}) size {}x{}",
    ///         img.name, img.bounds[0], img.bounds[1],
    ///         img.bounds[2], img.bounds[3]);
    /// }
    /// ```
    pub fn get_page_images(&mut self, page: usize) -> Result<Vec<ImageInfo>> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }

        // Get the original page index
        let original_page_idx = self.page_order[page];
        if original_page_idx < 0 {
            return Err(Error::InvalidPdf("Page has been deleted".to_string()));
        }

        // The extractor's content walk places the images: it tells an Image
        // XObject from a form, descends into forms under their /Matrix and
        // /Resources, and composes the matrices with the shared `Matrix`. The
        // name of each is the page-level `Do` that paints it, which is what
        // `reposition_image` and `resize_image` edit. An inline image has no
        // name and is not listed.
        let handles = self.source.page_image_handles(original_page_idx as usize)?;
        Ok(handles
            .into_iter()
            .filter_map(|h| {
                let name = h.xobject_name.clone()?;
                let m = h.matrix();
                Some(ImageInfo {
                    name,
                    bounds: [m[4], m[5], m[0].hypot(m[1]), m[2].hypot(m[3])],
                    bbox: [h.bbox.x, h.bbox.y, h.bbox.width, h.bbox.height],
                    matrix: m,
                    inside_form: h.inside_form,
                })
            })
            .collect())
    }

    /// Refuse the name of an image that only a form paints: an edit of it
    /// would rewrite the `cm` before the form's `Do` and move or scale the
    /// whole form. A name the page does not paint at all is not refused, as
    /// before (the edit is tracked and finds nothing to change).
    fn refuse_image_inside_a_form(&mut self, page: usize, image_name: &str) -> Result<()> {
        let listed = self.get_page_images(page)?;
        let direct = listed
            .iter()
            .any(|i| i.name == image_name && !i.inside_form);
        let in_form = listed.iter().any(|i| i.name == image_name && i.inside_form);
        if in_form && !direct {
            return Err(Error::InvalidOperation(format!(
                "{image_name} is a form XObject that contains the page's image, not an image the \
                 page paints itself; edit the form's placement instead"
            )));
        }
        Ok(())
    }

    /// Reposition an image on a page.
    ///
    /// # Arguments
    /// * `page` - The zero-based page index
    /// * `image_name` - The XObject name (e.g., "Im1")
    /// * `x` - New x position
    /// * `y` - New y position
    ///
    /// # Example
    ///
    /// ```ignore
    /// editor.reposition_image(0, "Im1", 100.0, 200.0)?;
    /// editor.save("output.pdf")?;
    /// ```
    pub fn reposition_image(
        &mut self,
        page: usize,
        image_name: &str,
        x: f32,
        y: f32,
    ) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }
        self.refuse_image_inside_a_form(page, image_name)?;

        let source_page = self.source_page_of(page)?;
        let page_mods = self.image_modifications.entry(source_page).or_default();
        let modification = page_mods
            .entry(image_name.to_string())
            .or_insert(ImageModification {
                x: None,
                y: None,
                width: None,
                height: None,
            });
        modification.x = Some(x);
        modification.y = Some(y);

        self.mark_modified();
        Ok(())
    }

    /// Resize an image on a page.
    ///
    /// # Arguments
    /// * `page` - The zero-based page index
    /// * `image_name` - The XObject name (e.g., "Im1")
    /// * `width` - New width
    /// * `height` - New height
    ///
    /// # Example
    ///
    /// ```ignore
    /// editor.resize_image(0, "Im1", 200.0, 150.0)?;
    /// editor.save("output.pdf")?;
    /// ```
    pub fn resize_image(
        &mut self,
        page: usize,
        image_name: &str,
        width: f32,
        height: f32,
    ) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }
        self.refuse_image_inside_a_form(page, image_name)?;

        let source_page = self.source_page_of(page)?;
        let page_mods = self.image_modifications.entry(source_page).or_default();
        let modification = page_mods
            .entry(image_name.to_string())
            .or_insert(ImageModification {
                x: None,
                y: None,
                width: None,
                height: None,
            });
        modification.width = Some(width);
        modification.height = Some(height);

        self.mark_modified();
        Ok(())
    }

    /// Reposition and resize an image on a page.
    ///
    /// # Arguments
    /// * `page` - The zero-based page index
    /// * `image_name` - The XObject name (e.g., "Im1")
    /// * `x` - New x position
    /// * `y` - New y position
    /// * `width` - New width
    /// * `height` - New height
    pub fn set_image_bounds(
        &mut self,
        page: usize,
        image_name: &str,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
    ) -> Result<()> {
        if page >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!("Page index {} out of range", page)));
        }
        self.refuse_image_inside_a_form(page, image_name)?;

        let source_page = self.source_page_of(page)?;
        let page_mods = self.image_modifications.entry(source_page).or_default();
        page_mods.insert(
            image_name.to_string(),
            ImageModification {
                x: Some(x),
                y: Some(y),
                width: Some(width),
                height: Some(height),
            },
        );

        self.mark_modified();
        Ok(())
    }

    /// Clear image modifications for a page.
    pub fn clear_image_modifications(&mut self, page: usize) {
        self.image_modifications.remove(&page);
    }

    /// Check if a page has image modifications.
    pub fn has_image_modifications(&self, page: usize) -> bool {
        self.image_modifications
            .get(&page)
            .map(|m| !m.is_empty())
            .unwrap_or(false)
    }

    /// Rewrite content stream with image modifications applied.
    fn rewrite_content_stream_with_image_mods(
        &self,
        content_data: &[u8],
        modifications: &HashMap<String, ImageModification>,
    ) -> Result<Vec<u8>> {
        use crate::content::parser::parse_content_stream;

        let operators = parse_content_stream(content_data)?;
        let mut output = Vec::new();

        // Track the last cm operator to potentially modify it
        let mut i = 0;
        while i < operators.len() {
            let op = &operators[i];

            // Look for pattern: q ... cm ... Do ... Q
            // We need to find cm operators that precede Do operators
            match op {
                crate::content::operators::Operator::Cm { a, b, c, d, e, f } => {
                    // Look ahead to see if next relevant op is Do
                    let mut j = i + 1;
                    let mut found_do = None;
                    while j < operators.len() {
                        match &operators[j] {
                            crate::content::operators::Operator::Do { name } => {
                                found_do = Some(name.clone());
                                break;
                            },
                            crate::content::operators::Operator::RestoreState => break,
                            crate::content::operators::Operator::SaveState => break,
                            crate::content::operators::Operator::Cm { .. } => break,
                            _ => {},
                        }
                        j += 1;
                    }

                    if let Some(name) = found_do {
                        if let Some(modification) = modifications.get(&name) {
                            // Apply modification to the matrix
                            // The image is placed by all six coefficients (§8.3.3,
                            // §8.9.5): its x axis is (a, b) and its y axis (c, d). A
                            // new width or height is a scale along its own axis,
                            // composed with the matrix already there, so a turned
                            // or flipped image keeps its turn and its flip.
                            let (a, b, c, d) =
                                (f64::from(*a), f64::from(*b), f64::from(*c), f64::from(*d));
                            // An axis of no length has no direction to keep: the
                            // size asked for is taken along the page's own axis.
                            let along = |vx: f64, vy: f64, to: Option<f64>, unit: (f64, f64)| {
                                let length = vx.hypot(vy);
                                match to {
                                    Some(size) if length > 0.0 => {
                                        (vx * size / length, vy * size / length)
                                    },
                                    Some(size) => (unit.0 * size, unit.1 * size),
                                    None => (vx, vy),
                                }
                            };
                            let (new_a, new_b) =
                                along(a, b, modification.width.map(f64::from), (1.0, 0.0));
                            let (new_c, new_d) =
                                along(c, d, modification.height.map(f64::from), (0.0, 1.0));
                            let new_e = modification.x.unwrap_or(*e);
                            let new_f = modification.y.unwrap_or(*f);

                            output.extend_from_slice(
                                format!(
                                    "{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} cm\n",
                                    new_a, new_b, new_c, new_d, new_e, new_f
                                )
                                .as_bytes(),
                            );
                            i += 1;
                            continue;
                        }
                    }

                    // No modification, output as-is
                    output.extend_from_slice(
                        format!("{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} cm\n", a, b, c, d, e, f)
                            .as_bytes(),
                    );
                },
                _ => {
                    // Serialize the operator
                    self.serialize_operator(&mut output, op);
                },
            }
            i += 1;
        }

        Ok(output)
    }

    /// Serialize an operator to content-stream bytes.
    ///
    /// Delegates to [`crate::redaction::serialize`] — the single source
    /// of truth (DRY, T1). Binary strings are emitted as
    /// hexadecimal per ISO 32000-1 §7.3.4.3 (binary-safe).
    fn serialize_operator(&self, output: &mut Vec<u8>, op: &crate::content::operators::Operator) {
        crate::redaction::serialize::serialize_operator(output, op);
    }

    /// Serialize a PDF object to bytes.
    ///
    /// Delegates to [`crate::redaction::serialize`] (single source of
    /// truth, T1).
    fn serialize_object(&self, output: &mut Vec<u8>, obj: &crate::object::Object) {
        crate::redaction::serialize::serialize_object(output, obj);
    }
}

/// Data for a redaction area.
#[derive(Debug, Clone)]
/// A redaction's overlay, drawn as a form XObject over its region once the
/// content under it is removed (ISO 32000-1:2008 Table 192).
struct RedactionOverlay {
    /// The region, page space: the form's /BBox.
    bbox: [f32; 4],
    /// The form's content, in page space.
    content: Vec<u8>,
    /// The form's resources.
    resources: HashMap<String, Object>,
}

struct RedactionData {
    /// Redaction rectangle [llx, lly, urx, ury]
    rect: [f32; 4],
    /// Fill color [r, g, b]
    color: [f32; 3],
    /// The `/QuadPoints` quadrilateral this region came from (Table 192),
    /// whose envelope is `rect`; `None` for a `/Rect` region.
    quad: Option<[f32; 8]>,
}

impl DocumentEditor {
    /// Get document metadata.
    pub fn get_info(&mut self) -> Result<DocumentInfo> {
        self.current_info()
    }

    /// Set document metadata.
    pub fn set_info(&mut self, info: DocumentInfo) -> Result<()> {
        self.modified_info = Some(info);
        self.mark_modified();
        Ok(())
    }

    /// Get the number of pages.
    pub fn page_count(&mut self) -> Result<usize> {
        Ok(self.current_page_count())
    }

    /// Get information about a specific page.
    pub fn get_page_info(&mut self, index: usize) -> Result<PageInfo> {
        let count = self.current_page_count();
        if index >= count {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of range (document has {} pages)",
                index, count
            )));
        }
        if self.merged_page_dict(index).is_some() {
            return Err(Error::InvalidOperation(format!(
                "page {index} is a merged page, which has no object in the source until saved"
            )));
        }
        // Output order to source order: after `remove_page` or a reorder the
        // caller's index names a different source page.
        let source_index = self.output_to_source_index(index);
        let page_ref = *self
            .get_page_refs()?
            .get(source_index)
            .ok_or_else(|| Error::InvalidPdf(format!("Page index {} out of range", index)))?;
        let [llx, lly, urx, ury] = self.get_page_media_box(index)?;
        let rotation = match self
            .modified_page_props
            .get(&source_index)
            .and_then(|p| p.rotation)
        {
            Some(r) => r,
            None => self.source.get_page_rotation(source_index)?,
        };
        Ok(PageInfo {
            index,
            width: urx - llx,
            height: ury - lly,
            rotation,
            object_ref: page_ref,
        })
    }

    /// Remove a page by index.
    pub fn remove_page(&mut self, index: usize) -> Result<()> {
        if index >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of range (document has {} pages)",
                index,
                self.current_page_count()
            )));
        }

        // A page past `page_order` is a merged one — a duplicate or a
        // page imported from another document — and lives in its own vector,
        // so marking `page_order` would remove nothing and report success.
        //
        // Found by the full suite: `test_editable_duplicate_then_remove`
        // duplicates page 0 and removes the copy, and once `duplicate_page`
        // started producing a real second object that removal silently did
        // nothing. Merged pages are a second representation of "a page", and
        // every operation that takes a page index has to handle both —
        // `extract_pages_to_bytes` already says as much in its own comment.
        let visible = self.page_order.iter().filter(|&&i| i >= 0).count();
        if index >= visible {
            self.merged_pages.remove(index - visible);
            self.mark_modified();
            return Ok(());
        }

        // Mark page as removed in page_order
        let mut visible_index = 0;
        for order in &mut self.page_order {
            if *order >= 0 {
                if visible_index == index {
                    *order = -1; // Mark as removed
                    break;
                }
                visible_index += 1;
            }
        }

        self.mark_modified();
        Ok(())
    }

    /// Move a page from one index to another.
    pub fn move_page(&mut self, from: usize, to: usize) -> Result<()> {
        let count = self.current_page_count();
        if from >= count || to >= count {
            return Err(Error::InvalidPdf(format!(
                "Page index out of range (document has {} pages)",
                count
            )));
        }

        // Get current visible pages
        let visible: Vec<i32> = self
            .page_order
            .iter()
            .filter(|&&i| i >= 0)
            .copied()
            .collect();

        // `count` above includes merged pages — duplicates and pages
        // imported from another document — and `visible` does not, so a merged
        // index would reach `Vec::remove` past the end and **panic** in a
        // public API.
        //
        // Refusing is the honest answer while the two live in separate
        // vectors: merged pages are always appended, so moving one into the
        // middle of `page_order` is not expressible without the unified
        // representation `extract_pages_to_bytes` works around today. Saving
        // and reopening collapses them into ordinary pages, after which this
        // works.
        if from >= visible.len() || to > visible.len() {
            return Err(Error::InvalidPdf(format!(
                "Cannot move page {from} to {to}: pages at or past index {} are \
                 merged or duplicated and are held separately from the page \
                 order. Save and reopen the document first.",
                visible.len()
            )));
        }

        // Reorder
        let mut new_visible = visible.clone();
        let moved = new_visible.remove(from);
        new_visible.insert(to, moved);

        // Rebuild page_order
        self.page_order = new_visible;
        self.mark_modified();
        Ok(())
    }

    /// Duplicate a page.
    pub fn duplicate_page(&mut self, index: usize) -> Result<usize> {
        if index >= self.current_page_count() {
            return Err(Error::InvalidPdf(format!(
                "Page index {} out of range (document has {} pages)",
                index,
                self.current_page_count()
            )));
        }

        // Get the original page index from page_order
        let visible: Vec<i32> = self
            .page_order
            .iter()
            .filter(|&&i| i >= 0)
            .copied()
            .collect();

        // Duplicating a page that is itself a duplicate, or one merged in from
        // another document: it has no source index, and `visible[index]` would
        // panic. Its dictionary is already here, so clone that.
        if index >= visible.len() {
            let source = self.merged_pages[index - visible.len()].clone();
            let page_id = Some(self.allocate_object_id());
            self.merged_pages.push(MergedPageData {
                page_object: source.page_object,
                // The dependents were written when the page it copies was
                // added; naming them twice would emit them twice.
                objects: Vec::new(),
                page_id,
                form_fields: Vec::new(),
                layers: Vec::new(),
            });
            self.mark_modified();
            return Ok(self.current_page_count() - 1);
        }

        let original_index = visible[index];

        // Give the copy its own page **object**.
        //
        // This used to push `original_index` onto `page_order` a second time,
        // which is a second *reference* to one object, not a duplicate. The
        // saved file then carried the same object twice in `/Kids`, so every
        // page-level property was shared: rotating the copy rotated the
        // original, and a reader counting `/Count` disagreed with a reader
        // walking distinct objects (is what makes such a file readable —
        // this is what stops the crate writing one).
        //
        // The copy shares the original's content streams and resources, by
        // reference. That is what a duplicate is: §7.3.10 makes an indirect
        // reference a reference, and two page objects naming one content stream
        // is how every producer writes a repeated page. What must be distinct
        // is the page dictionary, because that is where `/Rotate`,
        // `/MediaBox`, `/CropBox` and `/Annots` live.
        //
        // `/Parent` is stripped for the same reason `import_page_from_document`
        // strips it: the writer sets it to the rebuilt Pages root, and carrying
        // the old one in would name an object from the tree being replaced.
        let page_ref = self.source.get_page_ref(original_index as usize)?;
        let loaded = self.source.load_object(page_ref)?;
        // Refuse rather than copy a shape nothing downstream can use: every
        // consumer of a merged page's `page_object` — `/Parent` fixup, page
        // property edits, the writer — reads it as a dictionary.
        let Object::Dictionary(mut dict) = loaded else {
            return Err(Error::InvalidPdf(format!(
                "Page {original_index} is not a dictionary, so it cannot be duplicated"
            )));
        };
        dict.remove("Parent");
        // The copy is not in the structure tree's parent tree: its
        // `/StructParents` key is the original's, and two pages naming one key
        // is a structure the file cannot describe (§14.7.2, the ParentTree
        // entry: each integer key corresponds to a single page). The copy is
        // an untagged page, as a page merged in from another document is.
        dict.remove("StructParents");
        let page_object = Object::Dictionary(dict);

        // No dependent objects: every reference in the cloned dictionary names
        // an object this document already contains and the writer already
        // emits. `MergedPageData::objects` is for pages imported from *another*
        // document, whose dependents have to be carried across.
        let page_id = Some(self.allocate_object_id());
        self.merged_pages.push(MergedPageData {
            page_object,
            objects: Vec::new(),
            page_id,
            form_fields: Vec::new(),
            layers: Vec::new(),
        });
        self.mark_modified();

        Ok(self.current_page_count() - 1)
    }

    /// Save the document to a file.
    pub fn save(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.save_with_options(path, SaveOptions::full_rewrite())
    }

    #[cfg(not(target_arch = "wasm32"))]
    /// Save with specific options.
    pub fn save_with_options(
        &mut self,
        path: impl AsRef<Path>,
        options: SaveOptions,
    ) -> Result<()> {
        refuse_unwritable_layout(&options)?;
        self.check_certification()?;
        if options.incremental || self.save_keeps_signatures(&options)? {
            self.write_incremental(path, options.object_streams)
        } else {
            self.write_full(path, &options)
        }
    }

    #[cfg(target_arch = "wasm32")]
    /// Save with specific options.
    pub fn save_with_options(
        &mut self,
        _path: impl AsRef<Path>,
        _options: SaveOptions,
    ) -> Result<()> {
        Err(Error::InvalidPdf(
            "Filesystem save is not available in WASM. Use save_to_bytes() instead.".to_string(),
        ))
    }
}

/// The editing operations, implemented by [`DocumentEditor`]'s own methods.
#[allow(deprecated)]
impl EditableDocument for DocumentEditor {
    fn get_info(&mut self) -> Result<DocumentInfo> {
        DocumentEditor::get_info(self)
    }

    fn set_info(&mut self, info: DocumentInfo) -> Result<()> {
        DocumentEditor::set_info(self, info)
    }

    fn page_count(&mut self) -> Result<usize> {
        DocumentEditor::page_count(self)
    }

    fn get_page_info(&mut self, index: usize) -> Result<PageInfo> {
        DocumentEditor::get_page_info(self, index)
    }

    fn remove_page(&mut self, index: usize) -> Result<()> {
        DocumentEditor::remove_page(self, index)
    }

    fn move_page(&mut self, from: usize, to: usize) -> Result<()> {
        DocumentEditor::move_page(self, from, to)
    }

    fn duplicate_page(&mut self, index: usize) -> Result<usize> {
        DocumentEditor::duplicate_page(self, index)
    }

    fn save(&mut self, path: impl AsRef<Path>) -> Result<()> {
        DocumentEditor::save(self, path)
    }

    fn save_with_options(&mut self, path: impl AsRef<Path>, options: SaveOptions) -> Result<()> {
        DocumentEditor::save_with_options(self, path, options)
    }
}

impl DocumentEditor {
    /// Parse a MediaBox array into (width, height).
    fn parse_media_box(&self, media_box: &Object) -> Result<(f32, f32)> {
        if let Some(arr) = media_box.as_array() {
            if arr.len() >= 4 {
                let llx = arr[0]
                    .as_real()
                    .or_else(|| arr[0].as_integer().map(|i| i as f64))
                    .unwrap_or(0.0);
                let lly = arr[1]
                    .as_real()
                    .or_else(|| arr[1].as_integer().map(|i| i as f64))
                    .unwrap_or(0.0);
                let urx = arr[2]
                    .as_real()
                    .or_else(|| arr[2].as_integer().map(|i| i as f64))
                    .unwrap_or(612.0);
                let ury = arr[3]
                    .as_real()
                    .or_else(|| arr[3].as_integer().map(|i| i as f64))
                    .unwrap_or(792.0);

                return Ok(((urx - llx) as f32, (ury - lly) as f32));
            }
        }

        // Default to Letter size
        Ok((612.0, 792.0))
    }

    /// Generate a content stream from a StructureElement with marked content wrapping.
    ///
    /// This is used when writing modified structure elements back to a PDF.
    /// Wraps each element in BDC/EMC (Begin/End Marked Content) operators for tagged PDF support.
    ///
    /// Returns the content stream bytes and any pending images that need XObject registration.
    ///
    /// # PDF Spec Compliance
    ///
    /// - ISO 32000-1:2008, Section 14.7.4 - Marked Content Sequences
    fn generate_content_stream(
        &self,
        elem: &StructureElement,
    ) -> Result<(Vec<u8>, Vec<crate::writer::PendingImage>)> {
        let mut builder = ContentStreamBuilder::new();
        builder.add_structure_element(elem);
        let bytes = builder.build()?;
        let pending_images = builder.take_pending_images();
        Ok((bytes, pending_images))
    }

    /// Build an XObject stream from ImageContent.
    ///
    /// Creates a PDF Image XObject suitable for embedding in a PDF.
    /// Per PDF spec Section 8.9, images are represented as XObject streams.
    fn build_image_xobject(image: &crate::elements::ImageContent) -> Result<Object> {
        use crate::elements::ImageFormat as ElemImageFormat;

        let mut dict = HashMap::new();

        dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
        dict.insert("Subtype".to_string(), Object::Name("Image".to_string()));
        dict.insert("Width".to_string(), Object::Integer(image.width as i64));
        dict.insert("Height".to_string(), Object::Integer(image.height as i64));
        dict.insert(
            "BitsPerComponent".to_string(),
            Object::Integer(image.bits_per_component as i64),
        );

        dict.insert("ColorSpace".to_string(), image.colour_space_object()?);

        // Set filter based on image format
        match image.format {
            ElemImageFormat::Jpeg => {
                dict.insert("Filter".to_string(), Object::Name("DCTDecode".to_string()));
            },
            ElemImageFormat::Png => {
                dict.insert("Filter".to_string(), Object::Name("FlateDecode".to_string()));
            },
            ElemImageFormat::Raw => {
                // The samples are not compressed: naming a filter on them would
                // make every reader fail to inflate them. The save compresses
                // a stream that has none.
            },
            ElemImageFormat::Jpeg2000 => {
                dict.insert("Filter".to_string(), Object::Name("JPXDecode".to_string()));
            },
            ElemImageFormat::Jbig2 => {
                dict.insert("Filter".to_string(), Object::Name("JBIG2Decode".to_string()));
            },
            ElemImageFormat::Unknown => {
                // No filter for unknown format (raw data)
            },
        }

        dict.insert("Length".to_string(), Object::Integer(image.data.len() as i64));

        Ok(Object::Stream {
            dict,
            data: image.data.clone().into(),
        })
    }
}

/// The text strings a closure changed in a page structure, as
/// `(old, new)` pairs in document order, without duplicates.
///
/// A change to anything but a text string is an error: the structure is a
/// view of the page, and only the text has a place in the content stream to
/// be written back to.
fn text_edits_between(
    original: &StructureElement,
    modified: &StructureElement,
) -> Result<Vec<(String, String, usize)>> {
    fn texts(e: &StructureElement, out: &mut Vec<String>) {
        for child in &e.children {
            match child {
                ContentElement::Text(t) => out.push(t.text.clone()),
                ContentElement::Structure(s) => texts(s, out),
                _ => {},
            }
        }
    }
    fn blanked(e: &StructureElement) -> StructureElement {
        let mut e = e.clone();
        fn blank(e: &mut StructureElement) {
            for child in &mut e.children {
                match child {
                    ContentElement::Text(t) => t.text.clear(),
                    ContentElement::Structure(s) => blank(s),
                    _ => {},
                }
            }
        }
        blank(&mut e);
        e
    }
    if format!("{:?}", blanked(original)) != format!("{:?}", blanked(modified)) {
        return Err(Error::Unsupported(
            "modify_structure applies only changes to text strings, in place; the closure \
             changed something else of the page structure (an element, a font, a style, alternate \
             text or a language). Use set_page_content to replace the page's content with a \
             new structure"
                .to_string(),
        ));
    }
    let (mut old, mut new) = (Vec::new(), Vec::new());
    texts(original, &mut old);
    texts(modified, &mut new);
    // An edit replaces its text wherever the page shows it, so the text must
    // belong to the changed elements alone: no unchanged element holds it
    // (changing "1" must not touch "2019"), no changed element turns it into
    // something else, and no edit's result is another edit's search text.
    let mut edits: Vec<(String, String, usize)> = Vec::new();
    for (o, n) in old.iter().zip(&new) {
        if o == n || edits.iter().any(|(eo, en, _)| eo == o && en == n) {
            continue;
        }
        if old
            .iter()
            .zip(&new)
            .any(|(o2, n2)| o2 == o && n2 != n && o2 != n2)
        {
            return Err(Error::InvalidOperation(format!(
                "the closure turned {o:?} into different texts in different elements, and a \
                 text edit replaces it the same way everywhere"
            )));
        }
        let total: usize = old.iter().map(|t| t.matches(o.as_str()).count()).sum();
        let edited: usize = old
            .iter()
            .zip(&new)
            .filter(|(o2, n2)| *o2 == o && *n2 == n)
            .map(|(t, _)| t.matches(o.as_str()).count())
            .sum();
        if total != edited {
            return Err(Error::InvalidOperation(format!(
                "{o:?} is also shown by {} place(s) in elements the closure did not change; \
                 a text edit replaces it everywhere, so it would change them too",
                total - edited
            )));
        }
        edits.push((o.clone(), n.clone(), edited));
    }
    for (a, (_, new_a, _)) in edits.iter().enumerate() {
        for (b, (old_b, _, _)) in edits.iter().enumerate() {
            if a != b && new_a.contains(old_b.as_str()) {
                return Err(Error::InvalidOperation(format!(
                    "the new text {new_a:?} contains {old_b:?}, which another edit replaces; \
                     the edits would chain"
                )));
            }
        }
    }
    Ok(edits)
}

/// A resource dictionary's values in the order the save writes them:
/// indirect references by ascending object id, then everything else by key.
///
/// The dictionaries are `HashMap`s, and ISO 32000-1:2008 §7.3.7 gives their
/// entries no order, so writing the objects they reference in iteration order
/// made two saves of one document lay the same objects out differently.
fn values_in_id_order(dict: &HashMap<String, Object>) -> Vec<&Object> {
    let mut entries: Vec<(&String, &Object)> = dict.iter().collect();
    entries.sort_by(|(ka, a), (kb, b)| match (a.as_reference(), b.as_reference()) {
        (Some(ra), Some(rb)) => (ra.id, ra.gen).cmp(&(rb.id, rb.gen)).then(ka.cmp(kb)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => ka.cmp(kb),
    });
    entries.into_iter().map(|(_, v)| v).collect()
}

/// Where an XObject paints, read from its stream dictionary (§8.9.5, §8.10.2).
fn xobject_placement(obj: Option<&Object>) -> crate::redaction::XObjectPlacement {
    use crate::redaction::XObjectPlacement;
    let Some(Object::Stream { dict, .. }) = obj else {
        return XObjectPlacement::Unknown;
    };
    let nums = |key: &str, n: usize| -> Option<Vec<f32>> {
        let arr = dict.get(key)?.as_array()?;
        let v: Vec<f32> = arr
            .iter()
            .filter_map(|o| o.as_real().or_else(|| o.as_integer().map(|i| i as f64)))
            .map(|x| x as f32)
            .collect();
        (v.len() == n).then_some(v)
    };
    match dict.get("Subtype").and_then(|s| s.as_name()) {
        Some("Image") => XObjectPlacement::Image,
        Some("Form") => {
            // A form without a usable /BBox has no bound on where it paints.
            let Some(b) = nums("BBox", 4) else {
                return XObjectPlacement::Unknown;
            };
            let m = nums("Matrix", 6).unwrap_or_else(|| vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
            XObjectPlacement::Form {
                bbox: [
                    b[0].min(b[2]),
                    b[1].min(b[3]),
                    b[0].max(b[2]),
                    b[1].max(b[3]),
                ],
                matrix: [m[0], m[1], m[2], m[3], m[4], m[5]],
            }
        },
        _ => XObjectPlacement::Unknown,
    }
}

/// The sorted indices into a choice field's `/Opt` (§12.7.4.4, Table 231)
/// of the options `value` selects: a text string, or an array of them for a
/// multiple selection. An option given as an `[export display]` pair is
/// selected by its export value; one given as a text string, by that string.
fn choice_option_indices(opt: &[Object], value: &Object) -> Vec<i64> {
    let selected: Vec<&[u8]> = match value {
        Object::String(s) => vec![s.as_slice()],
        Object::Array(a) => a.iter().filter_map(Object::as_string).collect(),
        _ => Vec::new(),
    };
    let mut indices: Vec<i64> = opt
        .iter()
        .enumerate()
        .filter(|(_, o)| {
            let export = match o {
                Object::Array(pair) => pair.first().and_then(Object::as_string),
                other => other.as_string(),
            };
            export.is_some_and(|e| selected.contains(&e))
        })
        .filter_map(|(i, _)| i64::try_from(i).ok())
        .collect();
    indices.sort_unstable();
    indices.dedup();
    indices
}

/// An annotation's `/Rect` (§12.5.2), normalised.
fn annotation_rect(d: &HashMap<String, Object>) -> Option<crate::geometry::Rect> {
    let a = d.get("Rect")?.as_array()?;
    let n: Vec<f32> = a
        .iter()
        .filter_map(|v| {
            v.as_real()
                .map(|x| x as f32)
                .or_else(|| v.as_integer().map(|x| x as f32))
        })
        .collect();
    (n.len() == 4).then(|| crate::geometry::Rect::from_points(n[0], n[1], n[2], n[3]))
}

// Host-only: these tests read files by path and call the C ABI, which the
// wasm32 build does not have. The wasm32 tier runs the rest of the crate's
// tests, the wasm module's and tests/wasm_bindgen_tests.rs.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    /// An editor opened from a reader's bytes reads the same allocation:
    /// opening it copies nothing.
    #[test]
    fn test_an_editor_from_a_readers_bytes_shares_them() {
        let bytes = crate::api::Pdf::from_text("shared").unwrap().into_bytes();
        let reader = PdfDocument::from_bytes(bytes).unwrap();
        let shared = reader.source_bytes().unwrap();
        let editor = DocumentEditor::from_bytes(shared.clone()).unwrap();
        assert!(std::sync::Arc::ptr_eq(&editor.source.source_bytes().unwrap(), &shared));
        // A `Vec` still opens an editor, holding those bytes.
        let copy = shared.to_vec();
        let editor = DocumentEditor::from_bytes(copy.clone()).unwrap();
        assert_eq!(*editor.source.source_bytes().unwrap(), copy);
    }

    /// A catalog whose `/Pages` names an object that is not a dictionary
    /// has no tree to write: the save says so instead of writing that
    /// object as the root of a file with no pages.
    #[test]
    fn test_a_save_refuses_a_page_tree_root_that_is_not_a_dictionary() {
        let err = save_of_three_objects("42").expect_err("a root that is not a dictionary");
        let message = err.to_string();
        assert!(message.contains("page tree root 2 0 R is Integer"), "{message}");
    }

    /// A root without `/Kids` counts a slot it holds no page for, and the
    /// reader opens the file's one page there by scanning; dropping the slot
    /// would lose that page, so the save refuses.
    #[test]
    fn test_a_save_refuses_a_page_tree_root_with_no_kids() {
        let err =
            save_of_three_objects("<< /Type /Pages /Count 1 >>").expect_err("a root with no kids");
        let message = err.to_string();
        assert!(message.contains("page 0 opens as object 3 0 R, found by scanning"), "{message}");
    }

    /// A kid that is the catalog is no page: the reader numbers no page
    /// for it and opens the file's page by scanning, which the tree does not
    /// name, so the save refuses rather than write the catalog as the page.
    #[test]
    fn test_a_save_refuses_a_page_tree_kid_that_is_not_a_page() {
        let err = save_of_three_objects("<< /Type /Pages /Kids [1 0 R] /Count 1 >>")
            .expect_err("a kid that is the catalog");
        let message = err.to_string();
        assert!(message.contains("page 0 opens as object 3 0 R, found by scanning"), "{message}");
    }

    /// A kid naming a missing object holds its slot, as it does for the
    /// reader, and the save writes it as it was rather than refuse.
    #[test]
    fn test_a_save_passes_a_kid_naming_a_missing_object_through() {
        let saved = save_of_three_objects("<< /Type /Pages /Kids [3 0 R 7 0 R] /Count 2 >>")
            .expect("a dangling kid does not stop the save");
        let reread = PdfDocument::from_bytes(saved).unwrap();
        assert!(reread.get_page(0).is_ok());
    }

    /// An empty root without `/Kids` is walked as a leaf, but no page index
    /// resolves to it, so there is nothing to refuse. (With a page object
    /// elsewhere in the file the reader opens it, and the save refuses, as
    /// `test_a_save_refuses_a_page_tree_root_with_no_kids` shows.)
    #[test]
    fn test_a_save_writes_an_empty_page_tree_root_without_kids() {
        let saved =
            save_of_objects("<< /Type /Pages /Count 0 >>", "null").expect("an empty root saves");
        let reread = PdfDocument::from_bytes(saved).unwrap();
        assert_eq!(reread.page_count().unwrap(), 0);
    }

    /// The save of a catalog, a page tree root written as `root`, and a page.
    fn save_of_three_objects(root: &str) -> Result<Vec<u8>> {
        save_of_objects(root, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>")
    }

    /// The save of a catalog, a page tree root written as `root`, and `third`.
    fn save_of_objects(root: &str, third: &str) -> Result<Vec<u8>> {
        save_of(&["<< /Type /Catalog /Pages 2 0 R >>", root, third])
    }

    /// The save of `objects`, numbered from 1, with object 1 as the catalog.
    fn save_of(objects: &[&str]) -> Result<Vec<u8>> {
        let mut bytes = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(bytes.len());
            bytes.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref = bytes.len();
        let size = objects.len() + 1;
        bytes.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
        for offset in offsets {
            bytes.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        bytes.extend_from_slice(
            format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                .as_bytes(),
        );

        DocumentEditor::from_bytes(bytes).unwrap().save_to_bytes()
    }

    /// When the reader cannot walk the tree it serves the page it finds by
    /// scanning, here object 4; the tree's kid, object 3, has other
    /// contents, and the save does not write it in the page's place.
    #[test]
    fn test_a_save_refuses_a_kid_that_is_not_the_page_the_reader_reads() {
        let err = save_of(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pagesx /Kids [3 0 R] /Count 1 >>",
            "<< /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R >>",
            "<< /Length 0 >>\nstream\n\nendstream",
            "<< /Length 0 >>\nstream\n\nendstream",
        ])
        .expect_err("the kid is not the page the reader reads");
        let message = err.to_string();
        assert!(message.contains("page 0 opens as object 4 0 R, found by scanning"), "{message}");
    }

    /// A null kid keeps its slot only while the reader opens nothing there;
    /// here the reader opens object 4 by scanning, so the save refuses.
    #[test]
    fn test_a_save_refuses_a_null_kid_where_the_reader_opens_a_page() {
        let err = save_of(&[
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pagesx /Kids [3 0 R] /Count 1 >>",
            "null",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>",
        ])
        .expect_err("the null kid would lose the page the reader opens");
        let message = err.to_string();
        assert!(message.contains("page 0 opens as object 4 0 R, found by scanning"), "{message}");
    }

    #[test]
    fn test_document_info_builder() {
        let info = DocumentInfo::new()
            .title("Test Document")
            .author("Test Author")
            .subject("Test Subject")
            .keywords("test, rust, pdf");

        assert_eq!(info.title, Some("Test Document".to_string()));
        assert_eq!(info.author, Some("Test Author".to_string()));
        assert_eq!(info.subject, Some("Test Subject".to_string()));
        assert_eq!(info.keywords, Some("test, rust, pdf".to_string()));
    }

    #[test]
    fn test_document_info_to_object() {
        let info = DocumentInfo::new().title("My PDF").author("John Doe");

        let obj = info.to_object();
        let dict = obj.as_dict().unwrap();

        assert!(dict.contains_key("Title"));
        assert!(dict.contains_key("Author"));
        assert!(!dict.contains_key("Subject"));
    }

    #[test]
    fn test_document_info_from_object() {
        let mut dict = HashMap::new();
        dict.insert("Title".to_string(), Object::String(b"Test Title".to_vec()));
        dict.insert("Author".to_string(), Object::String(b"Test Author".to_vec()));

        let obj = Object::Dictionary(dict);
        let info = DocumentInfo::from_object(&obj);

        assert_eq!(info.title, Some("Test Title".to_string()));
        assert_eq!(info.author, Some("Test Author".to_string()));
        assert_eq!(info.subject, None);
    }

    #[test]
    fn test_save_options() {
        let full = SaveOptions::full_rewrite();
        assert!(!full.incremental);
        assert!(full.compress);
        assert!(full.garbage_collect);

        let inc = SaveOptions::incremental();
        assert!(inc.incremental);
        assert!(!inc.compress);
        assert!(!inc.garbage_collect);
    }

    // =========================================================================
    // DocumentInfo: additional coverage
    // =========================================================================

    #[test]
    fn test_document_info_default_is_all_none() {
        let info = DocumentInfo::default();
        assert_eq!(info.title, None);
        assert_eq!(info.author, None);
        assert_eq!(info.subject, None);
        assert_eq!(info.keywords, None);
        assert_eq!(info.creator, None);
        assert_eq!(info.producer, None);
        assert_eq!(info.creation_date, None);
        assert_eq!(info.mod_date, None);
    }

    #[test]
    fn test_document_info_creator_producer() {
        let info = DocumentInfo::new()
            .creator("pdf_oxide")
            .producer("Rust PDF Library");
        assert_eq!(info.creator, Some("pdf_oxide".to_string()));
        assert_eq!(info.producer, Some("Rust PDF Library".to_string()));
    }

    #[test]
    fn test_document_info_to_object_all_fields() {
        let info = DocumentInfo {
            title: Some("Title".into()),
            author: Some("Author".into()),
            subject: Some("Subject".into()),
            keywords: Some("Keywords".into()),
            creator: Some("Creator".into()),
            producer: Some("Producer".into()),
            creation_date: Some("D:20260101000000".into()),
            mod_date: Some("D:20260226000000".into()),
            ..Default::default()
        };

        let obj = info.to_object();
        let dict = obj.as_dict().unwrap();

        assert_eq!(dict.len(), 8);
        assert!(dict.contains_key("Title"));
        assert!(dict.contains_key("Author"));
        assert!(dict.contains_key("Subject"));
        assert!(dict.contains_key("Keywords"));
        assert!(dict.contains_key("Creator"));
        assert!(dict.contains_key("Producer"));
        assert!(dict.contains_key("CreationDate"));
        assert!(dict.contains_key("ModDate"));
    }

    #[test]
    fn test_document_info_to_object_empty() {
        let info = DocumentInfo::default();
        let obj = info.to_object();
        let dict = obj.as_dict().unwrap();
        assert!(dict.is_empty());
    }

    #[test]
    fn test_document_info_roundtrip() {
        let original = DocumentInfo {
            title: Some("My Title".into()),
            author: Some("My Author".into()),
            subject: Some("My Subject".into()),
            keywords: Some("a, b, c".into()),
            creator: Some("TestCreator".into()),
            producer: Some("TestProducer".into()),
            creation_date: Some("D:20260101".into()),
            mod_date: Some("D:20260226".into()),
            ..Default::default()
        };

        let obj = original.to_object();
        let reconstructed = DocumentInfo::from_object(&obj);

        assert_eq!(original.title, reconstructed.title);
        assert_eq!(original.author, reconstructed.author);
        assert_eq!(original.subject, reconstructed.subject);
        assert_eq!(original.keywords, reconstructed.keywords);
        assert_eq!(original.creator, reconstructed.creator);
        assert_eq!(original.producer, reconstructed.producer);
        assert_eq!(original.creation_date, reconstructed.creation_date);
        assert_eq!(original.mod_date, reconstructed.mod_date);
    }

    #[test]
    fn test_document_info_from_non_dict() {
        // from_object on a non-dict should return all None
        let obj = Object::Integer(42);
        let info = DocumentInfo::from_object(&obj);
        assert_eq!(info.title, None);
        assert_eq!(info.author, None);
    }

    #[test]
    fn test_document_info_from_dict_with_wrong_types() {
        // Values that are not Object::String should be ignored
        let mut dict = HashMap::new();
        dict.insert("Title".to_string(), Object::Integer(123));
        dict.insert("Author".to_string(), Object::Boolean(true));

        let obj = Object::Dictionary(dict);
        let info = DocumentInfo::from_object(&obj);
        assert_eq!(info.title, None);
        assert_eq!(info.author, None);
    }

    // =========================================================================
    // SaveOptions: additional coverage
    // =========================================================================

    #[test]
    fn test_save_options_default() {
        let opts = SaveOptions::default();
        assert!(!opts.incremental);
        assert!(!opts.compress);
        assert!(!opts.linearize);
        assert!(!opts.garbage_collect);
        assert!(opts.encryption.is_none());
    }

    /// A linearized save (Annex F) writes the linearization dictionary
    /// first. The flag was once silently a no-op, so a caller asking for
    /// fast-web-view output got an ordinary file and no word.
    #[test]
    fn test_a_linearized_save_writes_a_linearization_dictionary_first() {
        let pdf = crate::api::Pdf::from_text("linearize me")
            .unwrap()
            .into_bytes();
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        let options = SaveOptions {
            linearize: true,
            ..Default::default()
        };
        let bytes = editor.save_to_bytes_with_options(options).expect("save");
        let first = bytes
            .windows(6)
            .position(|w| w == b" 0 obj")
            .expect("an object");
        let head = String::from_utf8_lossy(&bytes[first..first + 40]).into_owned();
        assert!(head.contains("<</Linearized 1/L "), "{head}");
    }

    /// A linearized file is a full rewrite and holds no object streams;
    /// asking for either combination is refused, not quietly answered with
    /// one of the two.
    #[test]
    fn test_a_layout_that_cannot_be_written_is_refused() {
        let both = SaveOptions {
            linearize: true,
            object_streams: true,
            ..Default::default()
        };
        assert!(matches!(refuse_unwritable_layout(&both), Err(Error::Unsupported(_))));
        let incremental = SaveOptions {
            linearize: true,
            ..SaveOptions::incremental()
        };
        assert!(matches!(
            refuse_unwritable_layout(&incremental),
            Err(Error::InvalidOperation(_))
        ));
        assert!(refuse_unwritable_layout(&SaveOptions::full_rewrite()).is_ok());
    }

    #[test]
    fn test_save_options_with_encryption() {
        let config = EncryptionConfig::new("user", "owner");
        let opts = SaveOptions::with_encryption(config);
        assert!(!opts.incremental);
        assert!(opts.compress);
        assert!(opts.garbage_collect);
        assert!(opts.encryption.is_some());
    }

    // =========================================================================
    // EncryptionAlgorithm
    // =========================================================================

    #[test]
    fn test_encryption_algorithm_default() {
        let algo = EncryptionAlgorithm::default();
        assert_eq!(algo, EncryptionAlgorithm::Aes256);
    }

    #[test]
    fn test_encryption_algorithm_variants() {
        let _ = EncryptionAlgorithm::Rc4_40;
        let _ = EncryptionAlgorithm::Rc4_128;
        let _ = EncryptionAlgorithm::Aes128;
        let _ = EncryptionAlgorithm::Aes256;
    }

    // =========================================================================
    // Permissions
    // =========================================================================

    #[test]
    fn test_permissions_all() {
        let perms = Permissions::all();
        assert!(perms.print);
        assert!(perms.print_high_quality);
        assert!(perms.modify);
        assert!(perms.copy);
        assert!(perms.annotate);
        assert!(perms.fill_forms);
        assert!(perms.accessibility);
        assert!(perms.assemble);
    }

    #[test]
    fn test_permissions_read_only() {
        let perms = Permissions::read_only();
        assert!(!perms.print);
        assert!(!perms.print_high_quality);
        assert!(!perms.modify);
        assert!(!perms.copy);
        assert!(!perms.annotate);
        assert!(!perms.fill_forms);
        assert!(perms.accessibility); // Always true for compliance
        assert!(!perms.assemble);
    }

    #[test]
    fn test_permissions_to_bits_all() {
        let perms = Permissions::all();
        let bits = perms.to_bits();

        // All permission bits should be set
        assert!(bits & (1 << 2) != 0); // print
        assert!(bits & (1 << 3) != 0); // modify
        assert!(bits & (1 << 4) != 0); // copy
        assert!(bits & (1 << 5) != 0); // annotate
        assert!(bits & (1 << 8) != 0); // fill_forms
        assert!(bits & (1 << 9) != 0); // accessibility
        assert!(bits & (1 << 10) != 0); // assemble
        assert!(bits & (1 << 11) != 0); // print_high_quality
    }

    #[test]
    fn test_permissions_to_bits_read_only() {
        let perms = Permissions::read_only();
        let bits = perms.to_bits();

        // Only accessibility should be set (plus reserved bits)
        assert!(bits & (1 << 2) == 0); // print not set
        assert!(bits & (1 << 3) == 0); // modify not set
        assert!(bits & (1 << 4) == 0); // copy not set
        assert!(bits & (1 << 5) == 0); // annotate not set
        assert!(bits & (1 << 8) == 0); // fill_forms not set
        assert!(bits & (1 << 9) != 0); // accessibility is set
        assert!(bits & (1 << 10) == 0); // assemble not set
        assert!(bits & (1 << 11) == 0); // print_high_quality not set
    }

    #[test]
    fn test_permissions_to_bits_reserved_bits() {
        // Reserved bits 7-8 (0-indexed: 6-7) and 13-32 (0-indexed: 12-31) must be 1
        let perms = Permissions::default();
        let bits = perms.to_bits();

        // Bits 6 and 7 must be set
        assert!(bits & (1 << 6) != 0);
        assert!(bits & (1 << 7) != 0);

        // Bits 12-31 must be set
        for bit in 12..32 {
            assert!(bits & (1 << bit) != 0, "bit {} should be set", bit);
        }
    }

    #[test]
    fn test_permissions_to_bits_individual_flags() {
        // Test each flag individually
        let mut perms = Permissions::default();
        let base_bits = perms.to_bits();

        perms.print = true;
        assert_eq!(perms.to_bits(), base_bits | (1 << 2));

        perms = Permissions::default();
        perms.modify = true;
        assert_eq!(perms.to_bits(), base_bits | (1 << 3));

        perms = Permissions::default();
        perms.copy = true;
        assert_eq!(perms.to_bits(), base_bits | (1 << 4));

        perms = Permissions::default();
        perms.annotate = true;
        assert_eq!(perms.to_bits(), base_bits | (1 << 5));

        perms = Permissions::default();
        perms.fill_forms = true;
        assert_eq!(perms.to_bits(), base_bits | (1 << 8));

        perms = Permissions::default();
        perms.assemble = true;
        assert_eq!(perms.to_bits(), base_bits | (1 << 10));

        perms = Permissions::default();
        perms.print_high_quality = true;
        assert_eq!(perms.to_bits(), base_bits | (1 << 11));
    }

    // =========================================================================
    // EncryptionConfig
    // =========================================================================

    #[test]
    fn test_encryption_config_new() {
        let config = EncryptionConfig::new("user_pw", "owner_pw");
        assert_eq!(config.user_password, "user_pw");
        assert_eq!(config.owner_password, "owner_pw");
        assert_eq!(config.algorithm, EncryptionAlgorithm::Aes256);
        // Permissions should be all by default
        assert!(config.permissions.print);
        assert!(config.permissions.copy);
    }

    #[test]
    fn test_encryption_config_default() {
        let config = EncryptionConfig::default();
        assert!(config.user_password.is_empty());
        assert!(config.owner_password.is_empty());
        assert_eq!(config.algorithm, EncryptionAlgorithm::Aes256);
    }

    #[test]
    fn test_encryption_config_with_algorithm() {
        let config = EncryptionConfig::new("u", "o").with_algorithm(EncryptionAlgorithm::Aes128);
        assert_eq!(config.algorithm, EncryptionAlgorithm::Aes128);
    }

    #[test]
    fn test_encryption_config_with_permissions() {
        let config = EncryptionConfig::new("u", "o").with_permissions(Permissions::read_only());
        assert!(!config.permissions.print);
        assert!(config.permissions.accessibility);
    }

    // =========================================================================
    // ModifiedPageProps
    // =========================================================================

    #[test]
    fn test_modified_page_props_default() {
        let props = ModifiedPageProps::default();
        assert!(props.rotation.is_none());
        assert!(props.media_box.is_none());
        assert!(props.crop_box.is_none());
    }

    #[test]
    fn test_modified_page_props_with_values() {
        let props = ModifiedPageProps {
            rotation: Some(90),
            media_box: Some([0.0, 0.0, 612.0, 792.0]),
            crop_box: Some([10.0, 10.0, 602.0, 782.0]),
        };
        assert_eq!(props.rotation, Some(90));
        assert_eq!(props.media_box, Some([0.0, 0.0, 612.0, 792.0]));
        assert_eq!(props.crop_box, Some([10.0, 10.0, 602.0, 782.0]));
    }

    // =========================================================================
    // apply_page_props_to_object (private, tested from within module)
    // =========================================================================

    /// Helper to create a minimal DocumentEditor for internal method testing.
    /// Returns a DocumentEditor from a minimal valid PDF.
    fn create_test_editor() -> DocumentEditor {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        let pdf_bytes = minimal_pdf_bytes();
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp =
            std::env::temp_dir().join(format!("pdf_oxide_test_{}_{id}.pdf", std::process::id()));
        std::fs::write(&tmp, &pdf_bytes).unwrap();
        let editor = DocumentEditor::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        editor
    }

    /// Generates bytes for a minimal valid PDF with one page.
    /// A font that declares /Widths shows a code it gives a width: /MissingWidth
    /// (Table 122) is that width outside FirstChar..LastChar, and a standard font
    /// the reader supplies keeps its own metrics for codes /Widths leaves out.
    /// Without either, a code with no width has nothing to place it by.
    #[test]
    fn test_a_da_font_shows_the_codes_it_gives_a_width_or_missing_width() {
        let doc = crate::document::PdfDocument::from_bytes(minimal_pdf_bytes()).unwrap();
        let parse = |entries: Vec<(&str, Object)>| {
            let dict: HashMap<String, Object> = entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            crate::fonts::FontInfo::from_dict(&Object::Dictionary(dict), &doc).unwrap()
        };
        let base = |subtype: &str, name: &str, first: i64, widths: Vec<i64>| {
            vec![
                ("Type", Object::Name("Font".into())),
                ("Subtype", Object::Name(subtype.into())),
                ("BaseFont", Object::Name(name.into())),
                ("Encoding", Object::Name("WinAnsiEncoding".into())),
                ("FirstChar", Object::Integer(first)),
                ("LastChar", Object::Integer(first + widths.len() as i64 - 1)),
                ("Widths", Object::Array(widths.into_iter().map(Object::Integer).collect())),
            ]
        };
        // Helvetica with /Widths for 32..126 only: the reader's Helvetica has é.
        let helvetica = parse(base("Type1", "Helvetica", 32, vec![500; 95]));
        assert!(da_font_codes(Some(&helvetica), "caf\u{e9}").is_ok());
        // A TrueType font with a width for 'i' only and /MissingWidth 600: 'M'
        // has the missing width, and is shown.
        let mut with_missing = base("TrueType", "Sans", 105, vec![500]);
        with_missing.push((
            "FontDescriptor",
            Object::Dictionary(HashMap::from([
                ("Type".to_string(), Object::Name("FontDescriptor".into())),
                ("FontName".to_string(), Object::Name("Sans".into())),
                ("Flags".to_string(), Object::Integer(32)),
                ("MissingWidth".to_string(), Object::Integer(600)),
            ])),
        ));
        assert!(da_font_codes(Some(&parse(with_missing)), "iM").is_ok());
        // The same font without /MissingWidth: 'M' has no width and is refused.
        let without = parse(base("TrueType", "Sans", 105, vec![500]));
        let err = da_font_codes(Some(&without), "iM").err().expect("refused");
        assert!(err.contains("U+004D"), "{err}");
    }

    /// §9.7.4.3: a composite font with the Identity-V CMap is written top to
    /// bottom; a value laid out on a horizontal line is not written in it.
    #[test]
    fn test_a_vertical_composite_da_font_is_refused_for_a_value() {
        let doc = crate::document::PdfDocument::from_bytes(minimal_pdf_bytes()).unwrap();
        let font = |cmap: &str| {
            let descendant = Object::Dictionary(HashMap::from([
                ("Type".to_string(), Object::Name("Font".into())),
                ("Subtype".to_string(), Object::Name("CIDFontType2".into())),
                ("BaseFont".to_string(), Object::Name("Sans".into())),
                ("DW".to_string(), Object::Integer(1000)),
            ]));
            let dict = Object::Dictionary(HashMap::from([
                ("Type".to_string(), Object::Name("Font".into())),
                ("Subtype".to_string(), Object::Name("Type0".into())),
                ("BaseFont".to_string(), Object::Name("Sans".into())),
                ("Encoding".to_string(), Object::Name(cmap.into())),
                ("DescendantFonts".to_string(), Object::Array(vec![descendant])),
            ]));
            crate::fonts::FontInfo::from_dict(&dict, &doc).unwrap()
        };
        let vertical = font("Identity-V");
        assert_eq!(vertical.wmode, 1);
        let err = da_font_codes(Some(&vertical), "A").err().expect("refused");
        assert!(err.contains("vertical"), "{err}");
        // Guard: the horizontal font is not refused for being vertical (it is
        // refused here for having no ToUnicode CMap to read codes from).
        let err = da_font_codes(Some(&font("Identity-H")), "A")
            .err()
            .expect("refused");
        assert!(!err.contains("vertical"), "{err}");
    }

    /// A reference to a number the file does not define reads as null
    /// (§7.3.10); having read one before the editor opens does not move the
    /// numbers the editor gives new objects.
    #[test]
    fn test_a_dangling_reference_read_before_does_not_move_new_object_numbers() {
        let fresh = DocumentEditor::from_bytes(minimal_pdf_bytes()).expect("open");
        let doc = PdfDocument::from_bytes(minimal_pdf_bytes()).expect("open");
        let _ = doc.load_object(ObjectRef::new(2_000_000_000, 0));
        let after = DocumentEditor::from_document(doc).expect("editor");
        assert_eq!(after.next_object_id, fresh.next_object_id);
    }

    fn minimal_pdf_bytes() -> Vec<u8> {
        let pdf = b"%PDF-1.4\n\
            1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
            2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
            3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n\
            xref\n\
            0 4\n\
            0000000000 65535 f \n\
            0000000009 00000 n \n\
            0000000058 00000 n \n\
            0000000115 00000 n \n\
            trailer\n<< /Size 4 /Root 1 0 R >>\n\
            startxref\n197\n%%EOF\n";
        pdf.to_vec()
    }

    /// A document whose object 5 is a form XObject, with a correct xref.
    fn pdf_with_a_form_xobject() -> Vec<u8> {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>",
            "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 0 >>\nstream\n\nendstream",
        ];
        let mut out = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref = out.len();
        out.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for off in &offsets {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        out
    }

    /// The refusal of a catalog or page-tree node as the target of an associated
    /// file is made again where the /AF is written: an object staged as a page-tree
    /// node after a file was associated with it fails the save, loudly, and does not
    /// get an /AF no reader would look at.
    #[test]
    fn test_an_associated_file_target_staged_as_a_page_tree_node_fails_the_save() {
        let mut editor = DocumentEditor::from_bytes(pdf_with_a_form_xobject()).unwrap();
        let target = ObjectRef::new(4, 0);
        editor
            .associate_file_with_object(
                target,
                crate::writer::EmbeddedFile::new("a.txt", b"x".to_vec()),
            )
            .unwrap();
        editor.modified_objects.insert(
            4,
            Object::Dictionary(HashMap::from([("Kids".to_string(), Object::Array(Vec::new()))])),
        );
        let err = editor.save_to_bytes().unwrap_err();
        assert!(err.to_string().contains("cannot take an /AF"), "{err}");
    }

    #[test]
    fn test_apply_page_props_rotation() {
        let editor = create_test_editor();

        let mut page_dict = HashMap::new();
        page_dict.insert("Type".to_string(), Object::Name("Page".to_string()));
        let page_obj = Object::Dictionary(page_dict);

        let props = ModifiedPageProps {
            rotation: Some(90),
            media_box: None,
            crop_box: None,
        };

        let result = editor
            .apply_page_props_to_object(&page_obj, &props)
            .unwrap();
        let dict = result.as_dict().unwrap();
        assert_eq!(dict.get("Rotate").unwrap().as_integer().unwrap(), 90);
    }

    #[test]
    fn test_apply_page_props_media_box() {
        let editor = create_test_editor();

        let mut page_dict = HashMap::new();
        page_dict.insert("Type".to_string(), Object::Name("Page".to_string()));
        let page_obj = Object::Dictionary(page_dict);

        let props = ModifiedPageProps {
            rotation: None,
            media_box: Some([0.0, 0.0, 300.0, 400.0]),
            crop_box: None,
        };

        let result = editor
            .apply_page_props_to_object(&page_obj, &props)
            .unwrap();
        let dict = result.as_dict().unwrap();
        let mb = dict.get("MediaBox").unwrap().as_array().unwrap();
        assert_eq!(mb.len(), 4);
    }

    #[test]
    fn test_apply_page_props_crop_box() {
        let editor = create_test_editor();

        let mut page_dict = HashMap::new();
        page_dict.insert("Type".to_string(), Object::Name("Page".to_string()));
        let page_obj = Object::Dictionary(page_dict);

        let props = ModifiedPageProps {
            rotation: None,
            media_box: None,
            crop_box: Some([10.0, 10.0, 602.0, 782.0]),
        };

        let result = editor
            .apply_page_props_to_object(&page_obj, &props)
            .unwrap();
        let dict = result.as_dict().unwrap();
        assert!(dict.contains_key("CropBox"));
    }

    #[test]
    fn test_apply_page_props_all_at_once() {
        let editor = create_test_editor();

        let mut page_dict = HashMap::new();
        page_dict.insert("Type".to_string(), Object::Name("Page".to_string()));
        let page_obj = Object::Dictionary(page_dict);

        let props = ModifiedPageProps {
            rotation: Some(180),
            media_box: Some([0.0, 0.0, 500.0, 700.0]),
            crop_box: Some([20.0, 20.0, 480.0, 680.0]),
        };

        let result = editor
            .apply_page_props_to_object(&page_obj, &props)
            .unwrap();
        let dict = result.as_dict().unwrap();
        assert!(dict.contains_key("Rotate"));
        assert!(dict.contains_key("MediaBox"));
        assert!(dict.contains_key("CropBox"));
    }

    #[test]
    fn test_apply_page_props_non_dict_error() {
        let editor = create_test_editor();
        let page_obj = Object::Integer(42);
        let props = ModifiedPageProps::default();

        let result = editor.apply_page_props_to_object(&page_obj, &props);
        assert!(result.is_err());
    }

    // =========================================================================
    // generate_erase_overlay
    // =========================================================================

    #[test]
    fn test_generate_erase_overlay_no_regions() {
        let editor = create_test_editor();
        // No regions added for page 0
        let result = editor.generate_erase_overlay(0);
        assert!(result.is_none());
    }

    #[test]
    fn test_generate_erase_overlay_empty_regions() {
        let mut editor = create_test_editor();
        // Insert an empty vec for page 5
        editor.erase_regions.insert(5, vec![]);
        let result = editor.generate_erase_overlay(5);
        assert!(result.is_none());
    }

    #[test]
    fn test_generate_erase_overlay_single_region() {
        let mut editor = create_test_editor();
        editor
            .erase_regions
            .insert(0, vec![[10.0, 20.0, 100.0, 200.0]]);

        let content = editor.generate_erase_overlay(0).unwrap();
        let content_str = String::from_utf8(content).unwrap();

        assert!(content_str.contains("q\n"));
        assert!(content_str.contains("1 1 1 rg\n"));
        assert!(content_str.contains("re f\n"));
        assert!(content_str.contains("Q\n"));
    }

    #[test]
    fn test_generate_erase_overlay_multiple_regions() {
        let mut editor = create_test_editor();
        editor
            .erase_regions
            .insert(0, vec![[10.0, 20.0, 100.0, 200.0], [300.0, 400.0, 500.0, 600.0]]);

        let content = editor.generate_erase_overlay(0).unwrap();
        let content_str = String::from_utf8(content).unwrap();

        // Should contain two "re f" operations
        assert_eq!(content_str.matches("re f\n").count(), 2);
    }

    // =========================================================================
    // generate_flatten_overlay
    // =========================================================================

    #[test]
    fn test_generate_flatten_overlay_empty() {
        let editor = create_test_editor();
        let content = editor.generate_flatten_overlay(&[], &[]);
        assert!(content.is_empty());
    }

    #[test]
    fn test_generate_flatten_overlay_single_appearance() {
        let editor = create_test_editor();

        let appearance = AnnotationAppearance {
            content: b"test content".to_vec(),
            bbox: [0.0, 0.0, 100.0, 50.0],
            annot_rect: [10.0, 20.0, 210.0, 70.0],
            matrix: None,
            resources: None,
            extra_objects: Vec::new(),
        };

        let names = vec!["FlatAnnot0".to_string()];
        let content = editor.generate_flatten_overlay(&[appearance], &names);
        let content_str = String::from_utf8(content).unwrap();

        assert!(content_str.contains("q\n"));
        assert!(content_str.contains("cm\n"));
        assert!(content_str.contains("/FlatAnnot0 Do\n"));
        assert!(content_str.contains("Q\n"));
    }

    #[test]
    fn test_generate_flatten_overlay_with_matrix() {
        let editor = create_test_editor();

        let appearance = AnnotationAppearance {
            content: b"test".to_vec(),
            bbox: [0.0, 0.0, 100.0, 100.0],
            annot_rect: [0.0, 0.0, 100.0, 100.0],
            matrix: Some([1.0, 0.0, 0.0, 1.0, 5.0, 5.0]),
            resources: None,
            extra_objects: Vec::new(),
        };

        let names = vec!["Xobj0".to_string()];
        let content = editor.generate_flatten_overlay(&[appearance], &names);
        let content_str = String::from_utf8(content).unwrap();

        // Should have two cm operators: one for positioning, one for the appearance matrix
        assert_eq!(content_str.matches("cm\n").count(), 2);
    }

    #[test]
    fn test_generate_flatten_overlay_zero_size_bbox() {
        let editor = create_test_editor();

        let appearance = AnnotationAppearance {
            content: b"empty".to_vec(),
            bbox: [0.0, 0.0, 0.0, 0.0], // zero-size
            annot_rect: [10.0, 20.0, 110.0, 120.0],
            matrix: None,
            resources: None,
            extra_objects: Vec::new(),
        };

        let names = vec!["Xobj0".to_string()];
        let content = editor.generate_flatten_overlay(&[appearance], &names);
        let content_str = String::from_utf8(content).unwrap();

        // Should still generate content even with zero bbox (uses 1.0 fallback for scale)
        assert!(content_str.contains("/Xobj0 Do\n"));
    }

    // =========================================================================
    // generate_redaction_overlay
    // =========================================================================

    #[test]
    fn test_generate_redaction_overlay_single() {
        let editor = create_test_editor();

        let redactions = vec![RedactionData {
            rect: [50.0, 100.0, 200.0, 150.0],
            color: [0.0, 0.0, 0.0],
            quad: None,
        }];

        let content = editor.generate_redaction_overlay(&redactions);
        let content_str = String::from_utf8(content).unwrap();

        assert!(content_str.contains("q\n"));
        assert!(content_str.contains("0.000 0.000 0.000 rg\n"));
        assert!(content_str.contains("re f\n"));
        assert!(content_str.contains("Q\n"));
    }

    #[test]
    fn test_generate_redaction_overlay_custom_color() {
        let editor = create_test_editor();

        let redactions = vec![RedactionData {
            rect: [0.0, 0.0, 100.0, 100.0],
            color: [1.0, 0.0, 0.0], // Red
            quad: None,
        }];

        let content = editor.generate_redaction_overlay(&redactions);
        let content_str = String::from_utf8(content).unwrap();
        assert!(content_str.contains("1.000 0.000 0.000 rg\n"));
    }

    #[test]
    fn test_generate_redaction_overlay_multiple() {
        let editor = create_test_editor();

        let redactions = vec![
            RedactionData {
                rect: [0.0, 0.0, 100.0, 50.0],
                color: [0.0, 0.0, 0.0],
                quad: None,
            },
            RedactionData {
                rect: [200.0, 200.0, 400.0, 300.0],
                color: [0.5, 0.5, 0.5],
                quad: None,
            },
        ];

        let content = editor.generate_redaction_overlay(&redactions);
        let content_str = String::from_utf8(content).unwrap();

        // Should contain two q/Q pairs
        assert_eq!(content_str.matches("q\n").count(), 2);
        assert_eq!(content_str.matches("Q\n").count(), 2);
    }

    #[test]
    fn test_generate_redaction_overlay_empty() {
        let editor = create_test_editor();
        let content = editor.generate_redaction_overlay(&[]);
        assert!(content.is_empty());
    }

    // =========================================================================
    // serialize_operator
    // =========================================================================

    #[test]
    fn test_serialize_operator_save_restore_state() {
        let editor = create_test_editor();
        let mut output = Vec::new();

        editor.serialize_operator(&mut output, &crate::content::operators::Operator::SaveState);
        assert_eq!(&output, b"q\n");

        output.clear();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::RestoreState);
        assert_eq!(&output, b"Q\n");
    }

    #[test]
    fn test_serialize_operator_cm() {
        let editor = create_test_editor();
        let mut output = Vec::new();

        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Cm {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 10.0,
                f: 20.0,
            },
        );

        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("1.0"));
        assert!(s.contains("10.0"));
        assert!(s.contains("20.0"));
        assert!(s.ends_with("cm\n"));
    }

    #[test]
    fn test_serialize_operator_text_operations() {
        let editor = create_test_editor();

        // BT
        let mut output = Vec::new();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::BeginText);
        assert_eq!(&output, b"BT\n");

        // ET
        output.clear();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::EndText);
        assert_eq!(&output, b"ET\n");

        // Tf
        output.clear();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Tf {
                font: "Helv".to_string(),
                size: 12.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("/Helv"));
        assert!(s.contains("Tf\n"));
    }

    #[test]
    fn test_serialize_operator_td() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Td { tx: 5.0, ty: 10.0 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("Td\n"));
    }

    #[test]
    fn test_serialize_operator_tj() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Tj {
                text: b"Hello World".to_vec(),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("Hello World"));
        assert!(s.ends_with("Tj\n"));
    }

    #[test]
    fn test_serialize_operator_tj_with_escapes() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Tj {
                text: b"Hello (World) \\ test".to_vec(),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("\\("));
        assert!(s.contains("\\)"));
        assert!(s.contains("\\\\"));
    }

    #[test]
    fn test_serialize_operator_tj_array() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::TJ {
                array: vec![
                    crate::content::operators::TextElement::String(b"AB".to_vec()),
                    crate::content::operators::TextElement::Offset(-120.0),
                    crate::content::operators::TextElement::String(b"CD".to_vec()),
                ],
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.starts_with("["));
        assert!(s.contains("(AB)"));
        assert!(s.contains("(CD)"));
        assert!(s.ends_with("TJ\n"));
    }

    #[test]
    fn test_serialize_operator_do() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Do {
                name: "Im1".to_string(),
            },
        );
        assert_eq!(&output, b"/Im1 Do\n");
    }

    #[test]
    fn test_serialize_operator_color_ops() {
        let editor = create_test_editor();

        // SetFillRgb
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetFillRgb {
                r: 1.0,
                g: 0.0,
                b: 0.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("rg\n"));

        // SetStrokeGray
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetStrokeGray { gray: 0.5 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("G\n"));

        // SetFillCmyk
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetFillCmyk {
                c: 0.1,
                m: 0.2,
                y: 0.3,
                k: 0.4,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("k\n"));
    }

    #[test]
    fn test_serialize_operator_path_ops() {
        let editor = create_test_editor();

        // Stroke
        let mut output = Vec::new();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::Stroke);
        assert_eq!(&output, b"S\n");

        // Fill
        output.clear();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::Fill);
        assert_eq!(&output, b"f\n");

        // FillEvenOdd
        output.clear();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::FillEvenOdd);
        assert_eq!(&output, b"f*\n");

        // EndPath
        output.clear();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::EndPath);
        assert_eq!(&output, b"n\n");

        // ClosePath
        output.clear();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::ClosePath);
        assert_eq!(&output, b"h\n");

        // CloseFillStroke
        output.clear();
        editor
            .serialize_operator(&mut output, &crate::content::operators::Operator::CloseFillStroke);
        assert_eq!(&output, b"b\n");
    }

    #[test]
    fn test_serialize_operator_clipping() {
        let editor = create_test_editor();

        let mut output = Vec::new();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::ClipNonZero);
        assert_eq!(&output, b"W\n");

        output.clear();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::ClipEvenOdd);
        assert_eq!(&output, b"W*\n");
    }

    #[test]
    fn test_serialize_operator_rectangle() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Rectangle {
                x: 10.0,
                y: 20.0,
                width: 100.0,
                height: 50.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("re\n"));
    }

    #[test]
    fn test_serialize_operator_marked_content() {
        let editor = create_test_editor();

        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::BeginMarkedContent {
                tag: "P".to_string(),
            },
        );
        assert_eq!(&output, b"/P BMC\n");

        output.clear();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::EndMarkedContent,
        );
        assert_eq!(&output, b"EMC\n");
    }

    #[test]
    fn test_serialize_operator_set_line_width() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetLineWidth { width: 2.5 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("w\n"));
    }

    #[test]
    fn test_serialize_operator_set_dash() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetDash {
                array: vec![3.0, 2.0],
                phase: 0.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.starts_with("["));
        assert!(s.ends_with("d\n"));
    }

    #[test]
    fn test_serialize_operator_tstar() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(&mut output, &crate::content::operators::Operator::TStar);
        assert_eq!(&output, b"T*\n");
    }

    #[test]
    fn test_serialize_operator_quote() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Quote {
                text: b"Hello".to_vec(),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("Hello"));
        assert!(s.ends_with("'\n"));
    }

    #[test]
    fn test_serialize_operator_double_quote() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::DoubleQuote {
                word_space: 1.0,
                char_space: 0.5,
                text: b"Hi".to_vec(),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("Hi"));
        assert!(s.ends_with("\"\n"));
    }

    #[test]
    fn test_serialize_operator_ext_gstate() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetExtGState {
                dict_name: "GS1".to_string(),
            },
        );
        assert_eq!(&output, b"/GS1 gs\n");
    }

    #[test]
    fn test_serialize_operator_paint_shading() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::PaintShading {
                name: "Sh1".to_string(),
            },
        );
        assert_eq!(&output, b"/Sh1 sh\n");
    }

    #[test]
    fn test_serialize_operator_set_rendering_intent() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetRenderingIntent {
                intent: "RelativeColorimetric".to_string(),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("/RelativeColorimetric"));
        assert!(s.ends_with("ri\n"));
    }

    #[test]
    fn test_serialize_operator_color_space() {
        let editor = create_test_editor();

        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetFillColorSpace {
                name: "DeviceRGB".to_string(),
            },
        );
        assert_eq!(&output, b"/DeviceRGB cs\n");

        output.clear();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetStrokeColorSpace {
                name: "DeviceCMYK".to_string(),
            },
        );
        assert_eq!(&output, b"/DeviceCMYK CS\n");
    }

    #[test]
    fn test_serialize_operator_set_fill_stroke_color() {
        let editor = create_test_editor();

        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetFillColor {
                components: vec![0.5, 0.6, 0.7],
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("sc\n"));

        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetStrokeColor {
                components: vec![0.1, 0.2],
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("SC\n"));
    }

    #[test]
    fn test_serialize_operator_color_n_with_pattern() {
        let editor = create_test_editor();

        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetFillColorN {
                components: vec![0.5],
                name: Some(Box::new("P1".to_string())),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("/P1"));
        assert!(s.ends_with("scn\n"));

        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetStrokeColorN {
                components: vec![],
                name: None,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("SCN\n"));
    }

    #[test]
    fn test_serialize_operator_other() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Other {
                name: "DP".to_string(),
                operands: Box::new(vec![Object::Name("MC0".to_string())]),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("/MC0"));
        assert!(s.contains("DP"));
    }

    #[test]
    fn test_serialize_operator_inline_image() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        let mut dict = std::collections::HashMap::new();
        dict.insert("W".to_string(), Object::Integer(10));
        dict.insert("H".to_string(), Object::Integer(10));
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::InlineImage {
                dict: Box::new(dict),
                data: vec![0xFF; 10],
            },
        );
        let s = String::from_utf8_lossy(&output);
        assert!(s.contains("BI\n"));
        assert!(s.contains("ID "));
        assert!(s.contains("EI\n"));
    }

    #[test]
    fn test_serialize_operator_curves() {
        let editor = create_test_editor();

        // CurveTo
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::CurveTo {
                x1: 1.0,
                y1: 2.0,
                x2: 3.0,
                y2: 4.0,
                x3: 5.0,
                y3: 6.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("c\n"));

        // CurveToV
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::CurveToV {
                x2: 1.0,
                y2: 2.0,
                x3: 3.0,
                y3: 4.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("v\n"));

        // CurveToY
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::CurveToY {
                x1: 1.0,
                y1: 2.0,
                x3: 3.0,
                y3: 4.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("y\n"));
    }

    #[test]
    fn test_serialize_operator_text_state() {
        let editor = create_test_editor();

        let ops: Vec<(crate::content::operators::Operator, &str)> = vec![
            (crate::content::operators::Operator::Tc { char_space: 1.0 }, "Tc\n"),
            (crate::content::operators::Operator::Tw { word_space: 2.0 }, "Tw\n"),
            (crate::content::operators::Operator::Tz { scale: 100.0 }, "Tz\n"),
            (crate::content::operators::Operator::TL { leading: 14.0 }, "TL\n"),
            (crate::content::operators::Operator::Tr { render: 0 }, "Tr\n"),
            (crate::content::operators::Operator::Ts { rise: 3.0 }, "Ts\n"),
        ];

        for (op, suffix) in ops {
            let mut output = Vec::new();
            editor.serialize_operator(&mut output, &op);
            let s = String::from_utf8(output).unwrap();
            assert!(s.ends_with(suffix), "Expected suffix '{}', got '{}'", suffix, s);
        }
    }

    // =========================================================================
    // serialize_object
    // =========================================================================

    #[test]
    fn test_serialize_object_null() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::Null);
        assert_eq!(&output, b"null");
    }

    #[test]
    fn test_serialize_object_boolean() {
        let editor = create_test_editor();

        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::Boolean(true));
        assert_eq!(&output, b"true");

        output.clear();
        editor.serialize_object(&mut output, &Object::Boolean(false));
        assert_eq!(&output, b"false");
    }

    #[test]
    fn test_serialize_object_integer() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::Integer(42));
        assert_eq!(&output, b"42");
    }

    #[test]
    fn test_serialize_object_real() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::Real(std::f64::consts::PI));
        let s = String::from_utf8(output).unwrap();
        assert!(s.starts_with("3.14"));
    }

    #[test]
    fn test_serialize_object_name() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::Name("Type".to_string()));
        assert_eq!(&output, b"/Type");
    }

    #[test]
    fn test_serialize_object_string() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::String(b"hello".to_vec()));
        assert_eq!(&output, b"(hello)");
    }

    #[test]
    fn test_serialize_object_string_with_escapes() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::String(b"a(b)c\\d".to_vec()));
        assert_eq!(&output, b"(a\\(b\\)c\\\\d)");
    }

    #[test]
    fn test_serialize_object_array() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(
            &mut output,
            &Object::Array(vec![Object::Integer(1), Object::Integer(2), Object::Integer(3)]),
        );
        assert_eq!(&output, b"[1 2 3]");
    }

    #[test]
    fn test_serialize_object_empty_array() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::Array(vec![]));
        assert_eq!(&output, b"[]");
    }

    #[test]
    fn test_serialize_object_dictionary() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        let mut dict = HashMap::new();
        dict.insert("Key".to_string(), Object::Integer(42));
        editor.serialize_object(&mut output, &Object::Dictionary(dict));
        let s = String::from_utf8(output).unwrap();
        assert!(s.starts_with("<<"));
        assert!(s.ends_with(">>"));
        assert!(s.contains("/Key"));
        assert!(s.contains("42"));
    }

    #[test]
    fn test_serialize_object_reference() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(&mut output, &Object::Reference(ObjectRef::new(5, 0)));
        assert_eq!(&output, b"5 0 R");
    }

    #[test]
    fn test_serialize_object_stream_placeholder() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_object(
            &mut output,
            &Object::Stream {
                dict: HashMap::new(),
                data: bytes::Bytes::from_static(b"data"),
            },
        );
        assert_eq!(&output, b"(stream)");
    }

    // =========================================================================
    // build_image_xobject
    // =========================================================================

    #[test]
    fn test_build_image_xobject_jpeg() {
        use crate::elements::{ImageContent, ImageFormat};

        let image = ImageContent::new(
            crate::geometry::Rect::new(0.0, 0.0, 100.0, 50.0),
            ImageFormat::Jpeg,
            vec![0xFF, 0xD8, 0xFF, 0xE0], // Fake JPEG header
            100,
            50,
        );

        let obj = DocumentEditor::build_image_xobject(&image).unwrap();
        if let Object::Stream { dict, data } = obj {
            assert_eq!(dict.get("Type").unwrap(), &Object::Name("XObject".to_string()));
            assert_eq!(dict.get("Subtype").unwrap(), &Object::Name("Image".to_string()));
            assert_eq!(dict.get("Width").unwrap().as_integer().unwrap(), 100);
            assert_eq!(dict.get("Height").unwrap().as_integer().unwrap(), 50);
            assert_eq!(dict.get("Filter").unwrap(), &Object::Name("DCTDecode".to_string()));
            assert_eq!(dict.get("ColorSpace").unwrap(), &Object::Name("DeviceRGB".to_string()));
        } else {
            panic!("Expected Stream object");
        }
    }

    #[test]
    fn test_build_image_xobject_png() {
        use crate::elements::{ImageContent, ImageFormat};

        let image = ImageContent {
            bbox: crate::geometry::Rect::new(0.0, 0.0, 200.0, 100.0),
            format: ImageFormat::Png,
            data: vec![0x89, 0x50, 0x4E, 0x47], // Fake PNG header
            width: 200,
            height: 100,
            bits_per_component: 8,
            color_space: crate::elements::ColorSpace::Gray,
            reading_order: None,
            alt_text: None,
            horizontal_dpi: None,
            vertical_dpi: None,
            soft_mask: None,
            matrix: None,
            is_artifact: false,
            colour_data: None,
        };

        let obj = DocumentEditor::build_image_xobject(&image).unwrap();
        if let Object::Stream { dict, .. } = obj {
            assert_eq!(dict.get("Filter").unwrap(), &Object::Name("FlateDecode".to_string()));
            assert_eq!(dict.get("ColorSpace").unwrap(), &Object::Name("DeviceGray".to_string()));
        } else {
            panic!("Expected Stream object");
        }
    }

    #[test]
    fn test_build_image_xobject_jpeg2000() {
        use crate::elements::{ImageContent, ImageFormat};

        let image = ImageContent {
            bbox: crate::geometry::Rect::new(0.0, 0.0, 10.0, 10.0),
            format: ImageFormat::Jpeg2000,
            data: vec![0; 8],
            width: 10,
            height: 10,
            bits_per_component: 8,
            color_space: crate::elements::ColorSpace::CMYK,
            reading_order: None,
            alt_text: None,
            horizontal_dpi: None,
            vertical_dpi: None,
            soft_mask: None,
            matrix: None,
            is_artifact: false,
            colour_data: None,
        };

        let obj = DocumentEditor::build_image_xobject(&image).unwrap();
        if let Object::Stream { dict, .. } = obj {
            assert_eq!(dict.get("Filter").unwrap(), &Object::Name("JPXDecode".to_string()));
            assert_eq!(dict.get("ColorSpace").unwrap(), &Object::Name("DeviceCMYK".to_string()));
        } else {
            panic!("Expected Stream object");
        }
    }

    #[test]
    fn test_build_image_xobject_jbig2() {
        use crate::elements::{ImageContent, ImageFormat};

        let image = ImageContent {
            bbox: crate::geometry::Rect::new(0.0, 0.0, 10.0, 10.0),
            format: ImageFormat::Jbig2,
            data: vec![0; 4],
            width: 10,
            height: 10,
            bits_per_component: 1,
            color_space: crate::elements::ColorSpace::Gray,
            reading_order: None,
            alt_text: None,
            horizontal_dpi: None,
            vertical_dpi: None,
            soft_mask: None,
            matrix: None,
            is_artifact: false,
            colour_data: None,
        };

        let obj = DocumentEditor::build_image_xobject(&image).unwrap();
        if let Object::Stream { dict, .. } = obj {
            assert_eq!(dict.get("Filter").unwrap(), &Object::Name("JBIG2Decode".to_string()));
            assert_eq!(dict.get("BitsPerComponent").unwrap().as_integer().unwrap(), 1);
        } else {
            panic!("Expected Stream object");
        }
    }

    #[test]
    fn test_build_image_xobject_raw_samples_name_no_filter() {
        use crate::elements::{ImageContent, ImageFormat};
        let mut image = ImageContent::new(
            crate::geometry::Rect::new(0.0, 0.0, 10.0, 10.0),
            ImageFormat::Raw,
            vec![1, 2, 3, 4],
            2,
            2,
        );
        image.color_space = crate::elements::ColorSpace::Gray;
        let Object::Stream { dict, data } = DocumentEditor::build_image_xobject(&image).unwrap()
        else {
            panic!("Expected Stream object");
        };
        assert!(!dict.contains_key("Filter"), "uncompressed samples carry no filter");
        assert_eq!(&data[..], &[1, 2, 3, 4]);
    }

    #[test]
    fn test_build_image_xobject_unknown_format() {
        use crate::elements::{ImageContent, ImageFormat};

        let image = ImageContent {
            bbox: crate::geometry::Rect::new(0.0, 0.0, 10.0, 10.0),
            format: ImageFormat::Unknown,
            data: vec![0; 4],
            width: 10,
            height: 10,
            bits_per_component: 8,
            color_space: crate::elements::ColorSpace::RGB,
            reading_order: None,
            alt_text: None,
            horizontal_dpi: None,
            vertical_dpi: None,
            soft_mask: None,
            matrix: None,
            is_artifact: false,
            colour_data: None,
        };

        let obj = DocumentEditor::build_image_xobject(&image).unwrap();
        if let Object::Stream { dict, .. } = obj {
            // Unknown format should not have a Filter
            assert!(!dict.contains_key("Filter"));
        } else {
            panic!("Expected Stream object");
        }
    }

    fn palette_image(
        color_space: crate::elements::ColorSpace,
        colour_data: Option<crate::elements::ColourSpaceData>,
    ) -> crate::elements::ImageContent {
        let mut image = crate::elements::ImageContent::new(
            crate::geometry::Rect::new(0.0, 0.0, 10.0, 10.0),
            crate::elements::ImageFormat::Raw,
            vec![0; 10],
            10,
            10,
        );
        image.color_space = color_space;
        image.colour_data = colour_data;
        image
    }

    #[test]
    fn test_build_image_xobject_indexed_colorspace() {
        use crate::elements::{ColorSpace, ColourSpaceData, IndexedPalette};

        let image = palette_image(
            ColorSpace::Indexed,
            Some(ColourSpaceData::Indexed(IndexedPalette {
                base: ColorSpace::RGB,
                hival: 1,
                lookup: vec![0, 0, 0, 255, 255, 255],
            })),
        );
        let Object::Stream { dict, .. } = DocumentEditor::build_image_xobject(&image).unwrap()
        else {
            panic!("Expected Stream object");
        };
        assert_eq!(
            dict.get("ColorSpace").unwrap(),
            &Object::Array(vec![
                Object::Name("Indexed".to_string()),
                Object::Name("DeviceRGB".to_string()),
                Object::Integer(1),
                Object::String(vec![0, 0, 0, 255, 255, 255]),
            ])
        );
        // Raw palette indices are not compressed, so no filter is named.
        assert!(!dict.contains_key("Filter"));
    }

    #[test]
    fn test_build_image_xobject_indexed_without_palette_is_an_error() {
        use crate::elements::{ColorSpace, ColourSpaceData, IndexedPalette};

        let missing = palette_image(ColorSpace::Indexed, None);
        assert!(DocumentEditor::build_image_xobject(&missing).is_err());
        let short = palette_image(
            ColorSpace::Indexed,
            Some(ColourSpaceData::Indexed(IndexedPalette {
                base: ColorSpace::RGB,
                hival: 3,
                lookup: vec![0; 9],
            })),
        );
        assert!(DocumentEditor::build_image_xobject(&short).is_err());
        let lab_base = palette_image(
            ColorSpace::Indexed,
            Some(ColourSpaceData::Indexed(IndexedPalette {
                base: ColorSpace::Lab,
                hival: 0,
                lookup: vec![0; 3],
            })),
        );
        assert!(DocumentEditor::build_image_xobject(&lab_base).is_err());
    }

    #[test]
    fn test_build_image_xobject_lab_colorspace() {
        use crate::elements::{ColorSpace, ColourSpaceData, LabParams};

        let image = palette_image(
            ColorSpace::Lab,
            Some(ColourSpaceData::Lab(LabParams {
                white_point: [0.5, 1.0, 0.25],
                black_point: None,
                range: Some([-128.0, 127.0, -128.0, 127.0]),
            })),
        );
        let Object::Stream { dict, .. } = DocumentEditor::build_image_xobject(&image).unwrap()
        else {
            panic!("Expected Stream object");
        };
        let Some(Object::Array(items)) = dict.get("ColorSpace") else {
            panic!("a Lab colour space is an array");
        };
        assert_eq!(items[0], Object::Name("Lab".to_string()));
        let params = items[1].as_dict().unwrap();
        assert_eq!(
            params.get("WhitePoint").unwrap(),
            &Object::Array(vec![Object::Real(0.5), Object::Real(1.0), Object::Real(0.25)])
        );
        assert!(params.contains_key("Range"));
        assert!(!params.contains_key("BlackPoint"));
    }

    #[test]
    fn test_build_image_xobject_lab_with_an_inverted_range_is_an_error() {
        use crate::elements::{ColorSpace, ColourSpaceData, LabParams};

        for range in [
            [127.0, -128.0, -128.0, 127.0],
            [-128.0, 127.0, 127.0, -128.0],
        ] {
            let image = palette_image(
                ColorSpace::Lab,
                Some(ColourSpaceData::Lab(LabParams {
                    white_point: [0.5, 1.0, 0.25],
                    black_point: None,
                    range: Some(range),
                })),
            );
            assert!(DocumentEditor::build_image_xobject(&image).is_err(), "{range:?}");
        }
    }

    #[test]
    fn test_build_image_xobject_lab_without_valid_white_point_is_an_error() {
        use crate::elements::{ColorSpace, ColourSpaceData, LabParams};

        assert!(DocumentEditor::build_image_xobject(&palette_image(ColorSpace::Lab, None)).is_err());
        let bad = palette_image(
            ColorSpace::Lab,
            Some(ColourSpaceData::Lab(LabParams {
                white_point: [0.9, 0.5, 1.0],
                black_point: None,
                range: None,
            })),
        );
        assert!(DocumentEditor::build_image_xobject(&bad).is_err());
    }

    #[test]
    fn test_build_image_xobject_length() {
        use crate::elements::{ImageContent, ImageFormat};

        let data = vec![1, 2, 3, 4, 5];
        let image = ImageContent::new(
            crate::geometry::Rect::new(0.0, 0.0, 5.0, 1.0),
            ImageFormat::Raw,
            data.clone(),
            5,
            1,
        );

        let obj = DocumentEditor::build_image_xobject(&image).unwrap();
        if let Object::Stream {
            dict,
            data: stream_data,
        } = obj
        {
            assert_eq!(dict.get("Length").unwrap().as_integer().unwrap(), 5);
            assert_eq!(stream_data.as_ref(), &data[..]);
        } else {
            panic!("Expected Stream object");
        }
    }

    // =========================================================================
    // parse_media_box
    // =========================================================================

    #[test]
    fn test_parse_media_box_real_values() {
        let editor = create_test_editor();
        let media_box = Object::Array(vec![
            Object::Real(0.0),
            Object::Real(0.0),
            Object::Real(595.28),
            Object::Real(841.89),
        ]);

        let (w, h) = editor.parse_media_box(&media_box).unwrap();
        assert!((w - 595.28).abs() < 0.01);
        assert!((h - 841.89).abs() < 0.01);
    }

    #[test]
    fn test_parse_media_box_integer_values() {
        let editor = create_test_editor();
        let media_box = Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(612),
            Object::Integer(792),
        ]);

        let (w, h) = editor.parse_media_box(&media_box).unwrap();
        assert_eq!(w, 612.0);
        assert_eq!(h, 792.0);
    }

    #[test]
    fn test_parse_media_box_non_zero_origin() {
        let editor = create_test_editor();
        let media_box = Object::Array(vec![
            Object::Real(50.0),
            Object::Real(50.0),
            Object::Real(562.0),
            Object::Real(742.0),
        ]);

        let (w, h) = editor.parse_media_box(&media_box).unwrap();
        assert!((w - 512.0).abs() < 0.01);
        assert!((h - 692.0).abs() < 0.01);
    }

    #[test]
    fn test_parse_media_box_non_array() {
        let editor = create_test_editor();
        let media_box = Object::Integer(42);

        let (w, h) = editor.parse_media_box(&media_box).unwrap();
        // Should return default Letter size
        assert_eq!(w, 612.0);
        assert_eq!(h, 792.0);
    }

    #[test]
    fn test_parse_media_box_short_array() {
        let editor = create_test_editor();
        let media_box = Object::Array(vec![Object::Integer(0), Object::Integer(0)]);

        let (w, h) = editor.parse_media_box(&media_box).unwrap();
        // Should return default Letter size
        assert_eq!(w, 612.0);
        assert_eq!(h, 792.0);
    }

    // =========================================================================
    // find_prev_xref_offset
    // =========================================================================

    #[test]
    fn test_find_prev_xref_offset_valid() {
        let editor = create_test_editor();

        // The function searches backwards from pos = len - 100 down to 1.
        // At each pos it checks if bytes[pos..] starts with "startxref".
        // So "startxref" must be at a position p where 1 <= p <= len - 100.
        // We put startxref at position 10, then pad after it to make total > 110.
        let mut pdf_data = Vec::new();
        pdf_data.extend_from_slice(b"%PDF-1.4\n"); // 9 bytes
        pdf_data.extend_from_slice(b"startxref\n12345\n%%EOF\n"); // startxref at byte 9
                                                                  // Pad to ensure len - 100 >= 9 (i.e., len >= 109)
        while pdf_data.len() < 120 {
            pdf_data.push(b'\n');
        }
        let result = editor.find_prev_xref_offset(&pdf_data);
        assert_eq!(result.unwrap(), 12345);
    }

    #[test]
    fn test_find_prev_xref_offset_with_whitespace() {
        let editor = create_test_editor();

        let mut pdf_data = Vec::new();
        pdf_data.extend_from_slice(b"%PDF-1.4\n"); // 9 bytes
        pdf_data.extend_from_slice(b"startxref\n  \r\n67890\n%%EOF\n"); // startxref at byte 9
        while pdf_data.len() < 120 {
            pdf_data.push(b'\n');
        }
        let result = editor.find_prev_xref_offset(&pdf_data);
        assert_eq!(result.unwrap(), 67890);
    }

    #[test]
    fn test_find_prev_xref_offset_not_found() {
        let editor = create_test_editor();

        // No "startxref" anywhere, and data is long enough
        let mut pdf_data = vec![b'X'; 200];
        pdf_data.extend_from_slice(b"\n%%EOF\n");
        let result = editor.find_prev_xref_offset(&pdf_data);
        assert!(result.is_err());
    }

    #[test]
    fn test_find_prev_xref_offset_short_data() {
        let editor = create_test_editor();

        // Data shorter than 100 bytes -- pos starts at 0, loop doesn't execute
        let pdf_data = b"startxref\n999\n%%EOF\n";
        let result = editor.find_prev_xref_offset(pdf_data);
        // Short data means pos starts at 0 and while pos > 0 is false, so it should err
        assert!(result.is_err());
    }

    // =========================================================================
    // allocate_object_id
    // =========================================================================

    #[test]
    fn test_allocate_object_id_sequential() {
        let mut editor = create_test_editor();
        let first = editor.allocate_object_id();
        let second = editor.allocate_object_id();
        let third = editor.allocate_object_id();

        assert_eq!(second, first + 1);
        assert_eq!(third, first + 2);
    }

    // =========================================================================
    // current_page_count and page manipulation
    // =========================================================================

    #[test]
    fn test_current_page_count_initial() {
        let editor = create_test_editor();
        assert_eq!(editor.current_page_count(), 1);
    }

    #[test]
    fn test_current_page_count_after_removal() {
        let mut editor = create_test_editor();
        // Mark page 0 as removed
        editor.page_order[0] = -1;
        assert_eq!(editor.current_page_count(), 0);
    }

    #[test]
    fn test_current_page_count_mixed() {
        let mut editor = create_test_editor();
        // Simulate 3 pages: [0, 1, 2], then remove page at index 1
        editor.page_order = vec![0, -1, 2];
        assert_eq!(editor.current_page_count(), 2);
    }

    // =========================================================================
    // is_modified
    // =========================================================================

    #[test]
    fn test_is_modified_initial() {
        let editor = create_test_editor();
        assert!(!editor.is_modified());
    }

    // =========================================================================
    // source_path
    // =========================================================================

    #[test]
    fn test_source_path() {
        let pdf_bytes = minimal_pdf_bytes();
        let tmp = std::env::temp_dir().join("pdf_oxide_test_path.pdf");
        std::fs::write(&tmp, &pdf_bytes).unwrap();
        let editor = DocumentEditor::open(&tmp).unwrap();
        assert!(editor.source_path().contains("pdf_oxide_test_path.pdf"));
        let _ = std::fs::remove_file(&tmp);
    }

    // =========================================================================
    // version
    // =========================================================================

    #[test]
    fn test_version() {
        let editor = create_test_editor();
        let (major, minor) = editor.version();
        assert_eq!(major, 1);
        assert_eq!(minor, 4);
    }

    // =========================================================================
    // build_info_object
    // =========================================================================

    #[test]
    fn test_build_info_object_none() {
        let editor = create_test_editor();
        assert!(editor.build_info_object().is_none());
    }

    #[test]
    fn test_build_info_object_some() {
        let mut editor = create_test_editor();
        editor.modified_info = Some(DocumentInfo::new().title("Test"));
        let obj = editor.build_info_object();
        assert!(obj.is_some());
        let dict = obj.unwrap().as_dict().unwrap().clone();
        assert!(dict.contains_key("Title"));
    }

    // =========================================================================
    // RedactionData
    // =========================================================================

    #[test]
    fn test_redaction_data_construction() {
        let rd = RedactionData {
            rect: [10.0, 20.0, 100.0, 200.0],
            color: [1.0, 0.0, 0.0],
            quad: None,
        };
        assert_eq!(rd.rect[0], 10.0);
        assert_eq!(rd.color[0], 1.0);
    }

    // =========================================================================
    // AnnotationAppearance
    // =========================================================================

    #[test]
    fn test_annotation_appearance_construction() {
        let ap = AnnotationAppearance {
            content: b"q 1 0 0 1 0 0 cm Q".to_vec(),
            bbox: [0.0, 0.0, 100.0, 50.0],
            annot_rect: [10.0, 20.0, 110.0, 70.0],
            matrix: Some([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            resources: None,
            extra_objects: Vec::new(),
        };
        assert_eq!(ap.bbox[2], 100.0);
        assert_eq!(ap.annot_rect[0], 10.0);
        assert!(ap.matrix.is_some());
        assert!(ap.resources.is_none());
    }

    #[test]
    fn test_annotation_appearance_no_matrix_no_resources() {
        let ap = AnnotationAppearance {
            content: vec![],
            bbox: [0.0, 0.0, 0.0, 0.0],
            annot_rect: [0.0, 0.0, 0.0, 0.0],
            matrix: None,
            resources: None,
            extra_objects: Vec::new(),
        };
        assert!(ap.matrix.is_none());
        assert!(ap.content.is_empty());
    }

    // =========================================================================
    // ImageInfo
    // =========================================================================

    #[test]
    fn test_image_info_construction() {
        let info = ImageInfo {
            name: "Im1".to_string(),
            bounds: [10.0, 20.0, 100.0, 50.0],
            bbox: [10.0, 20.0, 100.0, 50.0],
            matrix: [100.0, 0.0, 0.0, 50.0, 10.0, 20.0],
            inside_form: false,
        };
        assert_eq!(info.name, "Im1");
        assert_eq!(info.bounds[2], 100.0);
    }

    // =========================================================================
    // ImageModification
    // =========================================================================

    #[test]
    fn test_image_modification_construction() {
        let m = ImageModification {
            x: Some(10.0),
            y: None,
            width: Some(200.0),
            height: None,
        };
        assert_eq!(m.x, Some(10.0));
        assert_eq!(m.y, None);
        assert_eq!(m.width, Some(200.0));
        assert_eq!(m.height, None);
    }

    // =========================================================================
    // PageInfo
    // =========================================================================

    #[test]
    fn test_page_info_construction() {
        let info = PageInfo {
            index: 0,
            width: 612.0,
            height: 792.0,
            rotation: 90,
            object_ref: ObjectRef::new(5, 0),
        };
        assert_eq!(info.index, 0);
        assert_eq!(info.width, 612.0);
        assert_eq!(info.rotation, 90);
        assert_eq!(info.object_ref.id, 5);
    }

    // =========================================================================
    // Metadata setters (set_title, set_author, etc.)
    // =========================================================================

    #[test]
    fn test_set_title_marks_modified() {
        let mut editor = create_test_editor();
        assert!(!editor.is_modified());
        editor.set_title("New Title");
        assert!(editor.is_modified());
        assert_eq!(editor.modified_info.as_ref().unwrap().title, Some("New Title".to_string()));
    }

    #[test]
    fn test_set_author_marks_modified() {
        let mut editor = create_test_editor();
        editor.set_author("New Author");
        assert!(editor.is_modified());
        assert_eq!(editor.modified_info.as_ref().unwrap().author, Some("New Author".to_string()));
    }

    #[test]
    fn test_set_subject_marks_modified() {
        let mut editor = create_test_editor();
        editor.set_subject("New Subject");
        assert!(editor.is_modified());
        assert_eq!(editor.modified_info.as_ref().unwrap().subject, Some("New Subject".to_string()));
    }

    #[test]
    fn test_set_keywords_marks_modified() {
        let mut editor = create_test_editor();
        editor.set_keywords("kw1, kw2");
        assert!(editor.is_modified());
        assert_eq!(editor.modified_info.as_ref().unwrap().keywords, Some("kw1, kw2".to_string()));
    }

    #[test]
    fn test_set_multiple_metadata_fields() {
        let mut editor = create_test_editor();
        editor.set_title("T1");
        editor.set_author("A1");
        editor.set_subject("S1");
        editor.set_keywords("K1");

        let info = editor.modified_info.as_ref().unwrap();
        assert_eq!(info.title, Some("T1".to_string()));
        assert_eq!(info.author, Some("A1".to_string()));
        assert_eq!(info.subject, Some("S1".to_string()));
        assert_eq!(info.keywords, Some("K1".to_string()));
    }

    // =========================================================================
    // Erase region API methods
    // =========================================================================

    #[test]
    fn test_erase_region_valid() {
        let mut editor = create_test_editor();
        let result = editor.erase_region(0, [10.0, 20.0, 100.0, 200.0]);
        assert!(result.is_ok());
        assert!(editor.is_modified());
        assert_eq!(editor.erase_regions.get(&0).unwrap().len(), 1);
    }

    #[test]
    fn test_erase_region_out_of_range() {
        let mut editor = create_test_editor();
        let result = editor.erase_region(99, [10.0, 20.0, 100.0, 200.0]);
        assert!(result.is_err());
    }

    #[test]
    fn test_erase_regions_multiple() {
        let mut editor = create_test_editor();
        let rects = &[[10.0, 20.0, 100.0, 200.0], [200.0, 300.0, 400.0, 500.0]];
        let result = editor.erase_regions(0, rects);
        assert!(result.is_ok());
        assert_eq!(editor.erase_regions.get(&0).unwrap().len(), 2);
    }

    #[test]
    fn test_erase_regions_out_of_range() {
        let mut editor = create_test_editor();
        let result = editor.erase_regions(99, &[[10.0, 20.0, 100.0, 200.0]]);
        assert!(result.is_err());
    }

    #[test]
    fn test_clear_erase_regions() {
        let mut editor = create_test_editor();
        editor.erase_region(0, [10.0, 20.0, 100.0, 200.0]).unwrap();
        assert!(editor.erase_regions.contains_key(&0));
        editor.clear_erase_regions(0);
        assert!(!editor.erase_regions.contains_key(&0));
    }

    // =========================================================================
    // Annotation flatten methods
    // =========================================================================

    #[test]
    fn test_flatten_page_annotations_valid() {
        let mut editor = create_test_editor();
        assert!(!editor.is_page_marked_for_flatten(0));
        editor.flatten_page_annotations(0).unwrap();
        assert!(editor.is_page_marked_for_flatten(0));
        assert!(editor.is_modified());
    }

    #[test]
    fn test_flatten_page_annotations_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor.flatten_page_annotations(99).is_err());
    }

    #[test]
    fn test_flatten_all_annotations() {
        let mut editor = create_test_editor();
        editor.flatten_all_annotations().unwrap();
        assert!(editor.is_page_marked_for_flatten(0));
    }

    #[test]
    fn test_unmark_page_for_flatten() {
        let mut editor = create_test_editor();
        editor.flatten_page_annotations(0).unwrap();
        assert!(editor.is_page_marked_for_flatten(0));
        editor.unmark_page_for_flatten(0);
        assert!(!editor.is_page_marked_for_flatten(0));
    }

    // =========================================================================
    // Form flatten methods
    // =========================================================================

    #[test]
    fn test_flatten_forms_on_page_valid() {
        let mut editor = create_test_editor();
        assert!(!editor.is_page_marked_for_form_flatten(0));
        editor.flatten_forms_on_page(0).unwrap();
        assert!(editor.is_page_marked_for_form_flatten(0));
    }

    #[test]
    fn test_flatten_forms_on_page_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor.flatten_forms_on_page(99).is_err());
    }

    #[test]
    fn test_flatten_forms() {
        let mut editor = create_test_editor();
        assert!(!editor.will_remove_acroform());
        editor.flatten_forms().unwrap();
        assert!(editor.is_page_marked_for_form_flatten(0));
        assert!(editor.will_remove_acroform());
    }

    // =========================================================================
    // Redaction methods
    // =========================================================================

    #[test]
    fn test_apply_page_redactions_valid() {
        let mut editor = create_test_editor();
        assert!(!editor.is_page_marked_for_redaction(0));
        editor.apply_page_redactions(0).unwrap();
        assert!(editor.is_page_marked_for_redaction(0));
        assert!(editor.is_modified());
    }

    #[test]
    fn test_apply_page_redactions_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor.apply_page_redactions(99).is_err());
    }

    #[test]
    fn test_apply_all_redactions() {
        let mut editor = create_test_editor();
        editor.apply_all_redactions().unwrap();
        assert!(editor.is_page_marked_for_redaction(0));
    }

    #[test]
    fn test_unmark_page_for_redaction() {
        let mut editor = create_test_editor();
        editor.apply_page_redactions(0).unwrap();
        editor.unmark_page_for_redaction(0);
        assert!(!editor.is_page_marked_for_redaction(0));
    }

    // =========================================================================
    // Image modification methods
    // =========================================================================

    #[test]
    fn test_reposition_image_valid() {
        let mut editor = create_test_editor();
        let result = editor.reposition_image(0, "Im1", 100.0, 200.0);
        assert!(result.is_ok());
        assert!(editor.is_modified());
        assert!(editor.has_image_modifications(0));
    }

    #[test]
    fn test_reposition_image_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor.reposition_image(99, "Im1", 100.0, 200.0).is_err());
    }

    #[test]
    fn test_resize_image_valid() {
        let mut editor = create_test_editor();
        let result = editor.resize_image(0, "Im1", 300.0, 200.0);
        assert!(result.is_ok());
        assert!(editor.has_image_modifications(0));
    }

    #[test]
    fn test_resize_image_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor.resize_image(99, "Im1", 300.0, 200.0).is_err());
    }

    #[test]
    fn test_set_image_bounds_valid() {
        let mut editor = create_test_editor();
        let result = editor.set_image_bounds(0, "Im1", 10.0, 20.0, 300.0, 200.0);
        assert!(result.is_ok());
    }

    #[test]
    fn test_set_image_bounds_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor
            .set_image_bounds(99, "Im1", 10.0, 20.0, 300.0, 200.0)
            .is_err());
    }

    #[test]
    fn test_clear_image_modifications() {
        let mut editor = create_test_editor();
        editor.reposition_image(0, "Im1", 10.0, 20.0).unwrap();
        assert!(editor.has_image_modifications(0));
        editor.clear_image_modifications(0);
        assert!(!editor.has_image_modifications(0));
    }

    #[test]
    fn test_has_image_modifications_empty() {
        let editor = create_test_editor();
        assert!(!editor.has_image_modifications(0));
        assert!(!editor.has_image_modifications(99));
    }

    // =========================================================================
    // Embedded files
    // =========================================================================

    #[test]
    fn test_embed_file() {
        let mut editor = create_test_editor();
        let result = editor.embed_file("test.txt", b"Hello World".to_vec());
        assert!(result.is_ok());
        assert!(editor.is_modified());
        assert_eq!(editor.pending_embedded_files().len(), 1);
    }

    #[test]
    fn test_embed_file_multiple() {
        let mut editor = create_test_editor();
        editor.embed_file("a.txt", b"AAA".to_vec()).unwrap();
        editor.embed_file("b.txt", b"BBB".to_vec()).unwrap();
        assert_eq!(editor.pending_embedded_files().len(), 2);
    }

    #[test]
    fn test_clear_embedded_files() {
        let mut editor = create_test_editor();
        editor.embed_file("a.txt", b"AAA".to_vec()).unwrap();
        assert_eq!(editor.pending_embedded_files().len(), 1);
        editor.clear_embedded_files();
        assert!(editor.pending_embedded_files().is_empty());
    }

    // =========================================================================
    // set_page_rotation and rotate_page_by
    // =========================================================================

    #[test]
    fn test_set_page_rotation_valid_values() {
        let mut editor = create_test_editor();
        for &deg in &[0, 90, 180, 270] {
            assert!(editor.set_page_rotation(0, deg).is_ok());
        }
    }

    #[test]
    fn test_set_page_rotation_invalid_values() {
        let mut editor = create_test_editor();
        assert!(editor.set_page_rotation(0, 45).is_err());
        assert!(editor.set_page_rotation(0, 360).is_err());
        assert!(editor.set_page_rotation(0, -90).is_err());
    }

    #[test]
    fn test_set_page_rotation_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor.set_page_rotation(99, 90).is_err());
    }

    #[test]
    fn test_set_page_media_box_valid() {
        let mut editor = create_test_editor();
        let result = editor.set_page_media_box(0, [0.0, 0.0, 500.0, 700.0]);
        assert!(result.is_ok());
        assert!(editor.is_modified());
    }

    #[test]
    fn test_set_page_media_box_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor
            .set_page_media_box(99, [0.0, 0.0, 500.0, 700.0])
            .is_err());
    }

    #[test]
    fn test_set_page_crop_box_valid() {
        let mut editor = create_test_editor();
        let result = editor.set_page_crop_box(0, [10.0, 10.0, 602.0, 782.0]);
        assert!(result.is_ok());
        assert!(editor.is_modified());
    }

    #[test]
    fn test_set_page_crop_box_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor
            .set_page_crop_box(99, [10.0, 10.0, 602.0, 782.0])
            .is_err());
    }

    // =========================================================================
    // EditableDocument trait: page_count, set_info, get_info
    // =========================================================================

    #[test]
    fn test_editable_page_count() {
        let mut editor = create_test_editor();
        assert_eq!(DocumentEditor::page_count(&mut editor).unwrap(), 1);
    }

    /// The deprecated trait, until its removal, calls the editor's own methods.
    #[test]
    #[allow(deprecated)]
    fn test_the_deprecated_editing_trait_calls_the_editor_methods() {
        let mut editor = create_test_editor();
        assert_eq!(EditableDocument::page_count(&mut editor).unwrap(), 1);
        let copy = EditableDocument::duplicate_page(&mut editor, 0).unwrap();
        assert_eq!(DocumentEditor::page_count(&mut editor).unwrap(), 2);
        EditableDocument::remove_page(&mut editor, copy).unwrap();
        assert_eq!(DocumentEditor::page_count(&mut editor).unwrap(), 1);
    }

    #[test]
    fn test_editable_set_info() {
        let mut editor = create_test_editor();
        let info = DocumentInfo::new().title("SetInfo Test");
        DocumentEditor::set_info(&mut editor, info).unwrap();
        assert!(editor.is_modified());

        let retrieved = DocumentEditor::get_info(&mut editor).unwrap();
        assert_eq!(retrieved.title, Some("SetInfo Test".to_string()));
    }

    #[test]
    fn test_editable_get_info_returns_modified() {
        let mut editor = create_test_editor();

        // Set info via the trait
        let info = DocumentInfo::new()
            .title("Modified Title")
            .author("Modified Author");
        DocumentEditor::set_info(&mut editor, info).unwrap();

        // Get should return the modified version
        let result = DocumentEditor::get_info(&mut editor).unwrap();
        assert_eq!(result.title, Some("Modified Title".to_string()));
        assert_eq!(result.author, Some("Modified Author".to_string()));
    }

    // =========================================================================
    // set_page_content - error path
    // =========================================================================

    #[test]
    fn test_set_page_content_out_of_range() {
        let mut editor = create_test_editor();
        let content = StructureElement::default();
        let result = editor.set_page_content(99, content);
        assert!(result.is_err());
    }

    #[test]
    fn test_set_page_content_valid() {
        let mut editor = create_test_editor();
        let content = StructureElement {
            structure_type: "Document".to_string(),
            bbox: crate::geometry::Rect::new(0.0, 0.0, 612.0, 792.0),
            children: Vec::new(),
            reading_order: Some(0),
            alt_text: None,
            language: None,
        };
        let result = editor.set_page_content(0, content);
        assert!(result.is_ok());
        assert!(editor.is_modified());
        assert!(editor.structure_modified);
        assert!(editor.modified_content.contains_key(&0));
    }

    // =========================================================================
    // Annotations query methods
    // =========================================================================

    #[test]
    fn test_has_modified_annotations_false() {
        let editor = create_test_editor();
        assert!(!editor.has_modified_annotations(0));
    }

    #[test]
    fn test_get_page_annotations_none() {
        let editor = create_test_editor();
        assert!(editor.get_page_annotations(0).is_none());
    }

    // =========================================================================
    // rewrite_content_stream_with_image_mods
    // =========================================================================

    #[test]
    fn test_rewrite_content_stream_no_mods() {
        let editor = create_test_editor();
        let content = b"q\n100 0 0 50 10 20 cm\n/Im1 Do\nQ\n";
        let mods = HashMap::new(); // empty modifications
        let result = editor
            .rewrite_content_stream_with_image_mods(content, &mods)
            .unwrap();
        let s = String::from_utf8(result).unwrap();
        // Should preserve the cm operator as-is
        assert!(s.contains("cm\n"));
        assert!(s.contains("/Im1 Do\n"));
    }

    #[test]
    fn test_rewrite_content_stream_with_position_mod() {
        let editor = create_test_editor();
        let content = b"q\n100 0 0 50 10 20 cm\n/Im1 Do\nQ\n";
        let mut mods = HashMap::new();
        mods.insert(
            "Im1".to_string(),
            ImageModification {
                x: Some(200.0),
                y: Some(300.0),
                width: None,
                height: None,
            },
        );
        let result = editor
            .rewrite_content_stream_with_image_mods(content, &mods)
            .unwrap();
        let s = String::from_utf8(result).unwrap();
        // The e and f values (position) should be modified
        assert!(s.contains("200.0"));
        assert!(s.contains("300.0"));
    }

    #[test]
    fn test_rewrite_content_stream_with_size_mod() {
        let editor = create_test_editor();
        let content = b"q\n100 0 0 50 10 20 cm\n/Im1 Do\nQ\n";
        let mut mods = HashMap::new();
        mods.insert(
            "Im1".to_string(),
            ImageModification {
                x: None,
                y: None,
                width: Some(400.0),
                height: Some(300.0),
            },
        );
        let result = editor
            .rewrite_content_stream_with_image_mods(content, &mods)
            .unwrap();
        let s = String::from_utf8(result).unwrap();
        // The a and d values (size) should be modified
        assert!(s.contains("400.0"));
        assert!(s.contains("300.0"));
    }

    // =========================================================================
    // Open with non-existent file
    // =========================================================================

    #[test]
    fn test_open_nonexistent_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let result = DocumentEditor::open(dir.path().join("missing.pdf"));
        assert!(result.is_err());
    }

    // =========================================================================
    // EditableDocument trait: remove_page, move_page, duplicate_page
    // =========================================================================

    /// Helper that creates a test editor with N pages (using a multi-page minimal PDF).
    #[test]
    fn test_stage_field_removal_updates_fields_and_annots() {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 5 0 R] >> >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Annots [4 0 R 5 0 R] >>",
            "<< /FT /Tx /T (a) /Type /Annot /Subtype /Widget /Rect [0 0 10 10] >>",
            "<< /FT /Tx /T (b) /Type /Annot /Subtype /Widget /Rect [0 20 10 30] >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        editor.stage_field_removal(ObjectRef::new(4, 0)).unwrap();
        let refs = |o: &Object| -> Vec<u32> {
            o.as_array()
                .unwrap()
                .iter()
                .filter_map(|r| r.as_reference().map(|r| r.id))
                .collect()
        };
        let page = editor.modified_objects.get(&3).expect("page staged");
        assert_eq!(refs(page.as_dict().unwrap().get("Annots").unwrap()), vec![5]);
        let catalog = editor.modified_objects.get(&1).expect("catalog staged");
        let form = catalog.as_dict().unwrap().get("AcroForm").unwrap();
        assert_eq!(refs(form.as_dict().unwrap().get("Fields").unwrap()), vec![5]);
    }

    #[test]
    fn test_current_acroform_reads_inline_indirect_and_staged() {
        let pdf = |catalog: &str| {
            let objects = [
                catalog.to_string(),
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
                "<< /Fields [] /SigFlags 1 >>".to_string(),
            ];
            let mut pdf = b"%PDF-1.7\n".to_vec();
            let mut offsets = Vec::new();
            for (i, o) in objects.iter().enumerate() {
                offsets.push(pdf.len());
                pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
            }
            let xref = pdf.len();
            pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
            for off in &offsets {
                pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
            pdf.extend_from_slice(
                format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                    .as_bytes(),
            );
            DocumentEditor::from_bytes(pdf).unwrap()
        };
        let inline = pdf("<< /Type /Catalog /Pages 2 0 R /AcroForm << /SigFlags 2 >> >>");
        assert_eq!(inline.current_acroform().unwrap().get("SigFlags"), Some(&Object::Integer(2)));
        let mut indirect = pdf("<< /Type /Catalog /Pages 2 0 R /AcroForm 4 0 R >>");
        assert_eq!(indirect.current_acroform().unwrap().get("SigFlags"), Some(&Object::Integer(1)));
        let mut staged = HashMap::new();
        staged.insert("SigFlags".to_string(), Object::Integer(3));
        indirect
            .modified_objects
            .insert(4, Object::Dictionary(staged));
        assert_eq!(indirect.current_acroform().unwrap().get("SigFlags"), Some(&Object::Integer(3)));
        assert!(pdf("<< /Type /Catalog /Pages 2 0 R >>")
            .current_acroform()
            .is_none());
    }

    #[test]
    fn test_append_page_contents_handles_every_shape() {
        let mut editor = create_multi_page_editor(1);
        let r = |id| Object::Reference(ObjectRef::new(id, 0));
        let overlay = ObjectRef::new(90, 0);
        let appended = |editor: &DocumentEditor, contents: Option<Object>| {
            let mut page = HashMap::new();
            if let Some(c) = contents {
                page.insert("Contents".to_string(), c);
            }
            editor.append_page_contents(&mut page, overlay);
            page.remove("Contents").unwrap()
        };
        assert_eq!(appended(&editor, None), r(90));
        assert_eq!(appended(&editor, Some(r(7))), Object::Array(vec![r(7), r(90)]));
        assert_eq!(
            appended(&editor, Some(Object::Array(vec![r(7)]))),
            Object::Array(vec![r(7), r(90)])
        );
        // A reference to an array of streams is spliced, not nested.
        editor
            .modified_objects
            .insert(80, Object::Array(vec![r(7), r(8)]));
        assert_eq!(appended(&editor, Some(r(80))), Object::Array(vec![r(7), r(8), r(90)]));
    }

    #[test]
    fn test_merged_page_fields_climb_to_roots_and_drop_absent_kids() {
        let r = |id| Object::Reference(ObjectRef::new(id, 0));
        let dict = |entries: Vec<(&str, Object)>| {
            Object::Dictionary(
                entries
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect(),
            )
        };
        let widget = |parent, page: Object| {
            dict(vec![
                ("Subtype", Object::Name("Widget".into())),
                ("Parent", r(parent)),
                ("P", page),
            ])
        };
        let mut collected = vec![
            (
                10,
                dict(vec![
                    ("T", Object::String(b"root".to_vec())),
                    ("Kids", Object::Array(vec![r(11)])),
                ]),
            ),
            (
                11,
                dict(vec![
                    ("Parent", r(10)),
                    ("Kids", Object::Array(vec![r(12), r(13)])),
                ]),
            ),
            (12, widget(11, r(1))),
            // Its page was not imported.
            (13, widget(11, Object::Null)),
        ];
        let page = dict(vec![("Annots", Object::Array(vec![r(12)]))]);
        let roots = DocumentEditor::merged_page_fields(&page, &mut collected);
        assert_eq!(roots, vec![ObjectRef::new(10, 0)]);
        let kids = collected[1]
            .1
            .as_dict()
            .unwrap()
            .get("Kids")
            .unwrap()
            .clone();
        assert_eq!(kids, Object::Array(vec![r(12)]));
    }

    #[test]
    fn test_prune_outline_relinks_and_recounts() {
        // Outline: A (page 1) with open children A1 (page 2) and A2 (page
        // 1); B (page 2) with no children. Page 2 (object 4) is removed.
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>",
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
            "<< /Type /Outlines /First 6 0 R /Last 9 0 R /Count 4 >>",
            "<< /Title (A) /Parent 5 0 R /Next 9 0 R /First 7 0 R /Last 8 0 R /Count 2 \
             /Dest [3 0 R /Fit] >>",
            "<< /Title (A1) /Parent 6 0 R /Next 8 0 R /Dest [4 0 R /Fit] >>",
            "<< /Title (A2) /Parent 6 0 R /Prev 7 0 R /Dest [3 0 R /Fit] >>",
            "<< /Title (B) /Parent 5 0 R /Prev 6 0 R /Dest [4 0 R /Fit] >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 10\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 10 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        let removed: HashSet<u32> = [4].into_iter().collect();
        let visible = editor
            .prune_outline(ObjectRef::new(5, 0), &removed, &HashMap::new(), 0, &mut HashSet::new())
            .unwrap();
        // A and its one remaining child.
        assert_eq!(visible, 2);
        let get = |id: u32| editor.current_object(ObjectRef::new(id, 0)).unwrap();
        let d = |o: Object| o.as_dict().unwrap().clone();
        let root = d(get(5));
        assert_eq!(root.get("First"), Some(&Object::Reference(ObjectRef::new(6, 0))));
        assert_eq!(root.get("Last"), Some(&Object::Reference(ObjectRef::new(6, 0))));
        assert_eq!(root.get("Count"), Some(&Object::Integer(2)));
        let a = d(get(6));
        assert!(!a.contains_key("Next"));
        assert_eq!(a.get("First"), Some(&Object::Reference(ObjectRef::new(8, 0))));
        assert_eq!(a.get("Count"), Some(&Object::Integer(1)));
        assert!(!d(get(8)).contains_key("Prev"));
    }

    #[test]
    fn test_prune_outline_visits_a_shared_subtree_once() {
        // Items 6..=45 are siblings, each naming item 46 as its child; 46 is
        // its own child. Without a shared visited set the walk would follow
        // the cycle and repeat the subtree for every sibling.
        let mut objects: Vec<String> = vec![
            "<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".into(),
            "<< /Type /Outlines /First 6 0 R /Last 45 0 R >>".into(),
        ];
        for id in 6..=45 {
            let next = if id < 45 {
                format!("/Next {} 0 R", id + 1)
            } else {
                String::new()
            };
            objects.push(format!(
                "<< /Title (x) /Parent 5 0 R {next} /First 46 0 R /Last 46 0 R /Count 1 \
                 /Dest [3 0 R /Fit] >>"
            ));
        }
        objects.push(
            "<< /Title (loop) /First 46 0 R /Last 46 0 R /Count 1 /Dest [4 0 R /Fit] >>".into(),
        );
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        let removed: HashSet<u32> = [4].into_iter().collect();
        let mut visited = HashSet::new();
        editor
            .prune_outline(ObjectRef::new(5, 0), &removed, &HashMap::new(), 0, &mut visited)
            .unwrap();
        // The root, forty siblings and the shared item, each once.
        assert_eq!(visited.len(), 42);
    }

    #[test]
    fn test_merged_pages_have_no_source_page() {
        let mut editor = create_multi_page_editor(3);
        editor.remove_page(0).unwrap();
        editor.duplicate_page(0).unwrap();
        // Output pages: source 1, source 2, then the duplicate.
        assert_eq!(editor.merged_slot(1), None);
        assert_eq!(editor.merged_slot(2), Some(0));
        assert_eq!(editor.source_page_of(1).unwrap(), 2);
        assert!(editor.source_page_of(2).is_err());
        editor.set_page_rotation(2, 180).unwrap();
        assert_eq!(editor.get_page_rotation(2).unwrap(), 180);
        assert_eq!(editor.get_page_rotation(1).unwrap(), 0);
    }

    #[test]
    fn test_choice_option_indices() {
        let st = |v: &str| Object::String(v.as_bytes().to_vec());
        let plain = vec![st("A"), st("B"), st("C")];
        assert_eq!(choice_option_indices(&plain, &st("C")), vec![2]);
        assert_eq!(
            choice_option_indices(&plain, &Object::Array(vec![st("C"), st("A")])),
            vec![0, 2]
        );
        assert!(choice_option_indices(&plain, &st("Z")).is_empty());
        let pairs = vec![
            Object::Array(vec![st("a"), st("Apple")]),
            Object::Array(vec![st("b"), st("Banana")]),
        ];
        assert_eq!(choice_option_indices(&pairs, &st("b")), vec![1]);
        assert!(choice_option_indices(&pairs, &st("Banana")).is_empty());
    }

    #[test]
    fn test_merged_page_layers_carry_the_default_state() {
        let doc = |d: &str| {
            let objects = [
                format!("<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [4 0 R 5 0 R 6 0 R] /D {d} >> >>"),
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>".to_string(),
                "<< /Type /OCG /Name (a) >>".to_string(),
                "<< /Type /OCG /Name (b) >>".to_string(),
                "<< /Type /OCG /Name (c) >>".to_string(),
            ];
            let mut pdf = b"%PDF-1.7\n".to_vec();
            let mut offsets = Vec::new();
            for (i, o) in objects.iter().enumerate() {
                offsets.push(pdf.len());
                pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
            }
            let xref = pdf.len();
            pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
            for off in &offsets {
                pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
            }
            pdf.extend_from_slice(
                format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                    .as_bytes(),
            );
            PdfDocument::from_bytes(pdf).unwrap()
        };
        // Groups 4 and 5 were imported as 40 and 50; 6 was not.
        let id_map: HashMap<u32, u32> = [(4, 40), (5, 50)].into_iter().collect();
        let layers = DocumentEditor::merged_page_layers(&doc("<< /OFF [5 0 R] >>"), &id_map);
        assert_eq!(
            layers,
            vec![
                (ObjectRef::new(40, 0), false),
                (ObjectRef::new(50, 0), true)
            ]
        );
        let layers =
            DocumentEditor::merged_page_layers(&doc("<< /BaseState /OFF /ON [4 0 R] >>"), &id_map);
        assert_eq!(
            layers,
            vec![
                (ObjectRef::new(40, 0), false),
                (ObjectRef::new(50, 0), true)
            ]
        );
    }

    #[test]
    fn test_edits_a_page_with_piece_info() {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /PieceInfo << /A << /LastModified (D:2020) >> >> >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
        assert!(!editor.edits_a_page_with_piece_info());
        editor.erase_region(0, [0.0, 0.0, 1.0, 1.0]).unwrap();
        assert!(!editor.edits_a_page_with_piece_info(), "page 0 has no /PieceInfo");
        editor.erase_region(1, [0.0, 0.0, 1.0, 1.0]).unwrap();
        assert!(editor.edits_a_page_with_piece_info());
    }

    #[test]
    fn test_output_source_indices_follow_removals() {
        let mut editor = create_multi_page_editor(4);
        assert_eq!(editor.output_source_indices(), vec![0, 1, 2, 3]);
        editor.remove_page(1).unwrap();
        assert_eq!(editor.output_source_indices(), vec![0, 2, 3]);
        editor.apply_all_redactions().unwrap();
        let mut marked: Vec<usize> = editor.apply_redactions_pages.iter().copied().collect();
        marked.sort_unstable();
        assert_eq!(marked, vec![0, 2, 3]);
    }

    fn create_multi_page_editor(n: usize) -> DocumentEditor {
        // Build a minimal PDF with n pages
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");

        // Object 1: Catalog
        let catalog_offset = pdf.len();
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

        // Build Kids array
        let mut kids = String::from("[");
        for i in 0..n {
            if i > 0 {
                kids.push(' ');
            }
            kids.push_str(&format!("{} 0 R", i + 3));
        }
        kids.push(']');

        // Object 2: Pages
        let pages_offset = pdf.len();
        let pages_str =
            format!("2 0 obj\n<< /Type /Pages /Kids {} /Count {} >>\nendobj\n", kids, n);
        pdf.extend_from_slice(pages_str.as_bytes());

        // Page objects
        let mut page_offsets = Vec::new();
        for i in 0..n {
            page_offsets.push(pdf.len());
            let page_str = format!(
                "{} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n",
                i + 3
            );
            pdf.extend_from_slice(page_str.as_bytes());
        }

        // xref
        let xref_offset = pdf.len();
        let total_objects = n + 3;
        pdf.extend_from_slice(format!("xref\n0 {}\n", total_objects).as_bytes());
        pdf.extend_from_slice(b"0000000000 65535 f \n");
        pdf.extend_from_slice(format!("{:010} 00000 n \n", catalog_offset).as_bytes());
        pdf.extend_from_slice(format!("{:010} 00000 n \n", pages_offset).as_bytes());
        for offset in &page_offsets {
            pdf.extend_from_slice(format!("{:010} 00000 n \n", offset).as_bytes());
        }

        // trailer
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
                total_objects, xref_offset
            )
            .as_bytes(),
        );

        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir()
            .join(format!("pdf_oxide_multipage_test_{}_{id}.pdf", std::process::id()));
        std::fs::write(&tmp, &pdf).unwrap();
        let editor = DocumentEditor::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        editor
    }

    #[test]
    fn test_remove_page_valid() {
        let mut editor = create_multi_page_editor(3);
        assert_eq!(editor.current_page_count(), 3);
        editor.remove_page(1).unwrap();
        assert_eq!(editor.current_page_count(), 2);
        assert!(editor.is_modified());
    }

    #[test]
    fn test_remove_page_out_of_range() {
        let mut editor = create_multi_page_editor(2);
        assert!(editor.remove_page(5).is_err());
    }

    #[test]
    fn test_move_page_valid() {
        let mut editor = create_multi_page_editor(3);
        editor.move_page(0, 2).unwrap();
        assert!(editor.is_modified());
        // Page order should be rearranged
        assert_eq!(editor.page_order, vec![1, 2, 0]);
    }

    #[test]
    fn test_move_page_out_of_range() {
        let mut editor = create_multi_page_editor(2);
        assert!(editor.move_page(0, 5).is_err());
        assert!(editor.move_page(5, 0).is_err());
    }

    #[test]
    fn test_duplicate_page_valid() {
        let mut editor = create_multi_page_editor(2);
        let new_idx = editor.duplicate_page(0).unwrap();
        assert_eq!(new_idx, 2); // Was 2 pages, new one is at index 2
        assert_eq!(editor.current_page_count(), 3);
        assert!(editor.is_modified());
    }

    #[test]
    fn test_duplicate_page_out_of_range() {
        let mut editor = create_multi_page_editor(2);
        assert!(editor.duplicate_page(5).is_err());
    }

    // =========================================================================
    // get_page_info
    // =========================================================================

    #[test]
    fn test_get_page_info_valid() {
        let mut editor = create_test_editor();
        let info = editor.get_page_info(0).unwrap();
        assert_eq!(info.index, 0);
        assert_eq!(info.width, 612.0);
        assert_eq!(info.height, 792.0);
        assert_eq!(info.rotation, 0);
    }

    #[test]
    fn test_get_page_info_out_of_range() {
        let mut editor = create_test_editor();
        assert!(editor.get_page_info(99).is_err());
    }

    // =========================================================================
    // extract_pages error
    // =========================================================================

    #[test]
    fn test_extract_pages_works() {
        let mut editor = create_test_editor();
        let out = std::env::temp_dir().join("pdf_oxide_extract_test.pdf");
        let result = editor.extract_pages(&[0], &out);
        let _ = std::fs::remove_file(&out);
        assert!(result.is_ok());
    }

    #[test]
    fn test_extract_pages_out_of_range() {
        let mut editor = create_test_editor();
        let out = std::env::temp_dir().join("pdf_oxide_extract_oob.pdf");
        let result = editor.extract_pages(&[99], &out);
        assert!(result.is_err());
    }

    /// Sequential chunked extraction — mirrors an earlier report's S3-Lambda
    /// workflow: open once, extract non-overlapping page ranges in turn,
    /// each call must (a) succeed, (b) leave the source observably
    /// unchanged, (c) produce a PDF whose page count matches the slice.
    #[test]
    fn test_extract_pages_chunked_sequential() {
        let mut editor = create_multi_page_editor(10);
        let original_count = editor.current_page_count();

        for (start, end) in [(0, 3), (3, 6), (6, 10)] {
            let pages: Vec<usize> = (start..end).collect();
            let bytes = editor.extract_pages_to_bytes(&pages).unwrap();
            assert!(!bytes.is_empty());

            // Source document must be unchanged after each call.
            assert_eq!(
                editor.current_page_count(),
                original_count,
                "source page count changed after chunk {start}..{end}"
            );

            // Round-trip the chunk and verify its page count.
            let mut chunk = DocumentEditor::from_bytes(bytes).unwrap();
            assert_eq!(chunk.page_count().unwrap(), end - start);
        }
    }

    /// Out-of-order page selection (non-sequential indices).
    #[test]
    fn test_extract_pages_non_sequential() {
        let mut editor = create_multi_page_editor(5);
        let bytes = editor.extract_pages_to_bytes(&[3, 0, 4]).unwrap();
        let mut chunk = DocumentEditor::from_bytes(bytes).unwrap();
        assert_eq!(chunk.page_count().unwrap(), 3);
    }

    /// Batch extraction (Option A). Each output independently
    /// reopens with the right page count.
    #[test]
    fn test_extract_page_ranges_to_bytes_batch() {
        let mut editor = create_multi_page_editor(10);
        let chunks = editor
            .extract_page_ranges_to_bytes(&[(0, 3), (3, 6), (6, 10)])
            .unwrap();
        assert_eq!(chunks.len(), 3);
        for (i, bytes) in chunks.into_iter().enumerate() {
            let mut chunk = DocumentEditor::from_bytes(bytes).unwrap();
            let expected = match i {
                0 => 3,
                1 => 3,
                _ => 4,
            };
            assert_eq!(chunk.page_count().unwrap(), expected);
        }
    }

    /// In-place selection (Option B). After `select_pages`, the
    /// document has only the listed pages; subsequent `save_to_bytes` round-
    /// trips with the same count.
    #[test]
    fn test_select_pages_in_place() {
        let mut editor = create_multi_page_editor(5);
        editor.select_pages(&[1, 3, 4]).unwrap();
        assert_eq!(editor.current_page_count(), 3);
        let bytes = editor.save_to_bytes().unwrap();
        let mut reopened = DocumentEditor::from_bytes(bytes).unwrap();
        assert_eq!(reopened.page_count().unwrap(), 3);
    }

    /// `select_pages` validates indices.
    #[test]
    fn test_select_pages_out_of_range() {
        let mut editor = create_multi_page_editor(3);
        let result = editor.select_pages(&[5]);
        assert!(result.is_err());
    }

    /// A page listed twice is refused and the selection left as it was: one
    /// page object cannot stand twice in the page tree.
    #[test]
    fn test_selecting_a_page_twice_is_refused_and_changes_nothing() {
        let mut editor = create_multi_page_editor(3);
        assert!(editor.select_pages(&[1, 0, 1]).is_err());
        assert_eq!(editor.current_page_count(), 3);
    }

    // =========================================================================
    // rotate_page_by normalization
    // =========================================================================

    #[test]
    fn test_rotate_page_by_normalization() {
        let mut editor = create_test_editor();

        // Start at 0, rotate by 90
        editor.rotate_page_by(0, 90).unwrap();
        assert_eq!(editor.get_page_rotation(0).unwrap(), 90);

        // Rotate by another 90 -> 180
        editor.rotate_page_by(0, 90).unwrap();
        assert_eq!(editor.get_page_rotation(0).unwrap(), 180);

        // Rotate by another 90 -> 270
        editor.rotate_page_by(0, 90).unwrap();
        assert_eq!(editor.get_page_rotation(0).unwrap(), 270);

        // Rotate by another 90 -> 360 -> normalized to 0
        editor.rotate_page_by(0, 90).unwrap();
        assert_eq!(editor.get_page_rotation(0).unwrap(), 0);
    }

    #[test]
    fn test_rotate_all_pages() {
        let mut editor = create_multi_page_editor(3);
        editor.rotate_all_pages(90).unwrap();

        for i in 0..3 {
            assert_eq!(editor.get_page_rotation(i).unwrap(), 90);
        }
    }

    // =========================================================================
    // crop_margins
    // =========================================================================

    #[test]
    fn test_crop_margins() {
        let mut editor = create_test_editor();
        editor.crop_margins(72.0, 72.0, 72.0, 72.0).unwrap();

        // Should have set crop box for page 0
        let props = editor.modified_page_props.get(&0).unwrap();
        let crop = props.crop_box.unwrap();
        assert!((crop[0] - 72.0).abs() < 0.01); // left margin
        assert!((crop[1] - 72.0).abs() < 0.01); // bottom margin
        assert!((crop[2] - 540.0).abs() < 0.01); // 612 - 72
        assert!((crop[3] - 720.0).abs() < 0.01); // 792 - 72
    }

    // =========================================================================
    // next_free_object_id
    // =========================================================================

    #[test]
    fn test_next_free_object_id() {
        let editor = create_test_editor();
        // Our minimal PDF has /Size 4 in the trailer: objects 1-3, so 4 is free.
        let next = DocumentEditor::next_free_object_id(&editor.source);
        assert_eq!(next, 4);
    }

    // =========================================================================
    // Operator: MoveTo, LineTo, Tm, TD
    // =========================================================================

    #[test]
    fn test_serialize_operator_move_to() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::MoveTo { x: 10.0, y: 20.0 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("m\n"));
    }

    #[test]
    fn test_serialize_operator_line_to() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::LineTo { x: 100.0, y: 200.0 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("l\n"));
    }

    #[test]
    fn test_serialize_operator_tm() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::Tm {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
                e: 72.0,
                f: 700.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("Tm\n"));
    }

    #[test]
    fn test_serialize_operator_big_td() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::TD { tx: 0.0, ty: -14.0 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("TD\n"));
    }

    #[test]
    fn test_serialize_operator_set_line_cap() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetLineCap { cap_style: 1 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("J\n"));
    }

    #[test]
    fn test_serialize_operator_set_line_join() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetLineJoin { join_style: 2 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("j\n"));
    }

    #[test]
    fn test_serialize_operator_set_miter_limit() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetMiterLimit { limit: 10.0 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("M\n"));
    }

    #[test]
    fn test_serialize_operator_set_flatness() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetFlatness { tolerance: 50.0 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("i\n"));
    }

    #[test]
    fn test_serialize_operator_set_stroke_cmyk() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetStrokeCmyk {
                c: 0.0,
                m: 1.0,
                y: 0.5,
                k: 0.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("K\n"));
    }

    #[test]
    fn test_serialize_operator_set_stroke_rgb() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetStrokeRgb {
                r: 0.0,
                g: 0.5,
                b: 1.0,
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("RG\n"));
    }

    #[test]
    fn test_serialize_operator_set_fill_gray() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::SetFillGray { gray: 0.75 },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.ends_with("g\n"));
    }

    #[test]
    fn test_serialize_operator_begin_marked_content_dict() {
        let editor = create_test_editor();
        let mut output = Vec::new();
        editor.serialize_operator(
            &mut output,
            &crate::content::operators::Operator::BeginMarkedContentDict {
                tag: "Span".to_string(),
                properties: Box::new(Object::Name("MC0".to_string())),
            },
        );
        let s = String::from_utf8(output).unwrap();
        assert!(s.contains("/Span"));
        assert!(s.contains("/MC0"));
        assert!(s.ends_with("BDC\n"));
    }

    // =========================================================================
    // CLI merge creates blank documents
    // =========================================================================

    #[test]
    fn test_merge_from_bytes_preserves_content() {
        // Create two PDFs with distinct text content
        let pdf1_bytes = crate::api::Pdf::from_text("Hello from document one")
            .unwrap()
            .into_bytes();
        let pdf2_bytes = crate::api::Pdf::from_text("Goodbye from document two")
            .unwrap()
            .into_bytes();

        // Merge pdf2 into pdf1
        let mut editor = DocumentEditor::from_bytes(pdf1_bytes).unwrap();
        let merged_count = editor.merge_from_bytes(&pdf2_bytes).unwrap();
        assert_eq!(merged_count, 1, "should report 1 page merged");

        let result_bytes = editor.save_to_bytes().unwrap();

        // Open the merged result and verify both pages have content
        let mut merged_doc = crate::document::PdfDocument::from_bytes(result_bytes).unwrap();
        assert_eq!(merged_doc.page_count().unwrap(), 2, "merged PDF should have 2 pages");

        // Extract text from page 1 (original)
        let text1 = merged_doc.extract_text(0).unwrap();
        assert!(
            text1.contains("Hello from document one"),
            "Page 1 should contain original text, got: {:?}",
            text1
        );

        // Extract text from page 2 (merged)
        let text2 = merged_doc.extract_text(1).unwrap();
        assert!(
            text2.contains("Goodbye from document two"),
            "Page 2 should contain merged text, got: {:?}",
            text2
        );
    }

    #[test]
    fn test_merge_multiple_pages() {
        // Create PDFs with different content
        let pdf1_bytes = crate::api::Pdf::from_text("First").unwrap().into_bytes();
        let pdf2_bytes = crate::api::Pdf::from_text("Second").unwrap().into_bytes();
        let pdf3_bytes = crate::api::Pdf::from_text("Third").unwrap().into_bytes();

        let mut editor = DocumentEditor::from_bytes(pdf1_bytes).unwrap();
        editor.merge_from_bytes(&pdf2_bytes).unwrap();
        editor.merge_from_bytes(&pdf3_bytes).unwrap();

        let result_bytes = editor.save_to_bytes().unwrap();

        let mut merged_doc = crate::document::PdfDocument::from_bytes(result_bytes).unwrap();
        assert_eq!(merged_doc.page_count().unwrap(), 3, "merged PDF should have 3 pages");

        let text1 = merged_doc.extract_text(0).unwrap();
        let text2 = merged_doc.extract_text(1).unwrap();
        let text3 = merged_doc.extract_text(2).unwrap();

        assert!(text1.contains("First"), "Page 1 text: {:?}", text1);
        assert!(text2.contains("Second"), "Page 2 text: {:?}", text2);
        assert!(text3.contains("Third"), "Page 3 text: {:?}", text3);
    }

    /// Every leaf page object of `doc`'s page tree is listed once, and each
    /// one's `/Parent` names a page tree node: a repeated page must be a page
    /// object of its own, not the same object named twice in `/Kids`.
    fn assert_pages_are_distinct_objects(doc: &crate::document::PdfDocument) {
        let refs = doc.all_page_refs().unwrap();
        let distinct: std::collections::HashSet<ObjectRef> = refs.iter().copied().collect();
        assert_eq!(distinct.len(), refs.len(), "a page object is named twice in /Kids: {refs:?}");
        for r in &refs {
            let page = doc.load_object(*r).unwrap();
            let parent = page
                .as_dict()
                .and_then(|d| d.get("Parent"))
                .and_then(|p| p.as_reference())
                .unwrap_or_else(|| panic!("page {r:?} has no /Parent"));
            let kids = doc
                .load_object(parent)
                .unwrap()
                .as_dict()
                .and_then(|d| d.get("Kids"))
                .and_then(|k| k.as_array())
                .cloned()
                .unwrap_or_default();
            assert!(
                kids.contains(&Object::Reference(*r)),
                "page {r:?} names {parent:?} as /Parent, which does not list it"
            );
        }
    }

    /// Without merged pages too, a repeated index gives the repeat a page
    /// object of its own, in the requested order, and the editor's own
    /// document is left as it was.
    #[test]
    fn test_extract_pages_writes_a_repeated_page_as_its_own_page_object() {
        let mut editor = DocumentEditor::from_bytes(pages_with_labels_pdf_bytes(3)).unwrap();
        let out = editor.extract_pages_to_bytes(&[2, 0, 2]).unwrap();

        let doc = crate::document::PdfDocument::from_bytes(out).unwrap();
        assert_eq!(doc.page_count().unwrap(), 3);
        for (page, want) in [(0, "P2"), (1, "P0"), (2, "P2")] {
            let got = doc.extract_text(page).unwrap();
            assert!(got.contains(want), "page {page}: want {want:?}, got {got:?}");
        }
        assert_pages_are_distinct_objects(&doc);
        assert_eq!(editor.page_count().unwrap(), 3, "the editor's document is unchanged");
    }

    /// Extracting pages from an editor that holds merged pages writes them in
    /// the order asked for, a repeated index repeating its page as a page
    /// object of its own — the same document the call gives without merged
    /// pages.
    #[test]
    fn test_extract_pages_keeps_the_requested_order_after_a_merge() {
        let texts = ["Alpha page", "Bravo page", "Charlie page"];
        let bytes: Vec<Vec<u8>> = texts
            .iter()
            .map(|t| crate::api::Pdf::from_text(t).unwrap().into_bytes())
            .collect();

        let mut editor = DocumentEditor::from_bytes(bytes[0].clone()).unwrap();
        editor.merge_from_bytes(&bytes[1]).unwrap();
        editor.merge_from_bytes(&bytes[2]).unwrap();
        let out = editor.extract_pages_to_bytes(&[2, 0, 2]).unwrap();

        let doc = crate::document::PdfDocument::from_bytes(out).unwrap();
        assert_eq!(doc.page_count().unwrap(), 3);
        for (page, want) in [(0, "Charlie"), (1, "Alpha"), (2, "Charlie")] {
            let got = doc.extract_text(page).unwrap();
            assert!(got.contains(want), "page {page}: want {want:?}, got {got:?}");
        }
        assert_pages_are_distinct_objects(&doc);
    }

    /// A PDF of `n` pages, page `i` showing the text `P<i>` with Helvetica.
    fn pages_with_labels_pdf_bytes(n: usize) -> Vec<u8> {
        let mut pdf = b"%PDF-1.4\n".to_vec();
        // Objects: 1 catalog, 2 pages, 3 font, then (page, content) pairs.
        let mut offsets = vec![0usize; 4 + 2 * n];
        let kids: Vec<String> = (0..n).map(|i| format!("{} 0 R", 4 + 2 * i)).collect();
        let mut put = |pdf: &mut Vec<u8>, id: usize, body: String| {
            offsets[id] = pdf.len();
            pdf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
        };
        put(&mut pdf, 1, "<< /Type /Catalog /Pages 2 0 R >>".to_string());
        put(&mut pdf, 2, format!("<< /Type /Pages /Kids [{}] /Count {n} >>", kids.join(" ")));
        put(
            &mut pdf,
            3,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_string(),
        );
        for i in 0..n {
            let page_id = 4 + 2 * i;
            let content = format!("BT /F1 12 Tf 72 700 Td (P{i}) Tj ET");
            put(
                &mut pdf,
                page_id,
                format!(
                    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                     /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                    page_id + 1
                ),
            );
            put(
                &mut pdf,
                page_id + 1,
                format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            );
        }
        let xref = pdf.len();
        let size = offsets.len();
        pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets[1..] {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n")
                .as_bytes(),
        );
        pdf
    }

    /// Merging a whole document looks each source page up a bounded number
    /// of times, not once per page for every imported page, and every page
    /// arrives with its own content in order.
    #[test]
    fn test_merging_a_document_looks_up_each_source_page_a_bounded_number_of_times() {
        let n = 40;
        let mut source =
            crate::document::PdfDocument::from_bytes(pages_with_labels_pdf_bytes(n)).unwrap();
        let mut editor = DocumentEditor::from_bytes(pages_with_labels_pdf_bytes(1)).unwrap();
        let before = source
            .page_ref_lookups
            .load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(editor.merge_from_document(&mut source).unwrap(), n);
        let lookups = source
            .page_ref_lookups
            .load(std::sync::atomic::Ordering::Relaxed)
            - before;
        assert!(lookups <= 2 * n, "{lookups} page lookups to merge {n} pages");

        let out =
            crate::document::PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
        assert_eq!(out.page_count().unwrap(), n + 1);
        for i in 0..n {
            let text = out.extract_text(i + 1).unwrap();
            assert_eq!(text.trim(), format!("P{i}"), "merged page {i}");
        }
    }

    /// Regression test: merged PDFs must have extractable text on every page.
    ///
    /// Creates two single-page PDFs with known text content, merges them,
    /// then verifies that extract_text() returns the correct content for
    /// each page of the merged document.
    #[test]
    fn test_merge_text_extractable() {
        let pdf_a = crate::api::Pdf::from_text("Hello from A")
            .unwrap()
            .into_bytes();
        let pdf_b = crate::api::Pdf::from_text("Hello from B")
            .unwrap()
            .into_bytes();

        let mut editor = DocumentEditor::from_bytes(pdf_a).unwrap();
        let pages_merged = editor.merge_from_bytes(&pdf_b).unwrap();
        assert_eq!(pages_merged, 1, "should merge exactly 1 page from B");

        let result = editor.save_to_bytes().unwrap();

        let mut doc = crate::document::PdfDocument::from_bytes(result).unwrap();
        assert_eq!(doc.page_count().unwrap(), 2, "merged PDF must have 2 pages");

        let text_page0 = doc.extract_text(0).unwrap();
        let text_page1 = doc.extract_text(1).unwrap();

        assert!(
            text_page0.contains("Hello from A"),
            "Page 0 should contain 'Hello from A', got: {:?}",
            text_page0
        );
        assert!(
            text_page1.contains("Hello from B"),
            "Page 1 should contain 'Hello from B', got: {:?}",
            text_page1
        );

        // Verify no cross-contamination
        assert!(!text_page0.contains("Hello from B"), "Page 0 should NOT contain text from B");
        assert!(!text_page1.contains("Hello from A"), "Page 1 should NOT contain text from A");
    }

    // =========================================================================
    // Regression: destructive redaction + add_text() interaction on the same
    // page (three related bugs found together — see PR description).
    // =========================================================================

    /// A minimal single-page PDF with two separate text-showing (`Tj`) runs
    /// on one Type1/Helvetica font — unlike `minimal_pdf_bytes()` above,
    /// this page has real extractable text, split into two runs so that
    /// redacting one leaves the other's extraction untouched.
    fn minimal_pdf_with_text_bytes() -> Vec<u8> {
        let content_stream: &[u8] = b"BT\n/F1 12 Tf\n1 0 0 1 100 700 Tm\n(SECRETVALUE) Tj\n\
             1 0 0 1 100 680 Tm\n(public text) Tj\nET\n";
        let mut objs: Vec<Vec<u8>> = Vec::new();
        objs.push(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec());
        objs.push(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_vec());
        objs.push(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
                .to_vec(),
        );
        objs.push(
            [
                format!("4 0 obj\n<< /Length {} >>\nstream\n", content_stream.len()).into_bytes(),
                content_stream.to_vec(),
                b"\nendstream\nendobj\n".to_vec(),
            ]
            .concat(),
        );
        objs.push(
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_vec(),
        );

        let header = b"%PDF-1.4\n".to_vec();
        let mut body = header.clone();
        let mut offsets = vec![0u64];
        let mut pos = header.len() as u64;
        for o in &objs {
            offsets.push(pos);
            body.extend_from_slice(o);
            pos += o.len() as u64;
        }
        let xref_offset = pos;
        let mut xref = format!("xref\n0 {}\n", objs.len() + 1).into_bytes();
        xref.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offsets[1..] {
            xref.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
        }
        let trailer = format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref_offset
        )
        .into_bytes();

        [body, xref, trailer].concat()
    }

    /// Writes `minimal_pdf_with_text_bytes()` to a uniquely-named temp file
    /// and opens it as a `DocumentEditor`, mirroring `create_test_editor()`
    /// above but with real extractable text on the page.
    fn create_test_editor_with_text() -> DocumentEditor {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        let pdf_bytes = minimal_pdf_with_text_bytes();
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir()
            .join(format!("pdf_oxide_redact_addtext_test_{}_{id}.pdf", std::process::id()));
        std::fs::write(&tmp, &pdf_bytes).unwrap();
        let editor = DocumentEditor::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        editor
    }

    /// Bug 1 + bug 2 regression: destructive redaction on a page that also
    /// has `add_text()` overlay additions must not silently drop the added
    /// text (bug 1: `/Contents` was overwritten wholesale instead of
    /// preserving the overlay-additions array entry), and the replacement
    /// text's Base-14 font must be usable without breaking extraction of
    /// unrelated text on the same page (bug 2: the font resource was never
    /// registered in `/Resources/Font`).
    #[test]
    fn destructive_redaction_preserves_add_text_overlay() {
        let mut editor = create_test_editor_with_text();

        // Locate "SECRETVALUE" and redact it destructively.
        let bbox = {
            let pe = editor.page_editor(0).unwrap();
            let matches = pe.page.find_text_containing("SECRETVALUE");
            assert_eq!(matches.len(), 1, "expected exactly one match for SECRETVALUE");
            matches[0].bbox()
        };
        let rect = [bbox.x, bbox.y, bbox.x + bbox.width, bbox.y + bbox.height];
        editor
            .add_redaction(0, rect, Some([0.0, 0.0, 0.0]))
            .unwrap();
        let report = editor
            .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
            .unwrap();
        assert!(report.glyphs_removed > 0, "expected some glyphs to be removed");

        // Add replacement text at the same position (Base-14 font, no
        // dependency on the original page's font encoding).
        let mut pe = editor.page_editor(0).unwrap();
        let font = crate::elements::FontSpec {
            name: "Helvetica".to_string(),
            size: 12.0,
        };
        pe.page.add_text(crate::elements::TextContent::new(
            "{{REDACTED}}",
            bbox,
            font,
            crate::elements::TextStyle::default(),
        ));
        let page = pe.done().unwrap();
        editor.save_page_from_editor(page).unwrap();

        let bytes = editor.save_to_bytes().unwrap();

        // Re-open the saved bytes independently.
        let tmp = std::env::temp_dir()
            .join(format!("pdf_oxide_redact_addtext_verify_{}.pdf", std::process::id()));
        std::fs::write(&tmp, &bytes).unwrap();
        let mut verify = DocumentEditor::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let pe = verify.page_editor(0).unwrap();
        assert!(
            pe.page.find_text_containing("SECRETVALUE").is_empty(),
            "redacted text must not survive"
        );
        assert!(
            !pe.page.find_text_containing("{{REDACTED}}").is_empty(),
            "added replacement text must be present after save (was silently dropped \
             before the /Contents-array-preservation fix)"
        );
        assert!(
            !pe.page.find_text_containing("public text").is_empty(),
            "unrelated text on the same page must survive untouched — if the added \
             text's Base-14 font resource were left undeclared in /Resources/Font, a \
             strict content-stream parser would choke on the added text's `Tf` \
             operator and fail to extract this text too"
        );
    }

    /// Bug 3 regression: two separate `add_text()` + `save_page_from_editor()`
    /// round-trips on the same page must both survive to the saved output.
    /// Before the fix, `save_page()` used `HashMap::insert` on
    /// `overlay_additions`, so the second call silently discarded the first
    /// call's added element instead of accumulating both.
    #[test]
    fn multiple_add_text_calls_on_same_page_all_survive() {
        let mut editor = create_test_editor_with_text();
        let font = || crate::elements::FontSpec {
            name: "Helvetica".to_string(),
            size: 10.0,
        };
        let bbox_a = crate::geometry::Rect {
            x: 50.0,
            y: 50.0,
            width: 100.0,
            height: 12.0,
        };
        let bbox_b = crate::geometry::Rect {
            x: 50.0,
            y: 80.0,
            width: 100.0,
            height: 12.0,
        };

        for (bbox, label) in [(bbox_a, "TOKEN_ONE"), (bbox_b, "TOKEN_TWO")] {
            let mut pe = editor.page_editor(0).unwrap();
            pe.page.add_text(crate::elements::TextContent::new(
                label,
                bbox,
                font(),
                crate::elements::TextStyle::default(),
            ));
            let page = pe.done().unwrap();
            editor.save_page_from_editor(page).unwrap();
        }

        let bytes = editor.save_to_bytes().unwrap();
        let tmp = std::env::temp_dir()
            .join(format!("pdf_oxide_multi_addtext_verify_{}.pdf", std::process::id()));
        std::fs::write(&tmp, &bytes).unwrap();
        let mut verify = DocumentEditor::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let pe = verify.page_editor(0).unwrap();
        assert!(
            !pe.page.find_text_containing("TOKEN_ONE").is_empty(),
            "first add_text() call must survive a second, separate save_page() call"
        );
        assert!(
            !pe.page.find_text_containing("TOKEN_TWO").is_empty(),
            "second add_text() call must also be present"
        );
    }

    /// A single-page PDF whose *original* `/Contents` is already a
    /// two-element array `[c1 c2]` (ISO 32000-1 §7.7.3.3), with the
    /// page's `/Resources` **and** `/Resources/Font` reached through
    /// *indirect* references (the common shape for a page loaded from a
    /// real document). `c1` holds the secret, `c2` holds unrelated text.
    fn multi_stream_indirect_resources_pdf_bytes() -> Vec<u8> {
        let c1: &[u8] = b"BT\n/F1 12 Tf\n1 0 0 1 100 700 Tm\n(SECRETVALUE) Tj\nET\n";
        let c2: &[u8] = b"BT\n/F1 12 Tf\n1 0 0 1 100 680 Tm\n(public text) Tj\nET\n";
        let mut objs: Vec<Vec<u8>> = Vec::new();
        objs.push(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec());
        objs.push(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n".to_vec());
        // Page: /Contents is an array [4 0 R 5 0 R]; /Resources is an
        // indirect reference to obj 6; obj 6's /Font is an indirect
        // reference to obj 7.
        objs.push(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Contents [4 0 R 5 0 R] /Resources 6 0 R >>\nendobj\n"
                .to_vec(),
        );
        objs.push(
            [
                format!("4 0 obj\n<< /Length {} >>\nstream\n", c1.len()).into_bytes(),
                c1.to_vec(),
                b"\nendstream\nendobj\n".to_vec(),
            ]
            .concat(),
        );
        objs.push(
            [
                format!("5 0 obj\n<< /Length {} >>\nstream\n", c2.len()).into_bytes(),
                c2.to_vec(),
                b"\nendstream\nendobj\n".to_vec(),
            ]
            .concat(),
        );
        objs.push(b"6 0 obj\n<< /Font 7 0 R >>\nendobj\n".to_vec());
        objs.push(b"7 0 obj\n<< /F1 8 0 R >>\nendobj\n".to_vec());
        objs.push(
            b"8 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_vec(),
        );

        let header = b"%PDF-1.4\n".to_vec();
        let mut body = header.clone();
        let mut offsets = vec![0u64];
        let mut pos = header.len() as u64;
        for o in &objs {
            offsets.push(pos);
            body.extend_from_slice(o);
            pos += o.len() as u64;
        }
        let xref_offset = pos;
        let mut xref = format!("xref\n0 {}\n", objs.len() + 1).into_bytes();
        xref.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offsets[1..] {
            xref.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
        }
        let trailer = format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref_offset
        )
        .into_bytes();

        [body, xref, trailer].concat()
    }

    fn open_editor_from_bytes(bytes: &[u8], tag: &str) -> DocumentEditor {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp =
            std::env::temp_dir().join(format!("pdf_oxide_{tag}_{}_{id}.pdf", std::process::id()));
        std::fs::write(&tmp, bytes).unwrap();
        let editor = DocumentEditor::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        editor
    }

    /// Assert that every reference in the page's `/Contents` array points
    /// to an object that is **physically defined** in the saved bytes —
    /// i.e. no *dangling* reference. This is the property strict validators
    /// (veraPDF / Poppler strict mode) reject and the one the multi-stream
    /// `/Contents` must-fix is about.
    ///
    /// This deliberately works on the raw saved bytes rather than through
    /// `DocumentEditor::load_object`: a missing object is silently
    /// recovered by `load_object` (file-scan fallback, or `Object::Null`
    /// per §7.3.10), which would *mask* a dangling reference. A strict
    /// validator has no such tolerance, so the test must not either.
    fn assert_no_dangling_contents_in_bytes(bytes: &[u8]) {
        let text = String::from_utf8_lossy(bytes);
        // Find the page object's /Contents array. Our fixtures have a
        // single /Type /Page; locate its dict and the [...] after
        // /Contents.
        let page_pos = text
            .find("/Type /Page")
            .or_else(|| text.find("/Type/Page"))
            .expect("no /Type /Page object found in saved bytes");
        let contents_pos = text[page_pos..]
            .find("/Contents")
            .map(|p| page_pos + p)
            .expect("page has no /Contents");
        let after = &text[contents_pos + "/Contents".len()..];
        let after = after.trim_start();
        assert!(
            after.starts_with('['),
            "expected an array /Contents in this multi-stream fixture, got: {}",
            &after[..after.len().min(40)]
        );
        let close = after.find(']').expect("unterminated /Contents array");
        let inner = &after[1..close];

        // Parse "N G R" triples out of the array.
        let toks: Vec<&str> = inner.split_whitespace().collect();
        let mut ids: Vec<u32> = Vec::new();
        let mut i = 0;
        while i + 2 < toks.len() + 1 && i + 2 <= toks.len() {
            if toks.get(i + 2) == Some(&"R") {
                if let Ok(id) = toks[i].parse::<u32>() {
                    ids.push(id);
                }
                i += 3;
            } else {
                i += 1;
            }
        }
        assert!(!ids.is_empty(), "no object references parsed from /Contents array");

        for id in ids {
            // A defined object appears as "\n<id> <gen> obj". Accept any
            // generation number.
            let defined =
                text.contains(&format!("\n{id} 0 obj")) || text.starts_with(&format!("{id} 0 obj"));
            assert!(
                defined,
                "dangling /Contents reference to object {id}: it appears in the \
                 array but no `{id} 0 obj` is defined in the saved file — strict \
                 validators reject this"
            );
        }
    }

    /// Must-fix 1 regression: a page whose *original* `/Contents` is
    /// already a `[c1 c2]` array, redacted destructively and then given an
    /// `add_text()` overlay, must (a) drop the secret, (b) keep the
    /// unrelated stream's text, (c) keep the overlay, and (d) leave **no
    /// dangling `/Contents` reference** — the entry-0-only replacement in
    /// the original PR left `c2` dangling. Also exercises indirect
    /// `/Resources` and `/Resources/Font` (the headline complexity), which
    /// the earlier tests did not cover.
    #[test]
    fn destructive_redaction_multi_stream_contents_no_dangling_ref() {
        let mut editor =
            open_editor_from_bytes(&multi_stream_indirect_resources_pdf_bytes(), "multistream");

        let bbox = {
            let pe = editor.page_editor(0).unwrap();
            let matches = pe.page.find_text_containing("SECRETVALUE");
            assert_eq!(matches.len(), 1, "expected exactly one match for SECRETVALUE");
            matches[0].bbox()
        };
        let rect = [bbox.x, bbox.y, bbox.x + bbox.width, bbox.y + bbox.height];
        editor
            .add_redaction(0, rect, Some([0.0, 0.0, 0.0]))
            .unwrap();
        let report = editor
            .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
            .unwrap();
        assert!(report.glyphs_removed > 0, "expected some glyphs to be removed");

        let mut pe = editor.page_editor(0).unwrap();
        let font = crate::elements::FontSpec {
            name: "Helvetica".to_string(),
            size: 12.0,
        };
        pe.page.add_text(crate::elements::TextContent::new(
            "{{REDACTED}}",
            bbox,
            font,
            crate::elements::TextStyle::default(),
        ));
        let page = pe.done().unwrap();
        editor.save_page_from_editor(page).unwrap();

        let bytes = editor.save_to_bytes().unwrap();

        // (d) No dangling /Contents reference after the multi-stream
        // rewrite — this is the core of must-fix 1. Checked on the raw
        // bytes, since load_object() would silently mask a missing object.
        assert_no_dangling_contents_in_bytes(&bytes);

        let mut verify = open_editor_from_bytes(&bytes, "multistream_verify");

        let pe = verify.page_editor(0).unwrap();
        // (a) secret gone.
        assert!(
            pe.page.find_text_containing("SECRETVALUE").is_empty(),
            "redacted text must not survive"
        );
        // (b) unrelated original stream (c2) text survives.
        assert!(
            !pe.page.find_text_containing("public text").is_empty(),
            "text from the *second* original content stream must survive the redaction"
        );
        // (c) overlay survives.
        assert!(
            !pe.page.find_text_containing("{{REDACTED}}").is_empty(),
            "add_text() overlay must survive destructive redaction of a multi-stream page"
        );
    }

    /// Must-fix 2 regression: a **bold** overlay makes the writer emit
    /// `/Helvetica-Bold` via `map_font_name`, so the registration must key
    /// off that transformed name — not the raw `"Helvetica"` — or the
    /// `Tf` operator references an undeclared font and a strict parser
    /// chokes on the overlay (and, via the shared stream, unrelated text).
    #[test]
    fn styled_overlay_font_registered_under_emitted_name() {
        let mut editor = create_test_editor_with_text();

        let bbox = crate::geometry::Rect {
            x: 100.0,
            y: 600.0,
            width: 120.0,
            height: 14.0,
        };
        let mut pe = editor.page_editor(0).unwrap();
        let font = crate::elements::FontSpec {
            name: "Helvetica".to_string(),
            size: 12.0,
        };
        let style = crate::elements::TextStyle {
            weight: crate::layout::FontWeight::Bold,
            ..crate::elements::TextStyle::default()
        };
        pe.page
            .add_text(crate::elements::TextContent::new("BOLDTOKEN", bbox, font, style));
        let page = pe.done().unwrap();
        editor.save_page_from_editor(page).unwrap();

        let bytes = editor.save_to_bytes().unwrap();
        let mut verify = open_editor_from_bytes(&bytes, "boldfont_verify");

        // The bold overlay text and the original page text must both
        // extract cleanly: if `/Helvetica-Bold` were unregistered while
        // the stream emits `/Helvetica-Bold Tf`, a strict parser would
        // fail on the overlay's `Tf`.
        let pe = verify.page_editor(0).unwrap();
        assert!(
            !pe.page.find_text_containing("BOLDTOKEN").is_empty(),
            "bold overlay text must survive — the emitted /Helvetica-Bold must be registered"
        );
        assert!(
            !pe.page.find_text_containing("public text").is_empty(),
            "unrelated original text must still extract"
        );

        // The emitted font name (/Helvetica-Bold) must be present in the
        // saved bytes as a registered **/BaseFont** — not merely as the
        // `/Helvetica-Bold Tf` operand inside the content stream (which is
        // there regardless of registration). Checking for the `/BaseFont`
        // key proves registration keyed off the transformed name rather
        // than the raw "Helvetica".
        let haystack = String::from_utf8_lossy(&bytes);
        assert!(
            haystack.contains("/BaseFont /Helvetica-Bold")
                || haystack.contains("/BaseFont/Helvetica-Bold"),
            "a Font object with /BaseFont /Helvetica-Bold must be written — the \
             overlay stream emits `/Helvetica-Bold Tf`, so registering the raw \
             \"Helvetica\" leaves that Tf dangling"
        );
    }

    /// A single-page PDF where the page has NO own `/Resources` and inherits
    /// it from the `/Pages` node. The inherited `/Resources` carries both a
    /// `/Font` sub-dict (needed by the page's text) and an `/XObject`
    /// sub-dict referencing a Form XObject (`/SecretForm`) whose stream
    /// contains sensitive text. This models the shape behind the
    /// inherited-/Resources leak concern.
    fn inherited_resources_with_xobject_pdf_bytes() -> Vec<u8> {
        let content: &[u8] = b"BT\n/F1 12 Tf\n1 0 0 1 100 700 Tm\n(visible text) Tj\nET\n";
        let secret: &[u8] = b"BT\n/F1 12 Tf\n1 0 0 1 10 10 Tm\n(XOBJECTSECRET) Tj\nET\n";
        let mut objs: Vec<Vec<u8>> = Vec::new();
        objs.push(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n".to_vec());
        // /Pages node holds the inheritable /Resources (Font + XObject).
        objs.push(
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 \
              /Resources << /Font << /F1 5 0 R >> /XObject << /SecretForm 6 0 R >> >> >>\nendobj\n"
                .to_vec(),
        );
        // Page: NO own /Resources — must inherit from /Pages (§7.7.3.4).
        objs.push(
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Contents 4 0 R >>\nendobj\n"
                .to_vec(),
        );
        objs.push(
            [
                format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.to_vec(),
                b"\nendstream\nendobj\n".to_vec(),
            ]
            .concat(),
        );
        objs.push(
            b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n".to_vec(),
        );
        objs.push(
            [
                format!(
                    "6 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 20 20] /Length {} >>\nstream\n",
                    secret.len()
                )
                .into_bytes(),
                secret.to_vec(),
                b"\nendstream\nendobj\n".to_vec(),
            ]
            .concat(),
        );

        let header = b"%PDF-1.4\n".to_vec();
        let mut body = header.clone();
        let mut offsets = vec![0u64];
        let mut pos = header.len() as u64;
        for o in &objs {
            offsets.push(pos);
            body.extend_from_slice(o);
            pos += o.len() as u64;
        }
        let xref_offset = pos;
        let mut xref = format!("xref\n0 {}\n", objs.len() + 1).into_bytes();
        xref.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offsets[1..] {
            xref.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
        }
        let trailer = format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref_offset
        )
        .into_bytes();

        [body, xref, trailer].concat()
    }

    /// When overlay text forces the page's `/Resources` to be materialised
    /// and the page inherits `/Resources` from an ancestor, the materialised
    /// dict takes every inherited category, `/XObject` included: §7.7.3.4
    /// makes a page's own `/Resources` replace the inherited one, so a
    /// Font-only copy left the page's `Do` naming nothing. Nothing becomes
    /// newly reachable (the ancestor already reaches the XObject), and a
    /// destructively redacted object is never written whatever refers to
    /// it. The overlay font is registered too, so the added `Tf` resolves.
    #[test]
    fn overlay_keeps_inherited_xobject_in_page_resources() {
        let mut editor =
            open_editor_from_bytes(&inherited_resources_with_xobject_pdf_bytes(), "inherit_xobj");

        let bbox = crate::geometry::Rect {
            x: 100.0,
            y: 500.0,
            width: 120.0,
            height: 14.0,
        };
        let mut pe = editor.page_editor(0).unwrap();
        let font = crate::elements::FontSpec {
            name: "Helvetica".to_string(),
            size: 12.0,
        };
        pe.page.add_text(crate::elements::TextContent::new(
            "OVERLAYTOKEN",
            bbox,
            font,
            crate::elements::TextStyle::default(),
        ));
        let page = pe.done().unwrap();
        editor.save_page_from_editor(page).unwrap();

        let bytes = editor.save_to_bytes().unwrap();
        let mut verify = open_editor_from_bytes(&bytes, "inherit_xobj_verify");

        // Inspect the saved page's OWN /Resources (now materialised).
        let page_ref = verify.source.get_page_ref(0).unwrap();
        let page_obj = verify.source.load_object(page_ref).unwrap();
        let page_dict = page_obj.as_dict().unwrap();
        let res_obj = page_dict
            .get("Resources")
            .cloned()
            .expect("page should have a materialised /Resources after overlay");
        let res_dict = match res_obj {
            Object::Dictionary(d) => d,
            Object::Reference(r) => verify
                .source
                .load_object(r)
                .unwrap()
                .as_dict()
                .cloned()
                .unwrap(),
            other => panic!("unexpected /Resources object: {other:?}"),
        };

        // The overlay font must be registered (Tf must resolve)...
        assert!(
            res_dict.contains_key("Font"),
            "materialised /Resources must carry a /Font sub-dict for the overlay"
        );
        // ...and the inherited /XObject is kept, so the page's `Do` resolves.
        assert!(
            res_dict.contains_key("XObject"),
            "the page's own /Resources replaces the inherited one, so it must \
             carry the inherited /XObject"
        );

        // The overlay text still extracts.
        let pe = verify.page_editor(0).unwrap();
        assert!(
            !pe.page.find_text_containing("OVERLAYTOKEN").is_empty(),
            "overlay text must survive with its font registered"
        );
    }

    /// One page under a Redact annotation `redact`; object 6 is a 10 × 20
    /// form XObject.
    fn redact_annotation_pdf_bytes(redact: &str) -> Vec<u8> {
        redact_annotation_pdf_bytes_with_resources(redact, "<< >>")
    }

    /// As [`redact_annotation_pdf_bytes`], the page's resources `resources`.
    fn redact_annotation_pdf_bytes_with_resources(redact: &str, resources: &str) -> Vec<u8> {
        redact_annotation_pdf_bytes_full(redact, resources, "", "")
    }

    /// As [`redact_annotation_pdf_bytes_with_resources`] (no page
    /// /Resources when `resources` is empty), with `pages_extra` in the
    /// page-tree root and `form_extra` in object 6.
    fn redact_annotation_pdf_bytes_full(
        redact: &str,
        resources: &str,
        pages_extra: &str,
        form_extra: &str,
    ) -> Vec<u8> {
        let resources = if resources.is_empty() {
            String::new()
        } else {
            format!("/Resources {resources}")
        };
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            format!("<< /Type /Pages /Kids [3 0 R] /Count 1 {pages_extra} >>"),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
                 {resources} /Annots [5 0 R] >>"
            ),
            "<< /Length 0 >>\nstream\n\nendstream".to_string(),
            redact.to_string(),
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 10 20] {form_extra} /Length 0 >>\n\
                 stream\n\nendstream"
            ),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        pdf
    }

    #[test]
    fn redaction_overlay_form_is_fitted_to_the_region() {
        let mut editor = open_editor_from_bytes(
            &redact_annotation_pdf_bytes(
                "<< /Type /Annot /Subtype /Redact /Rect [50 100 150 140] /RO 6 0 R >>",
            ),
            "redact_ro",
        );
        let overlays = editor.redaction_overlays_for(0).unwrap();
        assert_eq!(overlays.len(), 1);
        assert_eq!(overlays[0].bbox, [50.0, 100.0, 150.0, 140.0]);
        // The 10 × 20 form scaled to 100 × 40 and moved to the region.
        assert_eq!(
            String::from_utf8_lossy(&overlays[0].content),
            "q 10 0 0 2 50 100 cm /RO Do Q\n"
        );
        assert!(overlays[0].resources.contains_key("XObject"));
    }

    #[test]
    fn redaction_overlay_text_is_set_in_its_appearance_and_centred() {
        let mut editor = open_editor_from_bytes(
            &redact_annotation_pdf_bytes(
                "<< /Type /Annot /Subtype /Redact /Rect [0 0 200 20] \
                 /OverlayText (Hidden\\)) /DA (/Helv 10 Tf 1 0 0 rg) /Q 1 >>",
            ),
            "redact_text",
        );
        let overlays = editor.redaction_overlays_for(0).unwrap();
        assert_eq!(overlays.len(), 1);
        let content = String::from_utf8_lossy(&overlays[0].content).into_owned();
        assert!(content.contains("/F0 10 Tf"), "{content}");
        assert!(content.contains("1 0 0 rg"), "{content}");
        // The parenthesis is escaped and the line centred: narrower than
        // the box, so it starts right of the left edge.
        assert!(content.contains("(Hidden\\)) Tj"), "{content}");
        let x: f32 = content
            .split("1 0 0 1 ")
            .nth(1)
            .and_then(|t| t.split(' ').next())
            .and_then(|v| v.parse().ok())
            .unwrap();
        assert!(x > 50.0 && x < 100.0, "centred start {x}");
    }

    #[test]
    fn redaction_overlay_form_sharing_the_page_content_is_refused() {
        // The /RO form is one the page itself draws: keeping it would carry
        // what the redaction removes from the page past it.
        let mut editor = open_editor_from_bytes(
            &redact_annotation_pdf_bytes_with_resources(
                "<< /Type /Annot /Subtype /Redact /Rect [0 0 200 20] /RO 6 0 R >>",
                "<< /XObject << /Fm0 6 0 R >> >>",
            ),
            "redact_ro_shared",
        );
        assert!(editor.redaction_overlays_for(0).unwrap().is_empty());
    }

    #[test]
    fn redaction_overlay_form_inheriting_the_page_resources_is_refused() {
        // The page inherits a resource dictionary that draws the /RO form.
        let mut editor = open_editor_from_bytes(
            &redact_annotation_pdf_bytes_full(
                "<< /Type /Annot /Subtype /Redact /Rect [0 0 200 20] /RO 6 0 R >>",
                "",
                "/Resources << /XObject << /Fm0 6 0 R >> >>",
                "",
            ),
            "redact_ro_inherited",
        );
        assert!(editor.redaction_overlays_for(0).unwrap().is_empty());
    }

    #[test]
    fn redaction_overlay_form_reaching_the_page_upward_is_refused() {
        // The form names the page through /P: a save would write what the
        // page reaches through it.
        let mut editor = open_editor_from_bytes(
            &redact_annotation_pdf_bytes_full(
                "<< /Type /Annot /Subtype /Redact /Rect [0 0 200 20] /RO 6 0 R >>",
                "<< >>",
                "",
                "/P 3 0 R",
            ),
            "redact_ro_upward",
        );
        assert!(editor.redaction_overlays_for(0).unwrap().is_empty());
    }

    #[test]
    fn repeated_overlay_text_stays_within_its_budget() {
        let long = "i".repeat(5000);
        let mut editor = open_editor_from_bytes(
            &redact_annotation_pdf_bytes(&format!(
                "<< /Type /Annot /Subtype /Redact /Rect [0 0 5000 5000] \
                 /OverlayText ({long}) /DA (/Helv 1 Tf) /Repeat true >>"
            )),
            "redact_repeat_budget",
        );
        let overlays = editor.redaction_overlays_for(0).unwrap();
        assert_eq!(overlays.len(), 1);
        let content = &overlays[0].content;
        assert!(content.len() < 300 * 1024, "{} bytes", content.len());
        // The text is cut to its first 1024 characters.
        let run = content
            .split(|b| *b == b'(' || *b == b')')
            .nth(1)
            .unwrap()
            .split(|b| *b == b' ')
            .next()
            .unwrap()
            .len();
        assert_eq!(run, 1024);
    }

    #[test]
    fn redaction_without_overlay_draws_nothing_over_the_fill() {
        let mut editor = open_editor_from_bytes(
            &redact_annotation_pdf_bytes("<< /Type /Annot /Subtype /Redact /Rect [0 0 200 20] >>"),
            "redact_plain",
        );
        assert!(editor.redaction_overlays_for(0).unwrap().is_empty());
    }
}

#[cfg(test)]
mod button_state_tests {
    use super::*;

    /// A document whose object 3 is a check box widget with on state
    /// `Checked` (and a down appearance `Pressed`), and whose object 4 is
    /// one with no appearance.
    fn editor() -> DocumentEditor {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "<< /Subtype /Widget /FT /Btn /AP << /N << /Off 5 0 R /Checked 5 0 R >> \
             /D << /Off 5 0 R /Pressed 5 0 R >> >> >>",
            "<< /Subtype /Widget /FT /Btn >>",
            "<< /Length 0 >>\nstream\n\nendstream",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).unwrap()
    }

    fn dict(editor: &DocumentEditor, id: u32) -> HashMap<String, Object> {
        editor
            .source
            .load_object(ObjectRef::new(id, 0))
            .unwrap()
            .as_dict()
            .unwrap()
            .clone()
    }

    /// The /DA colour operator is kept as written, the last one winning.
    #[test]
    fn test_da_colour_operator() {
        assert_eq!(DocumentEditor::da_colour_operator("/Helv 12 Tf 1 0 0 rg"), "1 0 0 rg");
        assert_eq!(DocumentEditor::da_colour_operator("0.5 g /Helv 0 Tf"), "0.5 g");
        assert_eq!(DocumentEditor::da_colour_operator("0 g 0 0 0 1 k /F1 9 Tf"), "0 0 0 1 k");
        assert_eq!(DocumentEditor::da_colour_operator("/Helv 12 Tf"), "");
    }

    /// §12.7.4.2.3: a check box's on state is its appearance name other
    /// than `Off`, from the normal and down appearances.
    #[test]
    fn test_on_states_are_the_appearance_names_other_than_off() {
        let editor = editor();
        assert_eq!(editor.widget_on_states(&dict(&editor, 3)), ["Checked", "Pressed"]);
        assert!(editor.widget_on_states(&dict(&editor, 4)).is_empty());
    }

    /// A set check box is written as its own on state, `Yes` only when it
    /// has no appearance; a name as given when a widget has it, or when no
    /// widget declares its states.
    #[test]
    fn test_button_values_are_names() {
        use crate::editor::form_fields::FormFieldValue;
        let editor = editor();
        let on = FormFieldValue::Boolean(true);
        assert_eq!(editor.button_state_for(&dict(&editor, 3), &on).unwrap(), "Checked");
        assert_eq!(editor.button_state_for(&dict(&editor, 4), &on).unwrap(), "Yes");
        let off = FormFieldValue::Boolean(false);
        assert_eq!(editor.button_state_for(&dict(&editor, 3), &off).unwrap(), "Off");
        let named = FormFieldValue::Choice("Checked".into());
        assert_eq!(editor.button_state_for(&dict(&editor, 3), &named).unwrap(), "Checked");
        let free = FormFieldValue::Choice("medium".into());
        assert_eq!(editor.button_state_for(&dict(&editor, 4), &free).unwrap(), "medium");
    }

    /// Table 227: `/Opt` holds each widget's export value, by index, and a
    /// value that is neither an on state nor an export value selects nothing.
    #[test]
    fn test_export_value_selects_the_widget_at_its_index() {
        use crate::editor::form_fields::FormFieldValue;
        let editor = radio_editor();
        let group = dict(&editor, 3);
        let choice = |s: &str| FormFieldValue::Choice(s.to_string());
        assert_eq!(editor.button_state_for(&group, &choice("Right")).unwrap(), "1");
        assert_eq!(editor.button_state_for(&group, &choice("Left")).unwrap(), "0");
        assert_eq!(editor.button_state_for(&group, &choice("1")).unwrap(), "1");
        assert!(editor.button_state_for(&group, &choice("Middle")).is_err());
        assert!(
            editor
                .button_state_for(&group, &FormFieldValue::Boolean(true))
                .is_err(),
            "true does not say which of two on states"
        );
    }

    /// Table 227 ties `/Opt` to the kids by index: a kid that cannot be read
    /// keeps its place, so `Right` still names the second kid.
    #[test]
    fn test_unreadable_kid_keeps_the_export_value_indices() {
        use crate::editor::form_fields::FormFieldValue;
        let editor = radio_editor();
        let mut group = dict(&editor, 3);
        group.insert(
            "Kids".to_string(),
            Object::Array(vec![
                Object::Reference(ObjectRef::new(99, 0)),
                Object::Reference(ObjectRef::new(5, 0)),
            ]),
        );
        let right = FormFieldValue::Choice("Right".to_string());
        assert_eq!(editor.button_state_for(&group, &right).unwrap(), "1");
        assert!(editor
            .button_state_for(&group, &FormFieldValue::Choice("Left".to_string()))
            .is_err());
    }

    /// Object 3 is a radio group with kids 4 (on state `0`) and 5 (on state
    /// `1`) and `/Opt [(Left) (Right)]`.
    fn radio_editor() -> DocumentEditor {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            "<< /FT /Btn /Ff 49152 /T (side) /Kids [4 0 R 5 0 R] /Opt [(Left) (Right)] >>",
            "<< /Subtype /Widget /Parent 3 0 R /AP << /N << /0 6 0 R /Off 6 0 R >> >> >>",
            "<< /Subtype /Widget /Parent 3 0 R /AP << /N << /1 6 0 R /Off 6 0 R >> >> >>",
            "<< /Length 0 >>\nstream\n\nendstream",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).unwrap()
    }
}

#[cfg(test)]
mod annotation_redaction_tests {
    use super::*;

    /// One page with text at (100, 700). Object 6 is a note over it with an
    /// appearance (7, sharing the page's font 5) and a popup (8); object 9
    /// is a square far from it; object 10 is the page's private data.
    fn editor() -> DocumentEditor {
        let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
        let content = "BT /F1 12 Tf 100 700 Td (Hidden) Tj ET";
        let form = "BT /F1 12 Tf 2 8 Td (Note) Tj ET";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 8 0 R 9 0 R] \
             /PieceInfo << /App << /LastModified (D:20200101) /Private 10 0 R >> >> >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            font.to_string(),
            "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) \
             /AP << /N 7 0 R >> /Popup 8 0 R >>"
                .to_string(),
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 30 30] \
                 /Resources << /Font << /F1 5 0 R >> >> /Length {} >>\nstream\n{form}\nendstream",
                form.len()
            ),
            "<< /Type /Annot /Subtype /Popup /Parent 6 0 R /Rect [300 600 450 700] >>".to_string(),
            "<< /Type /Annot /Subtype /Square /Rect [400 100 450 150] >>".to_string(),
            "<< /Length 7 >>\nstream\nprivate\nendstream".to_string(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 11\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 11 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("fixture opens")
    }

    /// The note over the region, its appearance and popup, and the page's
    /// private data are left out of the output; the far square, the shared
    /// font and the page are kept.
    #[test]
    fn test_a_redaction_leaves_out_what_annotations_over_it_show() {
        let mut editor = editor();
        editor
            .add_redaction(0, [85.0, 685.0, 305.0, 725.0], None)
            .expect("region");
        editor
            .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
            .expect("redaction");
        for id in [6, 7, 8, 10] {
            assert!(editor.redacted_orphan_ids.contains(&id), "object {id} is left out");
        }
        for id in [3, 5, 9] {
            assert!(!editor.redacted_orphan_ids.contains(&id), "object {id} is kept");
        }
    }

    /// Nothing is left out when no annotation meets the region and the page
    /// has no private data.
    #[test]
    fn test_a_redaction_away_from_annotations_keeps_them() {
        let mut editor = editor();
        editor
            .add_redaction(0, [500.0, 500.0, 520.0, 520.0], None)
            .expect("region");
        editor
            .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
            .expect("redaction");
        for id in [6, 7, 8, 9] {
            assert!(!editor.redacted_orphan_ids.contains(&id), "object {id} is kept");
        }
        assert!(editor.redacted_orphan_ids.contains(&10), "the private data still goes");
    }

    /// Build a file from numbered object bodies, `objects[k]` being object
    /// `k + 1`.
    fn file(objects: &[String]) -> Vec<u8> {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        let n = objects.len() + 1;
        pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        pdf
    }

    fn redact(editor: &mut DocumentEditor) -> Result<crate::redaction::RedactionReport> {
        editor
            .add_redaction(0, [85.0, 685.0, 305.0, 725.0], None)
            .expect("region");
        editor.apply_redactions_destructive(crate::redaction::RedactionOptions::default())
    }

    /// A note over the region on page 1 that page 2 also lists is shown
    /// there, so it is kept; so is private data page 2 shares.
    #[test]
    fn test_an_annotation_another_page_shows_is_kept() {
        let content = "BT /F1 12 Tf 100 700 Td (Hidden) Tj ET";
        let page = |annots: &str| {
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
                 /Resources << /Font << /F1 6 0 R >> >> /Annots [{annots}] \
                 /PieceInfo << /App << /Private 8 0 R >> >> >>"
            )
        };
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".to_string(),
            page("7 0 R"),
            page("7 0 R"),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) >>".to_string(),
            "<< /Length 7 >>\nstream\nprivate\nendstream".to_string(),
        ];
        let mut editor = DocumentEditor::from_bytes(file(&objects)).expect("opens");
        editor
            .add_redaction(0, [85.0, 685.0, 305.0, 725.0], None)
            .expect("region");
        // Metadata scrubbing strips every page's private data on its own;
        // what is checked here is the redaction's.
        let options = crate::redaction::RedactionOptions {
            scrub_metadata: false,
            ..Default::default()
        };
        editor
            .apply_redactions_destructive(options)
            .expect("redaction");
        assert!(!editor.redacted_orphan_ids.contains(&7), "page 2 shows the note");
        assert!(!editor.redacted_orphan_ids.contains(&8), "page 2 holds the data");
    }

    /// A redaction refused for content it cannot remove changes nothing:
    /// no annotation or private data is recorded as left out.
    #[test]
    fn test_a_refused_redaction_leaves_the_annotations_as_they_were() {
        let content = "100 690 m 200 710 l S";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Annots [5 0 R] /PieceInfo << /App << /Private 6 0 R >> >> >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) >>".to_string(),
            "<< /Length 7 >>\nstream\nprivate\nendstream".to_string(),
        ];
        let mut editor = DocumentEditor::from_bytes(file(&objects)).expect("opens");
        assert!(redact(&mut editor).is_err(), "a path through the region is refused");
        assert!(editor.redacted_orphan_ids.is_empty());
    }

    /// The structure element that refers to a dropped annotation loses the
    /// replacement text that stood for it, and so do the elements around it.
    #[test]
    fn test_structure_text_of_a_dropped_annotation_is_removed() {
        let content = "BT /F1 12 Tf 100 700 Td (Hidden) Tj ET";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 7 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R] >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            "<< /Type /Annot /Subtype /Text /Rect [90 690 120 720] /Contents (Note) /StructParent 0 >>"
                .to_string(),
            "<< /Type /StructTreeRoot /K [8 0 R] >>".to_string(),
            "<< /Type /StructElem /S /Sect /P 7 0 R /ActualText (outer) /K [9 0 R] >>".to_string(),
            "<< /Type /StructElem /S /Annot /P 8 0 R /Pg 3 0 R /Alt (inner) \
             /K << /Type /OBJR /Obj 6 0 R >> >>"
                .to_string(),
        ];
        let mut editor = DocumentEditor::from_bytes(file(&objects)).expect("opens");
        redact(&mut editor).expect("redaction");
        for id in [8u32, 9] {
            let obj = editor
                .modified_objects
                .get(&id)
                .unwrap_or_else(|| panic!("element {id} rewritten"));
            let d = obj.as_dict().expect("dict");
            assert!(!d.contains_key("Alt") && !d.contains_key("ActualText"), "element {id}");
        }
    }
}

#[cfg(test)]
mod structure_redaction_tests {
    use super::*;

    /// A tagged page: MCID 0 at (100, 700) under Span 8 under P 7, MCID 1 at
    /// (100, 300) under Span 10 under P 9. Every element carries replacement
    /// text.
    fn editor() -> DocumentEditor {
        let content = "/Span << /MCID 0 >> BDC BT /F1 12 Tf 100 700 Td (Hidden) Tj ET EMC \
                       /Span << /MCID 1 >> BDC BT /F1 12 Tf 100 300 Td (Kept) Tj ET EMC";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
                .to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            "<< /Type /StructTreeRoot /K [7 0 R 9 0 R] >>".to_string(),
            "<< /Type /StructElem /S /P /P 6 0 R /ActualText (first) /E (first) /K [8 0 R] >>"
                .to_string(),
            "<< /Type /StructElem /S /Span /P 7 0 R /Pg 3 0 R /Alt (first) /K 0 >>".to_string(),
            "<< /Type /StructElem /S /P /P 6 0 R /ActualText (second) /K [10 0 R] >>".to_string(),
            "<< /Type /StructElem /S /Span /P 9 0 R /Pg 3 0 R /Alt (second) /K 1 >>".to_string(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 11\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 11 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("fixture opens")
    }

    fn has_replacement_text(editor: &DocumentEditor, id: u32) -> bool {
        let obj = match editor.modified_objects.get(&id) {
            Some(o) => o.clone(),
            None => editor
                .source
                .load_object(ObjectRef::new(id, 0))
                .expect("element"),
        };
        let d = obj.as_dict().expect("a dictionary");
        ["ActualText", "Alt", "E"]
            .iter()
            .any(|k| d.contains_key(*k))
    }

    /// Replacement text stands for an element's whole subtree, so a
    /// redaction of a marked-content sequence takes it from the element that
    /// owns the sequence and from every element enclosing it; elements over
    /// untouched content keep theirs.
    #[test]
    fn test_a_redaction_takes_replacement_text_from_enclosing_elements() {
        let mut editor = editor();
        editor
            .add_redaction(0, [90.0, 690.0, 200.0, 720.0], None)
            .expect("region");
        editor
            .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
            .expect("redaction");
        assert!(!has_replacement_text(&editor, 8), "the owning span");
        assert!(!has_replacement_text(&editor, 7), "the enclosing paragraph");
        assert!(has_replacement_text(&editor, 9), "the untouched paragraph");
        assert!(has_replacement_text(&editor, 10), "the untouched span");
    }
}

#[cfg(test)]
mod replaced_content_untag_tests {
    use super::*;

    /// A tagged page: one `P` element owning MCID 0.
    fn tagged_editor() -> DocumentEditor {
        tagged_editor_with("")
    }

    /// The tagged page, with an XMP packet (object 8) holding `xmp`.
    fn tagged_editor_with(xmp: &str) -> DocumentEditor {
        let content = "/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (Old) Tj ET EMC";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> \
             /Metadata 8 0 R >>"
                .to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
                .to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            "<< /Type /StructTreeRoot /K [7 0 R] >>".to_string(),
            "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>".to_string(),
            format!(
                "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
                xmp.len()
            ),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 9\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("fixture opens")
    }

    fn paragraph() -> StructureElement {
        use crate::elements::{ContentElement, FontSpec, TextContent, TextStyle};
        StructureElement {
            structure_type: "Document".to_string(),
            bbox: crate::geometry::Rect::new(0.0, 0.0, 612.0, 792.0),
            children: vec![ContentElement::Text(TextContent::new(
                "New",
                crate::geometry::Rect::new(72.0, 700.0, 100.0, 12.0),
                FontSpec::helvetica(12.0),
                TextStyle::default(),
            ))],
            reading_order: Some(0),
            alt_text: None,
            language: None,
        }
    }

    fn staged_catalog(editor: &DocumentEditor) -> HashMap<String, Object> {
        editor
            .current_object(ObjectRef::new(1, 0))
            .and_then(|c| c.as_dict().cloned())
            .expect("the catalog")
    }

    /// The replaced content's MCIDs are not the ones the tree names, and the
    /// tree is not rebuilt, so the catalog loses the tree and is no longer
    /// marked as tagged.
    #[test]
    fn test_replaced_page_content_drops_the_stale_structure_tree() {
        let mut editor = tagged_editor();
        editor
            .set_page_content(0, paragraph())
            .expect("set content");
        editor.stage_untag_replaced_content().expect("stage");
        let catalog = staged_catalog(&editor);
        assert!(!catalog.contains_key("StructTreeRoot"), "the stale tree is dropped");
        let marked = catalog
            .get("MarkInfo")
            .and_then(|m| m.as_dict())
            .and_then(|m| m.get("Marked"))
            .cloned();
        assert_eq!(marked, Some(Object::Boolean(false)));
    }

    /// PDF/UA and PDF/A level A need a tagged file: an XMP packet that still
    /// claims either once the file is saved untagged is reported.
    #[test]
    fn test_untagging_reports_a_tagged_conformance_claim() {
        let xmp = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF><rdf:Description \
                   pdfuaid:part=\"1\" pdfaid:conformance=\"A\"/></rdf:RDF></x:xmpmeta>";
        let mut editor = tagged_editor_with(xmp);
        editor
            .set_page_content(0, paragraph())
            .expect("set content");
        editor.stage_untag_replaced_content().expect("stage");
        let warnings: Vec<String> = editor
            .source
            .structured_warnings()
            .into_iter()
            .map(|w| w.message)
            .collect();
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("PDF/UA") && w.contains("PDF/A level A")),
            "{warnings:?}"
        );
    }

    /// Without a content replacement the tagged document stays tagged.
    #[test]
    fn test_untouched_tagged_document_keeps_its_structure_tree() {
        let mut editor = tagged_editor();
        editor.stage_untag_replaced_content().expect("stage");
        let catalog = staged_catalog(&editor);
        assert!(catalog.contains_key("StructTreeRoot"));
    }
}

#[cfg(test)]
mod need_appearances_flush_tests {
    use super::*;
    use crate::editor::form_fields::FormFieldValue;

    /// Fields `first` (4) and `second` (5); the form is object 6.
    fn editor() -> DocumentEditor {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R] >>",
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (first) /P 3 0 R \
             /Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g) >>",
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (second) /P 3 0 R \
             /Rect [100 600 300 620] /DA (/Helv 12 Tf 0 g) >>",
            "<< /Fields [4 0 R 5 0 R] >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("fixture opens")
    }

    /// The flag is set on the form as staged: a field removed earlier is not
    /// put back into `/Fields`.
    #[test]
    fn test_need_appearances_is_set_on_the_staged_form() {
        let mut editor = editor();
        editor.remove_form_field("first").expect("remove");
        editor
            .set_form_field_value("second", FormFieldValue::Text("\u{3B1}".into()))
            .expect("fill");
        editor
            .flush_form_fields_to_modified_objects()
            .expect("flush");
        let form = editor
            .current_object(ObjectRef::new(6, 0))
            .and_then(|f| f.as_dict().cloned())
            .expect("the form");
        assert_eq!(form.get("NeedAppearances"), Some(&Object::Boolean(true)));
        let fields = form
            .get("Fields")
            .and_then(Object::as_array)
            .expect("/Fields");
        assert_eq!(fields, &vec![Object::Reference(ObjectRef::new(5, 0))]);
    }
}

#[cfg(test)]
mod effective_page_resources_tests {
    use super::*;

    /// Page 3 has no `/Resources`; its parent 2 holds `/Font /F1`.
    fn editor(page_resources: &str) -> DocumentEditor {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 /Resources << /Font << /F1 4 0 R >> >> >>"
                .to_string(),
            format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] {page_resources} >>"),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("fixture opens")
    }

    fn page(editor: &DocumentEditor) -> HashMap<String, Object> {
        editor
            .current_object(ObjectRef::new(3, 0))
            .and_then(|p| p.as_dict().cloned())
            .expect("the page")
    }

    /// §7.7.3.4: a page without its own `/Resources` uses its nearest
    /// ancestor's, so new resources are merged into those.
    #[test]
    fn test_page_without_resources_merges_into_the_inherited_ones() {
        let editor = editor("");
        let resources = editor.effective_page_resources(&page(&editor));
        let fonts = resources
            .get("Font")
            .and_then(Object::as_dict)
            .expect("the inherited /Font");
        assert!(fonts.contains_key("F1"));
    }

    /// A page's own `/Resources` replaces the inherited ones.
    #[test]
    fn test_page_own_resources_replace_the_inherited_ones() {
        let editor = editor("/Resources << /ProcSet [/PDF] >>");
        let resources = editor.effective_page_resources(&page(&editor));
        assert!(!resources.contains_key("Font"));
        assert!(resources.contains_key("ProcSet"));
    }
}

#[cfg(test)]
mod certification_scope_tests {
    use super::*;

    /// Text fields `free` (4) and `locked` (5) on page 3, a signed signature
    /// field (6, signature 7). `perms` goes in the catalog, `lock` in the
    /// signature field.
    fn editor(perms: &str, lock: &str) -> DocumentEditor {
        let objects = [
            format!(
                "<< /Type /Catalog /Pages 2 0 R {perms} /AcroForm << /Fields [4 0 R 5 0 R 6 0 R] >> >>"
            ),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R 6 0 R] >>"
                .to_string(),
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (free) /P 3 0 R /Rect [72 700 272 720] >>"
                .to_string(),
            "<< /Type /Annot /Subtype /Widget /FT /Tx /T (locked) /P 3 0 R /Rect [72 650 272 670] >>"
                .to_string(),
            format!(
                "<< /Type /Annot /Subtype /Widget /FT /Sig /T (sig) /P 3 0 R /Rect [0 0 0 0] \
                 /V 7 0 R {lock} >>"
            ),
            "<< /Type /Sig /ByteRange [0 0 0 0] /Contents <00> \
             /Reference [<< /TransformMethod /DocMDP /TransformParams << /P 2 >> >>] >>"
                .to_string(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("fixture opens")
    }

    /// Table 254: P 2 permits filling in fields, not flattening them away.
    #[test]
    fn test_fill_in_only_certification_refuses_flattening() {
        let mut editor = editor("/Perms << /DocMDP 7 0 R >>", "");
        editor.flatten_forms().expect("staged");
        assert!(editor.check_certification().is_err());
    }

    /// Table 256: flattening the page of a locked field changes the field.
    #[test]
    fn test_field_lock_refuses_flattening_its_page() {
        let mut editor = editor("", "/Lock << /Action /Include /Fields [(locked)] >>");
        assert_eq!(editor.field_names_on_source_page(0), ["free", "locked", "sig"]);
        editor.flatten_forms_on_page(0).expect("staged");
        assert!(editor.check_certification().is_err());
    }

    /// Table 256: a removed locked field is a changed locked field.
    #[test]
    fn test_field_lock_refuses_removing_the_locked_field() {
        let mut editor = editor("", "/Lock << /Action /Include /Fields [(locked)] >>");
        assert!(editor.remove_form_field("locked").is_err());
        assert!(editor.remove_form_field("free").is_ok());
    }

    /// §12.8.1: a save of a signed document keeps the signed bytes as an
    /// incremental update; one that needs a full rewrite is refused unless
    /// the caller opts in.
    #[test]
    fn test_signed_document_saves_incrementally_or_refuses() {
        use crate::editor::form_fields::FormFieldValue;
        let mut editor = editor("", "");
        assert_eq!(editor.source.signed_signature_count(), 1);
        editor
            .set_form_field_value("free", FormFieldValue::Text("x".into()))
            .expect("fill");
        let full = SaveOptions::full_rewrite();
        assert!(editor
            .save_keeps_signatures(&full)
            .expect("a fill can be appended"));
        editor.set_page_rotation(0, 90).expect("staged");
        let err = editor
            .save_keeps_signatures(&full)
            .expect_err("rotation needs a rewrite");
        assert!(err.to_string().contains("signed signature"), "{err}");
        assert!(editor
            .save_keeps_signatures(&SaveOptions::with_encryption(EncryptionConfig::default()))
            .is_err());
        editor.allow_invalidating_signatures(true);
        assert!(!editor
            .save_keeps_signatures(&full)
            .expect("the caller opted in"));
    }

    /// An incremental save restores what it derives: the ids it allocated,
    /// the objects it staged and the warnings of the previous save.
    #[test]
    fn test_incremental_save_leaves_the_editor_as_it_was() {
        use crate::editor::form_fields::FormFieldValue;
        let mut editor = editor("", "");
        editor
            .set_form_field_value("free", FormFieldValue::Text("x".into()))
            .expect("fill");
        let (next_id, staged) = (editor.next_object_id, editor.modified_objects.len());
        let first = editor.write_incremental_to_bytes(false).expect("first");
        assert_eq!(editor.next_object_id, next_id);
        assert_eq!(editor.modified_objects.len(), staged);
        let second = editor.write_incremental_to_bytes(false).expect("second");
        assert!(first == second, "two saves of one fill differ");
    }
}

#[cfg(test)]
mod widget_removal_tests {
    use super::*;

    /// `/Fields [4]`: `top` (4) has the kid `grp` (5), whose kids are the
    /// widgets `a` (6) and `b` (7), each with a `/T` of its own.
    fn editor() -> DocumentEditor {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [6 0 R 7 0 R] >>",
            "<< /T (top) /Kids [5 0 R] >>",
            "<< /FT /Tx /T (grp) /Parent 4 0 R /Kids [6 0 R 7 0 R] >>",
            "<< /Type /Annot /Subtype /Widget /T (a) /Parent 5 0 R /Rect [0 0 10 10] >>",
            "<< /Type /Annot /Subtype /Widget /T (b) /Parent 5 0 R /Rect [0 20 10 30] >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("fixture opens")
    }

    fn kids(editor: &DocumentEditor, id: u32) -> Vec<Object> {
        editor
            .current_object(ObjectRef::new(id, 0))
            .and_then(|o| o.as_dict().and_then(|d| d.get("Kids")).cloned())
            .and_then(|k| k.as_array().cloned())
            .unwrap_or_default()
    }

    /// §12.7.3.1: a widget with its own `/T` is listed in its parent's
    /// `/Kids` and leaves it; a parent left with no kids leaves its own
    /// parent, and the top field leaves `/Fields`.
    #[test]
    fn test_removed_kid_with_its_own_name_leaves_every_kids_array() {
        let mut editor = editor();
        let r = |id| ObjectRef::new(id, 0);
        let leaving = editor
            .remove_widgets_from_form(&[(r(6), Some(r(5)))])
            .expect("remove a");
        assert_eq!(kids(&editor, 5), vec![Object::Reference(r(7))]);
        assert!(!leaving.contains(&r(5)), "grp keeps b");

        let leaving = editor
            .remove_widgets_from_form(&[(r(7), Some(r(5)))])
            .expect("remove b");
        assert!(kids(&editor, 5).is_empty());
        assert!(leaving.contains(&r(5)) && leaving.contains(&r(4)), "{leaving:?}");
        assert!(kids(&editor, 4).is_empty(), "grp left top");
        let form = editor
            .current_object(ObjectRef::new(1, 0))
            .and_then(|c| c.as_dict().and_then(|d| d.get("AcroForm")).cloned())
            .expect("the form");
        let fields = form
            .as_dict()
            .and_then(|f| f.get("Fields"))
            .and_then(Object::as_array)
            .cloned()
            .unwrap_or_default();
        assert!(fields.is_empty(), "top left /Fields: {fields:?}");
    }
}

#[cfg(test)]
mod da_font_codes_tests {
    use super::*;

    /// Font object 3 of a file holding only it: `font` is its dictionary.
    fn font(font: &str) -> crate::fonts::FontInfo {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
            font,
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        let doc = PdfDocument::from_bytes(pdf).expect("fixture opens");
        let dict = doc.load_object(ObjectRef::new(3, 0)).expect("the font");
        crate::fonts::FontInfo::from_dict(&dict, &doc).expect("a font")
    }

    /// §9.6.4: a subset font has glyphs only for the codes it was made with;
    /// a code outside /FirstChar../LastChar or with no width is not used.
    #[test]
    fn test_subset_font_codes_without_a_glyph_are_not_used() {
        let subset = font(
            "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Helvetica \
             /Encoding /WinAnsiEncoding /FirstChar 65 /LastChar 66 /Widths [600 0] >>",
        );
        assert!(da_font_codes(Some(&subset), "A").is_ok());
        assert!(da_font_codes(Some(&subset), "B").is_err(), "B has no width");
        assert!(da_font_codes(Some(&subset), "C").is_err(), "C is past /LastChar");
        let whole = font(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        );
        assert!(da_font_codes(Some(&whole), "ABC").is_ok());
    }

    /// Without a `/DR` font the name is a standard font in WinAnsiEncoding:
    /// a character it lacks is named, never replaced.
    #[test]
    fn test_character_without_a_code_is_named() {
        let codes = da_font_codes(None, "Caf\u{E9}").expect("WinAnsi has these");
        assert_eq!(codes.operand("Caf\u{E9}").as_deref(), Some("(Caf\\351)"));
        let err = match da_font_codes(None, "a\u{3B1}") {
            Ok(_) => panic!("alpha has no WinAnsi code"),
            Err(e) => e,
        };
        assert!(err.contains("U+03B1"), "{err}");
    }

    /// One-byte codes escape the string delimiters; two-byte codes are hex.
    #[test]
    fn test_operands_are_written_in_the_font_codes() {
        let one = DaFontCodes {
            codes: HashMap::from([('(', 0x28), (')', 0x29), ('\\', 0x5C), ('x', 0x78)]),
            two_byte: false,
        };
        assert_eq!(one.operand("(x)\\").as_deref(), Some("(\\(x\\)\\\\)"));
        assert_eq!(one.operand("x\ny").as_deref(), None, "no code for y");
        let two = DaFontCodes {
            codes: HashMap::from([('A', 1), ('B', 2)]),
            two_byte: true,
        };
        assert_eq!(two.operand("AB").as_deref(), Some("<00010002>"));
    }
}

#[cfg(test)]
mod incremental_trailer_tests {
    use super::*;

    /// §7.5.6 and Table 15: the update carries the previous trailer's
    /// entries, not a cross-reference stream's own keys (Table 17, Table 5),
    /// and writes /Size, /Prev, /Root, /Info and /ID itself.
    #[test]
    fn test_stream_only_keys_are_not_carried_into_a_classic_trailer() {
        let stream_only = [
            "Type",
            "W",
            "Index",
            "Filter",
            "DecodeParms",
            "Length",
            "DL",
        ];
        for key in stream_only.into_iter().chain(["XRefStm"]) {
            assert!(!incremental_trailer_carries(key), "{key}");
        }
        for key in ["Size", "Prev", "Root", "Info", "ID"] {
            assert!(!incremental_trailer_carries(key), "{key} is written by the update");
        }
        assert!(incremental_trailer_carries("Encrypt"));
        assert!(incremental_trailer_carries("AdditionalKey"));
    }
}

#[cfg(test)]
mod annots_without_tests {
    use super::*;

    /// A page whose `/Annots` holds a Square (4), its Popup (5), a Link (6)
    /// and an inline Text note.
    fn editor() -> DocumentEditor {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
             /Annots [4 0 R 5 0 R 6 0 R << /Type /Annot /Subtype /Text /Rect [0 0 9 9] >>] >>",
            "<< /Type /Annot /Subtype /Square /Rect [0 0 10 10] /Popup 5 0 R >>",
            "<< /Type /Annot /Subtype /Popup /Rect [0 20 10 30] /Parent 4 0 R >>",
            "<< /Type /Annot /Subtype /Link /Rect [0 40 10 50] >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("open")
    }

    fn page_dict(editor: &mut DocumentEditor) -> HashMap<String, Object> {
        editor
            .load_source_object(ObjectRef::new(3, 0))
            .expect("page")
            .as_dict()
            .cloned()
            .expect("dict")
    }

    #[test]
    fn test_a_consumed_annotation_leaves_with_its_popup_and_the_others_stay() {
        let mut editor = editor();
        let page = page_dict(&mut editor);
        let kept = editor
            .annots_without(&page, |slot, _, _| slot == 0)
            .expect("some stay");
        let kept = kept.as_array().expect("array");
        assert_eq!(kept.len(), 2, "the link and the inline note stay: {kept:?}");
        assert_eq!(kept[0].as_reference(), Some(ObjectRef::new(6, 0)));
        assert!(matches!(kept[1], Object::Dictionary(_)), "the inline note stays inline");
    }

    #[test]
    fn test_no_annots_are_left_when_every_entry_is_consumed() {
        let mut editor = editor();
        let page = page_dict(&mut editor);
        assert!(editor.annots_without(&page, |_, _, _| true).is_none());
    }
}

#[cfg(test)]
mod rewrite_fidelity_tests {
    use super::*;

    /// A file from `(number, generation, body)` objects; object 1 is the catalog.
    fn pdf_from(objects: &[(u32, u16, &str)]) -> Vec<u8> {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let max = objects.iter().map(|o| o.0).max().unwrap_or(0) as usize;
        let mut offsets: Vec<Option<(usize, u16)>> = vec![None; max + 1];
        for (id, gen, body) in objects {
            offsets[*id as usize] = Some((pdf.len(), *gen));
            pdf.extend_from_slice(format!("{id} {gen} obj\n{body}\nendobj\n").as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", max + 1).as_bytes());
        for entry in &offsets[1..] {
            match entry {
                Some((off, gen)) => {
                    pdf.extend_from_slice(format!("{off:010} {gen:05} n \n").as_bytes())
                },
                None => pdf.extend_from_slice(b"0000000000 65535 f \n"),
            }
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", max + 1)
                .as_bytes(),
        );
        pdf
    }

    fn nested_tree() -> Vec<u8> {
        pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 2 >>"),
            (3, 0, "<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 2 /Rotate 90 >>"),
            (4, 0, "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 10 10] >>"),
            (5, 0, "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 10 10] >>"),
        ])
    }

    #[test]
    fn test_intermediate_page_nodes_are_the_inner_pages_nodes_only() {
        let editor = DocumentEditor::from_bytes(nested_tree()).unwrap();
        let nodes = editor.intermediate_page_nodes(ObjectRef::new(2, 0));
        assert_eq!(nodes, HashSet::from([3]));
    }

    #[test]
    fn test_flat_page_tree_has_no_intermediate_nodes() {
        let editor = DocumentEditor::from_bytes(pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>"),
        ]))
        .unwrap();
        assert!(editor
            .intermediate_page_nodes(ObjectRef::new(2, 0))
            .is_empty());
    }

    #[test]
    fn test_leaf_attached_to_root_takes_inherited_entries_and_root_parent() {
        let editor = DocumentEditor::from_bytes(nested_tree()).unwrap();
        let root = ObjectRef::new(2, 0);
        let leaf = editor.source.get_page_ref(0).unwrap();
        let page = editor.source.load_object(leaf).unwrap();
        let attached = editor.attach_page_to_root(page, 0, root).unwrap();
        let dict = attached.as_dict().unwrap();
        assert_eq!(dict.get("Parent"), Some(&Object::Reference(root)));
        assert_eq!(dict.get("Rotate"), Some(&Object::Integer(90)));
        assert!(dict.contains_key("MediaBox"));
    }

    #[test]
    fn test_save_keeps_the_generation_of_a_source_object() {
        let mut editor = DocumentEditor::from_bytes(pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Foo 4 2 R >>"),
            (4, 2, "<< /Bar 1 >>"),
        ]))
        .unwrap();
        editor.set_title("t");
        let out = editor.save_to_bytes().unwrap();
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("4 2 obj"), "the definition keeps generation 2");
        assert!(text.contains("00002 n"), "the cross-reference entry records it");
    }

    #[test]
    fn test_removed_annotation_refs_names_the_annotations_the_list_dropped() {
        let mut editor = DocumentEditor::from_bytes(pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (
                3,
                0,
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Annots [4 0 R 5 0 R] >>",
            ),
            (4, 0, "<< /Type /Annot /Subtype /Text /Rect [0 0 1 1] >>"),
            (5, 0, "<< /Type /Annot /Subtype /Text /Rect [2 2 3 3] >>"),
        ]))
        .unwrap();
        let mut page = editor.get_page(0).unwrap();
        assert_eq!(page.annotations()[1].source_ref(), Some(ObjectRef::new(5, 0)));
        page.remove_annotation(1);
        editor.save_page(page).unwrap();
        assert_eq!(editor.removed_annotation_refs(0, false), HashSet::from([ObjectRef::new(5, 0)]));
    }

    /// The save raises the "cannot be matched" warning once; the page write
    /// asks again without reporting. The sink drops a repeat of a recent
    /// warning, so other warnings are pushed between the calls to push the
    /// first out of its window: a call that reported would then be kept.
    #[test]
    fn test_removed_annotation_refs_reports_only_when_asked() {
        let mut editor = DocumentEditor::from_bytes(pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (
                3,
                0,
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Annots [4 0 R 5 0 R] >>",
            ),
            (4, 0, "<< /Type /Annot /Subtype /Text /Rect [0 0 1 1] >>"),
            (5, 0, "<< /Type /Annot /Subtype /Text /Rect [2 2 3 3] >>"),
        ]))
        .unwrap();
        let mut page = editor.get_page(0).unwrap();
        let copy = page.annotation(0).unwrap().original().unwrap().clone();
        page.annotations_mut()[0] = crate::editor::dom::AnnotationWrapper::from_read(copy);
        page.remove_annotation(1);
        editor.save_page(page).unwrap();
        let count = |editor: &DocumentEditor| {
            editor
                .source
                .structured_warnings()
                .iter()
                .filter(|w| w.message.contains("cannot be matched"))
                .count()
        };
        let filler = |editor: &DocumentEditor| {
            for i in 0..40 {
                editor
                    .source
                    .push_structured_warning(crate::extractors::warnings::Warning {
                        category: crate::extractors::warnings::WarningCategory::ContentSkipped,
                        page: Some(0),
                        message: format!("filler {i}"),
                        spec_section: None,
                    });
            }
        };
        editor.removed_annotation_refs(0, true);
        assert_eq!(count(&editor), 1);
        filler(&editor);
        editor.removed_annotation_refs(0, false);
        assert_eq!(count(&editor), 1, "a call that does not report adds nothing");
        // The filler really does push a repeat out of the window.
        editor.removed_annotation_refs(0, true);
        assert_eq!(count(&editor), 2);
    }

    #[test]
    fn test_set_outline_with_a_page_out_of_range_is_an_error() {
        let mut editor = DocumentEditor::from_bytes(nested_tree()).unwrap();
        let mut outline = crate::writer::OutlineBuilder::new();
        outline.add_item(crate::writer::OutlineItem::new("x", 5));
        editor.set_outline(outline);
        assert!(editor.stage_outline_change().is_err());
        assert!(editor.outline_change.is_some(), "the request stays for the caller to fix");
    }
    fn tagged_destination() -> Vec<u8> {
        pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /StructParents 0 >>"),
        ])
    }

    fn mark_info_of(editor: &DocumentEditor) -> HashMap<String, Object> {
        editor
            .current_object(ObjectRef::new(1, 0))
            .and_then(|c| c.as_dict().and_then(|d| d.get("MarkInfo").cloned()))
            .and_then(|m| m.as_dict().cloned())
            .expect("MarkInfo")
    }

    #[test]
    fn test_import_into_tagged_document_stages_suspects() {
        let mut editor = DocumentEditor::from_bytes(tagged_destination()).unwrap();
        let imported = pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Contents 4 0 R >>"),
            (4, 0, "<< /Length 3 >>\nstream\n0 g\nendstream"),
        ]);
        editor.merge_from_bytes(&imported).unwrap();
        editor.stage_suspect_untagged_imports().unwrap();
        let mark_info = mark_info_of(&editor);
        assert_eq!(mark_info.get("Suspects"), Some(&Object::Boolean(true)));
        assert_eq!(mark_info.get("Marked"), Some(&Object::Boolean(true)));
    }

    #[test]
    fn test_import_of_a_page_without_content_stages_no_suspects() {
        let mut editor = DocumentEditor::from_bytes(tagged_destination()).unwrap();
        let imported = pdf_from(&[
            (1, 0, "<< /Type /Catalog /Pages 2 0 R >>"),
            (2, 0, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
            (3, 0, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>"),
        ]);
        editor.merge_from_bytes(&imported).unwrap();
        editor.stage_suspect_untagged_imports().unwrap();
        assert!(!mark_info_of(&editor).contains_key("Suspects"));
    }

    #[test]
    fn test_tagged_document_without_imports_is_not_flagged() {
        let mut editor = DocumentEditor::from_bytes(tagged_destination()).unwrap();
        editor.stage_suspect_untagged_imports().unwrap();
        assert!(!mark_info_of(&editor).contains_key("Suspects"));
    }
}

#[cfg(test)]
mod inline_annotation_redaction_tests {
    use super::*;

    /// A page showing a word, with two annotations written inline in its
    /// `/Annots` (a FreeText note over the word, whose appearance stream 6
    /// draws its own text, and a Link far below it) and an indirect Stamp (5)
    /// far below too. With `indirect_array` the page names its `/Annots` array
    /// as object 8 instead of writing it in the page.
    fn editor(indirect_array: bool) -> DocumentEditor {
        let content = b"BT /F1 12 Tf 72 720 Td (Public) Tj ET";
        let appearance = b"BT /F1 9 Tf 2 2 Td (marker inside the note) Tj ET";
        let mut objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            if indirect_array {
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
                  /Resources << /Font << /F1 7 0 R >> >> /Annots 8 0 R >>"
                    .to_vec()
            } else {
                b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 7 0 R >> >> \
              /Annots [<< /Type /Annot /Subtype /FreeText /Rect [60 700 200 740] /P 3 0 R \
              /Contents (words of the note) /DA (/F1 9 Tf 0 g) /AP << /N 6 0 R >> >> \
              5 0 R << /Type /Annot /Subtype /Link /Rect [72 100 272 130] /Border [0 0 0] \
              /A << /S /URI /URI (https://example.com/) >> >>] >>"
                    .to_vec()
            },
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat(),
            b"<< /Type /Annot /Subtype /Stamp /Rect [72 400 172 450] /P 3 0 R >>".to_vec(),
            [
                format!(
                    "<< /Type /XObject /Subtype /Form /BBox [0 0 140 40] \
                     /Resources << /Font << /F1 7 0 R >> >> /Length {} >>\nstream\n",
                    appearance.len()
                )
                .into_bytes(),
                appearance.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        if indirect_array {
            objects.push(
                b"[<< /Type /Annot /Subtype /FreeText /Rect [60 700 200 740] /P 3 0 R \
              /Contents (words of the note) /DA (/F1 9 Tf 0 g) /AP << /N 6 0 R >> >> \
              5 0 R << /Type /Annot /Subtype /Link /Rect [72 100 272 130] /Border [0 0 0] \
              /A << /S /URI /URI (https://example.com/) >> >>]"
                    .to_vec(),
            );
        }
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(o);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("open")
    }

    #[test]
    fn test_an_inline_annotation_under_a_destructive_redaction_leaves_with_its_appearance() {
        redact_and_check(editor(false));
    }

    #[test]
    fn test_an_inline_annotation_in_an_annotation_array_object_leaves_with_the_array() {
        redact_and_check(editor(true));
    }

    fn redact_and_check(mut editor: DocumentEditor) {
        editor
            .add_redaction(0, [60.0, 700.0, 200.0, 740.0], None)
            .expect("region");
        editor
            .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
            .expect("redact");
        let saved = editor.save_to_bytes().expect("save");
        let contains = |needle: &[u8]| saved.windows(needle.len()).any(|w| w == needle);
        assert!(!contains(b"words of the note"), "the note's text was written out");
        assert!(!contains(b"marker inside the note"), "the note's appearance was written out");
        let doc = crate::PdfDocument::from_bytes(saved).expect("reopen");
        let mut kept: Vec<String> = doc
            .get_annotations(0)
            .expect("annotations")
            .into_iter()
            .filter_map(|a| a.subtype)
            .collect();
        kept.sort();
        assert_eq!(kept, ["Link", "Stamp"], "the annotations outside the region stay");
    }

    /// A page with an inline FreeText note over its word and an inline Link
    /// over it too (pointing at this page), and a Stamp far below that shares
    /// the note's appearance stream (6).
    fn editor_sharing() -> DocumentEditor {
        let content =
            b"BT /F1 12 Tf 72 720 Td (Public) Tj ET BT /F1 12 Tf 72 300 Td (Elsewhere) Tj ET";
        let appearance = b"0 0 1 rg 0 0 140 40 re f";
        let stream = |dict: &str, data: &[u8]| {
            [
                format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes(),
                data.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat()
        };
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 7 0 R >> >> \
              /Annots [<< /Type /Annot /Subtype /FreeText /Rect [60 700 200 740] /P 3 0 R \
              /Contents (words of the note) /DA (/F1 9 Tf 0 g) /AP << /N 6 0 R >> >> \
              << /Type /Annot /Subtype /Link /Rect [60 700 200 740] /Dest [3 0 R /Fit] >> \
              5 0 R] >>"
                .to_vec(),
            stream("", content),
            b"<< /Type /Annot /Subtype /Stamp /Rect [72 400 172 450] /P 3 0 R \
              /AP << /N 6 0 R >> >>"
                .to_vec(),
            stream("/Type /XObject /Subtype /Form /BBox [0 0 140 40]", appearance),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(o);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("open")
    }

    fn redacted(mut editor: DocumentEditor, flatten: bool) -> Vec<u8> {
        editor
            .add_redaction(0, [60.0, 700.0, 200.0, 740.0], None)
            .expect("region");
        editor
            .apply_redactions_destructive(crate::redaction::RedactionOptions::default())
            .expect("redact");
        if flatten {
            editor.flatten_page_annotations(0).expect("flatten");
        }
        editor.save_to_bytes().expect("save")
    }

    #[test]
    fn test_what_a_removed_inline_annotation_shares_with_a_kept_one_stays() {
        let saved = redacted(editor_sharing(), false);
        let doc = crate::PdfDocument::from_bytes(saved).expect("reopen");
        let stamp = doc
            .get_annotations(0)
            .expect("annotations")
            .into_iter()
            .find(|a| a.subtype.as_deref() == Some("Stamp"))
            .expect("the stamp outside the region stays");
        let ap = stamp
            .raw_dict
            .as_ref()
            .and_then(|d| d.get("AP"))
            .and_then(|ap| ap.as_dict())
            .and_then(|ap| ap.get("N"))
            .and_then(|n| n.as_reference())
            .expect("the stamp keeps its appearance");
        assert!(
            doc.load_object(ap)
                .is_ok_and(|o| matches!(o, Object::Stream { .. })),
            "the appearance the stamp shared with the removed note is still written"
        );
        assert!(
            doc.extract_text(0).expect("text").contains("Elsewhere"),
            "a removed link that points at its own page leaves the page's content"
        );
    }

    #[test]
    fn test_flattening_after_a_destructive_redaction_paints_no_removed_annotation_back() {
        let saved = redacted(editor(false), true);
        let contains = |needle: &[u8]| saved.windows(needle.len()).any(|w| w == needle);
        assert!(
            !contains(b"marker inside the note"),
            "the removed note's appearance was painted back"
        );
    }

    /// Two pages sharing one annotation array object (8) that holds an inline
    /// Link over page 1's word, whose action is object 9.
    fn editor_shared_array() -> DocumentEditor {
        let content = b"BT /F1 12 Tf 72 720 Td (Public) Tj ET";
        let objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            b"<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 7 0 R >> >> /Annots 8 0 R >>"
                .to_vec(),
            [
                format!("<< /Length {} >>\nstream\n", content.len()).into_bytes(),
                content.to_vec(),
                b"\nendstream".to_vec(),
            ]
            .concat(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots 8 0 R >>".to_vec(),
            b"<< >>".to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
            b"[<< /Type /Annot /Subtype /Link /Rect [60 700 200 740] /A 9 0 R >>]".to_vec(),
            b"<< /S /URI /URI (https://example.com/shared) >>".to_vec(),
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(o);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
        );
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        DocumentEditor::from_bytes(pdf).expect("open")
    }

    #[test]
    fn test_an_annotation_array_another_page_shares_keeps_what_it_holds_for_that_page() {
        let saved = redacted(editor_shared_array(), false);
        let doc = crate::PdfDocument::from_bytes(saved).expect("reopen");
        assert!(
            doc.get_annotations(0).expect("annotations").is_empty(),
            "the link under the region leaves the redacted page"
        );
        let link = doc
            .get_annotations(1)
            .expect("annotations")
            .into_iter()
            .find(|a| a.subtype.as_deref() == Some("Link"))
            .expect("the other page keeps the shared link");
        let action = link.raw_dict.as_ref().and_then(|d| d.get("A")).cloned();
        let resolved = match action {
            Some(Object::Reference(r)) => doc.load_object(r).ok(),
            other => other,
        };
        assert!(
            resolved
                .as_ref()
                .and_then(|a| a.as_dict())
                .is_some_and(|a| a.contains_key("URI")),
            "the other page's link keeps its action: {resolved:?}"
        );
    }

    #[test]
    fn test_clearing_erase_regions_moves_the_edit_generation() {
        let mut editor = editor(false);
        editor
            .erase_region(0, [0.0, 0.0, 10.0, 10.0])
            .expect("erase");
        let before = editor.edit_generation();
        editor.clear_erase_regions(0);
        assert!(
            editor.edit_generation() > before,
            "clearing a page's erase regions left the edit generation where it was"
        );
    }
}
