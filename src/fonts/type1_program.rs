//! Type 1 font programs: `eexec` decryption, charstring decoding and a
//! charstring interpreter that yields glyph outlines.
//!
//! A `/FontFile` stream (ISO 32000-1:2008 §9.9, Table 126) holds a Type 1
//! font program in PFA or PFB form: a clear-text prologue (the `/FontMatrix`
//! and the built-in `/Encoding`), then a portion encrypted with the `eexec`
//! scheme that carries the `/Subrs` and `/CharStrings`, each charstring
//! encrypted once more with its own key. None of that is an sfnt, so the
//! OpenType readers the renderer uses for TrueType and CFF cannot open it, and
//! until this module every embedded Type 1 face was drawn with a substitute —
//! which is why three pages differing only in which face they embed rendered
//! byte-identically, and why a Nimbus italic came out upright and its
//! `fi` ligature was followed by a gap: the substitute had neither the
//! slant nor the ligature.
//!
//! The format is the Adobe *Type 1 Font Format* specification (1990), which
//! ISO 32000-1 incorporates by reference for `FontFile`. This module
//! implements what a renderer needs from it and nothing else: the encryption
//! (chapter 7), the charstring number encoding and operators (chapter 6),
//! `Subrs`, `seac`, `div`, `sbw`/`hsbw` and the Flex / hint-replacement
//! `OtherSubrs` protocol (chapter 8). Hints are parsed and discarded.

use std::collections::HashMap;

/// A parsed Type 1 font program.
#[derive(Debug)]
pub struct Type1Program {
    /// `/FontMatrix`, mapping glyph space to text space. `[0.001 0 0 0.001 0 0]`
    /// for nearly every font; an oblique face carries its slant here.
    pub font_matrix: [f32; 6],
    /// The built-in encoding: code → glyph name. Empty when the program
    /// declares `StandardEncoding`.
    pub builtin_encoding: HashMap<u8, String>,
    /// True when the program's `/Encoding` is `StandardEncoding`.
    pub uses_standard_encoding: bool,
    /// Decrypted charstrings by glyph name, each with its outline once drawn.
    charstrings: HashMap<String, Charstring>,
    /// Decrypted subroutines by index.
    subrs: Vec<Vec<u8>>,
    /// The bytes of the outlines kept, within
    /// [`GLYPH_OUTLINES_MAX_BYTES`](super::font_dict::GLYPH_OUTLINES_MAX_BYTES)
    /// and the process's share.
    outline_bytes: super::font_dict::OutlineBytes,
}

/// A decrypted charstring and the outline interpreted from it the first time
/// it is drawn.
#[derive(Debug)]
struct Charstring {
    bytes: Vec<u8>,
    outline: std::sync::OnceLock<std::sync::Arc<Type1Glyph>>,
}

/// One outline, in glyph space (the units `/FontMatrix` maps to text space).
#[derive(Debug, Clone, Default)]
pub struct Type1Glyph {
    /// The path, as move/line/cubic commands.
    pub path: Vec<PathOp>,
    /// The advance width from `hsbw` / `sbw`, in glyph space.
    pub advance: f32,
}

/// A path command in glyph space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathOp {
    /// Start a new subpath.
    MoveTo(f32, f32),
    /// Straight segment.
    LineTo(f32, f32),
    /// Cubic Bézier segment: two control points and the end point.
    CurveTo(f32, f32, f32, f32, f32, f32),
    /// Close the current subpath.
    Close,
}

const EEXEC_KEY: u16 = 55665;
const CHARSTRING_KEY: u16 = 4330;

/// Decrypt `data` with the Type 1 scheme (spec chapter 7), dropping the
/// first `skip` bytes of plaintext (4 for eexec, `lenIV` for charstrings).
fn decrypt(data: &[u8], key: u16, skip: usize) -> Vec<u8> {
    let mut r: u16 = key;
    let c1: u16 = 52845;
    let c2: u16 = 22719;
    let mut out = Vec::with_capacity(data.len().saturating_sub(skip));
    for (i, &c) in data.iter().enumerate() {
        let plain = c ^ (r >> 8) as u8;
        r = (c as u16).wrapping_add(r).wrapping_mul(c1).wrapping_add(c2);
        if i >= skip {
            out.push(plain);
        }
    }
    out
}

/// Strip PFB segment headers if present, yielding the concatenated program.
fn unwrap_pfb(data: &[u8]) -> Vec<u8> {
    if data.len() < 6 || data[0] != 0x80 {
        return data.to_vec();
    }
    let mut out = Vec::with_capacity(data.len());
    let mut pos = 0;
    while pos + 6 <= data.len() && data[pos] == 0x80 {
        let kind = data[pos + 1];
        if kind == 3 {
            break;
        }
        let len = u32::from_le_bytes([data[pos + 2], data[pos + 3], data[pos + 4], data[pos + 5]])
            as usize;
        let start = pos + 6;
        let end = (start + len).min(data.len());
        out.extend_from_slice(&data[start..end]);
        pos = end;
    }
    out
}

fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from >= hay.len() {
        return None;
    }
    hay[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

fn is_hex_digit(b: u8) -> bool {
    b.is_ascii_hexdigit()
}

fn hex_value(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

/// A minimal PostScript tokenizer over the decrypted private portion: enough
/// to find `/lenIV`, `/Subrs`, `/CharStrings` and the `RD`/`-|` binary runs.
struct Tokens<'a> {
    data: &'a [u8],
    pos: usize,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok<'a> {
    Name(&'a [u8]),
    Int(i64),
    Word(&'a [u8]),
    Other,
}

impl<'a> Tokens<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b'%' {
                while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn next(&mut self) -> Option<Tok<'a>> {
        self.skip_ws();
        if self.pos >= self.data.len() {
            return None;
        }
        let start = self.pos;
        let b = self.data[start];
        let delim = |c: u8| {
            c.is_ascii_whitespace()
                || matches!(c, b'/' | b'{' | b'}' | b'[' | b']' | b'(' | b')' | b'<' | b'>')
        };
        if b == b'/' {
            self.pos += 1;
            let s = self.pos;
            while self.pos < self.data.len() && !delim(self.data[self.pos]) {
                self.pos += 1;
            }
            return Some(Tok::Name(&self.data[s..self.pos]));
        }
        if matches!(b, b'{' | b'}' | b'[' | b']' | b'(' | b')' | b'<' | b'>') {
            self.pos += 1;
            return Some(Tok::Other);
        }
        while self.pos < self.data.len() && !delim(self.data[self.pos]) {
            self.pos += 1;
        }
        let word = &self.data[start..self.pos];
        if let Ok(s) = std::str::from_utf8(word) {
            if let Ok(n) = s.parse::<i64>() {
                return Some(Tok::Int(n));
            }
        }
        Some(Tok::Word(word))
    }

    /// After `n RD `, the binary run of `n` bytes starts one space past the
    /// `RD` (or `-|`) token. Returns it and advances past it.
    fn binary_run(&mut self, n: usize) -> Option<&'a [u8]> {
        // Exactly one space separates the RD token from the data.
        if self.pos < self.data.len() && self.data[self.pos] == b' ' {
            self.pos += 1;
        }
        let end = self.pos.checked_add(n)?;
        if end > self.data.len() {
            return None;
        }
        let run = &self.data[self.pos..end];
        self.pos = end;
        Some(run)
    }
}

impl Type1Program {
    /// The `/lenIV` of a decrypted Private dictionary: the count of random
    /// bytes each charstring opens with, 4 where the entry is absent, and
    /// `None` for -1, charstrings stored without encryption (Adobe Type 1
    /// Font Format, §7.2). Any other value is not one the format defines and
    /// reads as the default.
    fn len_iv(private: &[u8]) -> Option<usize> {
        let declared = find(private, b"/lenIV", 0).and_then(|i| {
            let mut t = Tokens::new(&private[i..]);
            t.next(); // /lenIV
            match t.next() {
                Some(Tok::Int(n)) => Some(n),
                _ => None,
            }
        });
        match declared {
            Some(-1) => None,
            Some(n) if (0..=255).contains(&n) => Some(n as usize),
            _ => Some(4),
        }
    }

    /// Whether `data` looks like a Type 1 program (PFA or PFB) at all.
    pub fn looks_like_type1(data: &[u8]) -> bool {
        if data.starts_with(b"%!")
            || (data.len() > 6 && data[0] == 0x80 && matches!(data[1], 1 | 2))
        {
            return true;
        }
        // A subset that dropped the `%!` comment still opens with PostScript
        // and reaches `eexec` within its prologue.
        matches!(data.first(), Some(b'/' | b'%'))
            && find(&data[..data.len().min(16 * 1024)], b"eexec", 0).is_some()
    }

    /// Parse a PFA or PFB program. `None` when the bytes are not a Type 1
    /// program or carry no `/CharStrings`.
    pub fn parse(data: &[u8]) -> Option<Self> {
        crate::work::add(crate::work::Work::Type1ProgramParses, 1);
        let data = unwrap_pfb(data);
        let eexec_pos = find(&data, b"eexec", 0)?;
        let clear = &data[..eexec_pos];

        let font_matrix = parse_font_matrix(clear).unwrap_or([0.001, 0.0, 0.0, 0.001, 0.0, 0.0]);
        let (builtin_encoding, uses_standard_encoding) = parse_builtin_encoding(clear);

        // The encrypted portion begins after `eexec` and its line end. It may
        // be binary or hex; four hex digits open the hex form.
        let mut p = eexec_pos + 5;
        while p < data.len() && matches!(data[p], b'\r' | b'\n' | b' ' | b'\t') {
            p += 1;
        }
        let enc = &data[p..];
        let is_hex = enc.len() >= 4 && enc[..4].iter().all(|&b| is_hex_digit(b));
        let cipher: Vec<u8> = if is_hex {
            let mut out = Vec::with_capacity(enc.len() / 2);
            let mut hi: Option<u8> = None;
            for &b in enc {
                if !is_hex_digit(b) {
                    continue;
                }
                match hi {
                    None => hi = Some(hex_value(b)),
                    Some(h) => {
                        out.push((h << 4) | hex_value(b));
                        hi = None;
                    },
                }
            }
            out
        } else {
            enc.to_vec()
        };
        let private = decrypt(&cipher, EEXEC_KEY, 4);

        let len_iv = Self::len_iv(&private);

        let subrs = parse_subrs(&private, len_iv);
        let charstrings = parse_charstrings(&private, len_iv)?;
        if charstrings.is_empty() {
            return None;
        }
        Some(Self {
            font_matrix,
            builtin_encoding,
            uses_standard_encoding,
            charstrings: charstrings
                .into_iter()
                .map(|(name, bytes)| {
                    let outline = std::sync::OnceLock::new();
                    (name, Charstring { bytes, outline })
                })
                .collect(),
            subrs,
            outline_bytes: Default::default(),
        })
    }

    /// Whether the program has a charstring for `name`.
    pub fn has_glyph(&self, name: &str) -> bool {
        self.charstrings.contains_key(name)
    }

    /// Number of charstrings.
    pub fn glyph_count(&self) -> usize {
        self.charstrings.len()
    }

    /// Interpret the charstring for `name` into an outline. `None` when the
    /// glyph does not exist.
    pub fn glyph(&self, name: &str) -> Option<Type1Glyph> {
        let cs = &self.charstrings.get(name)?.bytes;
        crate::work::add(crate::work::Work::GlyphOutlinesBuilt, 1);
        let mut interp = Interp::new(self);
        interp.run(cs, 0);
        interp.finish();
        Some(Type1Glyph {
            path: interp.path,
            advance: interp.width,
        })
    }
}

impl Type1Program {
    /// The outline for `name`, interpreted once and shared by every later
    /// show of the glyph. `None` when the glyph does not exist.
    pub fn shared_glyph(&self, name: &str) -> Option<std::sync::Arc<Type1Glyph>> {
        let slot = &self.charstrings.get(name)?.outline;
        if let Some(kept) = slot.get() {
            return Some(kept.clone());
        }
        let glyph = std::sync::Arc::new(self.glyph(name)?);
        let bytes = 64 + glyph.path.capacity() * std::mem::size_of::<PathOp>();
        if self.outline_bytes.take(bytes) {
            return Some(slot.get_or_init(|| glyph).clone());
        }
        Some(glyph)
    }
}

fn parse_font_matrix(clear: &[u8]) -> Option<[f32; 6]> {
    let i = find(clear, b"/FontMatrix", 0)?;
    let start = find(clear, b"[", i)?;
    let end = find(clear, b"]", start)?;
    let body = std::str::from_utf8(&clear[start + 1..end]).ok()?;
    let nums: Vec<f32> = body
        .split_whitespace()
        .filter_map(|s| s.parse::<f32>().ok())
        .collect();
    if nums.len() != 6 {
        return None;
    }
    Some([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]])
}

fn parse_builtin_encoding(clear: &[u8]) -> (HashMap<u8, String>, bool) {
    let mut map = HashMap::new();
    let Some(i) = find(clear, b"/Encoding", 0) else {
        return (map, false);
    };
    let mut t = Tokens::new(&clear[i + 9..]);
    if let Some(Tok::Word(w)) = t.next() {
        if w == b"StandardEncoding" {
            return (map, true);
        }
    }
    // `dup <code> /<name> put` entries until `readonly def` / `def`.
    let mut t = Tokens::new(&clear[i..]);
    let mut pending_code: Option<u8> = None;
    let mut saw_dup = false;
    while let Some(tok) = t.next() {
        match tok {
            Tok::Word(b"dup") => {
                saw_dup = true;
                pending_code = None;
            },
            Tok::Int(n) if saw_dup && pending_code.is_none() => {
                if (0..=255).contains(&n) {
                    pending_code = Some(n as u8);
                } else {
                    saw_dup = false;
                }
            },
            Tok::Name(name) if saw_dup => {
                if let Some(code) = pending_code.take() {
                    if let Ok(s) = std::str::from_utf8(name) {
                        map.insert(code, s.to_string());
                    }
                }
                saw_dup = false;
            },
            Tok::Word(b"readonly") | Tok::Word(b"def") if !map.is_empty() => break,
            _ => {},
        }
    }
    (map, false)
}

/// A charstring as its program stores it: decrypted with the charstring key
/// and its first `n` bytes skipped for `/lenIV n`, or as it stands where
/// `/lenIV` is -1 — Adobe's Type 1 Font Format (§7.2) gives -1 for charstrings
/// stored without encryption.
fn charstring(run: &[u8], len_iv: Option<usize>) -> Vec<u8> {
    match len_iv {
        Some(n) => decrypt(run, CHARSTRING_KEY, n),
        None => run.to_vec(),
    }
}

fn parse_subrs(private: &[u8], len_iv: Option<usize>) -> Vec<Vec<u8>> {
    let mut subrs: Vec<Vec<u8>> = Vec::new();
    let Some(i) = find(private, b"/Subrs", 0) else {
        return subrs;
    };
    let mut t = Tokens::new(&private[i..]);
    t.next(); // /Subrs
    let count = match t.next() {
        Some(Tok::Int(n)) if n >= 0 => n as usize,
        _ => return subrs,
    };
    subrs.resize(count.min(65536), Vec::new());
    // Entries: `dup <index> <len> RD <bytes> NP`
    let mut seen = 0usize;
    while seen < count {
        let Some(tok) = t.next() else { break };
        match tok {
            Tok::Word(b"dup") => {
                let idx = match t.next() {
                    Some(Tok::Int(n)) if n >= 0 => n as usize,
                    _ => break,
                };
                let len = match t.next() {
                    Some(Tok::Int(n)) if n >= 0 => n as usize,
                    _ => break,
                };
                // RD or -| token
                let _ = t.next();
                let Some(run) = t.binary_run(len) else { break };
                if idx < subrs.len() {
                    subrs[idx] = charstring(run, len_iv);
                }
                seen += 1;
            },
            Tok::Name(b"CharStrings") => break,
            _ => {},
        }
    }
    subrs
}

fn parse_charstrings(private: &[u8], len_iv: Option<usize>) -> Option<HashMap<String, Vec<u8>>> {
    let i = find(private, b"/CharStrings", 0)?;
    let mut t = Tokens::new(&private[i..]);
    t.next(); // /CharStrings
    let count = match t.next() {
        Some(Tok::Int(n)) if n >= 0 => n as usize,
        _ => 0,
    };
    // The count is the font's word, read from the file; an entry takes at
    // least four bytes (`/a 1 RD x`), so the program itself bounds how many
    // it can hold, as `cff_encoding` bounds its glyph count.
    let mut map: HashMap<String, Vec<u8>> =
        HashMap::with_capacity(count.min(private.len().saturating_sub(i) / 4));
    // Skip to `begin`.
    while let Some(tok) = t.next() {
        if tok == Tok::Word(b"begin") {
            break;
        }
    }
    // Entries: `/<name> <len> RD <bytes> ND`
    while let Some(tok) = t.next() {
        match tok {
            Tok::Name(name) => {
                let len = match t.next() {
                    Some(Tok::Int(n)) if n >= 0 => n as usize,
                    _ => continue,
                };
                let _ = t.next(); // RD / -|
                let Some(run) = t.binary_run(len) else { break };
                if let Ok(s) = std::str::from_utf8(name) {
                    map.insert(s.to_string(), charstring(run, len_iv));
                }
            },
            Tok::Word(b"end") => break,
            _ => {},
        }
    }
    Some(map)
}

/// The charstring interpreter state (Type 1 spec chapter 6).
struct Interp<'a> {
    font: &'a Type1Program,
    stack: Vec<f32>,
    ps_stack: Vec<f32>,
    x: f32,
    y: f32,
    width: f32,
    sbx: f32,
    sby: f32,
    path: Vec<PathOp>,
    open: bool,
    flex_points: Vec<(f32, f32)>,
    in_flex: bool,
    ops: u32,
}

impl<'a> Interp<'a> {
    fn new(font: &'a Type1Program) -> Self {
        Self {
            font,
            stack: Vec::with_capacity(24),
            ps_stack: Vec::new(),
            x: 0.0,
            y: 0.0,
            width: 0.0,
            sbx: 0.0,
            sby: 0.0,
            path: Vec::new(),
            open: false,
            flex_points: Vec::new(),
            in_flex: false,
            ops: 0,
        }
    }

    fn move_to(&mut self, x: f32, y: f32) {
        if self.in_flex {
            self.flex_points.push((x, y));
            return;
        }
        self.close();
        self.path.push(PathOp::MoveTo(x, y));
        self.open = true;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        if !self.open {
            self.path.push(PathOp::MoveTo(self.x, self.y));
            self.open = true;
        }
        self.path.push(PathOp::LineTo(x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        if !self.open {
            self.path.push(PathOp::MoveTo(self.x, self.y));
            self.open = true;
        }
        self.path.push(PathOp::CurveTo(x1, y1, x2, y2, x, y));
    }

    fn close(&mut self) {
        if self.open {
            self.path.push(PathOp::Close);
            self.open = false;
        }
    }

    fn finish(&mut self) {
        self.close();
    }

    /// Run a charstring. Returns `false` when `endchar` was reached.
    fn run(&mut self, cs: &[u8], depth: u32) -> bool {
        if depth > 30 {
            return false;
        }
        let mut i = 0;
        while i < cs.len() {
            self.ops += 1;
            if self.ops > 100_000 {
                return false;
            }
            let v = cs[i];
            i += 1;
            // Numbers (spec 6.2).
            if v >= 32 {
                if v <= 246 {
                    self.stack.push(v as f32 - 139.0);
                } else if v <= 250 {
                    let w = *cs.get(i).unwrap_or(&0) as f32;
                    i += 1;
                    self.stack.push((v as f32 - 247.0) * 256.0 + w + 108.0);
                } else if v <= 254 {
                    let w = *cs.get(i).unwrap_or(&0) as f32;
                    i += 1;
                    self.stack.push(-(v as f32 - 251.0) * 256.0 - w - 108.0);
                } else {
                    if i + 4 > cs.len() {
                        return false;
                    }
                    let n = i32::from_be_bytes([cs[i], cs[i + 1], cs[i + 2], cs[i + 3]]);
                    i += 4;
                    self.stack.push(n as f32);
                }
                continue;
            }
            match v {
                13 => {
                    // hsbw: sbx wx
                    if self.stack.len() >= 2 {
                        self.sbx = self.stack[0];
                        self.width = self.stack[1];
                        self.x = self.sbx;
                        self.y = 0.0;
                    }
                    self.stack.clear();
                },
                9 => {
                    self.close();
                    self.stack.clear();
                },
                1 | 3 => self.stack.clear(), // hstem vstem
                21 => {
                    // rmoveto
                    if self.stack.len() >= 2 {
                        self.x += self.stack[0];
                        self.y += self.stack[1];
                    }
                    let (x, y) = (self.x, self.y);
                    self.move_to(x, y);
                    self.stack.clear();
                },
                22 => {
                    // hmoveto
                    if let Some(&dx) = self.stack.first() {
                        self.x += dx;
                    }
                    let (x, y) = (self.x, self.y);
                    self.move_to(x, y);
                    self.stack.clear();
                },
                4 => {
                    // vmoveto
                    if let Some(&dy) = self.stack.first() {
                        self.y += dy;
                    }
                    let (x, y) = (self.x, self.y);
                    self.move_to(x, y);
                    self.stack.clear();
                },
                5 => {
                    // rlineto
                    if self.stack.len() >= 2 {
                        self.x += self.stack[0];
                        self.y += self.stack[1];
                    }
                    let (x, y) = (self.x, self.y);
                    self.line_to(x, y);
                    self.stack.clear();
                },
                6 => {
                    // hlineto
                    if let Some(&dx) = self.stack.first() {
                        self.x += dx;
                    }
                    let (x, y) = (self.x, self.y);
                    self.line_to(x, y);
                    self.stack.clear();
                },
                7 => {
                    // vlineto
                    if let Some(&dy) = self.stack.first() {
                        self.y += dy;
                    }
                    let (x, y) = (self.x, self.y);
                    self.line_to(x, y);
                    self.stack.clear();
                },
                8 => {
                    // rrcurveto
                    if self.stack.len() >= 6 {
                        let s = &self.stack;
                        let x1 = self.x + s[0];
                        let y1 = self.y + s[1];
                        let x2 = x1 + s[2];
                        let y2 = y1 + s[3];
                        let x = x2 + s[4];
                        let y = y2 + s[5];
                        self.curve_to(x1, y1, x2, y2, x, y);
                        self.x = x;
                        self.y = y;
                    }
                    self.stack.clear();
                },
                30 => {
                    // vhcurveto: dy1 dx2 dy2 dx3
                    if self.stack.len() >= 4 {
                        let s = &self.stack;
                        let x1 = self.x;
                        let y1 = self.y + s[0];
                        let x2 = x1 + s[1];
                        let y2 = y1 + s[2];
                        let x = x2 + s[3];
                        let y = y2;
                        self.curve_to(x1, y1, x2, y2, x, y);
                        self.x = x;
                        self.y = y;
                    }
                    self.stack.clear();
                },
                31 => {
                    // hvcurveto: dx1 dx2 dy2 dy3
                    if self.stack.len() >= 4 {
                        let s = &self.stack;
                        let x1 = self.x + s[0];
                        let y1 = self.y;
                        let x2 = x1 + s[1];
                        let y2 = y1 + s[2];
                        let x = x2;
                        let y = y2 + s[3];
                        self.curve_to(x1, y1, x2, y2, x, y);
                        self.x = x;
                        self.y = y;
                    }
                    self.stack.clear();
                },
                10 => {
                    // callsubr
                    let Some(n) = self.stack.pop() else { continue };
                    let idx = n as i64;
                    // Subrs 0-3 are the Flex / hint-replacement protocol when
                    // the font carries the standard OtherSubrs machinery; they
                    // still work when executed literally, because the
                    // `callothersubr` arm below implements the protocol.
                    if idx >= 0 {
                        if let Some(sub) = self.font.subrs.get(idx as usize) {
                            let sub = sub.clone();
                            if !self.run(&sub, depth + 1) {
                                return false;
                            }
                        }
                    }
                },
                11 => return true, // return
                14 => {
                    // endchar
                    self.close();
                    return false;
                },
                12 => {
                    let v2 = *cs.get(i).unwrap_or(&0);
                    i += 1;
                    match v2 {
                        0 => self.stack.clear(),     // dotsection
                        1 | 2 => self.stack.clear(), // vstem3 hstem3
                        6 => {
                            // seac: asb adx ady bchar achar
                            if self.stack.len() >= 5 {
                                let asb = self.stack[0];
                                let adx = self.stack[1];
                                let ady = self.stack[2];
                                let bchar = self.stack[3] as i32;
                                let achar = self.stack[4] as i32;
                                self.stack.clear();
                                self.seac(asb, adx, ady, bchar, achar, depth);
                            }
                            return false;
                        },
                        7 => {
                            // sbw: sbx sby wx wy
                            if self.stack.len() >= 4 {
                                self.sbx = self.stack[0];
                                self.sby = self.stack[1];
                                self.width = self.stack[2];
                                self.x = self.sbx;
                                self.y = self.sby;
                            }
                            self.stack.clear();
                        },
                        12 => {
                            // div
                            if self.stack.len() >= 2 {
                                let b = self.stack.pop().unwrap_or(1.0);
                                let a = self.stack.pop().unwrap_or(0.0);
                                self.stack.push(if b != 0.0 { a / b } else { 0.0 });
                            }
                        },
                        16 => {
                            // callothersubr: arg1 ... argn n othersubr#
                            let Some(which) = self.stack.pop() else {
                                continue;
                            };
                            let Some(n) = self.stack.pop() else { continue };
                            let n = (n.max(0.0) as usize).min(self.stack.len());
                            let args: Vec<f32> = self.stack.split_off(self.stack.len() - n);
                            self.other_subr(which as i32, &args);
                        },
                        17 => {
                            // pop: move a value from the PostScript stack
                            let v = self.ps_stack.pop().unwrap_or(0.0);
                            self.stack.push(v);
                        },
                        33 => {
                            // setcurrentpoint
                            if self.stack.len() >= 2 {
                                self.x = self.stack[0];
                                self.y = self.stack[1];
                            }
                            self.stack.clear();
                        },
                        _ => self.stack.clear(),
                    }
                },
                _ => self.stack.clear(),
            }
        }
        true
    }

    fn other_subr(&mut self, which: i32, args: &[f32]) {
        match which {
            1 => {
                // Flex begins: the following rmovetos collect reference and
                // control points instead of starting subpaths.
                self.in_flex = true;
                self.flex_points.clear();
            },
            0 => {
                // Flex ends. The charstring has collected seven points
                // through `rmoveto` + OtherSubrs[2]: the reference point,
                // then the two curves' control and end points.
                self.in_flex = false;
                if self.flex_points.len() >= 7 {
                    let p = &self.flex_points;
                    // p[0] is the reference point; p[1..=3] first curve,
                    // p[4..=6] second curve.
                    let (x1, y1) = p[1];
                    let (x2, y2) = p[2];
                    let (x3, y3) = p[3];
                    let (x4, y4) = p[4];
                    let (x5, y5) = p[5];
                    let (x6, y6) = p[6];
                    self.curve_to(x1, y1, x2, y2, x3, y3);
                    self.curve_to(x4, y4, x5, y5, x6, y6);
                    self.x = x6;
                    self.y = y6;
                } else if let Some(&(x, y)) = self.flex_points.last() {
                    self.line_to(x, y);
                    self.x = x;
                    self.y = y;
                }
                self.flex_points.clear();
                // The two `pop`s that follow read back the end point.
                self.ps_stack.clear();
                self.ps_stack.push(self.y);
                self.ps_stack.push(self.x);
            },
            3 => {
                // Hint replacement: `subr# 1 3 callothersubr pop callsubr`.
                // Leave 3 on the PostScript stack so the `pop` fetches a
                // subroutine number that only carries hints.
                self.ps_stack.clear();
                self.ps_stack.push(3.0);
            },
            _ => {
                // Unknown OtherSubr: return the arguments so that any `pop`s
                // that follow get them back in order.
                self.ps_stack.clear();
                for &a in args.iter().rev() {
                    self.ps_stack.push(a);
                }
            },
        }
    }

    /// Standard encoding accented character: draw the base glyph, then the
    /// accent displaced by (adx - asb + sbx_base, ady).
    fn seac(&mut self, asb: f32, adx: f32, ady: f32, bchar: i32, achar: i32, depth: u32) {
        let width = self.width;
        let sbx = self.sbx;
        let base_name = standard_encoding_name(bchar);
        let accent_name = standard_encoding_name(achar);
        if let Some(cs) = base_name
            .and_then(|n| self.font.charstrings.get(n))
            .map(|c| &c.bytes)
        {
            let mut sub = Interp::new(self.font);
            sub.run(cs, depth + 1);
            sub.finish();
            self.path.extend(sub.path);
        }
        if let Some(cs) = accent_name
            .and_then(|n| self.font.charstrings.get(n))
            .map(|c| &c.bytes)
        {
            let mut sub = Interp::new(self.font);
            sub.run(cs, depth + 1);
            sub.finish();
            let dx = sbx - asb + adx;
            let dy = ady;
            for op in sub.path {
                self.path.push(match op {
                    PathOp::MoveTo(x, y) => PathOp::MoveTo(x + dx, y + dy),
                    PathOp::LineTo(x, y) => PathOp::LineTo(x + dx, y + dy),
                    PathOp::CurveTo(a, b, c, d, e, f) => {
                        PathOp::CurveTo(a + dx, b + dy, c + dx, d + dy, e + dx, f + dy)
                    },
                    PathOp::Close => PathOp::Close,
                });
            }
        }
        self.width = width;
    }
}

/// The glyph name of a code in Adobe StandardEncoding, for `seac`.
fn standard_encoding_name(code: i32) -> Option<&'static str> {
    if !(0..=255).contains(&code) {
        return None;
    }
    crate::fonts::cff_encoding::standard_encoding_byte_to_name(code as u8)
}

/// Builders for synthetic Type 1 programs, for tests and fixtures.
///
/// Hidden from the documented API: a regression test needs a Type 1 program
/// built in code (CONTRIBUTING forbids committing a third-party font), and
/// building one means encrypting charstrings and an `eexec` section the way
/// the specification's chapter 7 describes.
#[doc(hidden)]
pub mod synth {
    use super::{CHARSTRING_KEY, EEXEC_KEY};

    /// Encrypt with the Type 1 scheme, prefixing `skip` bytes of padding.
    pub fn encrypt(plain: &[u8], key: u16, skip: usize) -> Vec<u8> {
        let mut r: u16 = key;
        let c1: u16 = 52845;
        let c2: u16 = 22719;
        let mut out = Vec::new();
        let padded: Vec<u8> = std::iter::repeat_n(0u8, skip)
            .chain(plain.iter().copied())
            .collect();
        for &p in &padded {
            let c = p ^ (r >> 8) as u8;
            r = (c as u16).wrapping_add(r).wrapping_mul(c1).wrapping_add(c2);
            out.push(c);
        }
        out
    }

    pub fn num(v: i32) -> Vec<u8> {
        if (-107..=107).contains(&v) {
            vec![(v + 139) as u8]
        } else if (108..=1131).contains(&v) {
            let w = v - 108;
            vec![(w / 256 + 247) as u8, (w % 256) as u8]
        } else if (-1131..=-108).contains(&v) {
            let w = -v - 108;
            vec![(w / 256 + 251) as u8, (w % 256) as u8]
        } else {
            let mut o = vec![255u8];
            o.extend_from_slice(&v.to_be_bytes());
            o
        }
    }

    /// A square glyph: hsbw, then four lines, closepath, endchar.
    pub fn square_charstring() -> Vec<u8> {
        let mut cs = Vec::new();
        cs.extend(num(50));
        cs.extend(num(600));
        cs.push(13); // hsbw
        cs.extend(num(0));
        cs.extend(num(0));
        cs.push(21); // rmoveto
        cs.extend(num(500));
        cs.push(6); // hlineto
        cs.extend(num(500));
        cs.push(7); // vlineto
        cs.extend(num(-500));
        cs.push(6); // hlineto
        cs.push(9); // closepath
        cs.push(14); // endchar
        cs
    }

    /// Build a complete PFA program with the given named charstrings.
    pub fn build_pfa(glyphs: &[(&str, Vec<u8>)], encoding: &[(u8, &str)]) -> Vec<u8> {
        build_pfa_declaring(glyphs, encoding, glyphs.len())
    }

    /// As [`build_pfa`], with `declared` written as the `/CharStrings` count.
    pub fn build_pfa_declaring(
        glyphs: &[(&str, Vec<u8>)],
        encoding: &[(u8, &str)],
        declared: usize,
    ) -> Vec<u8> {
        build_pfa_with(glyphs, encoding, declared, 4)
    }

    /// As [`build_pfa`], declaring `/lenIV -1`: the charstrings and
    /// subroutines stored without encryption.
    pub fn build_pfa_with_clear_charstrings(
        glyphs: &[(&str, Vec<u8>)],
        encoding: &[(u8, &str)],
    ) -> Vec<u8> {
        build_pfa_with(glyphs, encoding, glyphs.len(), -1)
    }

    fn build_pfa_with(
        glyphs: &[(&str, Vec<u8>)],
        encoding: &[(u8, &str)],
        declared: usize,
        len_iv: i32,
    ) -> Vec<u8> {
        let charstring = |cs: &[u8]| -> Vec<u8> {
            if len_iv < 0 {
                cs.to_vec()
            } else {
                encrypt(cs, CHARSTRING_KEY, len_iv as usize)
            }
        };
        let mut clear = String::from("%!PS-AdobeFont-1.0: TestFont\n/FontName /TestFont def\n/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n/Encoding 256 array\n0 1 255 {1 index exch /.notdef put} for\n");
        for (code, name) in encoding {
            clear.push_str(&format!("dup {code} /{name} put\n"));
        }
        clear.push_str("readonly def\ncurrentfile eexec\n");
        let mut private = String::from("dup /Private 8 dict dup begin\n/RD {string currentfile exch readstring pop} executeonly def\n/ND {noaccess def} executeonly def\n/NP {noaccess put} executeonly def\n").into_bytes();
        private.extend_from_slice(format!("/lenIV {len_iv} def\n/Subrs 1 array\n").as_bytes());
        let sub0 = charstring(&[11u8]); // return
        private.extend_from_slice(format!("dup 0 {} RD ", sub0.len()).as_bytes());
        private.extend_from_slice(&sub0);
        private.extend_from_slice(b" NP\nND\nend\n");
        private.extend_from_slice(format!("/CharStrings {declared} dict dup begin\n").as_bytes());
        for (name, cs) in glyphs {
            let enc = charstring(cs);
            private.extend_from_slice(format!("/{name} {} RD ", enc.len()).as_bytes());
            private.extend_from_slice(&enc);
            private.extend_from_slice(b" ND\n");
        }
        private.extend_from_slice(b"end\nend\nmark currentfile closefile\n");
        let cipher = encrypt(&private, EEXEC_KEY, 4);
        let mut out = clear.into_bytes();
        for b in cipher {
            out.extend_from_slice(format!("{b:02x}").as_bytes());
        }
        out.extend_from_slice(b"\n0000000000000000\ncleartomark\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::synth::*;
    use super::*;

    /// `/lenIV -1` stores charstrings without encryption; 4 is the default,
    /// and a declared count is used as it stands.
    #[test]
    fn test_len_iv_minus_one_is_charstrings_in_the_clear() {
        assert_eq!(Type1Program::len_iv(b"/Private 8 dict /lenIV -1 def /Subrs 0 array"), None);
        assert_eq!(Type1Program::len_iv(b"/Private 8 dict /lenIV 0 def"), Some(0));
        assert_eq!(Type1Program::len_iv(b"/Private 8 dict /Subrs 0 array"), Some(4));
        assert_eq!(charstring(&[1, 2, 3], None), vec![1, 2, 3]);
    }

    /// The `/CharStrings` count is the font's word, not a size to reserve:
    /// declared as two billion over two glyphs, it reserved a map for two
    /// billion entries and the allocation aborted the process.
    #[test]
    fn test_a_declared_charstring_count_is_not_a_reservation() {
        let pfa = build_pfa_declaring(
            &[("square", square_charstring()), (".notdef", vec![13, 14])],
            &[(65, "square")],
            2_000_000_000,
        );
        let font = Type1Program::parse(&pfa).expect("parses");
        assert_eq!(font.glyph_count(), 2);
    }

    #[test]
    fn decrypt_inverts_encrypt() {
        let plain = b"hello charstring";
        let enc = encrypt(plain, CHARSTRING_KEY, 4);
        assert_eq!(decrypt(&enc, CHARSTRING_KEY, 4), plain.to_vec());
    }

    #[test]
    fn a_square_charstring_becomes_a_closed_square() {
        let pfa = build_pfa(
            &[("square", square_charstring()), (".notdef", vec![13, 14])],
            &[(65, "square")],
        );
        let font = Type1Program::parse(&pfa).expect("parses");
        assert_eq!(font.builtin_encoding.get(&65).map(String::as_str), Some("square"));
        let g = font.glyph("square").expect("glyph");
        assert_eq!(g.advance, 600.0);
        assert_eq!(
            g.path,
            vec![
                PathOp::MoveTo(50.0, 0.0),
                PathOp::LineTo(550.0, 0.0),
                PathOp::LineTo(550.0, 500.0),
                PathOp::LineTo(50.0, 500.0),
                PathOp::Close,
            ]
        );
    }

    #[test]
    fn pfb_segments_are_unwrapped() {
        let pfa = build_pfa(&[("square", square_charstring())], &[(65, "square")]);
        let eexec = find(&pfa, b"eexec", 0).unwrap() + 6;
        let (clear, rest) = pfa.split_at(eexec);
        let mut pfb = vec![0x80, 1];
        pfb.extend_from_slice(&(clear.len() as u32).to_le_bytes());
        pfb.extend_from_slice(clear);
        pfb.extend_from_slice(&[0x80, 2]);
        pfb.extend_from_slice(&(rest.len() as u32).to_le_bytes());
        pfb.extend_from_slice(rest);
        pfb.extend_from_slice(&[0x80, 3]);
        assert!(Type1Program::looks_like_type1(&pfb));
        let font = Type1Program::parse(&pfb).expect("parses PFB");
        assert!(font.has_glyph("square"));
    }

    /// The standard Subrs 0–3 that carry the Flex and hint-replacement
    /// protocol, as every Type 1 font that uses Flex defines them.
    fn standard_subrs() -> Vec<Vec<u8>> {
        // Subrs[0]: 3 0 callothersubr pop pop setcurrentpoint return
        let s0 = [num(3), num(0), vec![12, 16, 12, 17, 12, 17, 12, 33, 11]].concat();
        // Subrs[1]: 0 1 callothersubr return
        let s1 = [num(0), num(1), vec![12, 16, 11]].concat();
        // Subrs[2]: 0 2 callothersubr return
        let s2 = [num(0), num(2), vec![12, 16, 11]].concat();
        // Subrs[3]: return
        let s3 = vec![11];
        vec![s0, s1, s2, s3]
    }

    /// Build a PFA whose Subrs are the standard four plus `extra`.
    fn build_pfa_with_subrs(glyphs: &[(&str, Vec<u8>)], subrs: &[Vec<u8>]) -> Vec<u8> {
        let mut clear = String::from(
            "%!PS-AdobeFont-1.0: TestFont\n/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n\
             /Encoding StandardEncoding def\ncurrentfile eexec\n",
        );
        let mut private =
            format!("dup /Private 8 dict dup begin\n/lenIV 4 def\n/Subrs {} array\n", subrs.len())
                .into_bytes();
        for (i, sub) in subrs.iter().enumerate() {
            let enc = encrypt(sub, CHARSTRING_KEY, 4);
            private.extend_from_slice(format!("dup {i} {} RD ", enc.len()).as_bytes());
            private.extend_from_slice(&enc);
            private.extend_from_slice(b" NP\n");
        }
        private.extend_from_slice(b"ND\nend\n");
        private.extend_from_slice(
            format!("/CharStrings {} dict dup begin\n", glyphs.len()).as_bytes(),
        );
        for (name, cs) in glyphs {
            let enc = encrypt(cs, CHARSTRING_KEY, 4);
            private.extend_from_slice(format!("/{name} {} RD ", enc.len()).as_bytes());
            private.extend_from_slice(&enc);
            private.extend_from_slice(b" ND\n");
        }
        private.extend_from_slice(b"end\nend\nmark currentfile closefile\n");
        let cipher = encrypt(&private, EEXEC_KEY, 4);
        clear.push_str(
            &cipher
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
        );
        clear.push_str("\n0000000000000000\ncleartomark\n");
        clear.into_bytes()
    }

    #[test]
    fn flex_becomes_two_curves_ending_at_the_declared_point() {
        // hsbw; move to (100, 0); flex: reference point then six control /
        // end points, all relative; close.
        let mut cs = Vec::new();
        cs.extend(num(0));
        cs.extend(num(700));
        cs.push(13); // hsbw
        cs.extend(num(100));
        cs.extend(num(0));
        cs.push(21); // rmoveto (100, 0)
        cs.extend(num(1));
        cs.push(10); // 1 callsubr — flex begins
                     // reference point (+100, 0) → (200, 0)
        let pts: [(i32, i32); 7] = [
            (100, 0),   // reference (200, 0)
            (-50, 20),  // c1 (150, 20)
            (50, 30),   // c2 (200, 50)
            (50, 0),    // end1 (250, 50)
            (50, 0),    // c3 (300, 50)
            (50, -30),  // c4 (350, 20)
            (-50, -20), // end2 (300, 0)
        ];
        for (dx, dy) in pts {
            cs.extend(num(dx));
            cs.extend(num(dy));
            cs.push(21); // rmoveto
            cs.extend(num(2));
            cs.push(10); // 2 callsubr
        }
        cs.extend(num(50)); // flex depth
        cs.extend(num(300)); // end x
        cs.extend(num(0)); // end y
        cs.extend(num(0));
        cs.push(10); // 0 callsubr — flex ends
        cs.push(9); // closepath
        cs.push(14);
        let pfa = build_pfa_with_subrs(&[("f", cs)], &standard_subrs());
        let font = Type1Program::parse(&pfa).expect("parses");
        let g = font.glyph("f").expect("glyph");
        assert_eq!(
            g.path,
            vec![
                PathOp::MoveTo(100.0, 0.0),
                PathOp::CurveTo(150.0, 20.0, 200.0, 50.0, 250.0, 50.0),
                PathOp::CurveTo(300.0, 50.0, 350.0, 20.0, 300.0, 0.0),
                PathOp::Close,
            ]
        );
    }

    #[test]
    fn seac_places_the_accent_over_the_base() {
        // `a` is a 400-wide box; `grave` a 100x100 box at the origin; `agrave`
        // composes them with the accent moved right by adx - asb and up by ady.
        let a = square_charstring(); // sbx 50, width 600, box 50..550 x 0..500
        let mut grave = Vec::new();
        grave.extend(num(0));
        grave.extend(num(300));
        grave.push(13);
        grave.extend(num(0));
        grave.extend(num(0));
        grave.push(21);
        grave.extend(num(100));
        grave.push(6);
        grave.extend(num(100));
        grave.push(7);
        grave.extend(num(-100));
        grave.push(6);
        grave.push(9);
        grave.push(14);
        // agrave: hsbw 50 600; seac asb=0 adx=200 ady=600 bchar='a'(97) achar=grave(193)
        let mut agrave = Vec::new();
        agrave.extend(num(50));
        agrave.extend(num(600));
        agrave.push(13);
        agrave.extend(num(0));
        agrave.extend(num(200));
        agrave.extend(num(600));
        agrave.extend(num(97));
        agrave.extend(num(193));
        agrave.extend([12, 6]); // seac
        let pfa = build_pfa_with_subrs(
            &[("a", a), ("grave", grave), ("agrave", agrave)],
            &standard_subrs(),
        );
        let font = Type1Program::parse(&pfa).expect("parses");
        let g = font.glyph("agrave").expect("glyph");
        assert_eq!(g.advance, 600.0);
        // Base square, then the accent box displaced by (50 - 0 + 200, 600).
        assert!(g.path.contains(&PathOp::MoveTo(50.0, 0.0)));
        assert!(g.path.contains(&PathOp::MoveTo(250.0, 600.0)), "{:?}", g.path);
        assert!(g.path.contains(&PathOp::LineTo(350.0, 700.0)));
    }

    #[test]
    fn a_number_of_every_width_round_trips() {
        for v in [-1131, -500, -108, -107, 0, 107, 108, 1131, 5000, -70000] {
            let mut cs = num(v);
            cs.extend(num(0));
            cs.push(13); // hsbw with sbx = v, width 0
            cs.push(14);
            let pfa = build_pfa(&[("g", cs)], &[]);
            let font = Type1Program::parse(&pfa).unwrap();
            let g = font.glyph("g").unwrap();
            // hsbw sets x to sbx; a bare endchar leaves no path, so read it
            // back through a move.
            let _ = g;
            let mut it = Interp::new(&font);
            it.run(&font.charstrings.get("g").unwrap().bytes, 0);
            assert_eq!(it.sbx, v as f32, "value {v}");
        }
    }
}
