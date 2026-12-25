// Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
// Licensed under MIT OR Apache-2.0.

namespace PdfOxide.Core
{
    /// <summary>
    /// A character extracted from a page. <see cref="Synthetic"/> is true for a
    /// character the library inserted (the space at a TJ word gap) and false for
    /// every character the content stream shows.
    /// </summary>
    /// <param name="Codepoint">The Unicode codepoint.</param>
    /// <param name="X">Left edge of the bounding box.</param>
    /// <param name="Y">Bottom edge of the bounding box.</param>
    /// <param name="W">Width of the bounding box.</param>
    /// <param name="H">Height of the bounding box.</param>
    /// <param name="FontName">The font's name.</param>
    /// <param name="FontSize">The font size in points.</param>
    /// <param name="Synthetic">Whether the library inserted the character.</param>
    public readonly record struct CharRecord(
        int Codepoint,
        float X,
        float Y,
        float W,
        float H,
        string FontName,
        float FontSize,
        bool Synthetic)
    {
        /// <summary>Distance from the baseline to the top of the glyph box, in points.</summary>
        public float Ascent { get; init; }

        /// <summary>Distance from the baseline to the bottom of the glyph box (negative), in points.</summary>
        public float Descent { get; init; }

        /// <summary>Advance to the next glyph's origin with character and word spacing, in points.</summary>
        public float RenderedAdvance { get; init; }

        /// <summary>The text rendering matrix [a b c d e f], or null when the character has none.</summary>
        public float[]? Matrix { get; init; }

        /// <summary>The character's place in the content stream.</summary>
        public ulong Sequence { get; init; }

        /// <summary>
        /// The font's own ascent in em (descriptor /Ascent ÷ 1000, or a standard 14
        /// font's metric), or null when the font declares none and <see cref="Ascent"/>
        /// is the library's default.
        /// </summary>
        public float? FontAscent { get; init; }

        /// <summary>The font's own descent in em, or null when the font declares none.</summary>
        public float? FontDescent { get; init; }

        /// <summary>The fill colour as [r g b], each in 0..1.</summary>
        public float[] Color { get; init; } = new float[3];

        /// <summary>The stroke colour as [r g b], each in 0..1, or null when the character does not record one.</summary>
        public float[]? StrokeColor { get; init; }

        /// <summary>The text rendering mode Tr, 0..7 (3 is invisible, 7 is clip only).</summary>
        public byte RenderMode { get; init; }

        /// <summary>Whether the character paints: its render mode is neither 3 (invisible) nor 7 (clip only).</summary>
        public bool IsVisible => RenderMode != 3 && RenderMode != 7;
    }

    /// <summary>The order of characters and spans (the C ABI's PDF_READING_ORDER_* values).</summary>
    public enum ReadingOrder
    {
        /// <summary>Top to bottom, left to right.</summary>
        TopToBottom = 0,
        /// <summary>Columns found by an XY-cut, each top to bottom. Spans only.</summary>
        ColumnAware = 1,
        /// <summary>The tagged structure tree's order for table cells. Spans only.</summary>
        Structure = 2,
        /// <summary>The order the page draws in: one span per text run, unmerged; characters by sequence.</summary>
        ContentStream = 3,
    }
}
