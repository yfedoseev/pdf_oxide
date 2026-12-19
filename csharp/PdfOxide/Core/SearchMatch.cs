using System.Collections.Generic;

namespace PdfOxide.Core
{
    /// <summary>
    /// The part of one text run a search match covers, in page points.
    /// </summary>
    public readonly record struct SearchBox(float X, float Y, float Width, float Height);

    /// <summary>
    /// A search match with the box of each text run it touches.
    /// </summary>
    /// <remarks>
    /// <see cref="X"/>, <see cref="Y"/>, <see cref="Width"/> and
    /// <see cref="Height"/> are the union of <see cref="SpanBoxes"/>. A match
    /// across lines has a box on each line, so highlight or redact the
    /// <see cref="SpanBoxes"/>, not the union, which also covers the text
    /// between the lines. <see cref="BboxFromGlyphs"/> is <c>false</c> when a
    /// run kept its whole box because its glyph positions were not recorded,
    /// or it is right-to-left, rotated, vertical or mirrored.
    /// </remarks>
    public sealed record SearchMatch(
        int Page,
        string Text,
        float X,
        float Y,
        float Width,
        float Height,
        IReadOnlyList<SearchBox> SpanBoxes,
        bool BboxFromGlyphs);
}
