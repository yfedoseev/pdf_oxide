using System;
using System.Collections.Generic;
using System.Text.Json;

namespace PdfOxide.Core
{
    /// <summary>
    /// One structured diagnostic raised while a document was parsed.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="Category"/> is a <see cref="string"/> and deliberately NOT an
    /// <c>enum</c>. The Rust <c>WarningCategory</c> it mirrors is
    /// <c>#[non_exhaustive]</c> and gains variants in minor releases; a binding
    /// that modelled it as a closed enum would turn a routine minor release
    /// into a deserialisation failure for every application using this package.
    /// Compare against the <see cref="WarningCategories"/> constants when you
    /// recognise a token, and pass anything else through.
    /// </para>
    /// </remarks>
    public sealed class PdfWarning
    {
        /// <summary>The snake_case category token, e.g. <c>spec_violation</c>.
        /// An open set — never switch on it exhaustively.</summary>
        public string Category { get; init; } = string.Empty;

        /// <summary>The 0-based page index, or <see langword="null"/> for a
        /// document-scoped warning (xref recovery, trailer parse, and so on).
        /// Null and 0 are different answers, which is why this is nullable.</summary>
        public int? Page { get; init; }

        /// <summary>Free-form message, matching the library's log output.</summary>
        public string Message { get; init; } = string.Empty;

        /// <summary>The ISO 32000-1 clause the warning references, e.g.
        /// <c>7.3.8.1</c>, when it references one.</summary>
        public string? SpecSection { get; init; }

        /// <inheritdoc/>
        public override string ToString() =>
            Page is int p ? $"[{Category}] p{p}: {Message}" : $"[{Category}] {Message}";
    }

    /// <summary>
    /// The category tokens known when this binding was generated. The set is
    /// open: treat an unlisted token as valid and pass it through.
    /// </summary>
    public static class WarningCategories
    {
        /// <summary>PDF spec violations during xref / stream / content parsing.</summary>
        public const string SpecViolation = "spec_violation";
        /// <summary>Font has no <c>ToUnicode</c>; falling back to the AGL / CID chain.</summary>
        public const string ToUnicodeMissing = "to_unicode_missing";
        /// <summary>Xref table corrupt; reconstructed by scan.</summary>
        public const string XrefRecovery = "xref_recovery";
        /// <summary>Content stream exceeded the operator cap; truncated.</summary>
        public const string OperatorCapExceeded = "operator_cap_exceeded";
        /// <summary>Type 3 font detected.</summary>
        public const string Type3Font = "type3_font";
        /// <summary>Unexpected EOF while reading an object.</summary>
        public const string EofPremature = "eof_premature";
        /// <summary>Encryption / decryption related warning.</summary>
        public const string Encryption = "encryption";
        /// <summary>Other font warnings.</summary>
        public const string Font = "font";
    }

    /// <summary>
    /// Parses the C ABI's JSON warning array into records.
    /// </summary>
    /// <remarks>
    /// JSON is the right WIRE format across the ABI — it is the frozen contract
    /// and lets fields be added without touching a C signature — but it is the
    /// wrong API format, so the parse happens once here instead of in every
    /// caller.
    /// <para>
    /// Walks a <see cref="JsonDocument"/> by hand rather than calling
    /// <c>JsonSerializer.Deserialize&lt;T&gt;</c>: this assembly is
    /// <c>IsAotCompatible</c> and <c>IsTrimmable</c>, and reflection-based
    /// deserialisation is neither. It also makes the unknown-field and
    /// unknown-category tolerance explicit rather than a serializer default
    /// that a later options change could silently remove.
    /// </para>
    /// </remarks>
    internal static class WarningParser
    {
        internal static IReadOnlyList<PdfWarning> Parse(string? raw)
        {
            // Every "nothing to report" shape is an empty list, not an error:
            // a clean document is the common case, and callers who learn to
            // ignore an exception here stop noticing the real ones.
            if (string.IsNullOrWhiteSpace(raw) || raw == "[]" || raw == "null")
            {
                return Array.Empty<PdfWarning>();
            }

            using var doc = JsonDocument.Parse(raw);
            if (doc.RootElement.ValueKind != JsonValueKind.Array)
            {
                throw new JsonException(
                    $"structured warnings: expected a JSON array, got {doc.RootElement.ValueKind}");
            }

            var list = new List<PdfWarning>(doc.RootElement.GetArrayLength());
            foreach (var e in doc.RootElement.EnumerateArray())
            {
                list.Add(new PdfWarning
                {
                    Category = GetString(e, "category") ?? string.Empty,
                    Page = GetInt(e, "page"),
                    Message = GetString(e, "message") ?? string.Empty,
                    SpecSection = GetString(e, "spec_section"),
                });
            }
            return list;
        }

        private static string? GetString(JsonElement e, string name) =>
            e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String
                ? v.GetString()
                : null;

        private static int? GetInt(JsonElement e, string name) =>
            e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number
                ? v.GetInt32()
                : null;
    }
}
