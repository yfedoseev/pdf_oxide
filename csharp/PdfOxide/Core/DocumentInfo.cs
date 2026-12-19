using System.Text.Json;

namespace PdfOxide.Core
{
    /// <summary>
    /// The document information dictionary (<c>/Info</c>) of a PDF.
    /// A property is <c>null</c> when the document does not carry that entry.
    /// Dates are the raw PDF date strings (e.g. <c>D:20090401163925-07'00'</c>).
    /// </summary>
    public sealed class DocumentInfo
    {
        /// <summary>Document title.</summary>
        public string? Title { get; }

        /// <summary>Document author.</summary>
        public string? Author { get; }

        /// <summary>Document subject.</summary>
        public string? Subject { get; }

        /// <summary>Document keywords.</summary>
        public string? Keywords { get; }

        /// <summary>Application that created the original document.</summary>
        public string? Creator { get; }

        /// <summary>Application that produced the PDF.</summary>
        public string? Producer { get; }

        /// <summary>Creation date as a raw PDF date string.</summary>
        public string? CreationDate { get; }

        /// <summary>Modification date as a raw PDF date string.</summary>
        public string? ModificationDate { get; }

        private DocumentInfo(JsonElement root)
        {
            Title = Read(root, "title");
            Author = Read(root, "author");
            Subject = Read(root, "subject");
            Keywords = Read(root, "keywords");
            Creator = Read(root, "creator");
            Producer = Read(root, "producer");
            CreationDate = Read(root, "creation_date");
            ModificationDate = Read(root, "mod_date");
        }

        // Parsed with JsonDocument (not reflection-based JsonSerializer) so
        // the type stays AOT/trim-safe.
        internal static DocumentInfo FromJson(string json)
        {
            using var doc = JsonDocument.Parse(json);
            return new DocumentInfo(doc.RootElement);
        }

        private static string? Read(JsonElement root, string key) =>
            root.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String
                ? v.GetString()
                : null;
    }
}
