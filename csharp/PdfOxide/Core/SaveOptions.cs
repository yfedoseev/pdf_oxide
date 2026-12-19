namespace PdfOxide.Core
{
    /// <summary>
    /// Options for a full-rewrite save of a <see cref="DocumentEditor"/>; see
    /// <see cref="DocumentEditor.SaveToBytes(SaveOptions)"/>. The defaults match the core's
    /// full-rewrite save: streams compressed, unused objects removed, not linearized.
    /// </summary>
    public sealed class SaveOptions
    {
        /// <summary>Compress streams (default true).</summary>
        public bool Compress { get; set; } = true;

        /// <summary>Remove objects nothing references (default true).</summary>
        public bool GarbageCollect { get; set; } = true;

        /// <summary>
        /// Write a linearized ("fast web view") file, ISO 32000-1 Annex F (default false):
        /// the first page's objects first, behind a linearization dictionary and a hint
        /// stream.
        /// </summary>
        public bool Linearize { get; set; }
    }
}
