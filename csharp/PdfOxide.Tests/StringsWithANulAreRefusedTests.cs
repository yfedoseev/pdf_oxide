using System;
using System.IO;
using System.Linq;
using System.Text;
using PdfOxide.Core;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// The native library reads a string up to its first NUL. One with a NUL
    /// inside is refused: a password would be cut short (to nothing, when it
    /// starts with the NUL) and a path would name another file.
    /// </summary>
    public class StringsWithANulAreRefusedTests
    {
        private static byte[] SampleBytes()
        {
            using var pdf = Pdf.FromText("private text");
            return pdf.SaveToBytes();
        }

        [Fact]
        public void An_encryption_password_with_a_NUL_is_refused()
        {
            using var editor = DocumentEditor.OpenFromBytes(SampleBytes());
            Assert.Throws<ArgumentException>(() => editor.SaveEncryptedToBytes("\0secret", "owner"));
            Assert.Throws<ArgumentException>(() => editor.SaveEncryptedToBytes("user", "ow\0ner"));

            using var builder = DocumentBuilder.Create();
            builder.LetterPage().At(72, 700).Text("private text").Done();
            Assert.Throws<ArgumentException>(() => builder.ToBytesEncrypted("\0secret", "owner"));
            Assert.NotEmpty(builder.ToBytesEncrypted("user", "owner"));
        }

        [Fact]
        public void A_path_with_a_NUL_is_refused_and_writes_nothing()
        {
            var path = Path.Combine(Path.GetTempPath(), $"nul_{Guid.NewGuid():N}.pdf");
            using var pdf = Pdf.FromText("private text");
            Assert.Throws<ArgumentException>(() => pdf.Save(path + "\0.txt"));
            Assert.Throws<ArgumentException>(() => PdfDocument.Open(path + "\0.txt"));
            Assert.False(File.Exists(path));
        }

        [Fact]
        public void An_optional_string_and_a_string_of_an_array_are_refused()
        {
            using var builder = DocumentBuilder.Create();
            var page = builder.LetterPage();
            Assert.Throws<ArgumentException>(() => page.TextField("name", 10, 10, 50, 20, "a\0b"));
            Assert.Throws<ArgumentException>(() => page.ComboBox("name", 10, 10, 50, 20, new[] { "a", "b\0c" }));
            page.TextField("name", 10, 10, 50, 20).Done();
        }

        [Fact]
        public void Bytes_with_a_NUL_still_open()
        {
            var bytes = SampleBytes().Concat(Encoding.ASCII.GetBytes("\n%\0\n")).ToArray();
            using var doc = PdfDocument.Open(bytes);
            Assert.Contains("private text", doc.ExtractText(0));
        }
    }
}
