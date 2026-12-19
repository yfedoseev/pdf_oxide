using System;
using System.IO;
using PdfOxide.Core;
using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    public class OpenWithPasswordTests
    {
        private static string Fixture(string name)
        {
            var dir = AppContext.BaseDirectory;
            while (!string.IsNullOrEmpty(dir))
            {
                var candidate = Path.Combine(dir, "tests", "fixtures", name);
                if (File.Exists(candidate))
                    return candidate;
                dir = Path.GetDirectoryName(dir);
            }
            throw new FileNotFoundException(name + " not found from " + AppContext.BaseDirectory);
        }

        [Fact]
        public void A_wrong_password_does_not_return_a_document()
        {
            var path = Fixture("encrypted_needs_password.pdf");
            Assert.Throws<InvalidPassword>(() => PdfDocument.OpenWithPassword(path, "totally-wrong-password"));
        }

        [Fact]
        public void The_empty_password_opens_a_file_encrypted_with_an_empty_user_password()
        {
            var path = Fixture("encrypted_cid_truetype.pdf");
            using var doc = PdfDocument.OpenWithPassword(path, "");
            Assert.True(doc.PageCount >= 1);
        }

        [Fact]
        public void Authenticate_reports_a_wrong_password_as_false_not_as_success()
        {
            var path = Fixture("encrypted_needs_password.pdf");
            using var doc = PdfDocument.Open(path);
            Assert.False(doc.Authenticate("totally-wrong-password"));
        }
    }
}
