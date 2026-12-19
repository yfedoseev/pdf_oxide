using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    public class ErrorMessageTests
    {
        [Fact]
        public void Code_8_is_an_unsupported_feature_not_an_internal_error()
        {
            Assert.Contains("nsupported", PdfException.GetErrorMessage(8));
            Assert.DoesNotContain("Internal", PdfException.GetErrorMessage(8));
        }

        [Fact]
        public void Code_5_is_an_internal_error_not_a_parse_failure()
        {
            Assert.Contains("nternal", PdfException.GetErrorMessage(5));
            Assert.DoesNotContain("parsing", PdfException.GetErrorMessage(5));
        }

        [Fact]
        public void Success_and_unknown_codes_have_messages()
        {
            Assert.Equal("Success", PdfException.GetErrorMessage(0));
            Assert.Contains("999", PdfException.GetErrorMessage(999));
        }
    }
}
