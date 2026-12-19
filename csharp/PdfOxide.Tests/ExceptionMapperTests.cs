using System.Text;
using PdfOxide.Core;
using PdfOxide.Exceptions;
using PdfOxide.Internal;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// Verifies that <see cref="ExceptionMapper.CreateException"/> maps every FFI
    /// error code to the <see cref="PdfException"/> subclass that reflects the
    /// Rust-side meaning.
    ///
    /// Error codes are defined in <c>src/ffi.rs</c>:
    ///   0 = SUCCESS
    ///   1 = INVALID_ARG
    ///   2 = IO
    ///   3 = PARSE
    ///   4 = EXTRACTION
    ///   5 = INTERNAL
    ///   6 = INVALID_PAGE
    ///   7 = SEARCH
    ///   8 = UNSUPPORTED
    ///
    /// Regression: the table was once offset by one, so a render failure with code 8
    /// (unsupported) surfaced as a signature error, and every lower code was shifted too.
    /// </summary>
    public class ExceptionMapperTests
    {
        [Fact]
        public void A_failed_open_names_the_operation_that_failed()
        {
            var ex = Assert.ThrowsAny<PdfException>(
                () => PdfDocument.Open(Encoding.UTF8.GetBytes("this is not a pdf")));
            Assert.Equal("Open", ex.Operation);
        }

        [Fact]
        public void An_exception_built_without_an_operation_reports_none()
        {
            Assert.Null(ExceptionMapper.CreateException(3, null).Operation);
        }

        [Fact]
        public void The_code_to_text_lookup_ignores_a_reason_left_on_the_thread()
        {
            Assert.ThrowsAny<PdfException>(
                () => PdfDocument.Open(Encoding.UTF8.GetBytes("this is not a pdf")));
            Assert.EndsWith(
                "Internal error: unexpected failure in the core library",
                PdfException.GetErrorMessage(5));
        }

        [Fact]
        public void A_failed_open_carries_the_reason_the_core_gave()
        {
            var ex = Assert.ThrowsAny<PdfException>(
                () => PdfDocument.Open(Encoding.UTF8.GetBytes("this is not a pdf")));
            Assert.IsType<ParseException>(ex);
            Assert.Matches(@": \S", ex.Message);
            Assert.NotEqual(
                "Parse error: invalid PDF structure or content stream", ex.Message);
        }

        [Fact]
        public void Success_ThrowsArgumentOutOfRange()
        {
            Assert.Throws<System.ArgumentOutOfRangeException>(
                () => ExceptionMapper.CreateException(0));
        }

        [Fact]
        public void Code1_Is_InvalidParameter_ForInvalidArg()
        {
            var ex = ExceptionMapper.CreateException(1);
            Assert.IsType<InvalidParameter>(ex);
        }

        [Fact]
        public void Code2_Is_IoException()
        {
            var ex = ExceptionMapper.CreateException(2);
            Assert.IsType<IoException>(ex);
        }

        [Fact]
        public void Code3_Is_ParseException()
        {
            var ex = ExceptionMapper.CreateException(3);
            Assert.IsType<ParseException>(ex);
        }

        [Fact]
        public void Code4_Is_ParseException_Extraction()
        {
            // Extraction failures are reported as parse errors — no dedicated type today.
            var ex = ExceptionMapper.CreateException(4);
            Assert.IsType<ParseException>(ex);
        }

        [Fact]
        public void Code5_Is_InternalError()
        {
            var ex = ExceptionMapper.CreateException(5);
            Assert.IsType<InternalError>(ex);
        }

        [Fact]
        public void Code6_Is_InvalidParameter_ForInvalidPageIndex()
        {
            var ex = ExceptionMapper.CreateException(6);
            Assert.IsType<InvalidParameter>(ex);
        }

        [Fact]
        public void Code7_Is_SearchException()
        {
            var ex = ExceptionMapper.CreateException(7);
            Assert.IsType<SearchException>(ex);
        }

        /// <summary>
        /// Code 8 (unsupported) maps to exactly the unsupported-feature type, not to the
        /// neighbouring signature error the table once produced.
        /// </summary>
        [Fact]
        public void Code8_Is_UnsupportedFeatureException_NotSignatureException()
        {
            var ex = ExceptionMapper.CreateException(8);
            Assert.IsType<UnsupportedFeatureException>(ex);
        }

        [Fact]
        public void UnknownCode_IsUnknownError()
        {
            var ex = ExceptionMapper.CreateException(999);
            Assert.IsType<UnknownError>(ex);
        }
    }
}
