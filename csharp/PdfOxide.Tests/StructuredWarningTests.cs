using System;
using System.Text.Json;
using PdfOxide.Core;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// Structured diagnostics as native records.
    ///
    /// The C ABI hands warnings across as a JSON array because JSON is the right
    /// WIRE format — it is the frozen contract, and fields can be added without
    /// touching a C signature. It is the wrong API format: returning the string
    /// would push the parsing burden onto every .NET application.
    ///
    /// The release-safety property here is the unknown category. Rust's
    /// <c>WarningCategory</c> is <c>#[non_exhaustive]</c> and gains variants in
    /// minor releases, so <see cref="PdfWarning.Category"/> is a string and not
    /// an enum. Had it been an enum, a routine minor release would become a
    /// deserialisation crash for every caller;
    /// <see cref="UnknownWarningCategoryDeserialises"/> is what keeps that from
    /// being reintroduced.
    ///
    /// These drive <see cref="WarningParser"/> directly rather than a live
    /// document, so they run without the native library and can feed a category
    /// that does not exist yet — which is the only way to test the property that
    /// matters.
    /// </summary>
    public class StructuredWarningTests
    {
        /// <summary>The one that matters: a token this binding has never seen
        /// must survive the round trip verbatim, not throw and not be coerced.</summary>
        [Fact]
        public void UnknownWarningCategoryDeserialises()
        {
            const string raw = """
                [{"category":"a_category_from_a_future_release",
                  "page":3,
                  "message":"something new happened",
                  "spec_section":"9.9.9"}]
                """;

            var got = WarningParser.Parse(raw);

            Assert.Single(got);
            Assert.Equal("a_category_from_a_future_release", got[0].Category);
            Assert.Equal(3, got[0].Page);
        }

        /// <summary>Records, not a string. The field reads are what make this an
        /// assertion rather than a type declaration.</summary>
        [Fact]
        public void StructuredWarningsReturnsRecords()
        {
            const string raw = """
                [{"category":"spec_violation",
                  "page":0,
                  "message":"SPEC VIOLATION: No newline after stream keyword",
                  "spec_section":"7.3.8.1"}]
                """;

            var got = WarningParser.Parse(raw);

            var w = Assert.Single(got);
            Assert.Equal(WarningCategories.SpecViolation, w.Category);
            Assert.Equal(0, w.Page);
            Assert.Contains("newline after stream", w.Message);
            Assert.Equal("7.3.8.1", w.SpecSection);
        }

        /// <summary>A document-scoped warning (xref recovery, trailer parse) has
        /// no page. Null and 0 are different answers, which is the whole reason
        /// <see cref="PdfWarning.Page"/> is nullable — a non-nullable int would
        /// report every document-scoped warning as page 1.</summary>
        [Fact]
        public void DocumentScopedWarningHasNoPage()
        {
            const string raw = """
                [{"category":"xref_recovery",
                  "page":null,
                  "message":"Xref table corrupt; reconstructing",
                  "spec_section":null}]
                """;

            var w = Assert.Single(WarningParser.Parse(raw));

            Assert.Null(w.Page);
            Assert.Null(w.SpecSection);
        }

        /// <summary>Every "nothing to report" shape is an empty list and not an
        /// exception. A clean document is the common case, and a caller who
        /// learns to swallow an exception here stops noticing the real ones.</summary>
        [Theory]
        [InlineData("")]
        [InlineData("  ")]
        [InlineData("[]")]
        [InlineData("null")]
        public void NoWarningsIsNotAnError(string raw)
        {
            Assert.Empty(WarningParser.Parse(raw));
        }

        /// <summary>Forward compatibility in the other direction: a future
        /// release may add fields as well as categories, and an unrecognised
        /// field must be ignored rather than rejected.</summary>
        [Fact]
        public void UnknownFieldsAreIgnored()
        {
            const string raw = """
                [{"category":"font",
                  "page":1,
                  "message":"m",
                  "spec_section":null,
                  "severity":"advisory",
                  "introduced_in":"0.4.0"}]
                """;

            var w = Assert.Single(WarningParser.Parse(raw));

            Assert.Equal(WarningCategories.Font, w.Category);
            Assert.Equal(1, w.Page);
        }

        /// <summary>Malformed input is reported, not swallowed. Without this the
        /// permissive cases above could all be satisfied by a parse that never
        /// fails and returns nothing.</summary>
        [Fact]
        public void MalformedPayloadThrows()
        {
            // ThrowsAny, not Throws: the reader raises a JsonReaderException,
            // which derives from JsonException, and xunit's Throws<T> demands an
            // exact type match. The contract is "a JsonException reaches the
            // caller", not which subclass the runtime picked.
            Assert.ThrowsAny<JsonException>(() => WarningParser.Parse("""[{"category":"""));
            Assert.ThrowsAny<JsonException>(() => WarningParser.Parse("""{"category":"font"}"""));
        }

        /// <summary>Several warnings keep their order and their distinct pages:
        /// the parse is not collapsing or de-duplicating entries.</summary>
        [Fact]
        public void MultipleWarningsKeepOrderAndPages()
        {
            const string raw = """
                [{"category":"type3_font","page":0,"message":"a","spec_section":null},
                 {"category":"encryption","page":2,"message":"b","spec_section":null},
                 {"category":"font","page":null,"message":"c","spec_section":null}]
                """;

            var got = WarningParser.Parse(raw);

            Assert.Equal(3, got.Count);
            Assert.Equal(new[] { "a", "b", "c" }, new[] { got[0].Message, got[1].Message, got[2].Message });
            Assert.Equal(2, got[1].Page);
            Assert.Null(got[2].Page);
        }

        /// <summary><see cref="PdfWarning.ToString"/> distinguishes a page-scoped
        /// warning from a document-scoped one, so log output does not invent a
        /// page for warnings that have none.</summary>
        [Fact]
        public void ToStringOmitsThePageWhenThereIsNone()
        {
            var paged = new PdfWarning { Category = "font", Page = 4, Message = "m" };
            var scoped = new PdfWarning { Category = "xref_recovery", Message = "m" };

            Assert.Contains("p4", paged.ToString());
            Assert.DoesNotContain("p", scoped.ToString().Replace("xref_recovery", ""));
        }
    }
}
