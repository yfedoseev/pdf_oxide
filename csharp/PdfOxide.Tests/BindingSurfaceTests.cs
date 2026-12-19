using System;
using System.IO;
using System.Linq;
using System.Reflection;
using PdfOxide.Core;
using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// Surface checks for the binding's public API: which exception types are live,
    /// which overloads are deprecated, and that failures surface instead of being dropped.
    /// </summary>
    public class BindingSurfaceTests
    {
        // The exception types the binding constructs. Every other public subclass of
        // PdfException is never thrown and must be marked obsolete.
        private static readonly Type[] ThrownExceptionTypes =
        {
            typeof(PdfException),
            typeof(ParseException),
            typeof(IoException),
            typeof(InvalidPassword),
            typeof(UnsupportedFeatureException),
            typeof(InvalidParameter),
            typeof(SearchException),
            typeof(UnknownError),
            typeof(InternalError),
        };

        private static PdfDocument CreateTestDoc()
        {
            using var pdf = Pdf.FromMarkdown("# Surface\n\nBody.");
            return PdfDocument.Open(pdf.SaveToBytes());
        }

        private static DocumentEditor CreateTestEditor()
        {
            using var pdf = Pdf.FromMarkdown("# Surface\n\nBody.");
            return DocumentEditor.OpenFromBytes(pdf.SaveToBytes());
        }

        [Fact]
        public void Exception_types_the_binding_never_throws_are_obsolete()
        {
            var unmarked = typeof(PdfException).Assembly.GetExportedTypes()
                .Where(t => typeof(PdfException).IsAssignableFrom(t))
                .Where(t => !ThrownExceptionTypes.Contains(t))
                .Where(t => t.GetCustomAttribute<ObsoleteAttribute>() is null)
                .Select(t => t.Name)
                .ToArray();
            Assert.Empty(unmarked);
        }

        [Fact]
        public void Exception_types_the_binding_throws_are_not_obsolete()
        {
            foreach (var t in ThrownExceptionTypes)
            {
                Assert.Null(t.GetCustomAttribute<ObsoleteAttribute>());
            }
        }

        [Fact]
        public void The_unused_error_name_mapper_is_obsolete()
        {
            var mapper = typeof(PdfException).Assembly.GetType("PdfOxide.Exceptions.ErrorMapper");
            Assert.NotNull(mapper);
            Assert.NotNull(mapper!.GetCustomAttribute<ObsoleteAttribute>());
        }

        [Fact]
        public void The_document_uses_the_shared_string_marshaler()
        {
            var copy = typeof(PdfDocument).GetMethod(
                "PtrToStringAndFree", BindingFlags.NonPublic | BindingFlags.Static);
            Assert.Null(copy);
        }

        [Theory]
        [InlineData(nameof(DocumentEditor.Title))]
        [InlineData(nameof(DocumentEditor.Author))]
        [InlineData(nameof(DocumentEditor.Subject))]
        public void Setting_editor_metadata_to_null_throws_argument_null(string property)
        {
            using var editor = CreateTestEditor();
            var prop = typeof(DocumentEditor).GetProperty(property)!;
            var ex = Assert.Throws<TargetInvocationException>(() => prop.SetValue(editor, null));
            Assert.IsType<ArgumentNullException>(ex.InnerException);
        }

        [Theory]
        [InlineData(nameof(PdfDocument.RenderPage), new[] { typeof(int), typeof(int) })]
        [InlineData(nameof(PdfDocument.RenderPageZoom), new[] { typeof(int), typeof(float), typeof(int) })]
        [InlineData(nameof(PdfDocument.RenderPageFit), new[] { typeof(int), typeof(int), typeof(int), typeof(int) })]
        [InlineData(nameof(PdfDocument.RenderThumbnail), new[] { typeof(int), typeof(int) })]
        [InlineData(nameof(PdfDocument.SaveRenderedImage), new[] { typeof(int), typeof(string), typeof(int) })]
        public void Integer_format_render_overloads_are_obsolete_and_have_an_enum_twin(string name, Type[] parameters)
        {
            var legacy = typeof(PdfDocument).GetMethod(name, parameters);
            Assert.NotNull(legacy);
            Assert.NotNull(legacy!.GetCustomAttribute<ObsoleteAttribute>());

            var enumParameters = parameters.ToArray();
            enumParameters[^1] = typeof(RenderImageFormat);
            var replacement = typeof(PdfDocument).GetMethod(name, enumParameters);
            Assert.NotNull(replacement);
            Assert.Null(replacement!.GetCustomAttribute<ObsoleteAttribute>());
        }

        [Fact]
        public void Page_view_integer_format_overloads_are_obsolete_and_have_an_enum_twin()
        {
            foreach (var name in new[] { nameof(Page.Render), nameof(Page.RenderThumbnail) })
            {
                var legacy = typeof(Page).GetMethod(name, new[] { typeof(int) });
                Assert.NotNull(legacy!.GetCustomAttribute<ObsoleteAttribute>());
                var replacement = typeof(Page).GetMethod(name, new[] { typeof(RenderImageFormat) });
                Assert.NotNull(replacement);
            }
        }

        [Fact]
        public void The_positional_bool_save_overload_is_obsolete()
        {
            var legacy = typeof(DocumentEditor).GetMethod(
                "SaveToBytesWithOptions", new[] { typeof(bool), typeof(bool), typeof(bool) });
            Assert.NotNull(legacy!.GetCustomAttribute<ObsoleteAttribute>());
        }

        [Fact]
        public void Save_with_options_returns_a_pdf()
        {
            using var editor = CreateTestEditor();
            var bytes = editor.SaveToBytes(new SaveOptions { Compress = false, GarbageCollect = true });
            Assert.True(bytes.Length > 100);
            Assert.Equal((byte)'%', bytes[0]);
        }

        [Fact]
        public void Save_with_linearize_writes_a_linearized_file()
        {
            using var editor = CreateTestEditor();
            var bytes = editor.SaveToBytes(new SaveOptions { Linearize = true });
            var head = System.Text.Encoding.ASCII.GetString(bytes, 0, System.Math.Min(bytes.Length, 1024));
            Assert.Contains("/Linearized 1", head);
        }

        [Fact]
        public void Render_with_an_enum_format_produces_that_encoding()
        {
            using var doc = CreateTestDoc();
            byte[] jpeg;
            try
            {
                jpeg = doc.RenderPage(0, RenderImageFormat.Jpeg);
            }
            catch (UnsupportedFeatureException)
            {
                return; // native library built without rendering
            }
            Assert.True(jpeg.Length > 3 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
        }

        [Fact]
        public void Saving_a_rendered_image_to_an_unwritable_path_throws()
        {
            using var doc = CreateTestDoc();
            var path = Path.Combine(Path.GetTempPath(), $"pdfoxide-missing-{Guid.NewGuid():N}", "out.png");
            try
            {
                doc.RenderPage(0);
            }
            catch (UnsupportedFeatureException)
            {
                return; // native library built without rendering
            }
            Assert.ThrowsAny<PdfException>(() => doc.SaveRenderedImage(0, path));
        }

        [Fact]
        public void A_failed_string_call_throws_the_mapped_exception_with_its_operation()
        {
            var ex = Assert.Throws<ParseException>(
                () => PdfOxide.Internal.ExceptionMapper.TakeString(IntPtr.Zero, 3));
            Assert.Equal(nameof(A_failed_string_call_throws_the_mapped_exception_with_its_operation), ex.Operation);
        }
    }
}
