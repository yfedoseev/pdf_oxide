using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Xunit;

namespace PdfOxide.Tests
{
    public class HandleLifetimeDuringCallsTests
    {
        private static byte[] Sample()
        {
            using var pdf = PdfOxide.Core.Pdf.FromMarkdown("# Title\n\nBody text.");
            return pdf.SaveToBytes();
        }

        [Fact]
        public void test_editor_properties_after_dispose_throw_object_disposed()
        {
            var editor = PdfOxide.Core.DocumentEditor.OpenFromBytes(Sample());
            Assert.True(editor.PageCount >= 1);
            editor.Dispose();
            Assert.Throws<ObjectDisposedException>(() => editor.PageCount);
            Assert.Throws<ObjectDisposedException>(() => editor.IsModified);
        }

        [Fact]
        public async Task test_disposing_an_editor_during_property_reads_only_raises_object_disposed()
        {
            for (var round = 0; round < 20; round++)
            {
                var editor = PdfOxide.Core.DocumentEditor.OpenFromBytes(Sample());
                var unexpected = new List<Exception>();
                var readers = new List<Task>();
                for (var i = 0; i < 4; i++)
                {
                    readers.Add(Task.Run(() =>
                    {
                        for (var n = 0; n < 200; n++)
                        {
                            try { _ = editor.PageCount; _ = editor.IsModified; _ = editor.Title; }
                            catch (ObjectDisposedException) { return; }
                            catch (Exception e) { lock (unexpected) unexpected.Add(e); return; }
                        }
                    }));
                }
                Thread.Sleep(1);
                editor.Dispose();
                await Task.WhenAll(readers);
                Assert.Empty(unexpected);
            }
        }

        [Fact]
        public void test_a_created_pdf_reports_its_pages_and_refuses_after_dispose()
        {
            var pdf = PdfOxide.Core.Pdf.FromMarkdown("# Title");
            Assert.True(pdf.PageCount >= 1);
            pdf.Dispose();
            Assert.Throws<ObjectDisposedException>(() => pdf.PageCount);
        }

        [Fact]
        public void test_ocr_page_check_on_a_disposed_document_throws_object_disposed()
        {
            var doc = PdfOxide.Core.PdfDocument.Open(Sample());
            doc.Dispose();
            Assert.Throws<ObjectDisposedException>(() => PdfOxide.Core.OcrEngine.PageNeedsOcr(doc, 0));
        }

        [Fact]
        public void test_ocr_page_check_on_a_live_document_returns_an_answer_or_reports_the_feature_off()
        {
            using var doc = PdfOxide.Core.PdfDocument.Open(Sample());
            try
            {
                // A page with real text does not need OCR.
                Assert.False(PdfOxide.Core.OcrEngine.PageNeedsOcr(doc, 0));
            }
            catch (PdfOxide.Exceptions.PdfException)
            {
                // The library was built without the OCR feature.
            }
        }

        [Fact]
        public void test_table_extraction_on_a_page_without_tables_still_returns_an_empty_array()
        {
            using var doc = PdfOxide.Core.PdfDocument.Open(Sample());
            Assert.Empty(doc.ExtractTables(0));
        }

        [Fact]
        public void test_validating_a_disposed_document_throws_object_disposed()
        {
            var doc = PdfOxide.Core.PdfDocument.Open(Sample());
            doc.Dispose();
            Assert.Throws<ObjectDisposedException>(() => PdfOxide.Core.PdfValidator.ValidatePdfA(doc));
            Assert.Throws<ObjectDisposedException>(() => PdfOxide.Core.PdfValidator.ValidatePdfUA(doc));
            Assert.Throws<ObjectDisposedException>(() => PdfOxide.Core.PdfValidator.ValidatePdfX(doc));
        }

        [Fact]
        public async Task test_validating_one_document_from_several_threads_gives_the_same_answer()
        {
            using var doc = PdfOxide.Core.PdfDocument.Open(Sample());
            var expected = PdfOxide.Core.PdfValidator.ValidatePdfA(doc).IsCompliant;
            var tasks = new List<Task<bool>>();
            for (var i = 0; i < 6; i++)
            {
                tasks.Add(Task.Run(() =>
                {
                    var all = true;
                    for (var n = 0; n < 10; n++)
                        all &= PdfOxide.Core.PdfValidator.ValidatePdfA(doc).IsCompliant == expected;
                    return all;
                }));
            }
            Assert.All(await Task.WhenAll(tasks), same => Assert.True(same));
        }

        [Fact]
        public async Task test_editor_writes_from_several_threads_leave_one_whole_value()
        {
            using var editor = PdfOxide.Core.DocumentEditor.OpenFromBytes(Sample());
            var tasks = new List<Task>();
            for (var t = 0; t < 4; t++)
            {
                var title = new string((char)('A' + t), 40);
                tasks.Add(Task.Run(() =>
                {
                    for (var n = 0; n < 50; n++)
                    {
                        editor.Title = title;
                        _ = editor.Title;
                    }
                }));
            }
            await Task.WhenAll(tasks);
            var final = editor.Title;
            Assert.Equal(40, final!.Length);
            Assert.Single(new HashSet<char>(final));
        }

        [Fact]
        public void test_the_ocr_engine_declares_a_finalizer()
        {
            var finalizer = typeof(PdfOxide.Core.OcrEngine).GetMethod(
                "Finalize",
                System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance
                | System.Reflection.BindingFlags.DeclaredOnly);
            Assert.NotNull(finalizer);
        }

        [Fact]
        public async Task test_ocr_page_checks_and_validation_on_one_document_run_one_at_a_time()
        {
            using var doc = PdfOxide.Core.PdfDocument.Open(Sample());
            var failures = new List<Exception>();
            var tasks = new List<Task>();
            for (var i = 0; i < 4; i++)
            {
                var ocr = i % 2 == 0;
                tasks.Add(Task.Run(() =>
                {
                    for (var n = 0; n < 10; n++)
                    {
                        try
                        {
                            if (ocr) PdfOxide.Core.OcrEngine.PageNeedsOcr(doc, 0);
                            else PdfOxide.Core.PdfValidator.ValidatePdfA(doc);
                        }
                        catch (PdfOxide.Exceptions.PdfException)
                        {
                            // The OCR feature may be off in this build; only crashes matter here.
                        }
                        catch (Exception e) { lock (failures) failures.Add(e); return; }
                    }
                }));
            }
            await Task.WhenAll(tasks);
            Assert.Empty(failures);
        }
    }
}
