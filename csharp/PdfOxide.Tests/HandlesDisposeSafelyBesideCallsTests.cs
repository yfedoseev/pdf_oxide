using System;
using System.Linq;
using System.Threading.Tasks;
using PdfOxide.Core;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// A handle disposed while other threads use it lets those calls finish:
    /// each runs on the live handle or reports the handle disposed, and the
    /// dispose never frees a handle a call is still reading.
    /// </summary>
    public class HandlesDisposeSafelyBesideCallsTests
    {
        [Fact]
        public async Task ABarcodeDisposedBesideReadsLetsThemFinish()
        {
            for (int round = 0; round < 20; round++)
            {
                Barcode barcode;
                try
                {
                    barcode = Barcode.GenerateQrCode("handles close safely");
                }
                catch (PdfOxide.Exceptions.UnsupportedFeatureException)
                {
                    return; // barcodes feature not compiled in
                }
                var readers = Enumerable.Range(0, 8).Select(_ => Task.Run(() =>
                {
                    for (int i = 0; i < 50; i++)
                    {
                        try
                        {
                            Assert.Equal("handles close safely", barcode.Data);
                        }
                        catch (ObjectDisposedException)
                        {
                            return;
                        }
                    }
                })).ToArray();
                barcode.Dispose();
                await Task.WhenAll(readers);
                barcode.Dispose(); // a second dispose is harmless
            }
        }
    }
}
