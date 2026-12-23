using System;
using System.Linq;
using System.Reflection;
using PdfOxide.Internal;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// A native function declared with another return type than the library's gives its first
    /// caller a cut pointer or a value read from an unset register.
    /// </summary>
    public class NativeDeclarationsMatchTheLibraryTests
    {
        private static MethodInfo[] Declarations() =>
            typeof(NativeMethods).GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static)
                .Where(m => !m.Name.Contains('<')).ToArray();

        private static Type ReturnKind(MethodInfo method) =>
            method.ReturnType == typeof(NativeHandle) ? typeof(IntPtr) : method.ReturnType;

        [Fact]
        public void OverloadsOfOneFunctionReturnTheSameKind()
        {
            var differing = Declarations().GroupBy(m => m.Name)
                .Where(overloads => overloads.Select(ReturnKind).Distinct().Count() > 1)
                .Select(overloads => overloads.Key);
            Assert.Empty(differing);
        }

        [Theory]
        [InlineData("pdf_document_search_all", typeof(IntPtr))]
        [InlineData("pdf_document_search_page", typeof(IntPtr))]
        [InlineData("pdf_certificate_get_validity", typeof(void))]
        [InlineData("pdf_certificate_is_valid", typeof(int))]
        public void TheReturnTypeIsTheLibrarys(string function, Type expected)
        {
            var declarations = Declarations().Where(m => m.Name == function).ToArray();
            Assert.NotEmpty(declarations);
            Assert.All(declarations, m => Assert.Equal(expected, ReturnKind(m)));
        }
    }
}
