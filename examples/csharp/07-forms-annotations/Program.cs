// List the form fields of a PDF.
// The C# binding reads no annotations; examples/operations.json records that.
// Run: dotnet run -- tests/fixtures/forms_annotations.pdf

using PdfOxide.Core;

if (args.Length < 1)
{
    Console.Error.WriteLine("Usage: dotnet run -- <document.pdf>");
    return 1;
}

var path = args[0];
using var doc = PdfDocument.Open(path);
Console.WriteLine($"Opened: {path}");

var fields = doc.GetFormFields();
Console.WriteLine($"\n--- Form Fields ({fields.Length}) ---");
foreach (var f in fields)
{
    Console.WriteLine($"  Name: {f.Name,-20} Type: {f.FieldType,-12} Value: \"{f.Value}\"");
}

return 0;
