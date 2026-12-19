// PDF/A, PDF/X, PDF/UA compliance validation
// Run: node index.js

import { ComplianceManager, DocumentBuilder, PdfDocument, PdfUALevel, PdfXLevel } from "pdf-oxide";

const builder = DocumentBuilder.create().title("Compliance Validation Demo");
builder.letterPage()
  .font("Helvetica", 12)
  .at(72, 720).heading(1, "Compliance Validation")
  .at(72, 690).paragraph("Testing PDF/A, PDF/X, and PDF/UA compliance validators.")
  .done();

const pdfBytes = builder.build();
const doc = PdfDocument.openFromBuffer(pdfBytes);

function report(name, result) {
  console.log(`Validating ${name} compliance...`);
  console.log(`  compliant: ${result.compliant}`);
  console.log(`  errors:   ${result.errors.length}`);
  for (const e of result.errors.slice(0, 5)) console.log(`    ${e}`);
  console.log(`  warnings: ${result.warnings.length}`);
}

report("PDF/A-2b", doc.validatePdfA("2b"));
report("PDF/X-4", doc.validatePdfX("4"));
const ua = doc.validatePdfUA("ua1");
report("PDF/UA-1", ua);
console.log(`  structure elements checked: ${ua.stats.structureElements}`);

// The compliance manager reaches the same validators through the document.
const manager = new ComplianceManager(doc);
const x = await manager.validatePdfX(PdfXLevel.X4);
const accessible = await manager.validatePdfUA(PdfUALevel.UA1);
console.log(`ComplianceManager: PDF/X-4 compliant: ${x.isCompliant}, PDF/UA-1 compliant: ${accessible.isCompliant}`);
doc.close();
