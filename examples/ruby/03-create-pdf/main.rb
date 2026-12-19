# frozen_string_literal: true

# 03 — Create a PDF (Ruby)
#
# Builds a PDF from Markdown, writes it, and reads it back.
#
#   ruby main.rb [out.pdf]

require 'pdf_oxide'

out = ARGV[0] || 'created.pdf'
markdown = "# Hello from pdf_oxide\n\nThis PDF was built from **Markdown**.\n"

PdfOxide::Pdf.from_markdown(markdown) { |pdf| pdf.save(out) }
puts "Created: #{out}"

PdfOxide.open(out) do |doc|
  puts "Pages: #{doc.page_count}"
  puts "Text: #{doc.extract_text(0).strip}"
end
