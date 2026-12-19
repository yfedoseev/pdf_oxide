# frozen_string_literal: true

# 06 — Edit a document (Ruby)
#
# Prints the document information, redacts a region of the first page (the
# content under it is removed, not covered), and saves the result.
#
#   ruby main.rb ../../../tests/fixtures/simple.pdf edited.pdf

require 'pdf_oxide'

input = ARGV[0] or abort 'usage: ruby main.rb <in.pdf> <out.pdf>'
output = ARGV[1] or abort 'usage: ruby main.rb <in.pdf> <out.pdf>'

PdfOxide.open(input) do |doc|
  info = doc.document_info
  puts "Title:    #{info[:title] || '(none)'}"
  puts "Author:   #{info[:author] || '(none)'}"
  puts "Producer: #{info[:producer] || '(none)'}"
end

PdfOxide::DocumentEditor.open(input) do |ed|
  # The region covers the first line of the sample document.
  ed.add_redaction(page: 0, rect: [90, 690, 240, 730])
  puts "Queued redactions on page 1: #{ed.redaction_count(0)}"
  ed.apply_redactions!
  ed.save_to(output)
end

PdfOxide.open(output) { |doc| puts "Saved #{output} (#{doc.page_count} pages)" }
