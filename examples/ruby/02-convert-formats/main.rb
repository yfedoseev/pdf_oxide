# frozen_string_literal: true

# 02 — Convert formats (Ruby)
#
# Converts the first page of a PDF to Markdown, HTML and plain text.
#
#   ruby main.rb ../../../tests/fixtures/simple.pdf

require 'pdf_oxide'

path = ARGV[0] or abort 'usage: ruby main.rb <pdf>'

PdfOxide.open(path) do |doc|
  puts "Pages: #{doc.page_count}"
  puts '--- Markdown (page 1) ---'
  puts doc.to_markdown(0)
  puts '--- HTML (page 1) ---'
  puts doc.to_html(0)
  puts '--- Plain text (page 1) ---'
  puts doc.to_plain_text(0)
end
