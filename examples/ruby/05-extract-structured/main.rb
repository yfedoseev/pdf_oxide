# frozen_string_literal: true

# 05 — Extract structured content (Ruby)
#
# Prints the first text spans and characters of each page with their
# positions.
#
#   ruby main.rb ../../../tests/fixtures/simple.pdf

require 'pdf_oxide'

path = ARGV[0] or abort 'usage: ruby main.rb <pdf>'

PdfOxide.open(path) do |doc|
  puts "Pages: #{doc.page_count}"
  doc.page_count.times do |i|
    spans = doc.spans(i)
    puts "--- Page #{i + 1}: #{spans.length} spans ---"
    spans.first(5).each do |s|
      puts "  \"#{s['text']}\" at (#{s['x'].round(1)}, #{s['y'].round(1)}) #{s['width'].round(1)} x #{s['height'].round(1)}"
    end
    chars = doc.extract_chars(i)
    puts "  characters: #{chars.length}"
    # `:character` is the Unicode code point, an Integer.
    chars.first(3).each { |c| puts "    #{c[:character].chr(Encoding::UTF_8).inspect} #{c[:font_name]} #{c[:font_size]}" }
  end
end
