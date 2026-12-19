# frozen_string_literal: true

# 04 — Search text (Ruby)
#
# Finds every occurrence of a term and prints where each one is.
#
#   ruby main.rb ../../../tests/fixtures/simple.pdf PDF

require 'pdf_oxide'

path = ARGV[0] or abort 'usage: ruby main.rb <pdf> <term>'
term = ARGV[1] or abort 'usage: ruby main.rb <pdf> <term>'

PdfOxide.open(path) do |doc|
  matches = doc.search(term)
  puts "Matches for \"#{term}\": #{matches.length}"
  matches.each do |m|
    puts "  page #{m[:page] + 1}: \"#{m[:text]}\" at #{m[:bbox]}"
  end
end
