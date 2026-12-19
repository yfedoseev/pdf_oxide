# frozen_string_literal: true

# 07 — Forms (Ruby)
#
# Lists the form fields of a PDF. The Ruby binding reads no annotations;
# examples/operations.json records that.
#
#   ruby main.rb ../../../tests/fixtures/simple.pdf

require 'pdf_oxide'

path = ARGV[0] or abort 'usage: ruby main.rb <pdf>'

PdfOxide.open(path) do |doc|
  fields = doc.form_fields
  puts "Form fields: #{fields.length}"
  fields.each { |f| puts "  #{f[:name]} (#{f[:type]}) = #{f[:value]}" }
end
