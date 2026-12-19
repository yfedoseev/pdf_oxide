# frozen_string_literal: true

require 'spec_helper'

# A handle closed while other threads use it lets those calls finish: each
# runs on the live handle or reports it closed, and the close never frees a
# handle a call (which releases the GVL) is still reading.
RSpec.describe 'Handles close safely beside calls' do
  include_context 'fixtures-present'

  it 'a certificate closed beside reads lets them finish' do
    p12 = File.binread(fixture('test_signing.p12'))
    20.times do
      cert = PdfOxide::Certificate.load(p12, 'testpass')
      readers = Array.new(8) do
        Thread.new do
          50.times do
            subject = cert.subject
            raise 'a live certificate read an empty subject' if subject.nil? || subject.empty?
          rescue PdfOxide::Error
            break
          end
        end
      end
      cert.close
      readers.each(&:join)
      cert.close # a second close is harmless
      expect(cert.closed?).to be(true)
    end
  end
end
