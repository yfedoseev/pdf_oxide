# frozen_string_literal: true

require 'spec_helper'

RSpec.describe 'native calls and the Ruby GVL' do
  # A long document so that one native call runs for a measurable time.
  def long_pdf
    text = (1..150).map { |i| "## Section #{i}\n\nParagraph #{i} " + ('lorem ipsum dolor sit amet ' * 40) }.join("\n\n")
    PdfOxide::Pdf.from_markdown(text) { |pdf| return pdf.to_bytes }
  end

  it 'lets other Ruby threads run while one thread is inside a long native call' do
    bytes = long_pdf
    ticks = 0
    stop = false
    ticker = Thread.new do
      until stop
        ticks += 1
        sleep 0.001
      end
    end
    sleep 0.05
    # The ticker's free rate, measured: `sleep 0.001` lasts a millisecond on
    # one system and a timer tick of 10-16 ms on another.
    idle_from = ticks
    idle_started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    sleep 0.2
    free_rate = (ticks - idle_from) / (Process.clock_gettime(Process::CLOCK_MONOTONIC) - idle_started)
    before = ticks
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    # Fresh documents, read until the native calls add up to a measurable
    # time however fast one read is: a page read once is kept, so the same
    # document read again would not reach native code for long.
    calls = 0
    elapsed = 0.0
    until elapsed > 0.3 || calls >= 200
      PdfOxide::PdfDocument.open(bytes, &:to_markdown)
      calls += 1
      elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
    end
    gained = ticks - before
    stop = true
    ticker.join
    expect(elapsed).to be > 0.3, "#{calls} reads took #{elapsed.round(3)} s"
    # A ticker free to run keeps near its free rate; one starved of the GVL
    # for the whole call ticks only when the scheduler's time slice ends.
    expect(free_rate).to be > 20, "the idle ticker ran #{free_rate.round} times a second"
    expect(gained).to be > (elapsed * free_rate * 0.3),
                      "#{gained} ticks in #{elapsed.round(3)} s over #{calls} reads, " \
                      "free rate #{free_rate.round} a second"
  end

  it 'gives the same text when several threads read one document' do
    bytes = long_pdf
    PdfOxide::PdfDocument.open(bytes) do |doc|
      serial = (0...[doc.page_count, 12].min).map { |i| doc.extract_text(i) }
      threads = Array.new(6) do
        Thread.new { (0...serial.size).map { |i| doc.extract_text(i) } }
      end
      threads.each { |t| expect(t.value).to eq(serial) }
    end
  end

  it 'lets a thread read one document while another thread is reading it' do
    bytes = long_pdf
    PdfOxide::PdfDocument.open(bytes) do |doc|
      holding = Queue.new
      release = Queue.new
      # One reader holds the document's handle for a native call of its own.
      reader = Thread.new do
        doc.with_shared_handle do |_handle|
          holding << true
          release.pop
        end
      end
      # Bounded: a holder that never starts fails the example, not the run.
      expect(holding.pop(timeout: 10)).to be(true)
      # A second reader reads a page meanwhile, without waiting for the first.
      second = Thread.new { doc.extract_text(0) }
      begin
        finished = second.join(10)
      ensure
        # Let the first reader go whatever happened, so a failure here
        # cannot leave the document held.
        release << true
        reader.join
        second.join
      end
      expect(finished).not_to be_nil
      expect(second.value).to eq(doc.extract_text(0))
    end
  end

  it 'closes a document only once the reads under way on it are done' do
    bytes = long_pdf
    doc = PdfOxide::PdfDocument.open(bytes)
    holding = Queue.new
    release = Queue.new
    reader = Thread.new do
      doc.with_shared_handle do |_handle|
        holding << true
        release.pop
      end
    end
    # Bounded: a holder that never starts fails the example, not the run.
    expect(holding.pop(timeout: 10)).to be(true)
    closer = Thread.new { doc.close }
    # The close waits for the read under way.
    begin
      waiting = closer.join(0.3).nil?
    ensure
      release << true
      reader.join
      closer.join
    end
    expect(waiting).to be(true)
    expect(doc.closed?).to be(true)
  end

  it 'keeps reads off a document while a call that may change it holds the document' do
    bytes = long_pdf
    PdfOxide::PdfDocument.open(bytes) do |doc|
      holding = Queue.new
      release = Queue.new
      # A call made on the handle as a validator makes it, which may change
      # the document: it holds the document alone.
      holder = Thread.new do
        doc.with_handle do |_handle|
          holding << true
          release.pop
        end
      end
      # Bounded: a holder that never starts fails the example, not the run.
      expect(holding.pop(timeout: 10)).to be(true)
      reader = Thread.new { doc.extract_text(0) }
      begin
        waiting = reader.join(0.3).nil?
      ensure
        release << true
        holder.join
        reader.join
      end
      expect(waiting).to be(true)
    end
  end

  it 'refuses a call on a document that another thread has closed' do
    PdfOxide::PdfDocument.open(long_pdf) do |doc|
      doc.close
      expect { doc.extract_text(0) }.to raise_error(PdfOxide::InvalidStateError)
    end
  end

  it 'holds a document open for the whole of a call made on its handle by a sibling class' do
    PdfOxide::PdfDocument.open(long_pdf) do |doc|
      events = Queue.new
      inside = Queue.new
      caller_thread = Thread.new do
        doc.with_handle do |_handle|
          inside << true
          sleep 0.3
          events << :call_finished
        end
      end
      expect(inside.pop(timeout: 10)).to be_truthy
      closer = Thread.new do
        doc.close
        events << :closed
      end
      [caller_thread, closer].each(&:join)
      expect([events.pop(timeout: 10), events.pop(timeout: 10)]).to eq(%i[call_finished closed])
    end
  end

  it 'survives a document being closed while a converter reads it from another thread' do
    20.times do
      doc = PdfOxide::PdfDocument.open(PdfOxide::Pdf.from_markdown("# T\n\nbody\n") { |pdf| break pdf.to_bytes })
      reader = Thread.new do
        PdfOxide::MarkdownConverter.to_markdown(doc, 0)
      rescue PdfOxide::Error
        :closed_first
      end
      doc.close
      expect(reader.value).to(satisfy { |v| v == :closed_first || v.is_a?(String) })
    end
  end
end
