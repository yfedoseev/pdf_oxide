# frozen_string_literal: true

# A run that hangs says where. A thread watches what the suite is doing —
# loading, or one named example — and when that has gone on for two minutes
# it writes the name and every thread's backtrace to stderr and ends the run
# with a failure, instead of leaving the job to its timeout with no output.
module SpecWatchdog
  LIMIT = 120
  @lock = Mutex.new
  @doing = 'loading the specs and the native library'
  @since = Process.clock_gettime(Process::CLOCK_MONOTONIC)

  class << self
    def doing(what)
      @lock.synchronize do
        @doing = what
        @since = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      end
    end

    def start
      Thread.new do
        loop do
          sleep 5
          what, since = @lock.synchronize { [@doing, @since] }
          next if Process.clock_gettime(Process::CLOCK_MONOTONIC) - since < LIMIT

          report(what)
        end
      end
    end

    private

    def report(what)
      warn "spec watchdog: #{what} has run for #{LIMIT} s; every thread's backtrace follows"
      Thread.list.each do |thread|
        warn "--- #{thread.inspect}"
        warn((thread.backtrace || []).join("\n"))
      end
      $stderr.flush
      exit!(1)
    end
  end
end
$stdout.sync = true
$stderr.sync = true
SpecWatchdog.start

require 'simplecov'

# Optional LCOV emit for Codecov; gated by env so dev/local runs stay
# fast and we don't hard-require simplecov-lcov in the dev Gemfile.
if ENV['COVERAGE_LCOV'] == '1'
  require 'simplecov-lcov'
  SimpleCov::Formatter::LcovFormatter.config do |c|
    c.report_with_single_file = true
    c.single_report_path = 'coverage/lcov.info'
  end
  SimpleCov.formatters = SimpleCov::Formatter::MultiFormatter.new(
    [
      SimpleCov::Formatter::HTMLFormatter,
      SimpleCov::Formatter::LcovFormatter
    ]
  )
end

SimpleCov.start do
  add_filter 'spec/'
  add_filter 'lib/pdf_oxide/version'
end

require 'pdf_oxide'
require 'rspec'

# Resolve the shared fixture set used by every binding's smoke tests.
# Tests skip silently when the directory isn't reachable (out-of-tree
# consumers won't have it).
PDF_OXIDE_FIXTURE_ROOT = File.expand_path('../../tests/fixtures', __dir__).freeze

RSpec.configure do |config|
  config.before { |example| SpecWatchdog.doing(example.full_description) }
  config.after { SpecWatchdog.doing('the suite between examples') }

  config.expect_with :rspec do |expectations|
    expectations.include_chain_clauses_in_custom_matcher_descriptions = true
  end

  config.mock_with :rspec do |mocks|
    mocks.verify_partial_doubles = true
  end
end

def fixture(name)
  File.join(PDF_OXIDE_FIXTURE_ROOT, name)
end

# Skip a whole example group when the fixture set is absent.
RSpec.shared_context 'fixtures-present' do
  before(:all) do
    skip "fixtures dir not present: #{PDF_OXIDE_FIXTURE_ROOT}" unless Dir.exist?(PDF_OXIDE_FIXTURE_ROOT)
  end
end
