# frozen_string_literal: true

require 'ffi'
require 'rbconfig'
require_relative '../version'

module PdfOxide
  module FFI
    # Loads the native PDF Oxide library with cross-platform support
    module Library
      # Finds library for current platform
      # @return [Array<String>] Library names to try loading
      def self.find_library
        case RbConfig::CONFIG['host_os']
        when /darwin/
          %w[libpdf_oxide.dylib libpdf_oxide.0.dylib]
        when /linux/
          %w[libpdf_oxide.so libpdf_oxide.so.0]
        when /mswin|mingw/
          %w[pdf_oxide.dll libpdf_oxide.dll]
        else
          raise UnsupportedPlatformError, "Unsupported OS: #{RbConfig::CONFIG['host_os']}"
        end
      end

      # @return [String] Path to native library
      def self.library_path
        @library_path ||= find_library_path
      end

      # Looks, in the order every binding does, in PDF_OXIDE_LIB_PATH (the
      # file; a LoadError when it does not exist), PDF_OXIDE_LIB_DIR (a
      # directory holding the library), the platform gem, the system and a
      # source checkout's target directory.
      def self.find_library_path
        from_env = library_from_environment
        return from_env if from_env

        find_library.each do |lib_name|
          search_order(lib_name).each do |candidate|
            next if candidate == :system

            return candidate if File.file?(candidate)
          end
          result = system_find_library(lib_name)
          return result if result
        end

        # Fallback to library name (the system loader searches for it)
        find_library.first
      end

      # Where `lib_name` is looked for after the environment, in order: the
      # copy a platform gem carries (ext/pdf_oxide/), the build of the source
      # checkout the gem sits in (target/release, target/debug at the
      # repository root), then the system (`:system`). Nothing is looked up
      # relative to the current directory.
      # @return [Array<String, Symbol>]
      def self.search_order(lib_name)
        repo_root = File.expand_path('../../../..', __dir__)
        [
          File.expand_path("../../../ext/pdf_oxide/#{lib_name}", __dir__),
          File.join(repo_root, 'target', 'release', lib_name),
          File.join(repo_root, 'target', 'debug', lib_name),
          :system
        ]
      end

      # Why the library at `path` cannot be used with this gem, or nil. A
      # library of another version (an exported development build in
      # PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR, a stale system copy) does not
      # match the functions this gem binds, so it is refused.
      # @return [String, nil]
      def self.version_mismatch(loaded, path)
        return nil if loaded == ::PdfOxide::VERSION

        "The pdf_oxide native library at #{path} is version #{loaded}, but this gem is version " \
          "#{::PdfOxide::VERSION}. Point PDF_OXIDE_LIB_PATH or PDF_OXIDE_LIB_DIR at a " \
          "#{::PdfOxide::VERSION} library, or unset them to use the one the gem ships."
      end

      # The file PDF_OXIDE_LIB_PATH names, or the former PDF_OXIDE_CDYLIB_PATH
      # when it is unset (deprecated, warned once). When both are set and
      # differ, PDF_OXIDE_LIB_PATH wins and the warning names both.
      # @return [String] the path, or '' when neither is set
      def self.named_library_file
        path = ENV.fetch('PDF_OXIDE_LIB_PATH', '')
        former = ENV.fetch('PDF_OXIDE_CDYLIB_PATH', '')
        if path.empty? && !former.empty?
          warn_once('PDF_OXIDE_CDYLIB_PATH is deprecated; set PDF_OXIDE_LIB_PATH instead.')
          return former
        end
        if !former.empty? && former != path
          warn_once("PDF_OXIDE_CDYLIB_PATH (#{former}) differs from PDF_OXIDE_LIB_PATH (#{path}); " \
                    'PDF_OXIDE_LIB_PATH wins. Unset PDF_OXIDE_CDYLIB_PATH.')
        end
        path
      end

      # Print a warning once per process.
      def self.warn_once(message)
        @warned ||= {}
        return if @warned[message]

        @warned[message] = true
        warn "pdf_oxide: #{message}"
      end

      # @return [String, nil] the library the environment names
      def self.library_from_environment
        path = named_library_file
        unless path.empty?
          raise LoadError, "PDF_OXIDE_LIB_PATH is set to #{path}, which is not a file." unless File.file?(path)

          return path
        end
        dir = ENV.fetch('PDF_OXIDE_LIB_DIR', '')
        return nil if dir.empty?

        find_library.map { |name| File.join(dir, name) }.find { |candidate| File.file?(candidate) }
      end

      def self.system_find_library(lib_name)
        case RbConfig::CONFIG['host_os']
        when /darwin/
          ldconfig_search(lib_name) || homebrew_find(lib_name)
        when /linux/
          ldconfig_search(lib_name)
        when /mswin|mingw/
          windows_find(lib_name)
        end
      end

      def self.ldconfig_search(lib_name)
        output = `ldconfig -p 2>/dev/null | grep #{lib_name}`.strip
        return nil if output.empty?

        output.split("\n").first&.split('=>')&.last&.strip
      rescue StandardError
        nil
      end

      def self.homebrew_find(lib_name)
        output = `brew --prefix 2>/dev/null`.strip
        return nil if output.empty?

        path = File.join(output, 'lib', lib_name)
        File.exist?(path) ? path : nil
      rescue StandardError
        nil
      end

      def self.windows_find(_lib_name)
        # Windows DLL search path is handled by system
        nil
      end
    end
  end
end
