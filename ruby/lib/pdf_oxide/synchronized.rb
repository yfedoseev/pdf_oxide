# frozen_string_literal: true

module PdfOxide
  # Guards the public instance methods of a class that owns a native handle.
  #
  # The library itself takes no locks around a handle. With the GVL released
  # during native calls, two Ruby threads could reach the same handle at once,
  # so each owning object has a lock of its own (`SharedLock`).
  #
  # - Methods that only read take the lock shared, so several threads reading
  #   one document run together. The core reads a document through a shared
  #   reference and is safe to call from many threads.
  # - Every other method takes the lock alone: closing a handle, and every
  #   method of a class whose calls change its handle.
  #
  # The lock is reentrant both ways, because the methods call one another.
  # Distinct objects never share a lock.
  module Synchronized
    CREATE_LOCK = Mutex.new
    private_constant :CREATE_LOCK

    # A reader-writer lock. A thread holding it either way may take it again
    # either way. Waiting writers do not hold back new readers, so a reader
    # re-entering never waits on a writer that is itself waiting on it.
    class SharedLock
      def initialize
        @mutex = Mutex.new
        @changed = ConditionVariable.new
        @readers = Hash.new(0) # thread => depth of its shared holds
        @writer = nil
        @writer_depth = 0
      end

      def shared(&block)
        me = Thread.current
        # No asynchronous interrupt between taking the hold and the block
        # that lets it go: a hold taken is always let go.
        Thread.handle_interrupt(Object => :never) do
          @mutex.synchronize do
            @changed.wait(@mutex) while @writer && @writer != me
            @readers[me] += 1
          end
        end
        begin
          Thread.handle_interrupt(Object => :immediate, &block)
        ensure
          @mutex.synchronize do
            @readers[me] -= 1
            @readers.delete(me) if @readers[me].zero?
            @changed.broadcast
          end
        end
      end

      def exclusive(&block)
        me = Thread.current
        Thread.handle_interrupt(Object => :never) do
          @mutex.synchronize do
            # Wait for other writers, and for other threads' readers. This
            # thread's own shared holds do not count: it is the one asking.
            @changed.wait(@mutex) while (@writer && @writer != me) || @readers.any? { |t, _| t != me }
            @writer = me
            @writer_depth += 1
          end
        end
        begin
          Thread.handle_interrupt(Object => :immediate, &block)
        ensure
          @mutex.synchronize do
            @writer_depth -= 1
            @writer = nil if @writer_depth.zero?
            @changed.broadcast
          end
        end
      end
    end

    # Wrap every public instance method `klass` defines itself. Those named in
    # `shared` (all of them, when `shared` is `:all_but`, except those named in
    # `exclusive`) take the object's lock shared; the rest take it alone.
    #
    # `dup` and `clone` are undefined: a copy would be a second owner of the
    # handle, and Ruby copies the finalizer that frees it too. Raising from
    # `initialize_copy` would be too late, as the finalizer is copied first.
    def self.wrap(klass, shared: [], exclusive: [])
      klass.undef_method(:dup, :clone)
      methods = klass.public_instance_methods(false) - %i[lock_for_handle with_handle with_shared_handle]
      shared_methods = shared == :all_but ? methods - exclusive : shared
      guard = ::Module.new do
        define_method(:lock_for_handle) do
          @lock_for_handle || CREATE_LOCK.synchronize { @lock_for_handle ||= SharedLock.new }
        end
        # Run the block with the object's native handle, holding its lock
        # alone for the whole of a native call another class makes on that
        # handle: such a call may change the handle (a validator takes the
        # document mutably), so nothing else runs on it meanwhile.
        define_method(:with_handle) do |&block|
          lock_for_handle.exclusive { block.call(handle) }
        end
        # As `with_handle`, for a native call that only reads the handle: it
        # shares the lock with the object's other readers, and a close or a
        # call that changes the handle waits for it.
        define_method(:with_shared_handle) do |&block|
          lock_for_handle.shared { block.call(handle) }
        end
        methods.each do |name|
          if shared_methods.include?(name)
            define_method(name) do |*args, **kwargs, &block|
              lock_for_handle.shared { super(*args, **kwargs, &block) }
            end
          else
            define_method(name) do |*args, **kwargs, &block|
              lock_for_handle.exclusive { super(*args, **kwargs, &block) }
            end
          end
        end
      end
      klass.prepend(guard)
    end
  end
end
