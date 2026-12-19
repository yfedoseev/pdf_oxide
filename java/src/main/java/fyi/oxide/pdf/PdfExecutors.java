/*
 * Copyright 2025-2026 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import java.lang.reflect.Method;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Supplier;

/**
 * The executors the {@code *Async} methods run on.
 *
 * <p>The native library is synchronous: an async method runs its blocking native call on an
 * executor thread for the whole call and completes the returned {@link CompletableFuture} with
 * the result. It never runs the call on the caller's thread, and never on
 * {@link java.util.concurrent.ForkJoinPool#commonPool()}, so PDF work cannot starve the
 * application's other tasks.
 *
 * <p><b>Default executor.</b> {@link #defaultExecutor()} is a pool of
 * {@link #defaultParallelism()} daemon threads named {@code pdf-oxide-N}, created on first use
 * and shared by every document. Calls beyond that many wait in its queue. Every async method has
 * an overload that takes an {@link Executor}, for callers who size their own pool.
 *
 * <p><b>Virtual threads.</b> On JDK 21 and later, {@link #virtualThreads()} offers
 * {@code Executors.newVirtualThreadPerTaskExecutor()}. A virtual thread inside a native call
 * stays mounted on its carrier thread for the call's duration (native frames pin it), so it
 * gives cheap waiting, not more parallel native work: the carrier pool, sized to the cores,
 * bounds the calls that run at once. The library is built for JDK 11, so the executor is found
 * at run time.
 *
 * <p><b>Cancellation.</b> The native library has no cancellation. Cancelling a returned future
 * before its task starts skips the native call: on the default executor (or any
 * {@link ThreadPoolExecutor}) the task leaves the queue at once; on another executor it stays
 * queued until a thread takes it and then returns without calling the library. A call that has
 * started runs to completion and its result is dropped. The page-by-page methods
 * ({@code extractTextPagesAsync}) run one task per page and check for cancellation before each
 * page.
 */
public final class PdfExecutors {

    private static final int PARALLELISM = Math.max(1, Runtime.getRuntime().availableProcessors());

    private PdfExecutors() {}

    private static final class DefaultPool {
        static final ThreadPoolExecutor POOL = create();

        private static ThreadPoolExecutor create() {
            AtomicInteger counter = new AtomicInteger();
            ThreadFactory factory = task -> {
                Thread t = new Thread(task, "pdf-oxide-" + counter.incrementAndGet());
                t.setDaemon(true);
                return t;
            };
            ThreadPoolExecutor pool = new ThreadPoolExecutor(
                    PARALLELISM, PARALLELISM, 60L, TimeUnit.SECONDS, new LinkedBlockingQueue<>(), factory);
            // Idle threads exit, so an application that stops using the library keeps none.
            pool.allowCoreThreadTimeOut(true);
            return pool;
        }
    }

    /**
     * @return the shared default executor: {@link #defaultParallelism()} daemon threads named
     *         {@code pdf-oxide-N}, idle ones exiting after a minute.
     */
    public static Executor defaultExecutor() {
        return DefaultPool.POOL;
    }

    /** @return how many threads the default executor runs at most: the available processors. */
    public static int defaultParallelism() {
        return PARALLELISM;
    }

    /**
     * A new virtual-thread-per-task executor, on a runtime that has virtual threads (JDK 21+).
     * The caller owns it and shuts it down. See the class documentation for how native calls
     * pin virtual threads.
     *
     * @return the executor, or {@link Optional#empty()} on a runtime before JDK 21.
     */
    public static Optional<ExecutorService> virtualThreads() {
        if (Runtime.version().feature() < 21) {
            return Optional.empty();
        }
        try {
            Method factory = java.util.concurrent.Executors.class.getMethod("newVirtualThreadPerTaskExecutor");
            return Optional.of((ExecutorService) factory.invoke(null));
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(
                    "JDK " + Runtime.version().feature() + " has no Executors.newVirtualThreadPerTaskExecutor()", e);
        }
    }

    /**
     * Runs {@code body} on {@code executor} and completes the returned future with its result or
     * failure. A future cancelled before the task starts skips {@code body}.
     */
    static <T> CompletableFuture<T> supply(Executor executor, Supplier<T> body) {
        java.util.Objects.requireNonNull(executor, "executor");
        CompletableFuture<T> future = new CompletableFuture<>();
        Runnable task = () -> {
            if (future.isDone()) {
                return;
            }
            try {
                future.complete(body.get());
            } catch (Throwable t) {
                future.completeExceptionally(t);
            }
        };
        try {
            executor.execute(task);
        } catch (RuntimeException rejected) {
            future.completeExceptionally(rejected);
            return future;
        }
        if (executor instanceof ThreadPoolExecutor) {
            // A cancelled future's task leaves the pool's queue at once rather than waiting
            // there for a thread. Another executor runs it later, and it returns at once.
            ThreadPoolExecutor pool = (ThreadPoolExecutor) executor;
            future.whenComplete((value, error) -> {
                if (future.isCancelled()) {
                    pool.remove(task);
                }
            });
        }
        return future;
    }
}
