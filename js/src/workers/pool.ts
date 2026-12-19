/**
 * Worker Thread Pool Manager
 * Enables non-blocking parallel PDF processing
 */

import os from 'os';
import path from 'path';
import { fileURLToPath } from 'url';
import { Worker } from 'worker_threads';
import { mapFfiErrorCode } from '../errors.js';
import { DocumentCache } from './document-cache.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/**
 * Represents a task to be processed by a worker. It names its document by
 * exactly one of `documentPath` or `documentBytes`.
 */
export interface WorkerTask<T = any> {
  operation: 'extract' | 'search' | 'render' | 'analyze';
  /** The PDF file the worker opens. */
  documentPath?: string;
  /**
   * The PDF itself, for a document opened from a buffer. Plain bytes are
   * copied to the worker with each task; bytes from {@link shareDocument}
   * live in shared memory and are not. A worker keeps the parsed document
   * for the same bytes and reuses it.
   */
  documentBytes?: Uint8Array;
  /**
   * The cache key of `documentBytes`, so a worker does not hash the bytes
   * for every task. Only the key {@link shareDocument} made for these very
   * bytes is used: {@link WorkerPool.runTask} replaces any other with none,
   * so a key cannot name a document other than the bytes it is sent with.
   */
  documentKey?: string;
  params: Record<string, any>;
}

/**
 * The task fields for a buffer that many tasks will name: the bytes copied
 * once into shared memory, so posting a task does not copy them again, and
 * their cache key computed once here instead of by the worker per task.
 */
export function shareDocument(
  bytes: Uint8Array
): Required<Pick<WorkerTask, 'documentBytes' | 'documentKey'>> {
  const shared = new Uint8Array(new SharedArrayBuffer(bytes.byteLength));
  shared.set(bytes);
  const documentKey = DocumentCache.keyOfBytes(shared);
  sharedKeys.set(shared, documentKey);
  return { documentBytes: shared, documentKey };
}

/** The key {@link shareDocument} made for each shared view it returned. */
const sharedKeys = new WeakMap<Uint8Array, string>();

/** The task fields naming a document given as a path or as its bytes. */
export function documentSource(
  source: string | Uint8Array
): Pick<WorkerTask, 'documentPath' | 'documentBytes'> {
  return typeof source === 'string' ? { documentPath: source } : { documentBytes: source };
}

/** The task's document, for messages: its path, or the size of its bytes. */
export function describeDocument(task: WorkerTask): string {
  return task.documentBytes
    ? `a ${task.documentBytes.byteLength}-byte buffer`
    : String(task.documentPath);
}

/** A worker's failure as a message: workers report errors as plain records. */
export function workerErrorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error && typeof error === 'object' && 'message' in error) {
    return String((error as { message: unknown }).message);
  }
  return String(error);
}

const FFI_ERROR_CODE = /\(error code (\d+)\)/;

/**
 * The exception for a worker's failure, as the calling thread throws it.
 * A worker sends its error as plain data, which loses the exception's class;
 * a native failure's message carries its C ABI code, so it is rebuilt into
 * the same typed exception (`ParseException`, `IoException`, ...) a call on
 * the calling thread throws. A `TypeError` or `RangeError` keeps its class;
 * any other failure is a plain `Error`.
 */
export function workerFailure(error: unknown, context: string): Error {
  const message = `${context}: ${workerErrorMessage(error)}`;
  const match = FFI_ERROR_CODE.exec(message);
  if (match) return mapFfiErrorCode(Number(match[1]), message);
  const name = error && typeof error === 'object' && 'name' in error ? String(error.name) : '';
  const Builtin = name === 'TypeError' ? TypeError : name === 'RangeError' ? RangeError : Error;
  return new Builtin(message);
}

function checkDocument(task: WorkerTask): void {
  const hasPath = typeof task.documentPath === 'string';
  const hasBytes = task.documentBytes !== undefined;
  if (hasPath === hasBytes) {
    throw new TypeError('A worker task needs exactly one of documentPath or documentBytes');
  }
  if (
    hasBytes &&
    !(task.documentBytes instanceof Uint8Array && task.documentBytes.byteLength > 0)
  ) {
    throw new TypeError('documentBytes must be a non-empty Uint8Array');
  }
}

/**
 * Result returned from a worker
 */
export interface WorkerResult<T = any> {
  success: boolean;
  data?: T;
  error?: Error | string;
  duration: number;
}

interface QueuedTask {
  task: WorkerTask<any>;
  resolve: (value: WorkerResult<any>) => void;
  reject: (error: Error) => void;
  /** The time a task may run for, in ms; its clock starts when a worker takes it. */
  limit: number;
  timeout?: NodeJS.Timeout;
}

/** A task a worker is running, and how to settle it. */
interface InFlight extends QueuedTask {
  /** Settled already (by a timeout or an error): ignore what comes after. */
  settled: boolean;
}

/** One worker and the task it is running, if any. */
interface Slot {
  worker: Worker;
  task: InFlight | null;
}

/**
 * Thread pool for parallel PDF processing.
 *
 * Workers are spawned **lazily** on the first {@link runTask} call — not
 * in the constructor. Merely importing the library (or using the
 * synchronous native APIs such as `extractText*`, `classifyPage`,
 * `prefetchModels`, which never touch the pool) spawns zero
 * `worker_threads`. Spawned workers are `unref()`'d so an idle/working
 * pool never keeps the event loop alive and process teardown
 * terminating them is not an abnormal exit (fixes spurious
 * "Worker N exited with code 1" on any short-lived consumer).
 *
 * Each slot holds one worker and the one task it runs, so a worker's
 * message, error or exit settles exactly that task. A worker that exits
 * or throws mid-task fails that task and is replaced; a worker whose task
 * times out is terminated and replaced, so it cannot hold its slot.
 */
export class WorkerPool {
  private slots: Slot[] = [];
  private queue: QueuedTask[] = [];
  private terminated = false;
  /** Holds the event loop open while tasks wait: workers are unref'd, a waiting task is not. */
  private keepAlive: NodeJS.Timeout | null = null;
  private readonly defaultTimeout = 30000; // 30 seconds
  /** Tasks that may wait for a free worker before new ones are refused. */
  private readonly maxQueued = 1000;

  /**
   * Configure the worker pool. Does NOT spawn workers — they are
   * created lazily on first use (see {@link runTask}).
   * @param poolSize - Number of worker threads to create on first use
   * @param workerScript - The worker module; the library's own by default
   */
  constructor(
    private poolSize: number = 4,
    private workerScript: string = path.join(__dirname, 'worker.js')
  ) {
    this.validatePoolSize();
  }

  private validatePoolSize(): void {
    if (this.poolSize < 1 || this.poolSize > 32) {
      throw new Error(`Pool size must be between 1 and 32, got ${this.poolSize}`);
    }
  }

  /** Spawn the worker threads on first use, or after a release (idempotent). */
  private ensureStarted(): void {
    if (this.slots.length > 0 || this.terminated) return;
    try {
      for (let i = 0; i < this.poolSize; i++) {
        this.slots.push({ worker: this.spawn(i), task: null });
      }
    } catch (error) {
      // Best-effort terminate any workers spawned before the failure, so a
      // partial init does not leak live (even if unref'd) worker threads.
      this.stopAll();
      throw new Error(
        `Failed to initialize worker pool: ${
          error instanceof Error ? error.message : String(error)
        }`
      );
    }
  }

  /** A worker for slot `i`, wired to settle that slot's task. */
  private spawn(i: number): Worker {
    const worker = new Worker(this.workerScript);
    // Events from a worker no longer in its slot (replaced, released or
    // terminated) settle nothing: the slot's task is someone else's.
    const current = () => this.slots[i]?.worker === worker;

    worker.on('message', (result: WorkerResult<any>) => {
      if (!current()) return;
      const task = this.finishSlot(i);
      if (task && !task.settled) task.resolve(result);
      this.processQueue();
    });

    worker.on('error', (error: unknown) => {
      if (!current()) return;
      // An uncaught exception in the worker; its 'exit' follows and
      // replaces it. Only the task it was running fails.
      const task = this.slots[i]?.task;
      if (task && !task.settled) {
        task.settled = true;
        clearTimeout(task.timeout);
        task.reject(error instanceof Error ? error : new Error(String(error)));
      }
    });

    worker.on('exit', (code) => {
      if (!current() || this.terminated) return;
      const task = this.slots[i]?.task;
      if (task && !task.settled) {
        task.settled = true;
        clearTimeout(task.timeout);
        task.reject(
          new Error(
            `Worker exited with code ${code} during ${task.task.operation} on ${describeDocument(task.task)}`
          )
        );
      }
      this.replace(i);
    });

    // Do not keep the process alive just because a pooled worker is idle;
    // a normal process exit terminating an unref'd worker is expected, not
    // an error.
    worker.unref();
    return worker;
  }

  /** Put a fresh worker in slot `i`, stopping the old one if it still runs. */
  private replace(i: number): void {
    const old = this.slots[i]?.worker;
    if (this.terminated || !old) return;
    this.slots[i] = { worker: this.spawn(i), task: null };
    void old.terminate().catch(() => {
      /* already gone */
    });
    this.processQueue();
  }

  /** Mark slot `i` idle and return the task it was running. */
  private finishSlot(i: number): InFlight | null {
    const slot = this.slots[i];
    if (!slot) return null;
    const task = slot.task;
    slot.task = null;
    if (task) clearTimeout(task.timeout);
    return task;
  }

  /**
   * Run a task in the worker pool
   * @param task - The task to run
   * @param timeout - Optional timeout in milliseconds
   * @returns Promise that resolves with the result
   */
  public async runTask<T = any>(
    task: WorkerTask<T>,
    timeout: number = this.defaultTimeout
  ): Promise<WorkerResult<T>> {
    if (this.terminated) {
      throw new Error('Worker pool has been terminated');
    }

    if (timeout < 1000 || timeout > 300000) {
      throw new Error('Timeout must be between 1 and 300 seconds');
    }
    checkDocument(task);
    // Only a key this module made for these very bytes reaches the worker.
    const documentKey = task.documentBytes ? sharedKeys.get(task.documentBytes) : undefined;
    const keyed = { ...task, documentKey };

    // Lazy spawn on first real task — keeps import + synchronous-native
    // call paths free of worker_threads entirely.
    this.ensureStarted();

    return new Promise<WorkerResult<T>>((resolve, reject) => {
      if (this.queue.length >= this.maxQueued) {
        reject(new Error(`Worker pool queue is full (${this.maxQueued} tasks waiting)`));
        return;
      }
      this.queue.push({ task: keyed, resolve, reject, limit: timeout });
      this.keepAlive ??= setInterval(() => {}, 2 ** 30);
      this.processQueue();
    });
  }

  /** A running task ran out of time: stop its worker. */
  private timeOut(queued: QueuedTask, timeout: number): void {
    const error = new Error(
      `Worker task timeout after ${timeout}ms: ${queued.task.operation} on ${describeDocument(queued.task)}`
    );
    const i = this.slots.findIndex((slot) => slot.task?.task === queued.task);
    const task = this.slots[i]?.task;
    if (!task) return;
    task.settled = true;
    queued.reject(error);
    this.replace(i);
  }

  private processQueue(): void {
    this.dispatchWaiting();
    if (this.queue.length === 0 && this.keepAlive) {
      clearInterval(this.keepAlive);
      this.keepAlive = null;
    }
  }

  private dispatchWaiting(): void {
    for (let i = 0; i < this.slots.length && this.queue.length > 0; i++) {
      const slot = this.slots[i];
      if (!slot || slot.task) continue;
      const queued = this.queue.shift() as QueuedTask;
      slot.task = { ...queued, settled: false };
      slot.task.timeout = setTimeout(() => this.timeOut(queued, queued.limit), queued.limit);
      try {
        slot.worker.postMessage(queued.task);
      } catch (error) {
        this.finishSlot(i);
        queued.reject(error instanceof Error ? error : new Error(String(error)));
      }
    }
  }

  /**
   * Terminate all workers
   * @returns Promise that resolves when all workers are terminated
   */
  public async terminate(): Promise<void> {
    // Set synchronously and first, so the workers' 'exit' events during
    // teardown settle nothing and warn nothing.
    this.terminated = true;

    const pending = [
      ...this.queue,
      ...this.slots.flatMap((slot) => (slot.task && !slot.task.settled ? [slot.task] : [])),
    ];
    for (const queued of pending) {
      clearTimeout(queued.timeout);
      queued.reject(new Error('Worker pool terminated'));
    }
    this.queue = [];
    if (this.keepAlive) clearInterval(this.keepAlive);
    this.keepAlive = null;
    await this.stopAll();
  }

  /**
   * Stop the workers while nothing is running or waiting; the pool stays
   * usable and spawns fresh workers for the next task. Run when the event
   * loop drains (`beforeExit`), which also happens between bursts of work
   * in a long-lived process — not only when the process ends.
   */
  public releaseIdleWorkers(): void {
    if (this.queue.length > 0 || this.slots.some((slot) => slot.task)) return;
    void this.stopAll();
  }

  private async stopAll(): Promise<void> {
    const workers = this.slots.map((slot) => slot.worker);
    this.slots = [];
    await Promise.all(
      workers.map((worker) =>
        worker.terminate().catch((error) => console.warn('Error terminating worker:', error))
      )
    );
  }

  /**
   * Synchronously mark the pool terminated. Intended solely for the
   * process `'exit'` hook, which cannot run the async {@link terminate}.
   * Flipping this flag is what silences the per-worker teardown 'exit'
   * handler — exposed as a method so shutdown code never has to reach
   * into private state via an unsafe cast.
   */
  public markTerminatedForExit(): void {
    this.terminated = true;
  }

  /**
   * Get current pool statistics
   */
  public getStats() {
    return {
      poolSize: this.poolSize,
      activeWorkers: this.slots.filter((slot) => slot.task).length,
      queuedTasks: this.queue.length,
      terminated: this.terminated,
    };
  }
}

/**
 * Global worker pool instance (singleton).
 * Auto-configured based on CPU count. Construction is cheap — no
 * `worker_threads` are spawned until the pool is actually used.
 */
const hardwareConcurrency = Math.max(1, os.cpus().length);

export const workerPool = new WorkerPool(Math.min(hardwareConcurrency, 8));

/**
 * Idle shutdown — without hijacking the host's signal semantics.
 *
 * `beforeExit` fires whenever the event loop drains: when a short-lived
 * consumer such as `prefetchModels()` is done, but also between bursts of
 * work in a long-lived one, which may submit more tasks afterwards. So the
 * pool only releases its idle workers there — the next task spawns fresh
 * ones — and is never terminated by it. On the final hard `exit` we only
 * flip the synchronous `terminated` flag so worker 'exit' events during
 * teardown stay silent.
 *
 * Deliberately NO `SIGINT`/`SIGTERM` listeners: registering them in a
 * library overrides Node's default "terminate on Ctrl-C / TERM" for
 * every consumer that merely imports this package — a breaking
 * operational change. Pooled workers are `unref()`'d (see
 * {@link WorkerPool}), so an abrupt signal teardown already exits
 * cleanly without us intercepting the signal.
 */
process.on('beforeExit', () => workerPool.releaseIdleWorkers());
process.on('exit', () => {
  // Sync only: ensure `terminated` is set so worker teardown is silent.
  workerPool.markTerminatedForExit();
});
