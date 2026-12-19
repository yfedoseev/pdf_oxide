/**
 * Worker Threads Module
 * Exports worker pool and types for parallel PDF processing
 */

export type { WorkerResult, WorkerTask } from './pool.js';
export {
  describeDocument,
  documentSource,
  shareDocument,
  WorkerPool,
  workerErrorMessage,
  workerFailure,
  workerPool,
} from './pool.js';
