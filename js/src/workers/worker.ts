/**
 * Worker Thread Script
 * Handles off-main-thread PDF processing tasks
 */

import { parentPort } from 'worker_threads';
import { getNative } from '../native-loader.js';
import { DocumentCache } from './document-cache.js';
import type { WorkerResult, WorkerTask } from './pool.js';

// Types for operations - will be available at runtime via the PdfDocument
type PdfDocument = any;

/**
 * Process a worker task
 */
let documents: DocumentCache | null = null;

/** The worker's open document for the task. */
function documentFor(PdfDocumentClass: any, task: WorkerTask<any>): PdfDocument {
  documents ??= new DocumentCache(
    (p) => PdfDocumentClass.open(p),
    4,
    (bytes) => PdfDocumentClass.openFromBuffer(bytes)
  );
  if (task.documentBytes) return documents.getBytes(task.documentBytes, task.documentKey).doc;
  return documents.get(task.documentPath as string);
}

/** Forget the task's document after a failure, so a bad handle is not reused. */
function dropDocument(task: WorkerTask<any>): void {
  if (!documents) return;
  if (task.documentBytes)
    documents.drop(task.documentKey ?? DocumentCache.keyOfBytes(task.documentBytes));
  else if (task.documentPath) documents.drop(task.documentPath);
}

async function handleTask(task: WorkerTask<any>): Promise<WorkerResult<any>> {
  const startTime = Date.now();

  try {
    // Dynamically import PdfDocument since we can't use top-level imports
    // in a worker context reliably across all environments
    const { PdfDocument } = await import('../index.js');

    if (!PdfDocument) {
      throw new Error('PdfDocument not available in worker');
    }

    let result: any;

    switch (task.operation) {
      case 'extract': {
        const doc = documentFor(PdfDocument, task);
        const { type, pageIndex } = task.params;
        const wholeDocument = pageIndex === undefined || pageIndex === null;
        if (type === 'markdown') {
          result = wholeDocument ? doc.toMarkdownAll() : doc.toMarkdown(pageIndex);
        } else if (type === 'html') {
          result = wholeDocument ? doc.toHtmlAll() : doc.toHtml(pageIndex);
        } else {
          result = wholeDocument ? doc.extractAllText() : doc.extractText(pageIndex);
        }
        break;
      }

      case 'search': {
        const doc = documentFor(PdfDocument, task);
        // The native result list is a handle that cannot cross to the caller,
        // so the worker reports the match count and releases it.
        const handle = doc.searchAll(
          task.params.query,
          task.params.options?.caseSensitive ?? false
        );
        const native = getNative();
        try {
          result = { count: native.searchResultCount(handle) };
        } finally {
          native.searchResultFree(handle);
        }
        break;
      }

      case 'render': {
        const doc = documentFor(PdfDocument, task);
        result = doc.renderPageWithOptions(task.params.pageIndex ?? 0, task.params.options || {});
        break;
      }

      case 'analyze': {
        const doc = documentFor(PdfDocument, task);
        result = { pageCount: doc.pageCount() };
        break;
      }

      default:
        throw new Error(`Unknown operation: ${task.operation}`);
    }

    const duration = Date.now() - startTime;

    return {
      success: true,
      data: result,
      duration,
    };
  } catch (error) {
    dropDocument(task);
    const duration = Date.now() - startTime;

    return {
      success: false,
      error:
        error instanceof Error
          ? {
              name: error.name,
              message: error.message,
              stack: error.stack,
            }
          : String(error),
      duration,
    };
  }
}

/**
 * Main worker message handler
 */
if (parentPort) {
  parentPort.on('message', async (task: WorkerTask<any>) => {
    const result = await handleTask(task);
    parentPort?.postMessage(result);
  });
} else {
  console.error('Worker script must be run as a Worker thread');
  process.exit(1);
}
