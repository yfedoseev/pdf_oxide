/**
 * Stream API support for PDF Oxide Node.js
 *
 * Provides Readable streams for search results, text extraction, and page metadata.
 * Supports backpressure handling and proper Node.js stream semantics.
 *
 * Phase 2.4 implementation for idiomatic Node.js patterns with Stream API.
 */

import { Readable } from 'node:stream';
import type { WorkerTask } from '../workers/pool.js';

/**
 * SearchResult emitted by SearchStream
 */
export interface SearchResultData {
  text?: string;
  pageIndex?: number;
  position?: number;
  boundingBox?: Record<string, number>;
}

/**
 * ExtractionProgress emitted by ExtractionStream
 */
export interface ExtractionProgressData {
  pageIndex: number;
  totalPages: number;
  extractedText: string;
  extractionType: 'text' | 'markdown' | 'html';
  progress: number;
}

/**
 * PageMetadata emitted by MetadataStream
 */
export interface PageMetadataData {
  pageIndex: number;
  width: number;
  height: number;
  fontCount: number;
  imageCount: number;
  rotation: number;
}

/**
 * Readable stream for search results
 *
 * Emits search results one at a time with proper backpressure handling.
 * Supports searching either a specific page or the entire document.
 *
 * Each page is searched on the calling thread when the reader asks for more,
 * so a page's search blocks the event loop while it runs. For page text off
 * the event loop, see {@link WorkerExtractionStream}.
 *
 * Supports both traditional stream API (.on('data')) and async iteration (for await...of).
 *
 * @example
 * ```typescript
 * // Traditional stream API
 * const stream = new SearchStream(searchManager, 'keyword');
 * stream.on('data', (result) => {
 *   console.log(`Found on page ${result.pageIndex}: ${result.text}`);
 * });
 *
 * // Async iteration
 * const stream = new SearchStream(searchManager, 'keyword');
 * for await (const result of stream) {
 *   console.log(`Found on page ${result.pageIndex}: ${result.text}`);
 * }
 * ```
 */
export class SearchStream extends Readable {
  private searchManager: any;
  private searchTerm: string;
  private options: Record<string, any>;
  private pageIndex: number | undefined;
  private caseSensitive: boolean;
  private wholeWords: boolean;
  private maxResults: number;
  private _results: any[] | null;
  private _currentIndex: number;
  private _resultCount: number;
  private _initialized: boolean;
  private _ended: boolean;
  private _nextPage = 0;
  private _emitted = 0;

  /**
   * Creates a new SearchStream
   * @param searchManager - The search manager instance
   * @param searchTerm - Text to search for
   * @param options - Search options
   * @throws Error if parameters are invalid
   */
  constructor(searchManager: any, searchTerm: string, options: Record<string, any> = {}) {
    super({ objectMode: true });

    if (!searchManager) {
      throw new Error('SearchManager is required');
    }
    if (!searchTerm || typeof searchTerm !== 'string') {
      throw new Error('Search term must be a non-empty string');
    }

    this.searchManager = searchManager;
    this.searchTerm = searchTerm;
    this.options = options;
    this.pageIndex = options.pageIndex;
    this.caseSensitive = options.caseSensitive ?? false;
    this.wholeWords = options.wholeWords ?? false;
    this.maxResults = options.maxResults ?? Infinity;

    this._results = null;
    this._currentIndex = 0;
    this._resultCount = 0;
    this._initialized = false;
    this._ended = false;
  }

  /**
   * The next match, searching one page at a time as the reader asks for more
   * so the first match arrives without scanning the whole document. A manager
   * that cannot report its page count is searched in one call instead.
   * @private
   */
  private _next(): SearchResultData | null {
    if (this._emitted >= this.maxResults) return null;
    while (!this._results || this._currentIndex >= this._results.length) {
      if (!this._fetchMore()) return null;
    }
    const result = this._results[this._currentIndex++];
    this._emitted++;
    return {
      text: result.text || result.getText?.(),
      pageIndex: result.pageIndex || result.page || 0,
      position: result.position || 0,
      boundingBox: result.boundingBox,
    };
  }

  /** Loads the next batch of matches; false when there is nothing left to search. */
  private _fetchMore(): boolean {
    const searchOptions = { caseSensitive: this.caseSensitive, wholeWords: this.wholeWords };
    this._currentIndex = 0;
    if (this.pageIndex !== undefined) {
      if (this._initialized) return false;
      this._initialized = true;
      this._results = (this.searchManager.search(this.searchTerm, this.pageIndex, searchOptions) ||
        []) as any[];
      return true;
    }
    if (typeof this.searchManager.pageCount !== 'function') {
      if (this._initialized) return false;
      this._initialized = true;
      this._results = (this.searchManager.searchAll(this.searchTerm, searchOptions) || []) as any[];
      return true;
    }
    if (this._nextPage >= this.searchManager.pageCount()) return false;
    const page = this._nextPage++;
    this._initialized = true;
    this._results = (
      (this.searchManager.search(this.searchTerm, page, searchOptions) || []) as any[]
    ).map((match) => ({ ...match, pageIndex: page }));
    return true;
  }

  /**
   * Implement _read() for readable stream
   * @private
   */
  _read(): void {
    let data: SearchResultData | null;
    try {
      data = this._next();
    } catch (error) {
      this.destroy(error as Error);
      return;
    }
    if (data) {
      this.push(data);
    } else if (!this._ended) {
      this._ended = true;
      this.push(null);
    }
  }

  /**
   * Implement async iteration protocol for `for await...of` support
   * @returns AsyncIterator for iterating over search results
   */
  async *[Symbol.asyncIterator](): AsyncGenerator<SearchResultData, undefined, unknown> {
    for (let data = this._next(); data; data = this._next()) {
      yield data;
    }

    if (!this._ended) {
      this._ended = true;
      this.destroy();
    }
  }
}

/**
 * Readable stream for text extraction with progress tracking
 *
 * Emits extraction progress for each page with progress percentage.
 * Supports multiple extraction formats: text, markdown, html.
 * Supports both traditional stream API and async iteration.
 *
 * Each page is extracted on the calling thread: a page's extraction blocks the
 * event loop while it runs (the async iterator yields between pages, data
 * events do not). To keep the event loop free, use
 * {@link WorkerExtractionStream}, which extracts each page on a worker thread.
 *
 * @example
 * ```typescript
 * // Traditional stream API
 * const stream = new ExtractionStream(extractionManager, 0, 10, 'markdown');
 * stream.on('data', (progress) => {
 *   console.log(`Progress: ${Math.round(progress.progress * 100)}%`);
 *   console.log(`Page ${progress.pageIndex + 1}: ${progress.extractedText.length} chars`);
 * });
 *
 * // Async iteration
 * const stream = new ExtractionStream(extractionManager, 0, 10, 'markdown');
 * for await (const progress of stream) {
 *   console.log(`Progress: ${Math.round(progress.progress * 100)}%`);
 * }
 * ```
 */
export class ExtractionStream extends Readable {
  private extractionManager: any;
  private startPage: number;
  private endPage: number;
  private extractionType: 'text' | 'markdown' | 'html';
  private options: Record<string, any>;
  private _currentPage: number;
  private _totalPages: number;
  private _ended: boolean;

  /**
   * Creates a new ExtractionStream
   * @param extractionManager - The extraction manager instance
   * @param startPage - Starting page index (inclusive)
   * @param endPage - Ending page index (exclusive)
   * @param extractionType - 'text', 'markdown', or 'html'
   * @param options - Additional extraction options
   * @throws Error if parameters are invalid
   */
  constructor(
    extractionManager: any,
    startPage: number,
    endPage: number,
    extractionType: 'text' | 'markdown' | 'html' = 'text',
    options: Record<string, any> = {}
  ) {
    super({ objectMode: true });

    if (!extractionManager) {
      throw new Error('ExtractionManager is required');
    }
    if (typeof startPage !== 'number' || startPage < 0) {
      throw new Error('Start page must be a non-negative number');
    }
    if (typeof endPage !== 'number' || endPage <= startPage) {
      throw new Error('End page must be greater than start page');
    }
    if (!['text', 'markdown', 'html'].includes(extractionType)) {
      throw new Error("Extraction type must be 'text', 'markdown', or 'html'");
    }

    this.extractionManager = extractionManager;
    this.startPage = startPage;
    this.endPage = endPage;
    this.extractionType = extractionType;
    this.options = options;

    this._currentPage = startPage;
    this._totalPages = endPage - startPage;
    this._ended = false;
  }

  /**
   * Extracts the next page, or returns null when the range is done. The one
   * step both the stream events and the async iterator take.
   * @private
   */
  private _next(): ExtractionProgressData | null {
    if (this._currentPage >= this.endPage) return null;
    let extractedText: string;
    if (this.extractionType === 'markdown') {
      extractedText = this.extractionManager.extractMarkdown(this._currentPage, this.options);
    } else if (this.extractionType === 'html') {
      extractedText = this.extractionManager.extractHtml(this._currentPage, this.options);
    } else {
      extractedText = this.extractionManager.extractText(this._currentPage, this.options);
    }
    const progress: ExtractionProgressData = {
      pageIndex: this._currentPage,
      totalPages: this._totalPages,
      extractedText: extractedText || '',
      extractionType: this.extractionType,
      progress: (this._currentPage - this.startPage + 1) / this._totalPages,
    };
    this._currentPage++;
    return progress;
  }

  /**
   * Implement _read() for readable stream
   * @private
   */
  _read(): void {
    let progress: ExtractionProgressData | null;
    try {
      progress = this._next();
    } catch (error) {
      this.destroy(error as Error);
      return;
    }
    if (progress) {
      this.push(progress);
    } else if (!this._ended) {
      this._ended = true;
      this.push(null);
    }
  }

  /**
   * Implement async iteration protocol for `for await...of` support. Each page
   * is read synchronously, so the iterator yields to the event loop between
   * pages to keep a long document from starving other work.
   * @returns AsyncGenerator for iterating over extraction progress
   */
  async *[Symbol.asyncIterator](): AsyncGenerator<ExtractionProgressData, undefined, unknown> {
    for (;;) {
      let progress: ExtractionProgressData | null;
      try {
        progress = this._next();
      } catch (error) {
        this.destroy(error as Error);
        return;
      }
      if (!progress) break;
      yield progress;
      await new Promise<void>((resolve) => setImmediate(resolve));
    }

    if (!this._ended) {
      this._ended = true;
      this.destroy();
    }
  }
}

/**
 * The pool a {@link WorkerExtractionStream} runs its pages on.
 */
export interface WorkerExtractionStreamOptions {
  /** The worker pool; the library's shared pool by default. */
  pool?: { runTask(task: any, timeout?: number): Promise<any> };
  /** Per-page time limit in ms (the pool's default when omitted). */
  timeout?: number;
}

/**
 * Readable stream of extracted pages, each extracted on a worker thread.
 *
 * {@link ExtractionStream} extracts each page on the calling thread, so every
 * page it delivers blocks the event loop for that page's extraction. This
 * stream sends each page to the worker pool instead: the event loop stays free
 * while a page is extracted, pages arrive in order, and the next page is only
 * requested when the reader asks for more (backpressure). The document is
 * named by its path or by its bytes, since a worker opens its own copy.
 *
 * @example
 * ```typescript
 * const stream = new WorkerExtractionStream(bytes, 0, doc.pageCount(), 'markdown');
 * for await (const page of stream) console.log(page.pageIndex, page.extractedText);
 * ```
 */
export class WorkerExtractionStream extends Readable {
  private readonly source: string | Uint8Array;
  private readonly startPage: number;
  private readonly endPage: number;
  private readonly extractionType: 'text' | 'markdown' | 'html';
  private readonly streamOptions: WorkerExtractionStreamOptions;
  private _currentPage: number;
  private _reading = false;
  /** The task fields naming the document, made once for every page. */
  private _document?: Pick<WorkerTask, 'documentPath' | 'documentBytes' | 'documentKey'>;

  /**
   * @param source - Path to the PDF, or its bytes
   * @param startPage - Starting page index (inclusive)
   * @param endPage - Ending page index (exclusive)
   * @param extractionType - 'text', 'markdown', or 'html'
   * @param options - Pool and per-page timeout
   * @throws Error if parameters are invalid
   */
  constructor(
    source: string | Uint8Array,
    startPage: number,
    endPage: number,
    extractionType: 'text' | 'markdown' | 'html' = 'text',
    options: WorkerExtractionStreamOptions = {}
  ) {
    super({ objectMode: true });
    const named =
      (typeof source === 'string' && source.length > 0) ||
      (source instanceof Uint8Array && source.byteLength > 0);
    if (!named) {
      throw new Error('Source must be a path or non-empty PDF bytes');
    }
    if (typeof startPage !== 'number' || startPage < 0) {
      throw new Error('Start page must be a non-negative number');
    }
    if (typeof endPage !== 'number' || endPage <= startPage) {
      throw new Error('End page must be greater than start page');
    }
    if (!['text', 'markdown', 'html'].includes(extractionType)) {
      throw new Error("Extraction type must be 'text', 'markdown', or 'html'");
    }
    this.source = source;
    this.startPage = startPage;
    this.endPage = endPage;
    this.extractionType = extractionType;
    this.streamOptions = options;
    this._currentPage = startPage;
  }

  /**
   * Requests the next page from the pool and pushes it when it arrives. One
   * page is in flight at a time; Node calls this again once the reader wants
   * more.
   * @private
   */
  _read(): void {
    if (this._reading) return;
    if (this._currentPage >= this.endPage) {
      this.push(null);
      return;
    }
    this._reading = true;
    const pageIndex = this._currentPage++;
    void this._extract(pageIndex).then(
      (progress) => {
        this._reading = false;
        this.push(progress);
      },
      (error: unknown) => {
        this._reading = false;
        this.destroy(error instanceof Error ? error : new Error(String(error)));
      }
    );
  }

  private async _extract(pageIndex: number): Promise<ExtractionProgressData> {
    const workers = await import('../workers/index.js');
    const pool = this.streamOptions.pool ?? workers.workerPool;
    const result = await pool.runTask(
      {
        operation: 'extract',
        // Bytes go to shared memory once, with their key, instead of being
        // copied and hashed for every page.
        ...(this._document ??=
          typeof this.source === 'string'
            ? workers.documentSource(this.source)
            : workers.shareDocument(this.source)),
        params: { type: this.extractionType, pageIndex },
      },
      this.streamOptions.timeout
    );
    if (!result.success) {
      throw workers.workerFailure(result.error, `Worker extraction of page ${pageIndex} failed`);
    }
    const totalPages = this.endPage - this.startPage;
    return {
      pageIndex,
      totalPages,
      extractedText: (result.data as string) || '',
      extractionType: this.extractionType,
      progress: (pageIndex - this.startPage + 1) / totalPages,
    };
  }
}

/**
 * Readable stream for page metadata retrieval
 *
 * Emits page metadata (dimensions, fonts, images) for each page in range.
 * Supports lazy loading of metadata per page. Each page's metadata is read on
 * the calling thread (a short native call per page).
 * Supports both traditional stream API and async iteration.
 *
 * @example
 * ```typescript
 * // Traditional stream API
 * const stream = new MetadataStream(renderingManager, 0, 10);
 * stream.on('data', (metadata) => {
 *   console.log(`Page ${metadata.pageIndex + 1}: ${metadata.width}x${metadata.height}`);
 *   console.log(`  Fonts: ${metadata.fontCount}, Images: ${metadata.imageCount}`);
 * });
 *
 * // Async iteration
 * const stream = new MetadataStream(renderingManager, 0, 10);
 * for await (const metadata of stream) {
 *   console.log(`Page ${metadata.pageIndex + 1}: ${metadata.width}x${metadata.height}`);
 * }
 * ```
 */
export class MetadataStream extends Readable {
  private renderingManager: any;
  private startPage: number;
  private endPage: number;
  private _currentPage: number;
  private _ended: boolean;

  /**
   * Creates a new MetadataStream
   * @param renderingManager - The rendering manager instance
   * @param startPage - Starting page index (inclusive)
   * @param endPage - Ending page index (exclusive)
   * @throws Error if parameters are invalid
   */
  constructor(renderingManager: any, startPage: number, endPage: number) {
    super({ objectMode: true });

    if (!renderingManager) {
      throw new Error('RenderingManager is required');
    }
    if (typeof startPage !== 'number' || startPage < 0) {
      throw new Error('Start page must be a non-negative number');
    }
    if (typeof endPage !== 'number' || endPage <= startPage) {
      throw new Error('End page must be greater than start page');
    }

    this.renderingManager = renderingManager;
    this.startPage = startPage;
    this.endPage = endPage;

    this._currentPage = startPage;
    this._ended = false;
  }

  /**
   * Reads the next page's metadata, or returns null when the range is done.
   * The one step both the stream events and the async iterator take.
   * @private
   */
  private _next(): PageMetadataData | null {
    if (this._currentPage >= this.endPage) return null;
    const dimensions = this.renderingManager.getPageDimensions(this._currentPage);
    const fonts = this.renderingManager.getEmbeddedFonts?.(this._currentPage) || [];
    const images = this.renderingManager.getEmbeddedImages?.(this._currentPage) || [];
    const metadata: PageMetadataData = {
      pageIndex: this._currentPage,
      width: dimensions?.width || 0,
      height: dimensions?.height || 0,
      fontCount: Array.isArray(fonts) ? fonts.length : 0,
      imageCount: Array.isArray(images) ? images.length : 0,
      rotation: dimensions?.rotation || 0,
    };
    this._currentPage++;
    return metadata;
  }

  /**
   * Implement _read() for readable stream
   * @private
   */
  _read(): void {
    let metadata: PageMetadataData | null;
    try {
      metadata = this._next();
    } catch (error) {
      this.destroy(error as Error);
      return;
    }
    if (metadata) {
      this.push(metadata);
    } else if (!this._ended) {
      this._ended = true;
      this.push(null);
    }
  }

  /**
   * Implement async iteration protocol for `for await...of` support. Yields to
   * the event loop between pages, as the extraction stream does.
   * @returns AsyncGenerator for iterating over page metadata
   */
  async *[Symbol.asyncIterator](): AsyncGenerator<PageMetadataData, undefined, unknown> {
    for (;;) {
      let metadata: PageMetadataData | null;
      try {
        metadata = this._next();
      } catch (error) {
        this.destroy(error as Error);
        return;
      }
      if (!metadata) break;
      yield metadata;
      await new Promise<void>((resolve) => setImmediate(resolve));
    }

    if (!this._ended) {
      this._ended = true;
      this.destroy();
    }
  }
}

/**
 * Creates a readable stream for search results
 *
 * Convenience function to create a SearchStream instance.
 *
 * @param searchManager - The search manager
 * @param searchTerm - Text to search for
 * @param options - Search options
 * @returns A readable stream of search results
 *
 * @example
 * ```typescript
 * createSearchStream(manager, 'error')
 *   .pipe(through2.obj((result, enc, cb) => {
 *     console.log(`Found: ${result.text}`);
 *     cb();
 *   }));
 * ```
 */
export function createSearchStream(
  searchManager: any,
  searchTerm: string,
  options: Record<string, any> = {}
): SearchStream {
  return new SearchStream(searchManager, searchTerm, options);
}

/**
 * Creates a readable stream for extraction with progress
 *
 * Convenience function to create an ExtractionStream instance.
 *
 * @param extractionManager - The extraction manager
 * @param startPage - Starting page index
 * @param endPage - Ending page index
 * @param extractionType - Extraction format
 * @param options - Additional options
 * @returns A readable stream of extraction progress
 *
 * @example
 * ```typescript
 * createExtractionStream(manager, 0, 10, 'markdown')
 *   .pipe(through2.obj((progress, enc, cb) => {
 *     console.log(`${Math.round(progress.progress * 100)}% complete`);
 *     cb();
 *   }));
 * ```
 */
export function createExtractionStream(
  extractionManager: any,
  startPage: number,
  endPage: number,
  extractionType: 'text' | 'markdown' | 'html' = 'text',
  options: Record<string, any> = {}
): ExtractionStream {
  return new ExtractionStream(extractionManager, startPage, endPage, extractionType, options);
}

/**
 * Creates a readable stream for page metadata
 *
 * Convenience function to create a MetadataStream instance.
 *
 * @param renderingManager - The rendering manager
 * @param startPage - Starting page index
 * @param endPage - Ending page index
 * @returns A readable stream of page metadata
 *
 * @example
 * ```typescript
 * createMetadataStream(manager, 0, 10)
 *   .pipe(through2.obj((metadata, enc, cb) => {
 *     console.log(`Page ${metadata.pageIndex}: ${metadata.width}x${metadata.height}`);
 *     cb();
 *   }));
 * ```
 */
export function createMetadataStream(
  renderingManager: any,
  startPage: number,
  endPage: number
): MetadataStream {
  return new MetadataStream(renderingManager, startPage, endPage);
}
