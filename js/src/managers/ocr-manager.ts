/**
 * OcrManager - Canonical OCR Manager (merged from 3 implementations)
 *
 * Consolidates:
 * - src/ocr-manager.ts (simple API with setLanguage, extractText, analyzePage)
 * - src/managers/ocr-compliance-cache.ts OCRManager (engine lifecycle)
 * - src/managers/ocr-manager-typed.ts OCRManager (full TypeScript, FFI-wired)
 *
 * Provides optical character recognition operations with complete type safety,
 * proper error handling, and full FFI integration.
 */

import { promises as fs } from 'fs';
import { dirname } from 'path';
import { getNative } from '../native-loader.js';
import {
  BaseManager,
  type ManagerOptions,
  type OcrBatchResult,
  OcrLanguage,
  type OcrResult,
  type PdfDocumentHandle,
  type TextRegion,
} from '../types/manager-types.js';
import { documentCall, nativeFunction } from './unavailable.js';

export type { OcrBatchResult, OcrResult, TextRegion };
// Re-export types for convenience
export { OcrLanguage };

/**
 * OCR detection modes for accuracy/speed tradeoff
 */
export enum OcrDetectionMode {
  Accurate = 'accurate',
  Fast = 'fast',
  Balanced = 'balanced',
}

/**
 * Configuration for OCR operations
 */
export interface OcrConfig {
  language?: OcrLanguage;
  detectionMode?: OcrDetectionMode;
  detectionThreshold?: number;
  recognitionThreshold?: number;
  maxSideLen?: number;
  useGpu?: boolean;
  gpuDeviceId?: number;
}

/**
 * A recognized text span with position and confidence
 */
export interface OcrSpan {
  text: string;
  confidence: number;
  x: number;
  y: number;
  width: number;
  height: number;
  charCount: number;
}

/**
 * Analysis result for a single page
 */
export interface OcrPageAnalysis {
  pageIndex: number;
  needsOcr: boolean;
  /** Recognition confidence, or `null` when the analysis ran no recognition. */
  confidence: number | null;
  spanCount: number;
  text: string;
}

/**
 * Canonical OcrManager - Comprehensive OCR with full TypeScript support
 *
 * Features:
 * - Full text recognition with confidence scoring
 * - Batch page processing with skip optimization
 * - Text region detection with coordinates
 * - Multi-language support
 * - Comprehensive event emission
 * - Automatic resource cleanup
 * - Legacy API compatibility (setLanguage, extractText, analyzePage, etc.)
 */
export class OcrManager extends BaseManager<PdfDocumentHandle> {
  private ocrEngine: unknown | null = null;
  private currentLanguage: OcrLanguage = OcrLanguage.ENGLISH;
  private preprocessingType: string = 'auto';
  private native: any;

  constructor(document: PdfDocumentHandle, options?: ManagerOptions) {
    super(document, options);
    this.native = getNative();
  }

  // ==========================================================================
  // Engine Lifecycle (from typed version)
  // ==========================================================================

  /**
   * Create the OCR engine from the detection model, recognition model and
   * character dictionary files (see `prefetchModels` for fetching them).
   * Fails when the library was built without OCR support.
   */
  async initializeEngine(models: {
    detModelPath: string;
    recModelPath: string;
    dictPath: string;
  }): Promise<boolean> {
    try {
      this.recordOperation();

      if (this.ocrEngine) {
        return true;
      }

      this.ocrEngine = getNative().createOCREngine(
        models.detModelPath,
        models.recModelPath,
        models.dictPath
      );
      this.emit('ocr-engine-initialized', { ...models });
      return true;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Destroy OCR engine and free resources
   */
  async destroyOcrEngine(): Promise<void> {
    try {
      this.recordOperation();

      if (this.ocrEngine) {
        getNative().freeOCREngine(this.ocrEngine);
        this.ocrEngine = null;
        this.emit('ocr-engine-destroyed', { timestamp: Date.now() });
      }
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  // ==========================================================================
  // Core Recognition (from typed version)
  // ==========================================================================

  /**
   * Check if page needs OCR processing
   */
  async pageNeedsOcr(pageIndex: number): Promise<boolean> {
    try {
      this.recordOperation();
      return await documentCall(
        this.document,
        'pageNeedsOcr',
        'OcrManager.pageNeedsOcr',
        pageIndex
      );
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Recognize text on a page with full confidence scoring
   */
  async recognizePage(pageIndex: number): Promise<string> {
    try {
      this.recordOperation();

      if (!this.ocrEngine) {
        throw new Error('OCR engine not initialized. Call initializeEngine() first.');
      }

      const text = (this.document as any).ocrExtractText(pageIndex, this.ocrEngine);

      this.emit('page-recognized', {
        pageIndex,
        textLength: text?.length || 0,
        timestamp: Date.now(),
      });

      return text;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Get OCR confidence score for a page
   */
  async getOcrConfidence(pageIndex: number): Promise<number> {
    try {
      this.recordOperation();

      if (!this.ocrEngine) {
        throw new Error('OCR engine not initialized. Call initializeEngine() first.');
      }

      return await documentCall(
        this.document,
        'getOcrConfidence',
        'OcrManager.getOcrConfidence',
        pageIndex
      );
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Detect text regions on a page with bounding boxes
   */
  async detectTextRegions(pageIndex: number): Promise<TextRegion[]> {
    try {
      this.recordOperation();

      if (!this.ocrEngine) {
        throw new Error('OCR engine not initialized. Call initializeEngine() first.');
      }

      const regions = await documentCall(
        this.document,
        'detectTextRegions',
        'OcrManager.detectTextRegions',
        pageIndex,
        this.ocrEngine
      );

      return regions;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  // ==========================================================================
  // Language Configuration (from typed + root versions)
  // ==========================================================================

  /**
   * Set OCR language for recognition (FFI-wired)
   */
  async setOcrLanguage(language: OcrLanguage | string): Promise<boolean> {
    try {
      this.recordOperation();

      if (!this.ocrEngine) {
        throw new Error('OCR engine not initialized');
      }

      const result = await documentCall(
        this.document,
        'setOcrLanguage',
        'OcrManager.setOcrLanguage',
        this.ocrEngine,
        language
      );

      if (result) {
        this.currentLanguage = (language as OcrLanguage) || OcrLanguage.ENGLISH;
        this.emit('language-changed', {
          language,
          timestamp: Date.now(),
        });
      }

      return !!result;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Sets the OCR language (convenience alias for setOcrLanguage)
   * From root-level OCRManager
   */
  setLanguage(language: OcrLanguage): void {
    this.currentLanguage = language;
    this.invalidateCache('ocr');
    this.emit('languageChanged', language);
  }

  /**
   * Gets the current OCR language
   * From root-level OCRManager
   */
  getLanguage(): OcrLanguage {
    return this.currentLanguage;
  }

  /**
   * Get available OCR languages
   */
  async getAvailableLanguages(): Promise<OcrLanguage[]> {
    try {
      this.recordOperation();

      const languages = await documentCall(
        this.document,
        'getAvailableLanguages',
        'OcrManager.getAvailableLanguages'
      );

      return languages;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  // ==========================================================================
  // Processing & Export (from typed version)
  // ==========================================================================

  /**
   * Preprocess page before OCR for better recognition
   */
  async preprocessPage(pageIndex: number, preprocessingType: string = 'auto'): Promise<boolean> {
    try {
      this.recordOperation();

      const result = await documentCall(
        this.document,
        'preprocessPage',
        'OcrManager.preprocessPage',
        pageIndex,
        preprocessingType
      );

      this.preprocessingType = preprocessingType;
      this.emit('page-preprocessed', {
        pageIndex,
        type: preprocessingType,
        timestamp: Date.now(),
      });

      return !!result;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Export OCR text to file
   */
  async exportOcrText(
    pageIndex: number,
    filePath: string,
    format: 'txt' | 'json' | 'xml' = 'txt'
  ): Promise<boolean> {
    try {
      this.recordOperation();

      const text = await this.recognizePage(pageIndex);

      await fs.mkdir(dirname(filePath), { recursive: true });

      let content: string;
      switch (format) {
        case 'json':
          content = JSON.stringify({ pageIndex, text, timestamp: Date.now() }, null, 2);
          break;
        case 'xml':
          content = `<?xml version="1.0"?>\n<page index="${pageIndex}">\n${text
            .split('\n')
            .map((line) => `  <line>${line}</line>`)
            .join('\n')}\n</page>`;
          break;
        default:
          content = text;
      }

      await fs.writeFile(filePath, content, 'utf8');

      this.emit('text-exported', {
        pageIndex,
        filePath,
        format,
        size: content.length,
        timestamp: Date.now(),
      });

      return true;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  // ==========================================================================
  // Statistics & Batch (from typed version)
  // ==========================================================================

  /**
   * Get comprehensive OCR statistics for a page
   */
  async getOcrStatistics(pageIndex: number): Promise<OcrResult> {
    try {
      this.recordOperation();

      const text = await this.recognizePage(pageIndex);
      const confidence = await this.getOcrConfidence(pageIndex);
      const regions = await this.detectTextRegions(pageIndex);

      return {
        pageIndex,
        text,
        confidence,
        regionCount: regions.length,
      };
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Batch recognize multiple pages
   */
  async batchRecognizePages(startPage: number, endPage: number): Promise<Map<number, string>> {
    try {
      this.recordOperation();

      const results = new Map<number, string>();

      for (let i = startPage; i <= endPage; i++) {
        const text = await this.recognizePage(i);
        results.set(i, text);
      }

      this.emit('batch-recognized', {
        startPage,
        endPage,
        pageCount: endPage - startPage + 1,
        totalCharacters: Array.from(results.values()).reduce((s, t) => s + t.length, 0),
        timestamp: Date.now(),
      });

      return results;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Extract OCR text with aggregated statistics from page range (FFI-wired)
   */
  async extractPageRange(
    startPage: number,
    endPage: number,
    skipNonScanned: boolean = true
  ): Promise<OcrBatchResult> {
    try {
      this.recordOperation();

      if (!this.ocrEngine) {
        throw new Error('OCR engine not initialized');
      }

      let totalSpans = 0;
      let confidenceSum = 0;
      let skippedPages = 0;

      for (let pageIdx = startPage; pageIdx <= endPage; pageIdx++) {
        try {
          if (skipNonScanned) {
            const needsOcr = await this.pageNeedsOcr(pageIdx);
            if (!needsOcr) {
              skippedPages++;
              continue;
            }
          }

          const text = await this.recognizePage(pageIdx);
          const confidence = await this.getOcrConfidence(pageIdx);
          const regions = await this.detectTextRegions(pageIdx);
          totalSpans += Math.max(regions.length, text ? 1 : 0);
          confidenceSum += confidence;
        } catch {}
      }

      const processedPages = endPage - startPage + 1 - skippedPages;
      const avgConfidence = processedPages > 0 ? confidenceSum / processedPages : 0;

      const result: OcrBatchResult = {
        startPage,
        endPage,
        totalPages: endPage - startPage + 1,
        totalSpans,
        averageConfidence: avgConfidence,
        skippedPages,
      };

      this.emit('page-range-extracted', {
        ...result,
        timestamp: Date.now(),
      });

      this.setCached(`ocr-batch:${startPage}-${endPage}`, result);

      return result;
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  // ==========================================================================
  // Engine Status & Configuration (from typed version)
  // ==========================================================================

  /**
   * Get OCR engine status and configuration
   */
  async getEngineStatus(): Promise<string> {
    try {
      this.recordOperation();

      if (!this.ocrEngine) {
        return 'not_initialized';
      }

      return await documentCall(
        this.document,
        'getEngineStatus',
        'OcrManager.getEngineStatus',
        this.ocrEngine
      );
    } catch (error) {
      this.recordError(error instanceof Error ? error : new Error(String(error)));
      throw error;
    }
  }

  /**
   * Get current OCR configuration
   */
  getConfiguration(): {
    language: OcrLanguage;
    preprocessingType: string;
    engineInitialized: boolean;
  } {
    return {
      language: this.currentLanguage,
      preprocessingType: this.preprocessingType,
      engineInitialized: !!this.ocrEngine,
    };
  }

  // ==========================================================================
  // Methods from root-level OCRManager
  // ==========================================================================

  /**
   * Extracts text from a page (convenience alias for recognizePage)
   * From root-level OCRManager
   */
  async extractText(pageIndex: number, config?: OcrConfig): Promise<string> {
    const cacheKey = `ocr:text:${pageIndex}:${this.currentLanguage}`;
    const cached = this.getCached<string>(cacheKey);
    if (cached !== undefined) {
      return cached;
    }

    const result: string = await documentCall(
      this.document,
      'extractText',
      'OcrManager.extractText',
      pageIndex
    );
    this.setCached(cacheKey, result);
    this.emit('textExtracted', pageIndex, result.length);
    return result;
  }

  /**
   * Analyzes a page and returns detailed results
   * From root-level OCRManager
   */
  async analyzePage(pageIndex: number, config?: OcrConfig): Promise<OcrPageAnalysis> {
    const cacheKey = `ocr:analysis:${pageIndex}:${this.currentLanguage}`;
    const cached = this.getCached<OcrPageAnalysis>(cacheKey);
    if (cached !== undefined) {
      return cached;
    }

    const text: string = await documentCall(
      this.document,
      'extractText',
      'OcrManager.analyzePage',
      pageIndex
    );
    const needsOcr = !text || text.trim().length < 10;

    // No recognition runs here, so there is no recognition confidence to report.
    const result: OcrPageAnalysis = {
      pageIndex,
      needsOcr,
      confidence: null,
      spanCount: text.split(' ').length || 0,
      text,
    };
    this.setCached(cacheKey, result);
    this.emit('pageAnalyzed', pageIndex, result);
    return result;
  }

  /**
   * Performs OCR analysis on all pages in the document
   * From root-level OCRManager
   */
  async analyzeDocument(config?: OcrConfig): Promise<OcrPageAnalysis[]> {
    const cacheKey = `ocr:document:${this.currentLanguage}`;
    const cached = this.getCached<OcrPageAnalysis[]>(cacheKey);
    if (cached !== undefined) {
      return cached;
    }

    const results: OcrPageAnalysis[] = [];
    const pageCount: number = await documentCall(
      this.document,
      'pageCount',
      'OcrManager.analyzeDocument'
    );

    for (let i = 0; i < pageCount; i++) {
      const analysis = await this.analyzePage(i, config);
      results.push(analysis);
      this.emit('pageProcessed', i + 1, pageCount);
    }

    this.setCached(cacheKey, results);
    this.emit('documentAnalyzed', results.length);
    return results;
  }

  /**
   * Extracts text spans with bounding boxes for a page
   * From root-level OCRManager
   */
  async extractSpans(pageIndex: number, config?: OcrConfig): Promise<OcrSpan[]> {
    const cacheKey = `ocr:spans:${pageIndex}:${this.currentLanguage}`;
    const cached = this.getCached<OcrSpan[]>(cacheKey);
    if (cached !== undefined) {
      return cached;
    }

    const spansJson: string[] = nativeFunction(
      this.native,
      'extract_spans',
      'OcrManager.extractSpans'
    )(pageIndex);
    const spans: OcrSpan[] = spansJson.map((json: string) => JSON.parse(json));

    this.setCached(cacheKey, spans);
    this.emit('spansExtracted', { page: pageIndex, count: spans.length });
    return spans;
  }

  /**
   * Checks if OCR is available/installed
   * From root-level OCRManager
   */
  async isAvailable(): Promise<boolean> {
    // The native module reports whether it was built with OCR.
    return Boolean(nativeFunction(this.native, 'prefetchAvailable', 'OcrManager.isAvailable')());
  }

  /**
   * Gets OCR engine version
   * From root-level OCRManager
   */
  async getVersion(): Promise<string> {
    const cacheKey = 'ocr:version';
    const cached = this.getCached<string>(cacheKey);
    if (cached !== undefined) {
      return cached;
    }

    const version: string = nativeFunction(
      this.native,
      'get_ocr_version',
      'OcrManager.getVersion'
    )();

    this.setCached(cacheKey, version);
    return version;
  }

  // ==========================================================================
  // Cache Operations (from root-level OCRManager)
  // ==========================================================================

  /**
   * Clears the result cache
   */
  clearCache(): void {
    this.invalidateCache();
    this.emit('cacheCleared');
  }

  /**
   * Gets cache statistics
   */
  getCacheStats(): Record<string, any> {
    return {
      cacheSize: this.cache.size,
      entries: Array.from(this.cache.keys()),
    };
  }

  // ==========================================================================
  // Cleanup
  // ==========================================================================

  /**
   * Cleanup on destroy
   */
  async destroy(): Promise<void> {
    try {
      await this.destroyOcrEngine();
      this.invalidateCache();
      this.removeAllListeners();
      this.initialized = false;
    } catch (error) {
      console.error('Error during OCR manager cleanup:', error);
    }
  }
}

/** @deprecated Use OcrManager instead */
export const OCRManager = OcrManager;

export default OcrManager;
