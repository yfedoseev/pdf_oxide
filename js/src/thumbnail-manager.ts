/**
 * ThumbnailManager for thumbnail generation and caching
 *
 * Generates and caches PDF thumbnails with multiple size and format options.
 * API is consistent with Python, Java, C#, Go, and Swift implementations.
 */

import { writeFile } from 'node:fs/promises';
import { EventEmitter } from 'events';
import { nativeFunction, unavailable } from './managers/unavailable.js';
import { getNative } from './native-loader.js';

/**
 * Thumbnail size presets
 */
export enum ThumbnailSize {
  Small = 'small', // 100x100
  Medium = 'medium', // 200x200
  Large = 'large', // 400x400
  ExtraLarge = 'xl', // 600x600
  Custom = 'custom',
}

/**
 * Image format options
 */
export enum ImageFormat {
  PNG = 'PNG',
  JPEG = 'JPEG',
  WEBP = 'WEBP',
}

/**
 * Configuration for thumbnail generation
 */
export interface ThumbnailConfig {
  size?: ThumbnailSize;
  customWidth?: number;
  customHeight?: number;
  format?: ImageFormat;
  quality?: number;
  preserveAspectRatio?: boolean;
  backgroundColor?: string;
}

/**
 * Thumbnail image information
 */
export interface ThumbnailInfo {
  pageIndex: number;
  width: number;
  height: number;
  mimeType: string;
  fileSize: number;
}

/**
 * Statistics about generated thumbnails
 */
export interface ThumbnailStatistics {
  totalGenerated: number;
  totalCached: number;
  averageGenerationTime: number;
  totalMemoryUsed: number;
}

/**
 * Thumbnail Manager for thumbnail operations
 *
 * Provides methods to:
 * - Generate thumbnails for individual pages
 * - Batch thumbnail generation
 * - Multiple size options
 * - Format conversion (PNG, JPEG, WebP)
 * - Efficient caching
 */
export class ThumbnailManager extends EventEmitter {
  private document: any;
  private resultCache = new Map<string, any>();
  private maxCacheSize = 100;
  private native: any;
  private stats: ThumbnailStatistics = {
    totalGenerated: 0,
    totalCached: 0,
    averageGenerationTime: 0,
    totalMemoryUsed: 0,
  };

  constructor(document: any) {
    super();
    this.document = document;
    this.native = getNative();
  }

  /**
   * Generates a thumbnail for a specific page
   * Matches: Python generateThumbnail(), Java generateThumbnail(), C# GenerateThumbnail()
   */
  async generateThumbnail(pageIndex: number, config?: ThumbnailConfig): Promise<Buffer> {
    const size = config?.size ?? ThumbnailSize.Medium;
    const cacheKey = `thumbnails:page:${pageIndex}:${size}`;

    if (this.resultCache.has(cacheKey)) {
      this.stats.totalCached += 1;
      return this.resultCache.get(cacheKey);
    }

    const imageData = Buffer.from(
      nativeFunction(
        this.native,
        'generate_thumbnail',
        'ThumbnailManager.generateThumbnail'
      )(pageIndex, size)
    );

    this.stats.totalGenerated += 1;
    this.setCached(cacheKey, imageData);
    this.emit('thumbnailGenerated', { page: pageIndex, size });
    return imageData;
  }

  /**
   * Generates thumbnails for a range of pages
   * Matches: Python generateBatchThumbnails(), Java generateBatchThumbnails(), C# GenerateBatchThumbnails()
   */
  async generateBatchThumbnails(
    startPage: number,
    endPage: number,
    config?: ThumbnailConfig
  ): Promise<Map<number, Buffer>> {
    const thumbnails = new Map<number, Buffer>();

    for (let pageIndex = startPage; pageIndex <= endPage; pageIndex++) {
      const thumb = await this.generateThumbnail(pageIndex, config);
      thumbnails.set(pageIndex, thumb);
    }

    return thumbnails;
  }

  /**
   * Generates thumbnails for all pages
   * Matches: Python generateAllThumbnails(), Java generateAllThumbnails(), C# GenerateAllThumbnails()
   */
  async generateAllThumbnails(config?: ThumbnailConfig): Promise<Map<number, Buffer>> {
    const size = config?.size ?? ThumbnailSize.Medium;
    const cacheKey = `thumbnails:all:${size}`;

    if (this.resultCache.has(cacheKey)) {
      this.stats.totalCached += 1;
      return this.resultCache.get(cacheKey);
    }

    const thumbnails = new Map<number, Buffer>();
    const thumbnailsJson = nativeFunction(
      this.native,
      'generate_all_thumbnails',
      'ThumbnailManager.generateAllThumbnails'
    )(size);
    const parsed = JSON.parse(thumbnailsJson);
    for (const [page, imageData] of Object.entries(parsed)) {
      thumbnails.set(parseInt(page), Buffer.from(imageData as any));
    }

    this.stats.totalGenerated += 1;
    this.setCached(cacheKey, thumbnails);
    this.emit('allThumbnailsGenerated', { size, count: thumbnails.size });
    return thumbnails;
  }

  /**
   * Saves a page thumbnail to disk
   * Matches: Python saveThumbnail(), Java saveThumbnail(), C# SaveThumbnail()
   */
  async saveThumbnail(
    pageIndex: number,
    filePath: string,
    config?: ThumbnailConfig
  ): Promise<void> {
    const imageData = await this.generateThumbnail(pageIndex, config);
    await writeFile(filePath, imageData);
    this.emit('thumbnailSaved', filePath);
  }

  /**
   * Gets thumbnail information
   * Matches: Python getThumbnailInfo(), Java getThumbnailInfo(), C# GetThumbnailInfo()
   */
  async getThumbnailInfo(pageIndex: number): Promise<ThumbnailInfo> {
    return unavailable(
      'ThumbnailManager.getThumbnailInfo',
      'no thumbnail metadata reader is wired'
    );
  }

  /**
   * Preload thumbnails for optimal viewing performance
   * Matches: Python preloadThumbnails(), Java preloadThumbnails(), C# PreloadThumbnails()
   */
  async preloadThumbnails(config?: ThumbnailConfig): Promise<void> {
    await this.generateAllThumbnails(config);
  }

  /**
   * Gets generation statistics
   * Matches: Python getStatistics(), Java getStatistics(), C# GetStatistics()
   */
  getStatistics(): ThumbnailStatistics {
    return { ...this.stats };
  }

  /**
   * Clears the result cache
   * Matches: Python clearCache(), Java clearCache(), C# ClearCache()
   */
  clearCache(): void {
    this.resultCache.clear();
    this.stats = {
      totalGenerated: 0,
      totalCached: 0,
      averageGenerationTime: 0,
      totalMemoryUsed: 0,
    };
    this.emit('cacheCleared');
  }

  /**
   * Gets cache statistics
   * Matches: Python getCacheStats(), Java getCacheStats(), C# GetCacheStats()
   */
  getCacheStats(): Record<string, any> {
    return {
      cacheSize: this.resultCache.size,
      maxCacheSize: this.maxCacheSize,
      entries: Array.from(this.resultCache.keys()),
    };
  }

  // Private helper methods
  private setCached(key: string, value: any): void {
    this.resultCache.set(key, value);

    // Simple LRU eviction
    if (this.resultCache.size > this.maxCacheSize) {
      const firstKey = this.resultCache.keys().next().value;
      if (firstKey !== undefined) {
        this.resultCache.delete(firstKey);
      }
    }
  }
}

export default ThumbnailManager;
