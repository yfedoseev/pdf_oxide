// `Pdf` is used only inside methods, at call time, so the import cycle with the
// package index is harmless in an ES module.

import { writeFileSync } from 'node:fs';
import { DocumentEditor } from '../document-editor.js';
import { UnsupportedFeatureException } from '../errors.js';
import { Pdf, PdfDocument } from '../index.js';

/**
 * Fluent builder for creating PDF documents from Markdown, HTML or text.
 *
 * A title, author, subject or keywords set on the builder are written into
 * the document's information dictionary after the factory runs. The factories
 * take no page size or margins, so a builder with either set refuses to build
 * with UnsupportedFeatureException instead of dropping them; use
 * DocumentBuilder for page geometry.
 *
 * @example
 * ```typescript
 * import { PdfBuilder } from 'pdf_oxide';
 *
 * const pdf = PdfBuilder.create()
 *   .title('My Document')
 *   .author('Jane Doe')
 *   .fromMarkdown('# Content\n\nMarkdown text here');
 *
 * pdf.save('output.pdf');
 * ```
 */

interface PdfBuilderConfig {
  title?: string;
  author?: string;
  subject?: string;
  keywords: string[];
  pageSize?: string;
  margins: {
    top: number;
    right: number;
    bottom: number;
    left: number;
  };
}

/** The margin, in points, a builder starts with. */
const DEFAULT_MARGIN = 36;

export class PdfBuilder {
  private _title?: string;
  private _author?: string;
  private _subject?: string;
  private _keywords: string[] = [];
  private _pageSize?: string;
  private _margins: { top: number; right: number; bottom: number; left: number } = {
    top: DEFAULT_MARGIN,
    bottom: DEFAULT_MARGIN,
    left: DEFAULT_MARGIN,
    right: DEFAULT_MARGIN,
  };

  /**
   * Creates a new PdfBuilder instance
   * @private
   */
  private constructor() {}

  /**
   * Creates a new PdfBuilder instance
   * @returns New builder instance
   *
   * @example
   * ```typescript
   * const builder = PdfBuilder.create();
   * ```
   */
  static create(): PdfBuilder {
    return new PdfBuilder();
  }

  /**
   * Sets the document title, written into the document information
   * dictionary after the factory builds the document
   * @param title - The document title
   * @returns This builder for chaining
   *
   * @example
   * ```typescript
   * builder.title('My Document Title');
   * ```
   */
  title(title: string): this {
    if (typeof title !== 'string' || title.length === 0) {
      throw new Error('Title must be a non-empty string');
    }
    this._title = title;
    return this;
  }

  /**
   * Sets the document author, written into the document information
   * dictionary after the factory builds the document
   * @param author - The author name
   * @returns This builder for chaining
   *
   * @example
   * ```typescript
   * builder.author('Jane Doe');
   * ```
   */
  author(author: string): this {
    if (typeof author !== 'string' || author.length === 0) {
      throw new Error('Author must be a non-empty string');
    }
    this._author = author;
    return this;
  }

  /**
   * Sets the document subject, written into the document information
   * dictionary after the factory builds the document
   * @param subject - The document subject
   * @returns This builder for chaining
   *
   * @example
   * ```typescript
   * builder.subject('Technical Documentation');
   * ```
   */
  subject(subject: string): this {
    if (typeof subject !== 'string' || subject.length === 0) {
      throw new Error('Subject must be a non-empty string');
    }
    this._subject = subject;
    return this;
  }

  /**
   * Sets the document keywords, written into the document information
   * dictionary after the factory builds the document
   * @param keywords - Array of keywords
   * @returns This builder for chaining
   *
   * @example
   * ```typescript
   * builder.keywords(['PDF', 'Document', 'Generation']);
   * ```
   */
  keywords(keywords: string[]): this {
    if (!Array.isArray(keywords)) {
      throw new Error('Keywords must be an array');
    }
    if (!keywords.every((k) => typeof k === 'string')) {
      throw new Error('All keywords must be strings');
    }
    this._keywords = keywords;
    return this;
  }

  /**
   * Adds a single keyword to the document
   * @param keyword - A keyword to add
   * @returns This builder for chaining
   *
   * @example
   * ```typescript
   * builder.addKeyword('Important').addKeyword('Urgent');
   * ```
   */
  addKeyword(keyword: string): this {
    if (typeof keyword !== 'string' || keyword.length === 0) {
      throw new Error('Keyword must be a non-empty string');
    }
    this._keywords.push(keyword);
    return this;
  }

  /**
   * Sets the default page size. The Markdown, HTML and text factories cannot
   * apply a page size, so a factory call on a builder with one set throws
   * UnsupportedFeatureException
   * @param pageSize - Page size name (e.g., 'Letter', 'A4', 'Legal')
   * @returns This builder for chaining
   *
   * @example
   * ```typescript
   * builder.pageSize('A4');
   * ```
   */
  pageSize(pageSize: string): this {
    const validSizes = ['Letter', 'Legal', 'A4', 'A3', 'A5', 'B4', 'B5'];
    if (!validSizes.includes(pageSize)) {
      throw new Error(`Invalid page size. Must be one of: ${validSizes.join(', ')}`);
    }
    this._pageSize = pageSize;
    return this;
  }

  /**
   * Sets page margins. The Markdown, HTML and text factories cannot apply
   * margins, so a factory call on a builder with non-default margins throws
   * UnsupportedFeatureException
   * @param top - Top margin in points
   * @param right - Right margin in points
   * @param bottom - Bottom margin in points
   * @param left - Left margin in points
   * @returns This builder for chaining
   *
   * @example
   * ```typescript
   * builder.margins(36, 36, 36, 36); // 0.5 inches on all sides
   * ```
   */
  margins(top: number, right: number, bottom: number, left: number): this {
    if (![top, right, bottom, left].every((m) => typeof m === 'number' && m >= 0)) {
      throw new Error('All margins must be non-negative numbers');
    }
    this._margins = { top, right, bottom, left };
    return this;
  }

  /**
   * Creates a PDF document from Markdown content
   * @param markdown - Markdown formatted content
   * @returns The created PDF document
   * @throws PdfError if PDF creation fails
   *
   * @example
   * ```typescript
   * const pdf = builder.fromMarkdown('# Title\n\nContent here');
   * ```
   */
  fromMarkdown(markdown: string): any {
    if (typeof markdown !== 'string') {
      throw new Error('Markdown must be a string');
    }

    this._refuseUnappliedSettings('fromMarkdown');
    return this._withMetadata(Pdf.fromMarkdown(markdown));
  }

  /**
   * Creates a PDF document from HTML content
   * @param html - HTML formatted content
   * @returns The created PDF document
   * @throws PdfError if PDF creation fails
   *
   * @example
   * ```typescript
   * const pdf = builder.fromHtml('<h1>Title</h1><p>Content</p>');
   * ```
   */
  fromHtml(html: string): any {
    if (typeof html !== 'string') {
      throw new Error('HTML must be a string');
    }

    this._refuseUnappliedSettings('fromHtml');
    return this._withMetadata(Pdf.fromHtml(html));
  }

  /**
   * Creates a PDF document from plain text content
   * @param text - Plain text content
   * @returns The created PDF document
   * @throws PdfError if PDF creation fails
   *
   * @example
   * ```typescript
   * const pdf = builder.fromText('Plain text content');
   * ```
   */
  fromText(text: string): any {
    if (typeof text !== 'string') {
      throw new Error('Text must be a string');
    }

    this._refuseUnappliedSettings('fromText');
    return this._withMetadata(Pdf.fromText(text));
  }

  fromHtmlCss(html: string, css: string, fontBytes: Buffer | Uint8Array): any {
    this._refuseUnappliedSettings('fromHtmlCss');
    return this._withMetadata(Pdf.fromHtmlCss(html, css, fontBytes));
  }

  fromHtmlCssWithFonts(
    html: string,
    css: string,
    families: string[],
    fonts: (Buffer | Uint8Array)[]
  ): any {
    this._refuseUnappliedSettings('fromHtmlCssWithFonts');
    return this._withMetadata(Pdf.fromHtmlCssWithFonts(html, css, families, fonts));
  }

  /**
   * Asynchronously creates a PDF document from Markdown content
   * @param markdown - Markdown formatted content
   * @returns Promise that resolves to the created PDF document
   * @throws PdfError if PDF creation fails
   *
   * @example
   * ```typescript
   * const pdf = await builder.fromMarkdownAsync('# Title\n\nContent');
   * ```
   */
  async fromMarkdownAsync(markdown: string): Promise<any> {
    // The native factory is synchronous; this runs it on the calling thread.
    return this.fromMarkdown(markdown);
  }

  /**
   * Asynchronously creates a PDF document from HTML content
   * @param html - HTML formatted content
   * @returns Promise that resolves to the created PDF document
   * @throws PdfError if PDF creation fails
   *
   * @example
   * ```typescript
   * const pdf = await builder.fromHtmlAsync('<h1>Title</h1>');
   * ```
   */
  async fromHtmlAsync(html: string): Promise<any> {
    // The native factory is synchronous; this runs it on the calling thread.
    return this.fromHtml(html);
  }

  /**
   * Asynchronously creates a PDF document from plain text content
   * @param text - Plain text content
   * @returns Promise that resolves to the created PDF document
   * @throws PdfError if PDF creation fails
   *
   * @example
   * ```typescript
   * const pdf = await builder.fromTextAsync('Plain text');
   * ```
   */
  async fromTextAsync(text: string): Promise<any> {
    // The native factory is synchronous; this runs it on the calling thread.
    return this.fromText(text);
  }

  /**
   * Gets the current configuration as a plain object
   * @returns Configuration object with title, author, subject, keywords
   *
   * @private
   */
  private _getConfiguration(): PdfBuilderConfig {
    return {
      title: this._title,
      author: this._author,
      subject: this._subject,
      keywords: this._keywords,
      pageSize: this._pageSize,
      margins: this._margins,
    };
  }

  /**
   * Throws when a page size or margins are set: the factories take only the
   * content, so either would otherwise be dropped while the build reports
   * success.
   * @private
   */
  private _refuseUnappliedSettings(factory: string): void {
    const set: string[] = [];
    if (this._pageSize !== undefined) set.push('pageSize');
    if (Object.values(this._margins).some((v) => v !== DEFAULT_MARGIN)) set.push('margins');
    if (set.length > 0) {
      throw new UnsupportedFeatureException(
        `PdfBuilder.${factory} cannot apply ${set.join(', ')}: the factory takes only the ` +
          'content. Use DocumentBuilder for page geometry.'
      );
    }
  }

  /**
   * Writes the builder's title, author, subject and keywords into `pdf`
   * through the document editor. With none set, `pdf` is returned as built;
   * otherwise a {@link BuiltPdf} over the edited bytes.
   * @private
   */
  private _withMetadata(pdf: any): any {
    if (
      this._title === undefined &&
      this._author === undefined &&
      this._subject === undefined &&
      this._keywords.length === 0
    ) {
      return pdf;
    }
    let bytes: Buffer;
    try {
      bytes = pdf.saveToBytes();
    } finally {
      pdf.close();
    }
    const editor = DocumentEditor.openFromBytes(bytes);
    try {
      if (this._title !== undefined) editor.setTitle(this._title);
      if (this._author !== undefined) editor.setAuthor(this._author);
      if (this._subject !== undefined) editor.setSubject(this._subject);
      if (this._keywords.length > 0) editor.setKeywords(this._keywords.join(', '));
      return new BuiltPdf(editor.saveToBytes());
    } finally {
      editor.close();
    }
  }
}

/**
 * A document a {@link PdfBuilder} built and then wrote metadata into. It has
 * the save methods of the factory result, over the edited bytes.
 */
export class BuiltPdf {
  private readonly _bytes: Buffer;

  constructor(bytes: Buffer) {
    this._bytes = bytes;
  }

  saveToBytes(): Buffer {
    return Buffer.from(this._bytes);
  }

  save(path: string): void {
    writeFileSync(path, this._bytes);
  }

  pageCount(): number {
    const doc = PdfDocument.openFromBuffer(this._bytes);
    try {
      return doc.pageCount();
    } finally {
      doc.close();
    }
  }

  /** Nothing native is held; present so the result closes like the factory's. */
  close(): void {}

  [Symbol.dispose](): void {}
}

/**
 * Create a new PdfBuilder with static factory
 * @deprecated Use PdfBuilder.create() instead
 * @returns New builder instance
 */
export function createPdfBuilder(): PdfBuilder {
  return PdfBuilder.create();
}
