/**
 * The documents a worker holds open: parsed once per file (or per distinct
 * bytes), closed when evicted or after a failure, and parsed again when the
 * file changed on disk.
 */

import { createHash } from 'node:crypto';
import { statSync } from 'node:fs';

type OpenDocument = { close?: () => void };

export class DocumentCache<T extends OpenDocument = any> {
  /** Most recently used last. */
  private readonly entries = new Map<string, { identity: string; doc: T }>();

  constructor(
    private readonly open: (path: string) => T,
    private readonly maxOpen = 4,
    private readonly openBytes: (bytes: Uint8Array) => T = () => {
      throw new Error('This cache opens documents from paths only');
    }
  ) {}

  get size(): number {
    return this.entries.size;
  }

  /** The open document for `path`, parsing it when it is new or has changed. */
  get(path: string): T {
    return this.lookup(path, DocumentCache.identityOf(path), () => this.open(path));
  }

  /**
   * The open document for these bytes, parsing them the first time they are
   * seen; `knownKey`, when given, is their {@link keyOfBytes}. Returns the key
   * to {@link drop} it by.
   */
  getBytes(bytes: Uint8Array, knownKey?: string): { key: string; doc: T } {
    const key = knownKey ?? DocumentCache.keyOfBytes(bytes);
    return { key, doc: this.lookup(key, key, () => this.openBytes(DocumentCache.ownCopy(bytes))) };
  }

  /** Bytes in shared memory copied into a buffer of their own before parsing. */
  private static ownCopy(bytes: Uint8Array): Uint8Array {
    return bytes.buffer instanceof SharedArrayBuffer ? new Uint8Array(bytes) : bytes;
  }

  /** The key {@link getBytes} files these bytes under. */
  static keyOfBytes(bytes: Uint8Array): string {
    return `bytes:${createHash('sha256').update(bytes).digest('hex')}`;
  }

  private lookup(key: string, identity: string, open: () => T): T {
    const cached = this.entries.get(key);
    if (cached?.identity === identity) {
      this.entries.delete(key);
      this.entries.set(key, cached);
      return cached.doc;
    }
    this.drop(key);
    const doc = open();
    this.entries.set(key, { identity, doc });
    while (this.entries.size > this.maxOpen) {
      const [oldest] = this.entries.keys();
      this.drop(oldest as string);
    }
    return doc;
  }

  /** Close and forget a document, so a bad handle is not reused. */
  drop(key: string): void {
    const entry = this.entries.get(key);
    if (entry) {
      try {
        entry.doc.close?.();
      } catch {
        /* already closed */
      }
    }
    this.entries.delete(key);
  }

  /** The file's device, inode, size and modification time. */
  private static identityOf(path: string): string {
    const { dev, ino, size, mtimeMs } = statSync(path);
    return `${dev}:${ino}:${size}:${mtimeMs}`;
  }
}
