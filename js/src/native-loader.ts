// Shared loader for the pdf-oxide native N-API module.
//
// The top-level classes, the managers, the workers and standalone classes like
// Timestamp and TsaClient all reach the addon through `getNative()` here, so a
// native failure throws the same typed exception whichever of them made the
// call.
//
// The loader resolves the prebuilt .node via the same prebuilds/<triple>
// layout index.ts uses, with fallbacks for development builds.

import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { arch, platform } from 'node:process';
import { fileURLToPath } from 'node:url';
import { mapFfiErrorCode, PdfException } from './errors.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const require = createRequire(import.meta.url);

type NativeModule = Record<string, any>;
let cached: NativeModule | null = null;

function prebuildPath(): string {
  const paths: Record<string, Record<string, string>> = {
    darwin: {
      x64: '../prebuilds/darwin-x64/pdf_oxide.node',
      arm64: '../prebuilds/darwin-arm64/pdf_oxide.node',
    },
    linux: {
      x64: '../prebuilds/linux-x64/pdf_oxide.node',
      arm64: '../prebuilds/linux-arm64/pdf_oxide.node',
    },
    win32: {
      x64: '../prebuilds/win32-x64/pdf_oxide.node',
    },
  };
  const plat = paths[platform];
  const rel = plat?.[arch];
  if (!rel) {
    throw new Error(`Unsupported platform: ${platform}/${arch}`);
  }
  return join(__dirname, rel);
}

const FFI_ERROR_CODE = /\(error code (\d+)\)/;

/**
 * Turns a native failure that carries a C ABI error code into the typed
 * exception for that code, so `instanceof ParseException` and friends hold,
 * with the code as `ffiCode` and the addon function that failed as `op`.
 * Failures without a code pass through unchanged.
 */
function toTypedError(error: unknown, op: string): unknown {
  if (error instanceof PdfException) {
    error.op ??= op;
    return error;
  }
  const match = error instanceof Error ? FFI_ERROR_CODE.exec(error.message) : null;
  if (!match) return error;
  const typed = mapFfiErrorCode(Number(match[1]), (error as Error).message);
  typed.ffiCode = Number(match[1]);
  typed.op = op;
  return typed;
}

/** The native module with every function throwing typed exceptions. */
function withTypedErrors(nativeModule: NativeModule): NativeModule {
  const wrapped: NativeModule = {};
  for (const key of Object.keys(nativeModule)) {
    const member = nativeModule[key];
    if (typeof member !== 'function') {
      wrapped[key] = member;
      continue;
    }
    wrapped[key] = function (this: unknown, ...args: unknown[]) {
      try {
        const result = member.apply(this, args);
        return result instanceof Promise
          ? result.catch((e) => Promise.reject(toTypedError(e, key)))
          : result;
      } catch (e) {
        throw toTypedError(e, key);
      }
    };
  }
  return wrapped;
}

function loadAddon(): NativeModule {
  try {
    return require(prebuildPath()) as NativeModule;
  } catch (e) {
    if (process.env.NODE_ENV === 'development' || process.env.NAPI_DEV) {
      try {
        return require('../build/Release/pdf_oxide.node') as NativeModule;
      } catch {
        throw e;
      }
    }
    throw e;
  }
}

/**
 * Returns the loaded native module, loading it on first call; its functions
 * throw typed exceptions. Throws if the prebuilt .node is missing and the
 * development fallback also fails.
 */
export function getNative(): NativeModule {
  cached ??= withTypedErrors(loadAddon());
  return cached;
}
