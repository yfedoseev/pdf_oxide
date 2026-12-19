/**
 * Fail-loudly helpers for the managers.
 *
 * A manager method that cannot reach an implementation throws
 * UnsupportedFeatureException naming the operation and what is missing. It
 * never answers with a zero, an empty list, `false` or a made-up confidence:
 * such a value is indistinguishable from a real result.
 */

import { UnsupportedFeatureException } from '../errors';

/** Throws an UnsupportedFeatureException for `op`, giving `reason`. */
export function unavailable(op: string, reason: string): never {
  throw new UnsupportedFeatureException(`${op} is not available: ${reason}`);
}

/** The native function `name` bound to `native`, or an UnsupportedFeatureException. */
export function nativeFunction(native: any, name: string, op: string): (...args: any[]) => any {
  const fn = native?.[name];
  if (typeof fn !== 'function') unavailable(op, `the native module has no ${name}`);
  return fn.bind(native);
}

/** Calls `document[method](...args)`; throws when the document has no such method. */
export async function documentCall(
  document: any,
  method: string,
  op: string,
  ...args: any[]
): Promise<any> {
  const fn = document?.[method];
  if (typeof fn !== 'function') unavailable(op, `the document has no ${method}`);
  return await fn.apply(document, args);
}

/** The document method `method` bound to `document`; throws when there is none. */
export function documentFunction(
  document: any,
  method: string,
  op: string
): (...args: any[]) => any {
  const fn = document?.[method];
  if (typeof fn !== 'function') unavailable(op, `the document has no ${method}`);
  return fn.bind(document);
}
