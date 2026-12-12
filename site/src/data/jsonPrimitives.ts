/**
 * Reusable strict JSON primitive assertions for status-page schema validators.
 *
 * User docs:
 *   Internal helper imported by section payload validators (such as
 *   `modelsValidator.ts`) to fail loudly with `SchemaValidationError`.
 *
 * Maintainer docs:
 *   Depends strictly on `./types`. Rejects `NaN`, `Infinity`, wrong types,
 *   empty strings, invalid ISO timestamps, and out-of-range numbers.
 */
import { SchemaValidationError } from "./types";

export function asObj(v: unknown, label: string): Record<string, unknown> {
  if (typeof v !== "object" || v === null || Array.isArray(v)) {
    throw new SchemaValidationError(`${label} must be a JSON object`);
  }
  return v as Record<string, unknown>;
}

export function asArr(v: unknown, label: string): unknown[] {
  if (!Array.isArray(v)) throw new SchemaValidationError(`${label} must be an array`);
  return v;
}

export function reqStr(o: Record<string, unknown>, k: string, allowEmpty = false): string {
  const v = o[k];
  if (typeof v !== "string" || (!allowEmpty && v.trim() === "")) {
    throw new SchemaValidationError(`${k} must be a ${allowEmpty ? "string" : "non-empty string"}`);
  }
  return v;
}

export function optStr(o: Record<string, unknown>, k: string): string | null {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "string" || v.trim() === "") {
    throw new SchemaValidationError(`${k} must be a non-empty string or null`);
  }
  return v;
}

export function reqIso(o: Record<string, unknown>, k: string): string {
  const raw = reqStr(o, k);
  if (Number.isNaN(Date.parse(raw))) {
    throw new SchemaValidationError(`${k} must be a valid ISO timestamp`);
  }
  return raw;
}

export function reqInt(o: Record<string, unknown>, k: string, min = 0, max = Infinity): number {
  const v = o[k];
  if (typeof v !== "number" || !Number.isInteger(v) || v < min || v > max) {
    throw new SchemaValidationError(`${k} must be an integer in [${min}, ${max}]`);
  }
  return v;
}

export function reqFin(o: Record<string, unknown>, k: string, min = -Infinity, max = Infinity): number {
  const v = o[k];
  if (typeof v !== "number" || !Number.isFinite(v) || v < min || v > max) {
    throw new SchemaValidationError(`${k} must be a finite number in [${min}, ${max}]`);
  }
  return v;
}

export function optFin(o: Record<string, unknown>, k: string, min = -Infinity, max = Infinity): number | null {
  const v = o[k];
  if (v === null || v === undefined) return null;
  if (typeof v !== "number" || !Number.isFinite(v) || v < min || v > max) {
    throw new SchemaValidationError(`${k} must be a finite number in [${min}, ${max}] or null`);
  }
  return v;
}

export function reqBool(o: Record<string, unknown>, k: string): boolean {
  const v = o[k];
  if (typeof v !== "boolean") throw new SchemaValidationError(`${k} must be a boolean`);
  return v;
}

export function reqEnum<T extends string>(o: Record<string, unknown>, k: string, allowed: readonly T[]): T {
  const v = reqStr(o, k);
  if (!(allowed as readonly string[]).includes(v)) {
    throw new SchemaValidationError(`${k} must be one of ${allowed.join(", ")}`);
  }
  return v as T;
}

export function reqUnitOpen(o: Record<string, unknown>, k: string): number {
  const v = reqFin(o, k);
  if (v <= 0 || v >= 1) throw new SchemaValidationError(`${k} must be strictly in (0, 1)`);
  return v;
}

export function asNonEmptyStrArr(v: unknown, label: string): readonly string[] {
  return asArr(v, label).map((item) => {
    if (typeof item !== "string" || item.trim() === "") {
      throw new SchemaValidationError(`${label} entry must be a non-empty string`);
    }
    return item;
  });
}

export function asPosIntArr(v: unknown, label: string): readonly number[] {
  return asArr(v, label).map((item) => {
    if (typeof item !== "number" || !Number.isInteger(item) || item < 1) {
      throw new SchemaValidationError(`${label} entry must be a positive integer`);
    }
    return item;
  });
}

export function asUnitOpenArr(v: unknown, label: string): readonly number[] {
  return asArr(v, label).map((item) => {
    if (typeof item !== "number" || !Number.isFinite(item) || item <= 0 || item >= 1) {
      throw new SchemaValidationError(`${label} entry must be strictly in (0, 1)`);
    }
    return item;
  });
}
