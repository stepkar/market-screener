export type Num = number | null | undefined;

const isNum = (v: Num): v is number => typeof v === "number" && Number.isFinite(v);

/** Fixed-decimals number or "n/a" for null/undefined/NaN. */
export function fixed(v: Num, digits = 1): string {
  return isNum(v) ? v.toFixed(digits) : "n/a";
}

/** Localized integer-ish number or "n/a". */
export function loc(v: Num, maxFractionDigits = 1): string {
  return isNum(v) ? v.toLocaleString("ru-RU", { maximumFractionDigits: maxFractionDigits }) : "n/a";
}

/** Signed bps value or "n/a". */
export function bps(v: Num): string {
  return isNum(v) ? `${v >= 0 ? "+" : ""}${loc(v)}` : "n/a";
}
