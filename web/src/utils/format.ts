export type Num = number | null | undefined;

const isNum = (v: Num): v is number => typeof v === "number" && Number.isFinite(v);

/** Число с фиксированным количеством знаков после запятой или "n/a" для null/undefined/NaN. */
export function fixed(v: Num, digits = 1): string {
  return isNum(v) ? v.toFixed(digits) : "n/a";
}

/** Локализованное число или "n/a". */
export function loc(v: Num, maxFractionDigits = 1): string {
  return isNum(v) ? v.toLocaleString("ru-RU", { maximumFractionDigits: maxFractionDigits }) : "n/a";
}

/** Значение в bps со знаком или "n/a". */
export function bps(v: Num): string {
  return isNum(v) ? `${v >= 0 ? "+" : ""}${loc(v)}` : "n/a";
}
