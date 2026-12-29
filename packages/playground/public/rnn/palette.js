// ============================================================
// palette.js — чтение общих токенов для канвасов страницы РНС
// ============================================================
// Своих цветов у страницы нет: все значения приходят из tokens.css.
// Здесь только разложение токена в RGB и смешивание для отрисовки.

let style = null;
const cache = new Map();

function rootStyle() {
  if (!style) style = getComputedStyle(document.documentElement);
  return style;
}

export function token(name) {
  let val = cache.get(name);
  if (val === undefined) {
    val = rootStyle().getPropertyValue(name).trim();
    if (val) cache.set(name, val);
  }
  return val;
}

export function tokenRgb(name) {
  const hex = token(name).slice(1);
  return [
    parseInt(hex.slice(0, 2), 16),
    parseInt(hex.slice(2, 4), 16),
    parseInt(hex.slice(4, 6), 16),
  ];
}

export function rgba(c, alpha) {
  return `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${alpha})`;
}

export function rgbCss(c) {
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
}

export function mix(a, b, t) {
  const k = Math.max(0, Math.min(1, t));
  return [
    Math.round(a[0] + (b[0] - a[0]) * k),
    Math.round(a[1] + (b[1] - a[1]) * k),
    Math.round(a[2] + (b[2] - a[2]) * k),
  ];
}

/** Знаковый цвет по шкале ядра: отрицание → ноль → положиние. */
export function signedColor(v, alpha = 1) {
  const neg = tokenRgb("--scale-negative");
  const zero = tokenRgb("--scale-zero");
  const pos = tokenRgb("--scale-positive");
  const t = Math.tanh(Math.max(-4, Math.min(4, v)));
  const c = t < 0 ? mix(zero, neg, Math.pow(-t, 0.85)) : mix(zero, pos, Math.pow(t, 0.85));
  return rgba(c, alpha);
}

export function tokens() {
  return {
    accent: tokenRgb("--nn-accent"),
    accentHover: tokenRgb("--nn-accent-hover"),
    crimson: tokenRgb("--nn-crimson"),
    green: tokenRgb("--nn-green"),
    yellow: tokenRgb("--nn-yellow"),
    yellowInk: tokenRgb("--nn-yellow-ink"),
    surface: tokenRgb("--nn-surface"),
    surfaceMuted: tokenRgb("--nn-surface-muted"),
    border: tokenRgb("--nn-border"),
    borderStrong: tokenRgb("--nn-border-strong"),
    text: tokenRgb("--nn-text"),
    textSecondary: tokenRgb("--nn-text-secondary"),
    textMuted: tokenRgb("--nn-text-muted"),
    neg: tokenRgb("--scale-negative"),
    zero: tokenRgb("--scale-zero"),
    pos: tokenRgb("--scale-positive"),
    class1: tokenRgb("--nn-class-1"),
    class2: tokenRgb("--nn-class-2"),
    class3: tokenRgb("--nn-class-3"),
    class4: tokenRgb("--nn-class-4"),
  };
}
