// ============================================================
// palette.js — дизайн-токены и числовая шкала для <canvas>
// ============================================================
// Страница — отдельный документ, поэтому токены --nn-*/--scale-* приходят из
// public/tokens.css, подключённого самой страницей. DOM берёт их напрямую,
// canvas ходит сюда, чтобы всё жило на одной палитре.

let rootStyle = null;

function root() {
  if (!rootStyle) rootStyle = getComputedStyle(document.documentElement);
  return rootStyle;
}

const cache = new Map();

/** Значение custom-свойства: token('--nn-accent') → '#3457a3'. */
export function token(name) {
  let value = cache.get(name);
  if (value === undefined) {
    value = root().getPropertyValue(name).trim();
    // Пустое — токен ещё не применён; перечитать в следующий раз.
    if (value) cache.set(name, value);
  }
  return value;
}

/** Токен вида '#rrggbb' как { r, g, b }. */
export function tokenRgb(name) {
  const hex = token(name).slice(1);
  return {
    r: parseInt(hex.slice(0, 2), 16),
    g: parseInt(hex.slice(2, 4), 16),
    b: parseInt(hex.slice(4, 6), 16),
  };
}

export function rgba({ r, g, b }, alpha) {
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// ---------- числовая шкала «значение → цвет» ----------
// Зеркало valueToRgb/weightColor из
// packages/core/src/playground/network/colors.ts: значение [-1, 1] идёт через
// белый к индиго (--scale-negative) или циану (--scale-positive); концы шкалы —
// цвета классов 0 и 1, так что точки совпадают со своим полем решений.
// Ядро хранит те же значения в colors.ts, тест держит их равными.

const GAMMA = 1.6;

function clamp(v, min, max) {
  return Math.min(max, Math.max(min, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function shaped(value, gamma) {
  const v = clamp(value, -1, 1);
  return v === 0 ? 0 : Math.sign(v) * Math.pow(Math.abs(v), gamma);
}

/** Значение [-1, 1] → { r, g, b } (как valueToRgb в ядре). */
export function valueToRgb(value, gamma = GAMMA) {
  const s = shaped(value, gamma);
  const zero = tokenRgb('--scale-zero');
  const endpoint = tokenRgb(s < 0 ? '--scale-negative' : '--scale-positive');
  const t = Math.abs(s);
  return {
    r: Math.round(lerp(zero.r, endpoint.r, t)),
    g: Math.round(lerp(zero.g, endpoint.g, t)),
    b: Math.round(lerp(zero.b, endpoint.b, t)),
  };
}

export function rgbCss({ r, g, b }) {
  return `rgb(${r}, ${g}, ${b})`;
}

/** Вес в [-1, 1] → CSS-цвет (как weightColor в ядре). */
export function weightColor(value, gamma) {
  return rgbCss(valueToRgb(value, gamma));
}

/** Плавная нормировка величины веса в [0, 1] (как weightMagnitude в ядре). */
export function weightMagnitude(weight) {
  return Math.tanh(Math.abs(weight));
}

/** Знаковая нормировка веса в (-1, 1) (как weightValueNormalized в ядре). */
export function weightValueNormalized(weight) {
  return Math.sign(weight) * weightMagnitude(weight);
}
