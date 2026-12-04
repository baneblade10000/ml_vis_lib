// ============================================================
// palette.js — дизайн-токены для <canvas>
// ============================================================
// Страница — отдельный документ, поэтому токены --nn-* приходят из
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
