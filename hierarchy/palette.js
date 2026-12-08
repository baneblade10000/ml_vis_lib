// ============================================================
// palette.js — дизайн-токены для <canvas> страницы иерархической
// классификации
// ============================================================
// Страница — отдельный документ, поэтому токены --nn-* приходят из
// public/tokens.css, подключённого самой страницей. DOM берёт их напрямую,
// canvas ходит сюда, чтобы всё жило на одной палитре. Своих цветов у страницы
// нет: ни один hex/rgba здесь не задан.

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

/** Токен вида '#rrggbb' как [r, g, b]. */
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

/** Линейная смесь двух цветов: mix(a, b, 0) = a, mix(a, b, 1) = b. */
export function mix(c1, c2, t) {
  return [
    Math.round(c1[0] + (c2[0] - c1[0]) * t),
    Math.round(c1[1] + (c2[1] - c1[1]) * t),
    Math.round(c1[2] + (c2[2] - c1[2]) * t),
  ];
}

/** Строка font для canvas в шрифте плейграунда. */
export function font(size, weight = '') {
  return `${weight} ${size}px ${token('--nn-font')}`.trim();
}
