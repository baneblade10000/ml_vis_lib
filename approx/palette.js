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

/** Строка font для canvas в шрифте плейграунда. */
export function font(size, weight = '') {
  return `${weight} ${size}px ${token('--nn-font')}`.trim();
}

// Цвета нейронов — из токенов страницы. Нейроны идут слева направо, и их цвета
// идут по маршруту через цвета палитры: у соседних нейронов разные оттенки при
// любом их числе.
const NEURON_STOPS = [
  '--scale-negative', '--nn-accent', '--scale-positive', '--nn-green', '--nn-crimson',
];

const mixRgb = (a, b, t) => ({
  r: Math.round(a.r + (b.r - a.r) * t),
  g: Math.round(a.g + (b.g - a.g) * t),
  b: Math.round(a.b + (b.b - a.b) * t),
});

/** Цвета count нейронов слева направо: массив { r, g, b }. */
export function neuronRgb(count) {
  const stops = NEURON_STOPS.map(tokenRgb);
  return Array.from({ length: count }, (_, i) => {
    const t = (i / count) * stops.length;
    const a = Math.floor(t);
    return mixRgb(stops[a % stops.length], stops[(a + 1) % stops.length], t - a);
  });
}
