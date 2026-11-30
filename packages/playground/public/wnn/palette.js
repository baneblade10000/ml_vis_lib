// ============================================================
// palette.js — дизайн-токены для <canvas>
// ============================================================
// Страница — отдельный документ, поэтому токены --nn-* объявлены на :root
// в style.css (зеркало public/tokens.css). DOM берёт их напрямую,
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

// Палитра классов: до 10 различимых цветов точек на белом.
export const CLASS_COLORS = [
  "#3457a3", // синий
  "#dc263a", // красный
  "#16a34a", // зелёный
  "#b45309", // охра
  "#6d28d9", // фиолетовый
  "#0891b2", // бирюзовый
  "#db2777", // розовый
  "#65a30d", // оливковый
  "#7c3aed", // ирисовый
  "#ea580c", // оранжевый
];

export function classColor(index, alpha = 1) {
  const hex = CLASS_COLORS[index % CLASS_COLORS.length];
  if (alpha === 1) return hex;
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}
