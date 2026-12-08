// cells.js — решающие области иерархического softmax на плоскости. Чистая
// геометрия: ни DOM, ни токенов, поэтому модуль прогоняется в node.
//
// Область ребёнка внутри области родителя — выпуклый многоугольник: softmax
// родителя выбирает его там, где его линейный счёт не ниже счёта остальных
// детей, то есть пересечение полуплоскостей по одной на каждого сиблинга.
// Ячейка узла — область ребёнка, пересечённая с ячейками всех предков; ячейки
// детей разрезают ячейку родителя без пропусков и наложений.

/**
 * Отсекает от выпуклого многоугольника poly ([[x, y], ...]) часть, где
 * a·x + b·y + c < 0. Возвращает новый массив вершин.
 */
function clipHalfPlane(poly, a, b, c) {
  const out = [];
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    const fp = a * p[0] + b * p[1] + c;
    const fq = a * q[0] + b * q[1] + c;
    if (fp >= 0) out.push(p);
    if ((fp >= 0) !== (fq >= 0)) {
      const t = fp / (fp - fq);
      out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
    }
  }
  return out;
}

/**
 * Ячейки всех узлов дерева: для узла v — вершины [[x, y], ...] или пустой
 * массив, если область узла не заходит в квадрат [-box, box]². Квадратом
 * обрезаются бесконечные области; ячейка корня — весь квадрат.
 * cls и head — классификатор модели (buildClassifier и его веса).
 */
export function buildCells(cls, head, hier, box) {
  const { w } = head;
  const cells = hier.nodes.map(() => []);
  cells[0] = [[-box, -box], [box, -box], [box, box], [-box, box]];
  for (const { node, children, off } of cls.heads) {
    children.forEach((child, k) => {
      let poly = cells[node];
      const ax = w[off + 3 * k];
      const ay = w[off + 3 * k + 1];
      for (let j = 0; j < children.length && poly.length > 0; j++) {
        if (j === k) continue;
        poly = clipHalfPlane(poly, ax - w[off + 3 * j], ay - w[off + 3 * j + 1], w[off + 3 * k + 2] - w[off + 3 * j + 2]);
      }
      cells[child] = poly;
    });
  }
  return cells;
}

/** Площадь многоугольника (формула шнурования). */
export function polygonArea(poly) {
  let s = 0;
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    s += p[0] * q[1] - q[0] * p[1];
  }
  return Math.abs(s) / 2;
}

/** Центр тяжести многоугольника; для вырожденного — среднее вершин. */
export function polygonCentroid(poly) {
  let s = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    const cross = p[0] * q[1] - q[0] * p[1];
    s += cross;
    cx += (p[0] + q[0]) * cross;
    cy += (p[1] + q[1]) * cross;
  }
  if (Math.abs(s) < 1e-12) {
    const n = poly.length || 1;
    return poly.reduce((acc, [x, y]) => [acc[0] + x / n, acc[1] + y / n], [0, 0]);
  }
  return [cx / (3 * s), cy / (3 * s)];
}

/** Лежит ли точка внутри выпуклого многоугольника (граница считается своей). */
export function insidePolygon(poly, x, y) {
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    if ((q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]) < -1e-9) return false;
  }
  return poly.length > 2;
}
