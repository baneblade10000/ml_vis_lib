// data.js — таксономии и выборка страницы иерархической классификации: дерево
// классов и гауссовы кластеры его листьев в ℝ³. Чистые данные и вычисления:
// ни DOM, ни токенов, поэтому модуль прогоняется в node (проверка потерь).

/** Датчик случайных чисел (mulberry32) со стандартными нормальными величинами. */
export function createRng(seed) {
  let s = seed >>> 0;
  const uniform = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  return {
    uniform,
    /** N(0, 1): преобразование Бокса — Мюллера, вторая величина пары идёт в запас. */
    normal() {
      if (spare !== null) {
        const value = spare;
        spare = null;
        return value;
      }
      const r = Math.sqrt(-2 * Math.log(1 - uniform()));
      const phi = 2 * Math.PI * uniform();
      spare = r * Math.sin(phi);
      return r * Math.cos(phi);
    },
    /** Целое 0 … n − 1. */
    int(n) {
      return Math.floor(uniform() * n);
    },
  };
}

/*
 * Таксономия: [название, дети]; узел без детей — лист. Корень у всех общий.
 */
export const TAXONOMIES = [
  {
    id: 'animals',
    name: 'Животные и транспорт',
    info: 'Полное дерево глубины 3: два класса, в каждом три подкласса, в тех по три листа — 18 листьев.',
    root: 'Классы',
    tree: [
      ['Животные', [
        ['Птицы', ['Воробей', 'Орёл', 'Попугай']],
        ['Млекопитающие', ['Кошка', 'Собака', 'Лошадь']],
        ['Рептилии', ['Ящерица', 'Змея', 'Черепаха']],
      ]],
      ['Транспорт', [
        ['Наземный', ['Автомобиль', 'Автобус', 'Грузовик']],
        ['Воздушный', ['Самолёт', 'Вертолёт', 'Дрон']],
        ['Водный', ['Лодка', 'Корабль', 'Катамаран']],
      ]],
    ],
  },
  {
    id: 'food',
    name: 'Еда и напитки',
    info: 'Несбалансированное дерево: листья на разной глубине. У «Фруктов», «Овощей» и «Напитков» есть подклассы, а рядом с ними — листья прямо под верхним узлом.',
    root: 'Продукты',
    tree: [
      ['Фрукты', [
        ['Цитрусовые', ['Апельсин', 'Лимон', 'Грейпфрут']],
        ['Ягоды', ['Клубника', 'Малина']],
        'Банан',
      ]],
      ['Овощи', [
        ['Корнеплоды', ['Морковь', 'Свёкла']],
        ['Листовые', ['Салат', 'Шпинат']],
        'Тыква',
      ]],
      ['Напитки', [
        ['Горячие', ['Чай', 'Кофе', 'Какао']],
        ['Соки', ['Яблочный', 'Апельсиновый']],
        'Вода',
      ]],
    ],
  },
  {
    id: 'life',
    name: 'Живые организмы',
    info: 'Глубокое двоичное дерево: четыре уровня, на каждом узле по два ребёнка — 16 листьев.',
    root: 'Организмы',
    tree: [
      ['Животные', [
        ['Позвоночные', [
          ['Птицы', ['Воробей', 'Орёл']],
          ['Звери', ['Кошка', 'Собака']],
        ]],
        ['Беспозвоночные', [
          ['Насекомые', ['Муравей', 'Бабочка']],
          ['Ракообразные', ['Краб', 'Рак']],
        ]],
      ]],
      ['Растения', [
        ['Деревья', [
          ['Хвойные', ['Сосна', 'Ель']],
          ['Лиственные', ['Дуб', 'Берёза']],
        ]],
        ['Травы', [
          ['Злаки', ['Пшеница', 'Рожь']],
          ['Цветковые', ['Ромашка', 'Тюльпан']],
        ]],
      ]],
    ],
  },
];

/**
 * Разбирает таксономию в массив узлов (узел 0 — корень). У каждого узла:
 * name, parent, depth (у корня 0), children, leaves (листья подкласса) и
 * path — путь от верхнего узла до самого узла включительно.
 */
export function parseTree(spec) {
  const nodes = [];
  const build = ([name, childSpecs], parent) => {
    const id = nodes.length;
    const node = { id, name, parent, depth: parent < 0 ? 0 : nodes[parent].depth + 1, children: [], leaves: [], path: [] };
    nodes.push(node);
    if (parent >= 0) {
      // Идентификаторы растут сверху вниз, поэтому путь родителя уже готов.
      node.path = [...nodes[parent].path, id];
      nodes[parent].children.push(id);
    }
    for (const child of childSpecs ?? []) build(typeof child === 'string' ? [child] : child, id);
  };
  build([spec.root, spec.tree], -1);

  const leaves = [];
  const leafRank = new Int32Array(nodes.length).fill(-1);
  for (const node of nodes) {
    if (node.children.length === 0) leafRank[node.id] = leaves.push(node.id) - 1;
  }
  for (const leaf of leaves) {
    for (let v = leaf; v > 0; v = nodes[v].parent) nodes[v].leaves.push(leaf);
  }

  const depth = Math.max(...nodes.map(node => node.depth));
  const byLevel = Array.from({ length: depth }, () => []);
  const internal = [];
  for (const node of nodes) {
    if (node.depth > 0) byLevel[node.depth - 1].push(node.id);
    if (node.children.length > 0) internal.push(node.id);
  }
  return { name: spec.root, nodes, depth, leaves, byLevel, internal, leafRank };
}

export const BOX = 3;       // центр класса — равномерно в кубе [−3, 3]³
const MIN_GAP = 2;          // минимальное расстояние между центрами классов

/** Центры классов безотносительно иерархии: иерархия есть только в метках. */
function placeCenters(rng, count) {
  const centers = new Float64Array(count * 3);
  let gap = MIN_GAP;
  for (let l = 0; l < count; l++) {
    for (let attempt = 0; ; attempt++) {
      const x = BOX * (2 * rng.uniform() - 1);
      const y = BOX * (2 * rng.uniform() - 1);
      const z = BOX * (2 * rng.uniform() - 1);
      let ok = true;
      for (let k = 0; k < l && ok; k++) {
        ok = Math.hypot(x - centers[3 * k], y - centers[3 * k + 1], z - centers[3 * k + 2]) >= gap;
      }
      if (ok) {
        centers[3 * l] = x;
        centers[3 * l + 1] = y;
        centers[3 * l + 2] = z;
        break;
      }
      // Стеснённой конфигурации — чуть меньший промежуток, иначе размещение не сходится.
      if (attempt % 4000 === 3999) gap *= 0.95;
    }
  }
  return centers;
}

/**
 * Выборка: perLeaf точек N(c, σ²I) на лист. leafOf[i] — лист точки i,
 * member[i·V + v] = 1, если узел v — предок её листа или сам корень,
 * leafSamples — индексы точек каждого листа.
 */
export function generateDataset(hier, { seed = 1, perLeaf = 40, spread = 0.4 }) {
  const rng = createRng(seed);
  const L = hier.leaves.length;
  const n = L * perLeaf;
  const V = hier.nodes.length;
  const X = new Float64Array(n * 3);
  const leafOf = new Int32Array(n);
  const member = new Uint8Array(n * V);
  const leafSamples = hier.leaves.map(() => new Int32Array(perLeaf));
  const centers = placeCenters(rng, L);
  for (let l = 0; l < L; l++) {
    const leaf = hier.leaves[l];
    for (let k = 0; k < perLeaf; k++) {
      const i = l * perLeaf + k;
      for (let d = 0; d < 3; d++) X[3 * i + d] = centers[3 * l + d] + spread * rng.normal();
      leafOf[i] = leaf;
      leafSamples[l][k] = i;
      member[i * V] = 1;
      for (const v of hier.nodes[leaf].path) member[i * V + v] = 1;
    }
  }
  return { X, n, leafOf, member, leafSamples, centers, spread, perLeaf, seed };
}
