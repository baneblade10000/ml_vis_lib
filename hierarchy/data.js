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
    id: 'mammals',
    name: 'Млекопитающие',
    info: 'Класс → отряды → семейства → виды: три отряда, семь семейств, 20 видов. Три уровня, в каждом узле 2–3 ребёнка.',
    root: 'Млекопитающие',
    tree: [
      ['Хищные', [
        ['Кошачьи', ['Тигр', 'Лев', 'Леопард']],
        ['Псовые', ['Волк', 'Лисица', 'Песец']],
      ]],
      ['Приматы', [
        ['Гоминиды', ['Шимпанзе', 'Бонобо', 'Человек']],
        ['Мартышковые', ['Макака-резус', 'Павиан-анубис']],
      ]],
      ['Парнокопытные', [
        ['Полорогие', ['Зубр', 'Сайгак', 'Овцебык']],
        ['Оленьи', ['Лось', 'Лань', 'Северный олень']],
        ['Верблюдовые', ['Бактриан', 'Лама', 'Гуанако']],
      ]],
    ],
  },
  {
    id: 'vertebrates',
    name: 'Позвоночные',
    info: 'Классы → отряды → виды: пять классов, 13 отрядов, в каждом по два вида. Три уровня, 26 листьев.',
    root: 'Позвоночные',
    tree: [
      ['Млекопитающие', [
        ['Хищные', ['Тигр', 'Волк']],
        ['Приматы', ['Шимпанзе', 'Бонобо']],
        ['Грызуны', ['Белка', 'Ондатра']],
      ]],
      ['Птицы', [
        ['Воробьинообразные', ['Сорока', 'Зяблик']],
        ['Курообразные', ['Тетерев', 'Глухарь']],
        ['Гусеобразные', ['Кряква', 'Гусь серый']],
      ]],
      ['Рептилии', [
        ['Чешуйчатые', ['Гадюка обыкновенная', 'Прыткая ящерица']],
        ['Крокодилы', ['Гавиал', 'Кайман очковый']],
      ]],
      ['Земноводные', [
        ['Бесхвостые', ['Квакша', 'Жаба серая']],
        ['Хвостатые', ['Саламандра огненная', 'Тритон гребенчатый']],
      ]],
      ['Костные рыбы', [
        ['Карпообразные', ['Карп', 'Лещ']],
        ['Окунеобразные', ['Окунь речной', 'Судак']],
        ['Лососеобразные', ['Сёмга', 'Кумжа']],
      ]],
    ],
  },
  {
    id: 'instruments',
    name: 'Музыкальные инструменты',
    info: 'По источнику звука: струнные, духовые и ударные; в каждой группе две подгруппы, в тех по три инструмента. Три уровня, 18 листьев.',
    root: 'Инструменты',
    tree: [
      ['Струнные', [
        ['Смычковые', ['Скрипка', 'Альт', 'Виолончель']],
        ['Щипковые', ['Гитара', 'Балалайка', 'Арфа']],
      ]],
      ['Духовые', [
        ['Деревянные', ['Флейта', 'Кларнет', 'Гобой']],
        ['Медные', ['Труба', 'Тромбон', 'Валторна']],
      ]],
      ['Ударные', [
        ['Мембранные', ['Барабан', 'Литавры', 'Бубен']],
        ['Самозвучащие', ['Ксилофон', 'Тарелки', 'Треугольник']],
      ]],
    ],
  },
  {
    id: 'cities',
    name: 'Города',
    info: 'Части света → страны → города. Америка поделена на Северную и Южную, поэтому её листья на уровень глубже остальных: 24 листа на разной глубине.',
    root: 'Города',
    tree: [
      ['Европа', [
        ['Франция', ['Париж', 'Лион']],
        ['Германия', ['Берлин', 'Мюнхен']],
      ]],
      ['Азия', [
        ['Япония', ['Токио', 'Осака']],
        ['Китай', ['Пекин', 'Шанхай']],
      ]],
      ['Африка', [
        ['Египет', ['Каир', 'Александрия']],
        ['ЮАР', ['Кейптаун', 'Йоханнесбург']],
      ]],
      ['Америка', [
        ['Северная', [
          ['США', ['Нью-Йорк', 'Чикаго']],
          ['Мексика', ['Мехико', 'Гвадалахара']],
        ]],
        ['Южная', [
          ['Бразилия', ['Рио-де-Жанейро', 'Сан-Паулу']],
          ['Аргентина', ['Буэнос-Айрес', 'Кордова']],
        ]],
      ]],
      ['Океания', [
        ['Австралия', ['Сидней', 'Мельбурн']],
        ['Новая Зеландия', ['Окленд', 'Веллингтон']],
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
// Точка не подходит, если к точке чужого класса ближе, чем CLEAR_SPREAD·σ.
// Пара точек разных классов в одном месте x заставила бы кодировщика рвать
// карту: он «застревает» с вечным нарушением, а шапочки классов не разделяются.
const CLEAR_SPREAD = 2.5;
const CLEAR_TRIES = 12;    // попыток перебросить точку; при большом σ классы перекрываются честно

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
 * Выборка: perLeaf точек N(c, σ²I) на лист, но не ближе 2.5σ к точке чужого
 * класса. leafOf[i] — лист точки i, member[i·V + v] = 1, если узел v — предок
 * её листа или сам корень, leafSamples — индексы точек каждого листа.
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
  const clear2 = (CLEAR_SPREAD * spread) ** 2;
  /** Нет ли среди уже выбранных точек чужого класса ближе clear. */
  const clearOfOthers = (i, x, y, z) => {
    for (let j = 0; j < i; j++) {
      if (leafOf[j] === leafOf[i]) continue;
      if ((x - X[3 * j]) ** 2 + (y - X[3 * j + 1]) ** 2 + (z - X[3 * j + 2]) ** 2 < clear2) return false;
    }
    return true;
  };
  for (let l = 0; l < L; l++) {
    const leaf = hier.leaves[l];
    for (let k = 0; k < perLeaf; k++) {
      const i = l * perLeaf + k;
      leafOf[i] = leaf;
      for (let attempt = 0; ; attempt++) {
        const x = centers[3 * l] + spread * rng.normal();
        const y = centers[3 * l + 1] + spread * rng.normal();
        const z = centers[3 * l + 2] + spread * rng.normal();
        if (attempt === CLEAR_TRIES || clearOfOthers(i, x, y, z)) {
          X[3 * i] = x;
          X[3 * i + 1] = y;
          X[3 * i + 2] = z;
          break;
        }
      }
      leafSamples[l][k] = i;
      member[i * V] = 1;
      for (const v of hier.nodes[leaf].path) member[i * V + v] = 1;
    }
  }
  return { X, n, leafOf, member, leafSamples, centers, spread, perLeaf, seed };
}
