import type { TheoryId } from "../theory";
import type { VisualizationId } from "../visualizations";

export interface Bilingual {
  ru: string;
  en: string;
}

/**
 * Node of the ML knowledge tree. Sections (depth 1) carry an accent color
 * that their subtree inherits; leaves may attach visualization cards and
 * theory blocks (PDF documents).
 * Nodes without visualizations are planned branches shown as ghosts.
 */
export interface CatalogTreeNode {
  id: string;
  label: Bilingual;
  accent?: string;
  children?: CatalogTreeNode[];
  vizIds?: VisualizationId[];
  theoryIds?: TheoryId[];
}

export const SECTION_ACCENTS = {
  supervised: "#b45309",
  evaluation: "#a16207",
  dlIntro: "#6d28d9",
  dlArchitectures: "#dc263a",
  generative: "#be185d",
  reinforcement: "#0c4a6e",
  theory: "#475569",
  optimization: "#3457a3",
  math: "#334155",
} as const;

/**
 * Chapters follow the YSDA ML handbook: classical supervised learning first,
 * then model evaluation, deep learning split into
 * introduction and architectures, then generative models, RL,
 * theory, optimization — and the math reference last.
 */
export const catalogKnowledgeTree: CatalogTreeNode = {
  id: "ml",
  label: { ru: "Машинное обучение", en: "Machine Learning" },
  children: [
    {
      id: "supervised",
      label: { ru: "Классические алгоритмы обучения с учителем",
        en: "Classical supervised learning algorithms" },
      accent: SECTION_ACCENTS.supervised,
      children: [
        {
          id: "classical-linear",
          label: { ru: "Линейные модели", en: "Linear models" },
        },
        {
          id: "classical-svm",
          label: { ru: "Метрические методы", en: "Metric-based methods" },
          vizIds: ["wnn-playground", "hierarchy-playground"],
        },
        {
          id: "classical-trees",
          label: { ru: "Решающие деревья", en: "Decision trees" },
        },
        {
          id: "classical-ensembles",
          label: { ru: "Ансамбли", en: "Ensembles" },
          vizIds: ["ensemble-playground"],
        },
        {
          id: "classical-boosting",
          label: { ru: "Градиентный бустинг", en: "Gradient boosting" },
        },
      ],
    },
    {
      id: "evaluation",
      label: { ru: "Оценка качества моделей", en: "Model evaluation" },
      accent: SECTION_ACCENTS.evaluation,
      children: [
        {
          id: "basics-metrics",
          label: { ru: "Метрики классификации и регрессии", en: "Classification & regression metrics" },
        },
        {
          id: "evaluation-cv",
          label: { ru: "Кросс-валидация", en: "Cross-validation" },
        },
        {
          id: "evaluation-tuning",
          label: { ru: "Подбор гиперпараметров", en: "Hyperparameter tuning" },
        },
      ],
    },
    {
      id: "dl-intro",
      label: { ru: "Основы глубокого обучения", en: "Deep learning basics" },
      accent: SECTION_ACCENTS.dlIntro,
      children: [
        {
          id: "nn-mlp",
          label: { ru: "Нейронные сети", en: "Neural networks" },
          vizIds: ["neural-network"],
        },
        {
          id: "nn-activations",
          label: { ru: "Функции активации", en: "Activation functions" },
          vizIds: ["approx-playground"],
        },
        {
          id: "nn-dense",
          label: { ru: "Полносвязные нейросети", en: "Fully connected neural networks" },
        },
        {
          id: "nn-backprop",
          label: { ru: "Метод обратного распространения ошибки", en: "Backpropagation" },
          vizIds: ["computational-graph"],
        },
        {
          id: "nn-training",
          label: { ru: "Тонкости обучения", en: "Training techniques" },
          vizIds: ["lottery-playground"],
        },
      ],
    },
    {
      id: "dl-architectures",
      label: { ru: "Архитектуры нейронных сетей", en: "Neural network architectures" },
      accent: SECTION_ACCENTS.dlArchitectures,
      children: [
        {
          id: "cv-conv",
          label: { ru: "Свёрточные нейросети", en: "Convolutional neural networks" },
          vizIds: ["convolutional-network"],
        },
        {
          id: "cv-architectures",
          label: { ru: "Архитектуры CNN (ResNet и др.)", en: "CNN architectures (ResNet etc.)" },
        },
        {
          id: "cv-detection",
          label: { ru: "Детектирование и сегментация", en: "Detection & segmentation" },
        },
        {
          id: "nlp-embeddings",
          label: { ru: "Эмбеддинги слов", en: "Word embeddings" },
        },
        {
          id: "nlp-rnn",
          label: { ru: "Нейросети для последовательностей", en: "Neural networks for sequences" },
          vizIds: ["rnn-playground"],
        },
        {
          id: "nlp-attention",
          label: { ru: "Механизм внимания", en: "Attention mechanism" },
        },
        {
          id: "nlp-transformers",
          label: { ru: "Трансформеры", en: "Transformers" },
          vizIds: ["transformer", "transformer-constructor"],
        },
      ],
    },
    {
      id: "generative",
      label: { ru: "Генеративные модели", en: "Generative models" },
      accent: SECTION_ACCENTS.generative,
      children: [
        {
          id: "generative-ae",
          label: { ru: "Variational Autoencoder (VAE)", en: "Variational Autoencoder (VAE)" },
          vizIds: ["autoencoder-playground"],
        },
        {
          id: "generative-gan",
          label: { ru: "Генеративно-состязательные сети (GAN)", en: "Generative adversarial networks (GAN)" },
        },
        {
          id: "generative-diffusion",
          label: { ru: "Диффузионные модели", en: "Diffusion models" },
        },
        {
          id: "generative-llm",
          label: { ru: "Языковые модели", en: "Language models" },
        },
      ],
    },
    {
      id: "rl",
      label: { ru: "Обучение с подкреплением", en: "Reinforcement learning" },
      accent: SECTION_ACCENTS.reinforcement,
      children: [
        {
          id: "rl-mdp",
          label: { ru: "Среда, стратегия и награда (MDP)", en: "Environments, policies & rewards (MDP)" },
        },
        {
          id: "rl-q",
          label: { ru: "Q-learning и Value-методы", en: "Q-learning & value methods" },
        },
      ],
    },
    {
      id: "theory",
      label: { ru: "Теория машинного обучения", en: "Machine learning theory" },
      accent: SECTION_ACCENTS.theory,
      children: [
        {
          id: "probabilistic-approach",
          label: { ru: "Вероятностный подход в ML", en: "Probabilistic approach to ML" },
        },
        {
          id: "probabilistic-bayes",
          label: { ru: "Байесовский подход", en: "Bayesian approach" },
        },
        {
          id: "basics-overfit",
          label: { ru: "Bias–variance decomposition", en: "Bias–variance decomposition" },
        },
        {
          id: "theory-generalization",
          label: { ru: "Обобщающая способность", en: "Generalization" },
        },
        {
          id: "theory-landscape",
          label: { ru: "Ландшафт функции потерь", en: "Loss landscape" },
        },
      ],
    },
    {
      id: "optimization",
      label: { ru: "Градиентные методы оптимизации", en: "Gradient optimization methods" },
      accent: SECTION_ACCENTS.optimization,
      children: [
        {
          id: "basics-optim",
          label: { ru: "Градиентный спуск", en: "Gradient descent" },
          vizIds: ["gradient-playground"],
          theoryIds: ["dlbook-ch4-numerical"],
        },
        {
          id: "optimization-sgd",
          label: { ru: "Сходимость SGD", en: "SGD convergence" },
        },
        {
          id: "optimization-second-order",
          label: { ru: "Методы второго порядка", en: "Second-order methods" },
        },
      ],
    },
    {
      id: "math",
      label: { ru: "Математические основы МО", en: "Mathematical foundations of ML" },
      accent: SECTION_ACCENTS.math,
      children: [
        {
          id: "basics-linalg",
          label: { ru: "Линейная алгебра и матрицы", en: "Linear algebra & matrices" },
        },
        {
          id: "math-calculus",
          label: { ru: "Матричное дифференцирование", en: "Matrix calculus" },
        },
        {
          id: "math-probability",
          label: { ru: "Вероятностные распределения", en: "Probability distributions" },
        },
      ],
    },
  ],
};

export function findTreeNode(id: string, node: CatalogTreeNode = catalogKnowledgeTree): CatalogTreeNode | undefined {
  if (node.id === id) return node;
  for (const child of node.children ?? []) {
    const found = findTreeNode(id, child);
    if (found) return found;
  }
  return undefined;
}

/**
 * Pedagogical progression between sections, drawn as dashed edges between
 * the section containers in the graph view. «A → B» reads as «B builds on A».
 */
export const SECTION_LINKS: Array<{ from: string; to: string }> = [
  { from: "supervised", to: "evaluation" },
  { from: "evaluation", to: "dl-intro" },
  { from: "dl-intro", to: "dl-architectures" },
  { from: "dl-architectures", to: "generative" },
  { from: "math", to: "optimization" },
  { from: "evaluation", to: "theory" },
  { from: "rl", to: "theory" },
  { from: "math", to: "theory" },
  { from: "optimization", to: "dl-intro" },
];
