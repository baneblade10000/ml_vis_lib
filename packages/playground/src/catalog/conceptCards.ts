import type { CardLink } from "./cardLinks";
import type { Bilingual } from "./tree";

/**
 * CONCEPT BRANCH ONLY. Captions for the cards of subtopics that have no
 * visualization yet, so the board reads as a filled catalog on a concept
 * shot. Nothing here is backed by a page: drop the file before merging.
 */
export interface ConceptCard {
  title: Bilingual;
  description: Bilingual;
}

/** Node id of the concept card of a subtopic. */
export function conceptCardKey(subtopicId: string): string {
  return `concept:${subtopicId}`;
}

/** Keyed by the subtopic id in the knowledge tree. */
export const conceptCards: Record<string, ConceptCard> = {
  "classical-linear": {
    title: { ru: "Линейная и логистическая регрессия", en: "Linear and logistic regression" },
    description: {
      ru: "Линейная модель: разделяющая поверхность, функции потерь, оценка методом наименьших квадратов.",
      en: "The linear model: the decision surface, loss functions, least-squares estimation.",
    },
  },
  "classical-trees": {
    title: { ru: "Решающее дерево", en: "Decision tree" },
    description: {
      ru: "Выбор порогов по признакам: разбиение плоскости признаков на области.",
      en: "Choosing thresholds on features: the feature plane split into regions.",
    },
  },
  "classical-boosting": {
    title: { ru: "Градиентный бустинг", en: "Gradient boosting" },
    description: {
      ru: "Модели добавляются последовательно, каждая приближает антиградиент функции потерь.",
      en: "Models are added in sequence, each fitting the negative gradient of the loss function.",
    },
  },
  "basics-metrics": {
    title: { ru: "Метрики качества", en: "Quality metrics" },
    description: {
      ru: "Точность, полнота, F-мера, ROC-кривая и AUC; среднеквадратичная ошибка для регрессии.",
      en: "Accuracy, precision, recall, F-measure, the ROC curve and AUC; the mean squared error for regression.",
    },
  },
  "evaluation-cv": {
    title: { ru: "Кросс-валидация", en: "Cross-validation" },
    description: {
      ru: "Оценка обобщающей способности: данные делятся на блоки, обучение и проверка чередуются.",
      en: "Estimating generalization: the data are split into folds, training and validation alternate.",
    },
  },
  "evaluation-tuning": {
    title: { ru: "Подбор гиперпараметров", en: "Hyperparameter search" },
    description: {
      ru: "Перебор по сетке и случайный поиск: ошибка на проверочных данных как функция гиперпараметров.",
      en: "Grid and random search: the validation error as a function of the hyperparameters.",
    },
  },
  "nn-dense": {
    title: { ru: "Полносвязная сеть", en: "Fully connected network" },
    description: {
      ru: "Чередование линейных слоёв и нелинейностей: ширина, глубина и выразительность.",
      en: "Alternating linear layers and nonlinearities: width, depth and expressiveness.",
    },
  },
  "cv-architectures": {
    title: { ru: "Остаточные сети", en: "Residual networks" },
    description: {
      ru: "Остаточные связи между слоями: обучение глубоких свёрточных сетей, градиент не затухает.",
      en: "Skip connections between layers: training deep convolutional networks without vanishing gradients.",
    },
  },
  "cv-detection": {
    title: { ru: "Детектирование объектов", en: "Object detection" },
    description: {
      ru: "Поиск объектов на изображении: рамки, мера перекрытия, карта сегментации.",
      en: "Locating objects in an image: boxes, an overlap measure, a segmentation map.",
    },
  },
  "nlp-embeddings": {
    title: { ru: "Векторные представления слов", en: "Word embeddings" },
    description: {
      ru: "Слова как векторы: обучение по контексту, близость представлений по смыслу.",
      en: "Words as vectors: training on context, semantic closeness of the representations.",
    },
  },
  "nlp-rnn": {
    title: { ru: "Рекуррентная сеть", en: "Recurrent network" },
    description: {
      ru: "Сеть с обратными связями: скрытое состояние переносит информацию вдоль последовательности.",
      en: "A network with feedback: the hidden state carries information along the sequence.",
    },
  },
  "nlp-attention": {
    title: { ru: "Механизм внимания", en: "Attention mechanism" },
    description: {
      ru: "Взвешенная сумма представлений: веса внимания выбирают учитываемые элементы последовательности.",
      en: "A weighted sum of representations: attention weights select the elements of the sequence to use.",
    },
  },
  "generative-gan": {
    title: { ru: "Генеративно-состязательная сеть", en: "Generative adversarial network" },
    description: {
      ru: "Генератор и дискриминатор обучаются совместно: распределение генерируемых точек сближается с данными.",
      en: "A generator and a discriminator are trained together: the generated distribution approaches the data.",
    },
  },
  "generative-diffusion": {
    title: { ru: "Диффузионная модель", en: "Diffusion model" },
    description: {
      ru: "Постепенное зашумление данных и обратный процесс: генерация удалением шума шаг за шагом.",
      en: "Gradual noising of the data and the learned reverse process: generation by removing noise step by step.",
    },
  },
  "generative-llm": {
    title: { ru: "Языковая модель", en: "Language model" },
    description: {
      ru: "Вероятностная модель последовательности слов: предсказание следующего слова, порождение текста.",
      en: "A probabilistic model of a word sequence: next-word prediction and text generation.",
    },
  },
  "rl-mdp": {
    title: { ru: "Марковский процесс принятия решений", en: "Markov decision process" },
    description: {
      ru: "Состояния, действия и награды: стратегия максимизирует суммарную награду.",
      en: "States, actions and rewards: a policy maximizes the accumulated reward.",
    },
  },
  "rl-q": {
    title: { ru: "Q-обучение", en: "Q-learning" },
    description: {
      ru: "Оценка ценности действий методом временных различий; жадный выбор действия по оценкам.",
      en: "Action values estimated by temporal differences; the action chosen greedily from the estimates.",
    },
  },
  "probabilistic-approach": {
    title: { ru: "Вероятностная постановка задачи", en: "Probabilistic formulation" },
    description: {
      ru: "Данные и параметры как случайные величины: правдоподобие, апостериорное распределение, прогноз.",
      en: "Data and parameters as random variables: likelihood, posterior distribution and prediction.",
    },
  },
  "probabilistic-bayes": {
    title: { ru: "Байесовский вывод", en: "Bayesian inference" },
    description: {
      ru: "Теорема Байеса: априорное распределение, правдоподобие и апостериорное распределение параметров.",
      en: "Bayes' theorem: the prior distribution, the likelihood and the posterior distribution of the parameters.",
    },
  },
  "basics-overfit": {
    title: { ru: "Разложение ошибки", en: "Bias–variance decomposition" },
    description: {
      ru: "Ошибка складывается из смещения, разброса и неустранимого шума; роль сложности модели.",
      en: "The error as the sum of bias, variance and irreducible noise; the role of model complexity.",
    },
  },
  "theory-generalization": {
    title: { ru: "Обобщающая способность", en: "Generalization" },
    description: {
      ru: "Различие ошибки на обучении и на новых данных; оценки через сложность класса гипотез.",
      en: "The gap between the training error and the error on new data; bounds via hypothesis-class complexity.",
    },
  },
  "theory-landscape": {
    title: { ru: "Ландшафт функции потерь", en: "Loss landscape" },
    description: {
      ru: "Поверхность функции потерь в пространстве весов: локальные минимумы, седловые точки.",
      en: "The loss surface in the weight space: local minima and saddle points.",
    },
  },
  "optimization-sgd": {
    title: { ru: "Стохастический градиентный спуск", en: "Stochastic gradient descent" },
    description: {
      ru: "Шаги по оценке градиента на случайных подвыборках: скорость обучения и сходимость.",
      en: "Steps on gradient estimates from random subsamples: the learning rate and convergence.",
    },
  },
  "optimization-second-order": {
    title: { ru: "Метод Ньютона", en: "Newton's method" },
    description: {
      ru: "Матрица Гессе и квадратичная аппроксимация: шаги к стационарной точке.",
      en: "The Hessian and a quadratic approximation: steps towards a stationary point.",
    },
  },
  "basics-linalg": {
    title: { ru: "Линейные преобразования", en: "Linear maps" },
    description: {
      ru: "Матрица как линейное отображение: собственные значения и векторы, ранг, разложения.",
      en: "A matrix as a linear map: eigenvalues and eigenvectors, rank, decompositions.",
    },
  },
  "math-calculus": {
    title: { ru: "Матричное дифференцирование", en: "Matrix calculus" },
    description: {
      ru: "Производные функций матричных аргументов: градиент, якобиан, правила дифференцирования.",
      en: "Derivatives of functions of matrix arguments: the gradient, the Jacobian, differentiation rules.",
    },
  },
  "math-probability": {
    title: { ru: "Вероятностные распределения", en: "Probability distributions" },
    description: {
      ru: "Основные распределения и их свойства: плотность, математическое ожидание, дисперсия.",
      en: "Principal distributions and their properties: density, expectation and variance.",
    },
  },
};

/**
 * CONCEPT BRANCH ONLY. Links to and from the concept cards, in the sense of
 * CARD_LINKS («B builds on A»). A concept card is addressed by its subtopic
 * id, a real card by its node id.
 */
export const conceptCardLinks: readonly CardLink[] = [
  { from: "classical-linear", to: "neural-network" },
  { from: "classical-linear", to: "basics-metrics" },
  { from: "classical-trees", to: "ensemble-playground" },
  { from: "ensemble-playground", to: "classical-boosting" },
  { from: "basics-metrics", to: "evaluation-cv" },
  { from: "evaluation-cv", to: "evaluation-tuning" },
  { from: "basics-metrics", to: "basics-overfit" },
  { from: "neural-network", to: "nn-dense" },
  { from: "nn-dense", to: "computational-graph" },
  { from: "computational-graph", to: "lottery-playground" },
  { from: "nn-dense", to: "convolutional-network" },
  { from: "convolutional-network", to: "cv-architectures" },
  { from: "cv-architectures", to: "cv-detection" },
  { from: "nlp-embeddings", to: "nlp-rnn" },
  { from: "nlp-rnn", to: "nlp-attention" },
  { from: "nlp-attention", to: "transformer" },
  { from: "transformer", to: "generative-llm" },
  { from: "autoencoder-playground", to: "generative-diffusion" },
  { from: "rl-mdp", to: "rl-q" },
  { from: "probabilistic-approach", to: "probabilistic-bayes" },
  { from: "basics-overfit", to: "theory-generalization" },
  { from: "gradient-playground", to: "optimization-sgd" },
  { from: "gradient-playground", to: "optimization-second-order" },
  { from: "basics-linalg", to: "math-calculus" },
  { from: "math-calculus", to: "gradient-playground" },
  { from: "math-probability", to: "probabilistic-approach" },
];
