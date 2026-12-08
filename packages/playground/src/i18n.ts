import { Locale } from "@ml-vis/core/i18n";

export type PlaygroundMessages = {
  language: string;
  openVisualization: string;
  backToCatalog: string;
  vizComputationalGraphTitle: string;
  vizComputationalGraphDescription: string;
  vizNeuralNetworkTitle: string;
  vizNeuralNetworkDescription: string;
  vizConvolutionalNetworkTitle: string;
  vizConvolutionalNetworkDescription: string;
  vizSignalLabTitle: string;
  vizSignalLabDescription: string;
  vizTransformerTitle: string;
  vizTransformerDescription: string;
  vizTransformerConstructorTitle: string;
  vizTransformerConstructorDescription: string;
  vizEnsemblePlaygroundTitle: string;
  vizEnsemblePlaygroundDescription: string;
  ensembleTabData: string;
  ensembleTabViz: string;
  ensembleTabTableEditor: string;
  ensembleTabTableForest: string;
  ensembleTabTableBoost: string;
  vizWnnPlaygroundTitle: string;
  vizWnnPlaygroundDescription: string;
  wnnTabData: string;
  wnnTabViz: string;
  vizHierarchyPlaygroundTitle: string;
  vizHierarchyPlaygroundDescription: string;
  hierarchyTabData: string;
  hierarchyTabSphere: string;
  hierarchyTabPlane: string;
  vizLotteryPlaygroundTitle: string;
  vizLotteryPlaygroundDescription: string;
  lotteryTabData: string;
  lotteryTabViz: string;
  vizApproxPlaygroundTitle: string;
  vizApproxPlaygroundDescription: string;
  approxTabData: string;
  approxTabViz: string;
  vizAutoencoderPlaygroundTitle: string;
  vizAutoencoderPlaygroundDescription: string;
  vizGradientPlaygroundTitle: string;
  vizGradientPlaygroundDescription: string;
  transformerConstructorTabTraining: string;
  transformerConstructorTabBuilder: string;
  transformerConstructorTabData: string;
  transformerConstructorActionOpen: string;
  transformerConstructorActionSave: string;
  catalogViewGraph: string;
  catalogViewList: string;
  catalogSearchPlaceholder: string;
  catalogSearchEmpty: string;
  catalogOtherMatches: string;
  siteUnderDevelopment: string;
  theoryDlbookCh4Title: string;
  theoryDlbookCh4Description: string;
  theoryBlockLabel: string;
  theoryDownloadPdf: string;
  theoryPages: string;
  theoryNoPreview: string;
  mobileStubService: string;
  mobileStubTitle: string;
  mobileStubBody: string;
  mobileStubNoticeLabel: string;
  mobileStubNotice: string;
  mobileStubFooter: string;
};

export const playgroundMessages: Record<Locale, PlaygroundMessages> = {
  en: {
    language: "Language",
    openVisualization: "Open",
    backToCatalog: "Back to catalog",
    vizComputationalGraphTitle: "Computational Graph",
    vizComputationalGraphDescription:
      "Forward and reverse-mode autodiff on a graph of elementary ops.",
    vizNeuralNetworkTitle: "Neural Network",
    vizNeuralNetworkDescription:
      "MLP training: decision boundary, loss, activations.",
    vizConvolutionalNetworkTitle: "Convolutional Network",
    vizConvolutionalNetworkDescription:
      "CNN training on images and 1-D signals: kernels, feature maps, metrics.",
    vizSignalLabTitle: "Signals & Transforms",
    vizSignalLabDescription:
      "Convolution, cross-correlation, Fourier transform, convolution theorem.",
    vizTransformerTitle: "Transformer",
    vizTransformerDescription:
      "Encoder-decoder seq2seq in Rust/WASM: self- and cross-attention heatmaps.",
    vizTransformerConstructorTitle: "Transformer — Constructor",
    vizTransformerConstructorDescription:
      "Build a transformer graph block by block: data-flow matrices, training, embeddings, attention diagnostics.",
    vizEnsemblePlaygroundTitle: "Tree Ensembles",
    vizEnsemblePlaygroundDescription:
      "Random Forest and gradient boosting step by step: decision plane, individual trees, bias–variance, tabular data with missing values.",
    ensembleTabData: "Data",
    ensembleTabViz: "Visualization",
    ensembleTabTableEditor: "Table editor",
    ensembleTabTableForest: "Table: forest",
    ensembleTabTableBoost: "Table: boosting",
    vizWnnPlaygroundTitle: "Windowed nearest neighbour",
    vizWnnPlaygroundDescription:
      "Classification with WNN: per-class networks, window masks P, projection planes and the distance vector.",
    wnnTabData: "Data",
    wnnTabViz: "Visualization",
    vizHierarchyPlaygroundTitle: "Hierarchical classification",
    vizHierarchyPlaygroundDescription:
      "Classes with a tree structure are embedded onto the sphere S² with a hierarchical triplet loss and onto the plane with a hierarchical cross-entropy.",
    hierarchyTabData: "Data",
    hierarchyTabSphere: "Sphere S²",
    hierarchyTabPlane: "Plane",
    vizLotteryPlaygroundTitle: "Lottery Ticket Hypothesis",
    vizLotteryPlaygroundDescription:
      "Iterative magnitude pruning: train a dense network, cut low-magnitude weights and compare the rewound ticket W₀ against a random reinit W₀'.",
    lotteryTabData: "Data",
    lotteryTabViz: "Experiment",
    vizApproxPlaygroundTitle: "Constructive approximation",
    vizApproxPlaygroundDescription:
      "A 1–N–1 network builds a curve out of shifted activation functions: step bars stacked into the sum, greedy neuron adding and training of the shifts.",
    approxTabData: "Data",
    approxTabViz: "Approximation",
    vizAutoencoderPlaygroundTitle: "Autoencoders & VAE",
    vizAutoencoderPlaygroundDescription:
      "Autoencoder and variational autoencoder on planar distributions: codes and q(z|x) ellipses on the latent plane, the N(0, I) density, reconstructions and random points from N(0, I).",
    vizGradientPlaygroundTitle: "Gradient descent & optimizers",
    vizGradientPlaygroundDescription:
      "Gradient descent, Adagrad, RMSProp, Adadelta and Adam on test surfaces: contour map, 3D surface and the loss curve.",
    transformerConstructorTabTraining: "Training",
    transformerConstructorTabBuilder: "Builder",
    transformerConstructorTabData: "Data",
    transformerConstructorActionOpen: "Open",
    transformerConstructorActionSave: "Save",
    catalogViewGraph: "Graph",
    catalogViewList: "List",
    catalogSearchPlaceholder: "Search…",
    catalogSearchEmpty: "Nothing found",
    catalogOtherMatches: "Other matches",
    siteUnderDevelopment: "Under development",
    theoryDlbookCh4Title: "NC",
    theoryDlbookCh4Description:
      "Summary in Russian: overflow and underflow, conditioning, gradient-based optimization, constrained optimization, least squares. PDF.",
    theoryBlockLabel: "Theory",
    theoryDownloadPdf: "Download",
    theoryPages: "{n} pp.",
    theoryNoPreview:
      "Your browser cannot display the document inline. Use the button above to open the PDF.",
    mobileStubService: "Interactive visualizations service",
    mobileStubTitle: "Access from mobile devices is not supported",
    mobileStubBody:
      "This service is intended for use on a personal computer or laptop. Interactive visualizations require a screen of sufficient size and a pointing device.",
    mobileStubNoticeLabel: "How to proceed",
    mobileStubNotice:
      "Open this page in a desktop browser (current version of Chrome, Firefox, Edge, or Safari).",
    mobileStubFooter:
      "If you believe this message was shown in error, widen the browser window or connect an external display.",
  },
  ru: {
    language: "Язык",
    openVisualization: "Открыть",
    backToCatalog: "Назад к каталогу",
    vizComputationalGraphTitle: "Вычислительный граф",
    vizComputationalGraphDescription:
      "Прямой и обратный проход (reverse-mode autodiff) на графе операций.",
    vizNeuralNetworkTitle: "Нейронная сеть",
    vizNeuralNetworkDescription:
      "Обучение MLP: граница решений, loss, активации.",
    vizConvolutionalNetworkTitle: "Свёрточная сеть",
    vizConvolutionalNetworkDescription:
      "Обучение CNN на изображениях и 1-D сигналах: ядра, карты признаков, метрики.",
    vizSignalLabTitle: "Сигналы и преобразования",
    vizSignalLabDescription:
      "Свёртка, кросс-корреляция, Фурье, теорема о свёртке.",
    vizTransformerTitle: "Трансформер",
    vizTransformerDescription:
      "Encoder-decoder seq2seq на Rust/WASM: теплокарты self- и cross-attention.",
    vizTransformerConstructorTitle: "Transformer — конструктор",
    vizTransformerConstructorDescription:
      "Сборка вычислительного графа трансформера по блокам: матрицы потока данных, обучение, эмбеддинги, диагностика внимания.",
    vizEnsemblePlaygroundTitle: "Ансамбли деревьев",
    vizEnsemblePlaygroundDescription:
      "Random Forest и градиентный бустинг пошагово: разделяющая плоскость, отдельные деревья, bias–variance, табличные данные с пропусками.",
    ensembleTabData: "Данные",
    ensembleTabViz: "Визуализация",
    ensembleTabTableEditor: "Создание табличных данных",
    ensembleTabTableForest: "Лес для табличных данных",
    ensembleTabTableBoost: "Бустинг для табличных данных",
    vizWnnPlaygroundTitle: "Windowed nearest neighbour",
    vizWnnPlaygroundDescription: "Классификации с помощью WNN",
    wnnTabData: "Данные",
    wnnTabViz: "Визуализация",
    vizHierarchyPlaygroundTitle: "Иерархическая классификация",
    vizHierarchyPlaygroundDescription:
      "Классы с древовидной иерархией отображаются на сферу S² иерархическим триплет-лоссом и на плоскость — иерархической кросс-энтропией.",
    hierarchyTabData: "Данные",
    hierarchyTabSphere: "Сфера S²",
    hierarchyTabPlane: "Плоскость",
    vizLotteryPlaygroundTitle: "Lottery Ticket Hypothesis",
    vizLotteryPlaygroundDescription:
      "Итеративный прунинг по величине весов: плотная сеть, поиск разреженного «выигрышного билета» W₀ и сравнение со случайной реинициализацией W₀'.",
    lotteryTabData: "Данные",
    lotteryTabViz: "Эксперимент",
    vizApproxPlaygroundTitle: "Конструктивная аппроксимация",
    vizApproxPlaygroundDescription:
      "Сеть 1–N–1 собирает кривую из смещённых функций активации: столбики-ступени, сложенные в сумму, жадное добавление нейронов и обучение сдвигов.",
    approxTabData: "Данные",
    approxTabViz: "Аппроксимация",
    vizAutoencoderPlaygroundTitle: "Автоэнкодеры и VAE",
    vizAutoencoderPlaygroundDescription:
      "Автоэнкодер и вариационный автоэнкодер на распределениях плоскости: коды и эллипсы q(z|x) на скрытой плоскости, плотность N(0, I), восстановления и случайные точки N(0, I).",
    vizGradientPlaygroundTitle: "Градиентные методы оптимизации",
    vizGradientPlaygroundDescription:
      "Gradient descent, Adagrad, RMSProp, Adadelta и Adam на тестовых поверхностях: линии уровня, 3D-поверхность и график функции потерь.",
    transformerConstructorTabTraining: "Обучение",
    transformerConstructorTabBuilder: "Конструктор",
    transformerConstructorTabData: "Данные",
    transformerConstructorActionOpen: "Открыть",
    transformerConstructorActionSave: "Сохранить",
    catalogViewGraph: "Граф",
    catalogViewList: "Список",
    catalogSearchPlaceholder: "Поиск…",
    catalogSearchEmpty: "Ничего не найдено",
    catalogOtherMatches: "Другие совпадения",
    siteUnderDevelopment: "Сайт в разработке",
    theoryDlbookCh4Title: "NC",
    theoryDlbookCh4Description:
      "Конспект на русском: переполнение и потеря значимости, обусловленность, градиентная оптимизация, оптимизация с ограничениями, наименьшие квадраты. PDF.",
    theoryBlockLabel: "Теория",
    theoryDownloadPdf: "Скачать",
    theoryPages: "{n} с.",
    theoryNoPreview:
      "Браузер не отображает документ встроенным средством просмотра. Воспользуйтесь кнопкой выше, чтобы открыть PDF.",
    mobileStubService: "Сервис интерактивных визуализаций",
    mobileStubTitle: "Доступ с мобильных устройств ограничен",
    mobileStubBody:
      "Сервис предназначен для работы на персональном компьютере или ноутбуке. Интерактивные визуализации требуют экрана достаточного размера и устройства ввода типа «мышь».",
    mobileStubNoticeLabel: "Что необходимо сделать",
    mobileStubNotice:
      "Откройте эту страницу в браузере на персональном компьютере (актуальная версия Chrome, Firefox, Edge или Safari).",
    mobileStubFooter:
      "Если данное сообщение отображается ошибочно, увеличьте ширину окна браузера или подключите внешний монитор.",
  },
};

export function usePlaygroundT(locale: Locale): (key: keyof PlaygroundMessages) => string {
  return (key) => playgroundMessages[locale][key];
}
