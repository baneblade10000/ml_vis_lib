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
  vizRnnPlaygroundTitle: string;
  vizRnnPlaygroundDescription: string;
  rnnActionOpen: string;
  rnnActionSave: string;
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
      "Automatic differentiation: values by the forward pass, derivatives by the backward pass.",
    vizNeuralNetworkTitle: "Neural Network",
    vizNeuralNetworkDescription:
      "Multilayer perceptron: backpropagation, the decision boundary and the loss function.",
    vizConvolutionalNetworkTitle: "Convolutional Network",
    vizConvolutionalNetworkDescription:
      "Convolutional neural network: kernels, feature maps, training on images and signals.",
    vizSignalLabTitle: "Signals & Transforms",
    vizSignalLabDescription:
      "Convolution, cross-correlation, Fourier transform, convolution theorem.",
    vizTransformerTitle: "Transformer",
    vizTransformerDescription:
      "Encoder–decoder transformer: processing of a word sequence and the attention weights.",
    vizTransformerConstructorTitle: "Transformer — Constructor",
    vizTransformerConstructorDescription:
      "Structure of a transformer: the blocks of the model, the attention matrices, training on text.",
    vizEnsemblePlaygroundTitle: "Tree Ensembles",
    vizEnsemblePlaygroundDescription:
      "Random forest and gradient boosting: compositions of decision trees and the decision surface.",
    ensembleTabData: "Data",
    ensembleTabViz: "Visualization",
    ensembleTabTableEditor: "Table editor",
    ensembleTabTableForest: "Table: forest",
    ensembleTabTableBoost: "Table: boosting",
    vizWnnPlaygroundTitle: "Windowed nearest neighbour",
    vizWnnPlaygroundDescription:
      "A metric method: the network of each class is built from its points and window masks; no training.",
    wnnTabData: "Data",
    wnnTabViz: "Visualization",
    vizHierarchyPlaygroundTitle: "Hierarchical classification",
    vizHierarchyPlaygroundDescription:
      "Classes with a hierarchy: nested partitions of the sphere and of the plane, a loss that reflects the kinship of classes.",
    hierarchyTabData: "Data",
    hierarchyTabSphere: "Sphere S²",
    hierarchyTabPlane: "Plane",
    vizLotteryPlaygroundTitle: "Lottery Ticket Hypothesis",
    vizLotteryPlaygroundDescription:
      "The winning-ticket hypothesis: a sparse subnetwork that trains from the initial initialization as well as the full one.",
    lotteryTabData: "Data",
    lotteryTabViz: "Experiment",
    vizApproxPlaygroundTitle: "Constructive approximation",
    vizApproxPlaygroundDescription:
      "A 1–N–1 network as a sum of shifted activation functions: approximation of a given curve.",
    approxTabData: "Data",
    approxTabViz: "Approximation",
    vizAutoencoderPlaygroundTitle: "Autoencoders & VAE",
    vizAutoencoderPlaygroundDescription:
      "Autoencoder and variational autoencoder: the latent code, its distribution, the reconstruction of the data.",
    vizGradientPlaygroundTitle: "Gradient descent & optimizers",
    vizGradientPlaygroundDescription:
      "Gradient descent, Adagrad, RMSProp, Adadelta and Adam: trajectories on test functions and the rate of convergence.",
    vizRnnPlaygroundTitle: "Recurrent networks: numbers and blocks",
    vizRnnPlaygroundDescription:
      "RNN, LSTM and GRU: state matrices, weight matrices, gates, backpropagation through time and the vanishing gradient.",
    rnnActionOpen: "Open",
    rnnActionSave: "Save",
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
      "A summary of chapter 4 of «Deep Learning»: numerical computation and gradient-based optimization.",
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
      "Автоматическое дифференцирование: значения — прямым проходом, производные — обратным.",
    vizNeuralNetworkTitle: "Нейронная сеть",
    vizNeuralNetworkDescription:
      "Многослойный персептрон: обратное распространение ошибки, граница решений, функция потерь.",
    vizConvolutionalNetworkTitle: "Свёрточная сеть",
    vizConvolutionalNetworkDescription:
      "Свёрточная нейронная сеть: ядра, карты признаков, обучение на изображениях и сигналах.",
    vizSignalLabTitle: "Сигналы и преобразования",
    vizSignalLabDescription:
      "Свёртка, кросс-корреляция, Фурье, теорема о свёртке.",
    vizTransformerTitle: "Трансформер",
    vizTransformerDescription:
      "Трансформер «кодировщик–декодер»: обработка последовательности слов и веса внимания.",
    vizTransformerConstructorTitle: "Transformer — конструктор",
    vizTransformerConstructorDescription:
      "Устройство трансформера: блоки модели, матрицы внимания, обучение на текстовых данных.",
    vizEnsemblePlaygroundTitle: "Ансамбли деревьев",
    vizEnsemblePlaygroundDescription:
      "Случайный лес и градиентный бустинг: композиции решающих деревьев и разделяющая поверхность.",
    ensembleTabData: "Данные",
    ensembleTabViz: "Визуализация",
    ensembleTabTableEditor: "Создание табличных данных",
    ensembleTabTableForest: "Лес для табличных данных",
    ensembleTabTableBoost: "Бустинг для табличных данных",
    vizWnnPlaygroundTitle: "Windowed nearest neighbour",
    vizWnnPlaygroundDescription: "Метрический метод: сеть каждого класса строится из его точек и масок-окон, без обучения.",
    wnnTabData: "Данные",
    wnnTabViz: "Визуализация",
    vizHierarchyPlaygroundTitle: "Иерархическая классификация",
    vizHierarchyPlaygroundDescription:
      "Классы с иерархией: вложенное разбиение сферы и плоскости, функция потерь учитывает родство классов.",
    hierarchyTabData: "Данные",
    hierarchyTabSphere: "Сфера S²",
    hierarchyTabPlane: "Плоскость",
    vizLotteryPlaygroundTitle: "Lottery Ticket Hypothesis",
    vizLotteryPlaygroundDescription:
      "Гипотеза «выигрышного билета»: разреженная подсеть, которая обучается с исходной инициализацией так же хорошо.",
    lotteryTabData: "Данные",
    lotteryTabViz: "Эксперимент",
    vizApproxPlaygroundTitle: "Конструктивная аппроксимация",
    vizApproxPlaygroundDescription:
      "Сеть 1–N–1 как сумма сдвинутых функций активации: приближение заданной кривой.",
    approxTabData: "Данные",
    approxTabViz: "Аппроксимация",
    vizAutoencoderPlaygroundTitle: "Автоэнкодеры и VAE",
    vizAutoencoderPlaygroundDescription:
      "Автоэнкодер и вариационный автоэнкодер: скрытый код, его распределение, восстановление данных.",
    vizGradientPlaygroundTitle: "Градиентные методы оптимизации",
    vizGradientPlaygroundDescription:
      "Градиентный спуск, Adagrad, RMSProp, Adadelta и Adam: траектории на тестовых функциях и скорость сходимости.",
    vizRnnPlaygroundTitle: "Рекуррентные сети: числа и блоки",
    vizRnnPlaygroundDescription:
      "RNN, LSTM и GRU: матрицы состояния и весов, ворота, обратное распространение через время и исчезающий градиент.",
    rnnActionOpen: "Открыть",
    rnnActionSave: "Сохранить",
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
      "Конспект главы 4 книги «Deep Learning»: численные вычисления и оптимизация на основе градиента.",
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
