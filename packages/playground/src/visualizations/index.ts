import { createElement, type ComponentType } from "react";
import {
  ComputationalGraphPlayground,
  ConvolutionalNetworkPlayground,
  NeuralNetworkPlayground,
  TransformerPlayground,
  // SignalPlayground, // hidden from the catalog for now — uncomment to re-enable
} from "@ml-vis/react";
import { createCnnTrainWorker } from "../wasm/cnn/createCnnTrainWorker";
import { createTransformerTrainWorker } from "../wasm/transformer/createTransformerTrainWorker";
import type { PlaygroundMessages } from "../i18n";

export type VisualizationId =
  | "neural-network"
  | "computational-graph"
  | "convolutional-network"
  | "transformer"
  | "transformer-constructor"
  | "ensemble-playground"
  | "wnn-playground"
  | "hierarchy-playground"
  | "lottery-playground"
  | "approx-playground"
  | "autoencoder-playground"
  | "gradient-playground"
  | "rnn-playground"
  | "signal-lab";

interface VisualizationBase {
  id: VisualizationId;
  path: string;
  titleKey: keyof PlaygroundMessages;
  descriptionKey: keyof PlaygroundMessages;
}

/** A visualization mounted by the viz page as a React component. */
export interface ComponentVisualization extends VisualizationBase {
  component: ComponentType;
  embeddedPage?: never;
}

/** A tab of an embedded page, shown in the catalog header. */
export interface EmbeddedPageTab {
  /** What the page receives in the tab message. */
  id: string;
  labelKey: keyof PlaygroundMessages;
}

/** A button of an embedded page, shown in the catalog header beside the tabs. */
export interface EmbeddedPageAction {
  /** What the page receives in the action message. */
  id: string;
  labelKey: keyof PlaygroundMessages;
}

/**
 * A self-contained page in public/ (own runtime and styles). The catalog embeds
 * it as a full page in an iframe instead of mounting a component.
 */
export interface EmbeddedPage {
  /** Path under public/, relative to the app base. */
  src: string;
  title: string;
  tabs?: EmbeddedPageTab[];
  actions?: EmbeddedPageAction[];
  defaultTab?: string;
}

/** Posted to an embedded page when one of its header tabs is picked. */
export interface EmbeddedPageTabMessage {
  type: "ml-vis:tab";
  id: string;
}

/** Posted to an embedded page when one of its header actions is picked. */
export interface EmbeddedPageActionMessage {
  type: "ml-vis:action";
  id: string;
}

/**
 * Posted by an embedded page: the tab it switched to on its own, and what its
 * header shows beyond the tabs declared here.
 */
export interface EmbeddedPageHeaderMessage {
  type: "ml-vis:header";
  tab?: string;
  title?: string;
  badge?: string;
}

/** A visualization the viz page embeds as a full page in an iframe. */
export interface EmbeddedVisualization extends VisualizationBase {
  component?: never;
  embeddedPage: EmbeddedPage;
}

export type VisualizationEntry = ComponentVisualization | EmbeddedVisualization;

function ConvolutionalNetworkWithWasm() {
  return createElement(ConvolutionalNetworkPlayground, {
    createWorker: createCnnTrainWorker,
  });
}

function TransformerWithWasm() {
  return createElement(TransformerPlayground, {
    createWorker: createTransformerTrainWorker,
  });
}

export const visualizations: VisualizationEntry[] = [
  {
    id: "computational-graph",
    path: "/viz/computational-graph",
    titleKey: "vizComputationalGraphTitle",
    descriptionKey: "vizComputationalGraphDescription",
    component: ComputationalGraphPlayground,
  },
  {
    id: "neural-network",
    path: "/viz/neural-network",
    titleKey: "vizNeuralNetworkTitle",
    descriptionKey: "vizNeuralNetworkDescription",
    component: NeuralNetworkPlayground,
  },
  {
    id: "transformer",
    path: "/viz/transformer",
    titleKey: "vizTransformerTitle",
    descriptionKey: "vizTransformerDescription",
    component: TransformerWithWasm,
  },
  {
    id: "transformer-constructor",
    path: "/viz/transformer-constructor",
    titleKey: "vizTransformerConstructorTitle",
    descriptionKey: "vizTransformerConstructorDescription",
    // #embedded: the catalog carries the page's header — its tabs, the model
    // badge and the open/save actions; without the hash the page shows its own.
    embeddedPage: {
      src: "transformer-constructor.html#embedded",
      title: "Transformer",
      tabs: [
        { id: "training", labelKey: "transformerConstructorTabTraining" },
        { id: "builder", labelKey: "transformerConstructorTabBuilder" },
        { id: "data", labelKey: "transformerConstructorTabData" },
      ],
      actions: [
        { id: "import", labelKey: "transformerConstructorActionOpen" },
        { id: "export", labelKey: "transformerConstructorActionSave" },
      ],
    },
  },
  {
    id: "ensemble-playground",
    path: "/viz/ensemble-playground",
    titleKey: "vizEnsemblePlaygroundTitle",
    descriptionKey: "vizEnsemblePlaygroundDescription",
    // #embedded tells the page it is framed by the catalog, which carries
    // its tabs; without the hash the page shows its own header.
    embeddedPage: {
      src: "ensemble.html#embedded",
      title: "Ensemble Playground",
      defaultTab: "viz",
      tabs: [
        { id: "data", labelKey: "ensembleTabData" },
        { id: "viz", labelKey: "ensembleTabViz" },
        { id: "edit", labelKey: "ensembleTabTableEditor" },
        { id: "tableForest", labelKey: "ensembleTabTableForest" },
        { id: "tableBoost", labelKey: "ensembleTabTableBoost" },
      ],
    },
  },
  {
    id: "wnn-playground",
    path: "/viz/wnn-playground",
    titleKey: "vizWnnPlaygroundTitle",
    descriptionKey: "vizWnnPlaygroundDescription",
    // #embedded tells the page it is framed by the catalog, which carries
    // its tabs; without the hash the page shows its own header.
    embeddedPage: {
      src: "wnn.html#embedded",
      title: "Windowed nearest neighbour",
      defaultTab: "viz",
      tabs: [
        { id: "data", labelKey: "wnnTabData" },
        { id: "viz", labelKey: "wnnTabViz" },
      ],
    },
  },
  {
    id: "hierarchy-playground",
    path: "/viz/hierarchy-playground",
    titleKey: "vizHierarchyPlaygroundTitle",
    descriptionKey: "vizHierarchyPlaygroundDescription",
    // #embedded tells the page it is framed by the catalog, which carries
    // its tabs; without the hash the page shows its own header.
    embeddedPage: {
      src: "hierarchy.html#embedded",
      title: "Hierarchical classification",
      defaultTab: "sphere",
      tabs: [
        { id: "data", labelKey: "hierarchyTabData" },
        { id: "sphere", labelKey: "hierarchyTabSphere" },
        { id: "plane", labelKey: "hierarchyTabPlane" },
      ],
    },
  },
  {
    id: "lottery-playground",
    path: "/viz/lottery-playground",
    titleKey: "vizLotteryPlaygroundTitle",
    descriptionKey: "vizLotteryPlaygroundDescription",
    // #embedded tells the page it is framed by the catalog, which carries
    // its tabs; without the hash the page shows its own header.
    embeddedPage: {
      src: "lottery.html#embedded",
      title: "Lottery Ticket Hypothesis",
      defaultTab: "viz",
      tabs: [
        { id: "data", labelKey: "lotteryTabData" },
        { id: "viz", labelKey: "lotteryTabViz" },
      ],
    },
  },
  {
    id: "approx-playground",
    path: "/viz/approx-playground",
    titleKey: "vizApproxPlaygroundTitle",
    descriptionKey: "vizApproxPlaygroundDescription",
    // #embedded tells the page it is framed by the catalog, which carries
    // its tabs; without the hash the page shows its own header.
    embeddedPage: {
      src: "approx.html#embedded",
      title: "Конструктивная аппроксимация",
      defaultTab: "viz",
      tabs: [
        { id: "data", labelKey: "approxTabData" },
        { id: "viz", labelKey: "approxTabViz" },
      ],
    },
  },
  {
    id: "autoencoder-playground",
    path: "/viz/autoencoder-playground",
    titleKey: "vizAutoencoderPlaygroundTitle",
    descriptionKey: "vizAutoencoderPlaygroundDescription",
    embeddedPage: {
      // #embedded tells the page it is framed by the catalog; without the
      // hash the page shows its own header.
      src: "autoencoder.html#embedded",
      title: "Autoencoders & VAE",
    },
  },
  {
    id: "gradient-playground",
    path: "/viz/gradient-playground",
    titleKey: "vizGradientPlaygroundTitle",
    descriptionKey: "vizGradientPlaygroundDescription",
    // #embedded tells the page it is framed by the catalog, which carries
    // its tabs; without the hash the page shows its own header. The page
    // has a single working area, so it declares no tabs of its own.
    embeddedPage: {
      src: "gradient.html#embedded",
      title: "Gradient descent",
    },
  },
  {
    id: "rnn-playground",
    path: "/viz/rnn-playground",
    titleKey: "vizRnnPlaygroundTitle",
    descriptionKey: "vizRnnPlaygroundDescription",
    // #embedded: шапка живёт у каталога, у страницы своих вкладок нет —
    // виды и объяснения открывает меню правой кнопки.
    embeddedPage: {
      src: "rnn.html#embedded",
      title: "Recurrent networks",
      actions: [
        { id: "import", labelKey: "rnnActionOpen" },
        { id: "export", labelKey: "rnnActionSave" },
      ],
    },
  },
  {
    id: "convolutional-network",
    path: "/viz/convolutional-network",
    titleKey: "vizConvolutionalNetworkTitle",
    descriptionKey: "vizConvolutionalNetworkDescription",
    component: ConvolutionalNetworkWithWasm,
  },
  // {
  //   id: "signal-lab",
  //   path: "/viz/signal-lab",
  //   titleKey: "vizSignalLabTitle",
  //   descriptionKey: "vizSignalLabDescription",
  //   component: SignalPlayground,
  // },
];

export function getVisualizationById(id: string): VisualizationEntry | undefined {
  return visualizations.find((viz) => viz.id === id);
}
