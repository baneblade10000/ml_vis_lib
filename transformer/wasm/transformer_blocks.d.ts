/* tslint:disable */
/* eslint-disable */

export class WasmBlocksEngine {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Loss and next-word accuracy of the validation (`which = 1`) or training (`0`) set.
     */
    evaluate(which: number, objective: string): any;
    /**
     * The chain's caches and the next-word distribution of a context.
     */
    forward(ids: Uint32Array, training: boolean, temperature: number): any;
    /**
     * Whether the optimizer has taken a step since the last reset.
     */
    has_moments(): boolean;
    /**
     * Adam's moments: the first moments, then the second, each laid out like the weights.
     */
    moments(): Float64Array;
    /**
     * `plan_json` is the builder's chain of blocks.
     */
    constructor(plan_json: string, dimension: number, vocab_size: number, seed: number);
    seed(): number;
    /**
     * The training examples, then the validation ones: ids of each sample
     * end to end, the token count of each, and the target of each.
     */
    set_data(ids: Uint32Array, lens: Uint32Array, targets: Uint32Array, validation_len: number): void;
    set_moments(flat: Float64Array): void;
    /**
     * Reseed the batch and dropout generator.
     */
    set_seed(seed: number): void;
    set_step(step: number): void;
    set_weights(flat: Float64Array): void;
    step(): number;
    /**
     * One optimizer step on a random minibatch of `batch` examples
     * (0 is every example).
     */
    train_step(lr: number, objective: string, optimizer: string, clip: number, batch: number): any;
    /**
     * Every weight, end to end in creation order.
     */
    weights(): Float64Array;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmblocksengine_free: (a: number, b: number) => void;
    readonly wasmblocksengine_evaluate: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly wasmblocksengine_forward: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly wasmblocksengine_has_moments: (a: number) => number;
    readonly wasmblocksengine_moments: (a: number) => [number, number];
    readonly wasmblocksengine_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly wasmblocksengine_seed: (a: number) => number;
    readonly wasmblocksengine_set_data: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number];
    readonly wasmblocksengine_set_moments: (a: number, b: number, c: number) => [number, number];
    readonly wasmblocksengine_set_seed: (a: number, b: number) => void;
    readonly wasmblocksengine_set_step: (a: number, b: number) => void;
    readonly wasmblocksengine_set_weights: (a: number, b: number, c: number) => [number, number];
    readonly wasmblocksengine_step: (a: number) => number;
    readonly wasmblocksengine_train_step: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly wasmblocksengine_weights: (a: number) => [number, number];
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
