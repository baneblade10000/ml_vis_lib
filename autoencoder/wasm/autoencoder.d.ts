/* tslint:disable */
/* eslint-disable */

export class Autoencoder {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Images `x0, x1` of the given points of the latent space.
     */
    decode(z: Float64Array): Float64Array;
    /**
     * Codes of all points: μ of all points, then σ of all points.
     */
    encode(x: Float64Array): Float64Array;
    /**
     * Metrics over the whole set without noise: `[mse, kl, loss, sigma]`.
     */
    evaluate(x: Float64Array, w: number, beta: number): Float64Array;
    /**
     * `depth` is 2 to 4, `latent` is 1 to 3.
     */
    constructor(vae: boolean, hidden: number, depth: number, latent: number, seed: number);
    /**
     * One Adam step over a random mini-batch; returns the mean `[recon, kl]`.
     */
    train_step(x: Float64Array, lr: number, w: number, beta: number, batch: number): Float64Array;
    /**
     * Number of trainable parameters.
     */
    readonly param_count: number;
    readonly step: number;
}

/**
 * KL(q(z|x) ‖ N(0, I)) of point `i`; `mu` and `sigma` hold `latent` numbers per point.
 */
export function point_kl(mu: Float64Array, sigma: Float64Array, i: number, latent: number): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_autoencoder_free: (a: number, b: number) => void;
    readonly autoencoder_decode: (a: number, b: number, c: number) => [number, number];
    readonly autoencoder_encode: (a: number, b: number, c: number) => [number, number];
    readonly autoencoder_evaluate: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly autoencoder_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly autoencoder_param_count: (a: number) => number;
    readonly autoencoder_step: (a: number) => number;
    readonly autoencoder_train_step: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly point_kl: (a: number, b: number, c: number, d: number, e: number, f: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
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
