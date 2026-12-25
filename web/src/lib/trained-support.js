/** Whether this browser can run Trained AI at all: its runtime needs the SIMD
 * instructions of WebAssembly, which an iPhone has from iOS 16.4 on. Asked as
 * the runtime itself asks, by the same few bytes (onnxruntime-web's
 * wasm-factory.ts), but before the network is downloaded for it. Inside a
 * try: where WebAssembly is switched off there is nothing to ask. */
const SIMD = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 10, 30, 1, 28, 0, 65, 0, 253, 15, 253, 12, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 253, 186, 1, 26, 11);
export const RUNS_TRAINED = (() => { try { return WebAssembly.validate(SIMD); } catch { return false; } })();
/** What is said where it cannot. */
export const CANNOT_RUN = 'This browser cannot run Trained AI.';
