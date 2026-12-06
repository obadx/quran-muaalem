# LiteRT.js WASM runtime

These files are copied unmodified from
[`@litertjs/core@2.6.0`](https://www.npmjs.com/package/@litertjs/core)
(`package/wasm/`).

They are served from the same origin as the app because the threaded
Emscripten runtime creates `new Worker(...)`; browsers reject worker scripts
loaded from a cross-origin CDN. `inference.js` keeps the JavaScript core
imported from jsDelivr, but loads this WASM runtime locally.

Keep this directory in sync with `LITERT_VERSION` in `inference.js`.

LiteRT.js is Apache-2.0 licensed; see the upstream package for details.
