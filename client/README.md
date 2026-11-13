# client/

The page the service serves. `app.py` mounts it at `/` when `client/index.html` exists, so
`http://<host>:8765/` is the page and `/v1/...` is the API on the same origin (no CORS, no
mixed content).

This copy is the **backend-mode minimum**. It runs the networks on the service and keeps the
gallery, the threshold and the door policy in the browser.

What is here (964 KB of assets, about 1 MB with this file):

| path | why |
|---|---|
| `index.html` | the page; everything is inline except the imports below |
| `js/*.js` | the modules `index.html` imports: imaging, shelf, cards, retinaface, scrfd, recognition, and `ort.js` (a shim over the UMD bundle) |
| `vectorstore.js` | the in-browser gallery |
| `ort/ort.min.js` | 443 KB ONNX Runtime UMD bundle; `index.html` loads it with a classic tag before the module, so the page parses even in backend mode |
| `vendor/fonts/` | the two web fonts the page's own CSS asks for |

What is **not** here, and why:

- `models/` (210 MB) -- the browser-side ONNX weights. Backend mode never fetches them; they
  are a separate artefact shared with the lab.
- `ort/ort-wasm-simd-threaded.{wasm,mjs}` (11 MB) -- the WASM runtime those weights need.
- `sw.js` -- a service worker that exists to serve COOP/COEP headers so WASM threads can run.
  Without the WASM models it has nothing to protect; the page registers it, the request 404s,
  and the registration error is caught.
- `fixtures/` -- sample face images used by the browser-mode self tests.

Nothing here is personal: no names, no faces, no embeddings, no camera addresses.
