# INFERA Frontend

React + Vite (JavaScript-only + Vanilla CSS / CSS Modules) web console for **INFERA — Adaptive Multimodal Intelligence**.

## Architecture Rules

- Pure `.js` / `.jsx` (`"type": "module"`, zero TypeScript, zero Tailwind CSS, zero shadcn/ui).
- Vanilla CSS design tokens ([tokens.css](src/styles/tokens.css), [global.css](src/styles/global.css), [animations.css](src/styles/animations.css)) plus co-located component CSS Modules (`<Name>/<Name>.module.css`).
- Modular domain API clients under [src/api/](src/api/) matching Flask `/api/v1/*` routes.
- **Zero secrets baked into `VITE_*` build variables:** Runtime admin tokens stay strictly in memory / `sessionStorage`.

## Local Development & Verification

```bash
cd frontend
npm install
npm run test
npm run build
npm run verify:security
npm run dev
```

During `npm run dev`, Vite proxies `/api/*` directly to Flask (`http://127.0.0.1:5000`).
