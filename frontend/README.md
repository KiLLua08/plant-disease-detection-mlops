# Frontend

React + TypeScript + Vite single-page application.

**Status: not scaffolded yet** (README roadmap, phase M7).

## Planned scope

- Leaf image upload (drag & drop) with client-side preview.
- Calls `POST /predict` on the FastAPI backend.
- Displays predicted class, confidence, top-k probabilities and the Grad-CAM
  overlay returned by the API.
- API base URL read from `VITE_API_URL` (see `.env.example`).

## Planned commands (after scaffolding)

```
npm create vite@latest . -- --template react-ts
npm install
npm run dev
```