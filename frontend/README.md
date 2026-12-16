# Frontend

React 18 + TypeScript + Vite single-page application for the plant disease
detector.

## Run

```powershell
npm install
npm run dev        # http://localhost:5173
```

`VITE_API_URL` sets the backend URL (default `http://localhost:8000`). Copy
`../.env.example` to `../.env` or create `frontend/.env.local`:

```
VITE_API_URL=http://localhost:8000
```

## Build

```powershell
npm run build      # type-check + bundle into dist/
npm run preview    # serve the bundle on http://localhost:3000
```

## Structure

```
src/
├── api.ts                     fetch wrappers + typed errors
├── types.ts                   API response types
├── App.tsx                    state machine (idle / predicting / explaining)
├── styles.css                 design system (CSS variables, responsive)
└── components/
    ├── UploadZone.tsx         drag & drop + validation + preview
    ├── ResultCard.tsx         class, confidence bar, top-k list
    ├── GradCamPanel.tsx       original vs heatmap, loading/error
    └── ModelInfoCard.tsx      /health + model metadata
```

The UI never hardcodes a prediction: every number comes from the API. When no
model is loaded the health card explains the degraded state and `/predict` errors
are shown verbatim.
