import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  API_URL,
  ApiError,
  getHealth,
  predict,
  predictWithExplanation,
} from "./api";
import GradCamPanel from "./components/GradCamPanel";
import ModelInfoCard from "./components/ModelInfoCard";
import ResultCard from "./components/ResultCard";
import SampleGallery from "./components/SampleGallery";
import UploadZone from "./components/UploadZone";
import WebcamCapture from "./components/WebcamCapture";
import type { ExplainResponse, HealthResponse, PredictionResponse } from "./types";

type IngestionTab = "upload" | "sample" | "webcam";
type Status = "idle" | "predicting" | "explaining";

export default function App() {
  const [tab, setTab] = useState<IngestionTab>("upload");
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [sampleLoading, setSampleLoading] = useState<string | null>(null);
  const [clientLatencyMs, setClientLatencyMs] = useState<number | null>(null);
  const startTimeRef = useRef<number>(0);

  // Poll health every 30 s
  useEffect(() => {
    function fetchHealth() {
      getHealth()
        .then(setHealth)
        .catch((err: unknown) =>
          setHealthError(err instanceof Error ? err.message : "Cannot reach the API"),
        );
    }
    fetchHealth();
    const id = setInterval(fetchHealth, 30_000);
    return () => clearInterval(id);
  }, []);

  // Object URL lifecycle
  useEffect(() => {
    if (!file) { setPreviewUrl(null); return; }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const reset = useCallback(() => {
    setFile(null);
    setPrediction(null);
    setExplanation(null);
    setError(null);
    setExplainError(null);
    setStatus("idle");
    setClientLatencyMs(null);
  }, []);

  const handleSelect = useCallback((selected: File) => {
    setFile(selected);
    setPrediction(null);
    setExplanation(null);
    setError(null);
    setExplainError(null);
    setStatus("idle");
    setClientLatencyMs(null);
  }, []);

  const runPrediction = useCallback(async () => {
    if (!file) return;
    setStatus("predicting");
    setError(null);
    setExplanation(null);
    startTimeRef.current = performance.now();
    try {
      const result = await predict(file);
      setClientLatencyMs(performance.now() - startTimeRef.current);
      setPrediction(result);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.message
          : "The server could not be reached. Is the API running?",
      );
    } finally {
      setStatus("idle");
    }
  }, [file]);

  const runExplain = useCallback(async () => {
    if (!file) return;
    setStatus("explaining");
    setExplainError(null);
    startTimeRef.current = performance.now();
    try {
      const result = await predictWithExplanation(file);
      setClientLatencyMs(performance.now() - startTimeRef.current);
      setExplanation(result);
      if (!prediction) {
        setPrediction({
          ...result.prediction,
          model: result.model,
          processing_time_ms: result.processing_time_ms,
        });
      }
    } catch (err) {
      setExplainError(
        err instanceof ApiError ? err.message : "Could not generate the heatmap.",
      );
    } finally {
      setStatus("idle");
    }
  }, [file, prediction]);

  const busy = status !== "idle";
  const canPredict = Boolean(file) && !busy;
  const modelInfo = prediction?.model ?? explanation?.model ?? null;

  const apiHost = useMemo(() => {
    try { return new URL(API_URL).host; } catch { return API_URL; }
  }, []);

  const tabs: Array<{ id: IngestionTab; label: string; icon: React.ReactNode }> = [
    {
      id: "upload",
      label: "Upload",
      icon: (
        <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M10 13V4m0 0L6.5 7.5M10 4l3.5 3.5M3 14v2a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-2" />
        </svg>
      ),
    },
    {
      id: "sample",
      label: "Sample Gallery",
      icon: (
        <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <rect x="2" y="2" width="7" height="7" rx="1.5" />
          <rect x="11" y="2" width="7" height="7" rx="1.5" />
          <rect x="2" y="11" width="7" height="7" rx="1.5" />
          <rect x="11" y="11" width="7" height="7" rx="1.5" />
        </svg>
      ),
    },
    {
      id: "webcam",
      label: "Webcam",
      icon: (
        <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M18 7l-4 3 4 3V7z" />
          <rect x="2" y="6" width="12" height="10" rx="2" />
        </svg>
      ),
    },
  ];

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100">
      {/* Background blobs */}
      <div className="fixed inset-0 pointer-events-none overflow-hidden" aria-hidden="true">
        <div className="absolute -top-32 -left-32 w-[600px] h-[600px] rounded-full bg-emerald-900/20 blur-[100px]" />
        <div className="absolute -top-20 right-0 w-[500px] h-[500px] rounded-full bg-teal-900/15 blur-[120px]" />
        <div className="absolute bottom-0 left-1/3 w-[400px] h-[400px] rounded-full bg-violet-900/10 blur-[100px]" />
      </div>

      <div className="relative max-w-screen-xl mx-auto px-4 sm:px-6 pb-16">
        {/* ── Header ── */}
        <header className="flex items-center justify-between gap-4 py-5 flex-wrap">
          <div className="flex items-center gap-3">
            <div className="flex items-center justify-center w-11 h-11 rounded-2xl bg-emerald-900/80 border border-emerald-700/50 text-emerald-400 shadow-lg shadow-emerald-900/40">
              <svg viewBox="0 0 32 32" width="22" height="22">
                <path
                  d="M23 8c-7 0-13 3.6-13 10.2 0 2.1.8 4 2.2 5.2C16.5 19 20 16 24.6 14.4c-3.6 3.2-6.3 6.3-8.1 9.2 1 .4 2 .6 3.1.6C25 24.2 26 16.4 25.4 9.2c-.7-.8-1.5-1.2-2.4-1.2Z"
                  fill="currentColor"
                />
              </svg>
            </div>
            <div>
              <p className="font-bold text-lg text-white leading-none">LeafScan</p>
              <p className="text-xs text-gray-500 mt-0.5">Plant disease detection · ResNet50 + ONNX + Grad-CAM</p>
            </div>
          </div>

          {/* API health badge */}
          <div
            className={[
              "flex items-center gap-2 px-4 py-2 rounded-full border text-xs font-semibold",
              healthError
                ? "bg-red-900/30 border-red-800/50 text-red-400"
                : health?.model_loaded
                  ? "bg-emerald-900/30 border-emerald-700/50 text-emerald-400"
                  : !health
                    ? "bg-gray-800 border-gray-700 text-gray-500"
                    : "bg-yellow-900/30 border-yellow-700/50 text-yellow-400",
            ].join(" ")}
          >
            <span
              className={[
                "w-2 h-2 rounded-full",
                healthError
                  ? "bg-red-400"
                  : health?.model_loaded
                    ? "bg-emerald-400 animate-pulse"
                    : !health
                      ? "bg-gray-500"
                      : "bg-yellow-400",
              ].join(" ")}
              aria-hidden="true"
            />
            {healthError
              ? `API offline · ${apiHost}`
              : health
                ? health.model_loaded
                  ? `API ready · ${health.backend?.toUpperCase() ?? "ONNX"}`
                  : "API ready · no model"
                : "Checking API…"}
          </div>
        </header>

        {/* ── Two-column layout ── */}
        <div className="grid grid-cols-1 lg:grid-cols-[1fr_1.1fr] gap-5 items-start">
          {/* ── Left: Input panel ── */}
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 shadow-2xl p-5">
            {/* Step pill */}
            <div className="flex items-center gap-3 mb-4">
              <span className="text-xs font-bold uppercase tracking-widest px-3 py-1 rounded-full bg-emerald-900/60 text-emerald-400 border border-emerald-700/50">
                Step 1
              </span>
              <h1 className="text-base font-semibold text-white">Choose an image</h1>
            </div>

            {/* Ingestion tabs */}
            <div className="flex gap-1 p-1 rounded-xl bg-gray-800/80 mb-5">
              {tabs.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => { setTab(t.id); reset(); }}
                  className={[
                    "flex items-center gap-1.5 flex-1 justify-center px-3 py-2 rounded-lg text-xs font-semibold transition-all duration-150",
                    tab === t.id
                      ? "bg-gray-700 text-white shadow"
                      : "text-gray-500 hover:text-gray-300",
                  ].join(" ")}
                >
                  {t.icon}
                  {t.label}
                </button>
              ))}
            </div>

            {/* Tab content */}
            {tab === "upload" && (
              <UploadZone onSelect={handleSelect} disabled={busy} hasImage={Boolean(file)} />
            )}
            {tab === "sample" && (
              <SampleGallery
                onSelect={(f) => { handleSelect(f); setTab("upload"); }}
                disabled={busy}
                loading={sampleLoading}
                onLoading={setSampleLoading}
              />
            )}
            {tab === "webcam" && (
              <WebcamCapture onCapture={(f) => { handleSelect(f); setTab("upload"); }} disabled={busy} />
            )}

            {/* Preview strip */}
            {previewUrl && (
              <div className="mt-4 flex items-center gap-4 p-3 rounded-xl border border-gray-700 bg-gray-800/50">
                <img
                  src={previewUrl}
                  alt="Selected leaf preview"
                  className="w-20 h-20 object-cover rounded-xl border border-gray-700 flex-shrink-0"
                />
                <div className="flex-1 min-w-0">
                  <p className="font-semibold text-sm text-gray-200 truncate">{file?.name}</p>
                  <p className="text-xs text-gray-500 mt-0.5">
                    {file ? `${(file.size / 1024).toFixed(0)} KB` : ""}
                  </p>
                  <div className="flex flex-wrap gap-2 mt-3">
                    <button
                      type="button"
                      onClick={() => void runPrediction()}
                      disabled={!canPredict}
                      className="flex items-center gap-2 px-4 py-2 rounded-xl bg-emerald-700 hover:bg-emerald-600 text-white text-sm font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                    >
                      {status === "predicting" ? (
                        <>
                          <div className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                          Analysing…
                        </>
                      ) : (
                        <>
                          <svg viewBox="0 0 20 20" width="14" height="14" fill="currentColor">
                            <path d="M10 1a9 9 0 1 0 0 18A9 9 0 0 0 10 1zm3.5 9.5-5 3A.5.5 0 0 1 8 13V7a.5.5 0 0 1 .5-.5l5 3a.5.5 0 0 1 0 .866z" />
                          </svg>
                          Analyse leaf
                        </>
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={reset}
                      disabled={busy}
                      className="px-4 py-2 rounded-xl border border-gray-600 bg-gray-800 text-gray-300 text-sm font-semibold hover:bg-gray-700 transition-colors disabled:opacity-50"
                    >
                      Clear
                    </button>
                  </div>
                </div>
              </div>
            )}

            {/* Loading indicator */}
            {status === "predicting" && (
              <div className="flex items-center gap-3 mt-4 px-4 py-3 rounded-xl bg-gray-800/70 border border-gray-700">
                <div className="w-5 h-5 border-2 border-gray-600 border-t-emerald-400 rounded-full animate-spin flex-shrink-0" />
                <p className="text-sm text-gray-400">Running inference on the server…</p>
              </div>
            )}

            {/* Error */}
            {error && (
              <div className="mt-4 flex items-start gap-3 px-4 py-3 rounded-xl bg-red-900/20 border border-red-800/40">
                <svg viewBox="0 0 20 20" width="16" height="16" fill="currentColor" className="text-red-400 flex-shrink-0 mt-0.5">
                  <path fillRule="evenodd" d="M10 18a8 8 0 1 0 0-16 8 8 0 0 0 0 16zm-1-9h2v4H9V9zm0-2h2v2H9V7z" clipRule="evenodd" />
                </svg>
                <p className="text-sm text-red-400">{error}</p>
              </div>
            )}

            {/* Tips */}
            {!file && tab === "upload" && (
              <div className="mt-5 pt-4 border-t border-gray-800">
                <p className="text-xs uppercase tracking-widest text-gray-600 font-semibold mb-3">
                  Tips for a good prediction
                </p>
                <ul className="space-y-1.5">
                  {[
                    "Fill the frame with one leaf on a plain background",
                    "Use natural light and avoid motion blur",
                    "JPEG or PNG, up to 10 MB",
                  ].map((tip) => (
                    <li key={tip} className="flex items-start gap-2 text-sm text-gray-500">
                      <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-emerald-600 flex-shrink-0" />
                      {tip}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* ── Right: Results panel ── */}
          <div className="flex flex-col gap-4">
            {/* Prediction result */}
            {prediction ? (
              <ResultCard result={prediction} clientLatencyMs={clientLatencyMs} />
            ) : (
              <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-5">
                <div className="flex items-center gap-3 mb-3">
                  <span className="text-xs font-bold uppercase tracking-widest px-3 py-1 rounded-full bg-gray-800 text-gray-500 border border-gray-700">
                    Step 2
                  </span>
                  <h2 className="text-base font-semibold text-gray-400">Prediction</h2>
                </div>
                <p className="text-sm text-gray-600">
                  Upload a leaf and press <span className="text-gray-400 font-semibold">Analyse leaf</span>. The API returns the predicted disease class, confidence score, and top-5 predictions.
                </p>
              </div>
            )}

            {/* Grad-CAM panel — shown once a file is loaded */}
            {previewUrl && (
              <GradCamPanel
                originalUrl={previewUrl}
                gradcamUrl={explanation?.gradcam_image ?? null}
                targetLayer={explanation?.target_layer ?? null}
                loading={status === "explaining"}
                error={explainError}
                onExplain={() => {
                  void (prediction ? runExplain() : runPrediction().then(() => runExplain()));
                }}
                onReset={() => setExplanation(null)}
              />
            )}

            {/* Model info */}
            <ModelInfoCard health={health} model={modelInfo} />
          </div>
        </div>

        {/* ── Footer ── */}
        <footer className="mt-10 text-center space-y-1">
          <p className="text-xs text-gray-600">
            Academic project · PlantVillage (15 classes) · PyTorch, ONNX Runtime, FastAPI, React
          </p>
          <p className="text-[11px] text-gray-500 max-w-xl mx-auto leading-relaxed">
            Scoped to 3 high-value crops (tomato, potato, pepper) within the 4 GB VRAM budget;
            the pipeline is architecture-agnostic and scales to 38 classes unchanged.
          </p>
          <p className="text-[11px] text-gray-700">
            Predictions are decision-support only. Confirm with an agronomist before treating plants.
          </p>
        </footer>
      </div>
    </div>
  );
}
