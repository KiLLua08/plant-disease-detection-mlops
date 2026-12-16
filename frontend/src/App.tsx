import { useCallback, useEffect, useMemo, useState } from "react";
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
import UploadZone from "./components/UploadZone";
import type { ExplainResponse, HealthResponse, PredictionResponse } from "./types";

type Status = "idle" | "predicting" | "explaining";

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [explainError, setExplainError] = useState<string | null>(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch((err: unknown) =>
        setHealthError(err instanceof Error ? err.message : "Cannot reach the API"),
      );
  }, []);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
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
  }, []);

  const handleSelect = useCallback((selected: File) => {
    setFile(selected);
    setPrediction(null);
    setExplanation(null);
    setError(null);
    setExplainError(null);
    setStatus("idle");
  }, []);

  const runPrediction = useCallback(async () => {
    if (!file) return;
    setStatus("predicting");
    setError(null);
    setExplanation(null);
    try {
      const result = await predict(file);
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
    try {
      const result = await predictWithExplanation(file);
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
    try {
      return new URL(API_URL).host;
    } catch {
      return API_URL;
    }
  }, []);

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <span className="brand__mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" width="26" height="26">
              <path
                d="M23 8c-7 0-13 3.6-13 10.2 0 2.1.8 4 2.2 5.2C16.5 19 20 16 24.6 14.4c-3.6 3.2-6.3 6.3-8.1 9.2 1 .4 2 .6 3.1.6C25 24.2 26 16.4 25.4 9.2c-.7-.8-1.5-1.2-2.4-1.2Z"
                fill="currentColor"
              />
            </svg>
          </span>
          <div>
            <p className="brand__name">LeafScan</p>
            <p className="brand__tag">Plant disease detection · ResNet50 + Grad-CAM</p>
          </div>
        </div>
        <div className={`api-status ${health?.model_loaded ? "api-status--ok" : "api-status--warn"}`}>
          <span className="status-dot" aria-hidden="true" />
          {healthError
            ? "API offline"
            : health
              ? health.model_loaded
                ? "API ready"
                : "API ready · no model"
              : "Checking API…"}
        </div>
      </header>

      <main className="layout">
        <section className="card upload-card">
          <header className="card__header">
            <div>
              <span className="pill pill--success">Step 1</span>
              <h1 className="card__title">Upload a leaf photo</h1>
            </div>
          </header>

          <UploadZone onSelect={handleSelect} disabled={busy} hasImage={Boolean(file)} />

          {previewUrl && (
            <div className="preview">
              <img src={previewUrl} alt="Selected leaf preview" />
              <div className="preview__meta">
                <p className="preview__name">{file?.name}</p>
                <p className="muted tiny">
                  {file ? `${(file.size / 1024).toFixed(0)} KB` : ""}
                </p>
                <div className="preview__actions">
                  <button
                    type="button"
                    className="button button--primary"
                    onClick={runPrediction}
                    disabled={!canPredict}
                  >
                    {status === "predicting" ? "Analysing…" : "Analyse leaf"}
                  </button>
                  <button type="button" className="button button--ghost" onClick={reset} disabled={busy}>
                    Clear
                  </button>
                </div>
              </div>
            </div>
          )}

          {status === "predicting" && (
            <div className="loading-row">
              <div className="spinner" aria-label="Running inference" />
              <p className="muted small">Running inference on the server…</p>
            </div>
          )}

          {error && (
            <p className="alert alert--error">
              {error}
              {healthError ? ` (API at ${apiHost})` : ""}
            </p>
          )}

          {!file && (
            <div className="tips">
              <h2>Tips for a good prediction</h2>
              <ul>
                <li>Fill the frame with one leaf, on a plain background.</li>
                <li>Use natural light and avoid blur.</li>
                <li>JPEG or PNG, up to 10 MB.</li>
              </ul>
            </div>
          )}
        </section>

        <div className="stack">
          {prediction ? (
            <ResultCard result={prediction} />
          ) : (
            <section className="card empty-card">
              <span className="pill pill--soft">Step 2</span>
              <h2 className="card__title">Prediction</h2>
              <p className="muted">
                Upload a leaf and press <strong>Analyse leaf</strong>. The API
                returns the predicted class, the confidence score and the top 5
                classes.
              </p>
            </section>
          )}

          {previewUrl && (
            <GradCamPanel
              originalUrl={previewUrl}
              gradcamUrl={explanation?.gradcam_image ?? null}
              targetLayer={explanation?.target_layer ?? null}
              loading={status === "explaining"}
              error={explainError}
              onExplain={() => {
                void (prediction ? runExplain() : runPrediction().then(runExplain));
              }}
              onReset={() => setExplanation(null)}
            />
          )}

          <ModelInfoCard health={health} model={modelInfo} />
        </div>
      </main>

      <footer className="footer">
        <p>
          Academic project · PlantVillage (38 classes) · PyTorch, ONNX Runtime,
          FastAPI, React
        </p>
        <p className="muted tiny">
          Predictions are decision support only. Confirm with an agronomist before
          treating plants.
        </p>
      </footer>
    </div>
  );
}
