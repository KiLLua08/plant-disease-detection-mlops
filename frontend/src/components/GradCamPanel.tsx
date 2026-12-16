interface GradCamPanelProps {
  originalUrl: string;
  gradcamUrl: string | null;
  targetLayer: string | null;
  loading: boolean;
  error: string | null;
  onExplain: () => void;
  onReset: () => void;
}

export default function GradCamPanel({
  originalUrl,
  gradcamUrl,
  targetLayer,
  loading,
  error,
  onExplain,
  onReset,
}: GradCamPanelProps) {
  return (
    <section className="card gradcam-card">
      <header className="card__header">
        <div>
          <span className="pill pill--accent">Grad-CAM</span>
          <h3 className="card__title">Why this prediction?</h3>
        </div>
        <div className="card__actions">
          {gradcamUrl ? (
            <button type="button" className="button button--ghost" onClick={onReset}>
              Hide
            </button>
          ) : (
            <button
              type="button"
              className="button button--primary"
              onClick={onExplain}
              disabled={loading}
            >
              {loading ? "Computing…" : "Explain prediction"}
            </button>
          )}
        </div>
      </header>

      <div className="gradcam-grid">
        <figure>
          <img src={originalUrl} alt="Uploaded leaf" />
          <figcaption>Input image</figcaption>
        </figure>
        <figure className={gradcamUrl ? "" : "gradcam-grid__placeholder"}>
          {gradcamUrl ? (
            <img src={gradcamUrl} alt="Grad-CAM heatmap over the leaf" />
          ) : (
            <div className="placeholder">
              {loading ? (
                <div className="spinner" aria-label="Computing Grad-CAM" />
              ) : (
                <p>No heatmap yet</p>
              )}
            </div>
          )}
          <figcaption>
            {targetLayer ? `Heatmap · ${targetLayer}` : "Heatmap"}
          </figcaption>
        </figure>
      </div>

      {error && <p className="alert alert--error">{error}</p>}

      <p className="muted small">
        Red areas pushed the model towards the predicted class, blue areas pushed
        it away. Grad-CAM reads the gradients at the last convolutional layer, so
        the map has a low resolution and is upsampled to the image size.
      </p>
    </section>
  );
}
