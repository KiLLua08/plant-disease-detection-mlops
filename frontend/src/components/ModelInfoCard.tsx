import type { HealthResponse, ModelInfo } from "../types";

interface ModelInfoCardProps {
  health: HealthResponse | null;
  model: ModelInfo | null;
}

export default function ModelInfoCard({ health, model }: ModelInfoCardProps) {
  const rows: Array<[string, string]> = [
    ["Status", health ? (health.model_loaded ? "Model loaded" : "No model loaded") : "Checking…"],
    ["Architecture", model?.architecture ?? health?.architecture ?? "—"],
    ["Inference runtime", model?.backend?.toUpperCase() ?? health?.backend?.toUpperCase() ?? "—"],
    ["Classes", String(model?.num_classes ?? health?.num_classes ?? "—")],
    ["Input size", model ? `${model.image_size} × ${model.image_size}` : "—"],
    ["Device", model?.device ?? "—"],
    ["API version", health?.version ?? "—"],
  ];

  return (
    <section className="card model-card">
      <header className="card__header">
        <div>
          <span className="pill pill--soft">Model</span>
          <h3 className="card__title">Model information</h3>
        </div>
        <span
          className={`status-dot ${
            health?.model_loaded ? "status-dot--ok" : "status-dot--warn"
          }`}
          aria-hidden="true"
        />
      </header>

      <dl className="model-info">
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>

      {health?.message && <p className="alert alert--warning">{health.message}</p>}

      <p className="muted small">
        ResNet50 fine-tuned on PlantVillage (38 classes, ~54,305 images), exported
        to ONNX for fast inference. Grad-CAM uses the PyTorch checkpoint.
      </p>
    </section>
  );
}
