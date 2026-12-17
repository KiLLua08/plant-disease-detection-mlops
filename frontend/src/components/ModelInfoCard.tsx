import type { HealthResponse, ModelInfo } from "../types";

interface ModelInfoCardProps {
  health: HealthResponse | null;
  model: ModelInfo | null;
}

export default function ModelInfoCard({ health, model }: ModelInfoCardProps) {
  const rows: Array<[string, string]> = [
    ["Status", health ? (health.model_loaded ? "Model loaded" : "No model") : "Checking…"],
    ["Architecture", model?.architecture ?? health?.architecture ?? "—"],
    ["Runtime", model?.backend?.toUpperCase() ?? health?.backend?.toUpperCase() ?? "—"],
    ["Classes", String(model?.num_classes ?? health?.num_classes ?? "—")],
    ["Input size", model ? `${model.image_size} × ${model.image_size}` : "—"],
    ["Device", model?.device ?? "—"],
    ["Version", health?.version ?? "—"],
  ];

  return (
    <section className="rounded-2xl border border-gray-700 bg-gray-900/80 shadow-xl p-5">
      <div className="flex items-center justify-between gap-3 mb-4">
        <div>
          <span className="text-xs font-bold uppercase tracking-widest px-3 py-1 rounded-full bg-gray-800 text-gray-400 border border-gray-700">
            Model
          </span>
          <h3 className="mt-2 text-base font-semibold text-white">Model information</h3>
        </div>
        <span
          className={`w-3 h-3 rounded-full ${health?.model_loaded ? "bg-emerald-400 shadow-[0_0_6px_2px_rgba(52,211,153,0.4)]" : "bg-yellow-500"}`}
          aria-hidden="true"
        />
      </div>

      <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt className="text-[11px] uppercase tracking-wider text-gray-500 font-semibold">{label}</dt>
            <dd className="mt-0.5 text-sm font-semibold text-gray-200 break-words">{value}</dd>
          </div>
        ))}
      </dl>

      {health?.message && (
        <p className="mt-4 text-sm text-yellow-300 bg-yellow-900/20 border border-yellow-700/40 rounded-xl px-4 py-2.5">
          {health.message}
        </p>
      )}

      <p className="mt-4 text-xs text-gray-600 leading-relaxed">
        ResNet50 fine-tuned on PlantVillage, exported to ONNX for fast inference.
        Grad-CAM uses the PyTorch checkpoint.
      </p>
    </section>
  );
}
