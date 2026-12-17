import { useEffect, useState } from "react";
import { getMetadata } from "../api";
import type { HealthResponse, MetadataResponse, ModelInfo } from "../types";

interface ModelInfoCardProps {
  health: HealthResponse | null;
  model: ModelInfo | null;
}

function MetricBadge({ label, value }: { label: string; value: number }) {
  const pct = (value * 100).toFixed(2);
  const color =
    value >= 0.98
      ? "text-emerald-400"
      : value >= 0.95
        ? "text-lime-400"
        : value >= 0.9
          ? "text-yellow-400"
          : "text-red-400";
  return (
    <div className="flex flex-col gap-1">
      <span className="text-[11px] uppercase tracking-wider text-gray-500 font-semibold">
        {label}
      </span>
      <div className="flex items-baseline gap-1.5">
        <span className={`text-lg font-bold tabular-nums ${color}`}>{pct}%</span>
      </div>
      {/* Mini progress bar */}
      <div className="h-1.5 rounded-full bg-gray-700 overflow-hidden">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${
            value >= 0.98
              ? "from-emerald-500 to-lime-400"
              : value >= 0.95
                ? "from-lime-500 to-yellow-400"
                : "from-yellow-500 to-orange-400"
          }`}
          style={{ width: `${value * 100}%`, transition: "width 0.6s ease-out" }}
        />
      </div>
    </div>
  );
}

export default function ModelInfoCard({ health, model }: ModelInfoCardProps) {
  const [metadata, setMetadata] = useState<MetadataResponse | null>(null);
  const [fetchError, setFetchError] = useState(false);

  // Fetch /model/metadata whenever the model becomes available
  useEffect(() => {
    if (!health?.model_loaded) return;
    setFetchError(false);
    getMetadata()
      .then(setMetadata)
      .catch(() => setFetchError(true));
  }, [health?.model_loaded]);

  // Prefer live metadata over the per-prediction ModelInfo stub
  const arch = metadata?.architecture ?? model?.architecture ?? health?.architecture ?? "—";
  const backend = metadata?.backend ?? model?.backend ?? health?.backend ?? "—";
  const numClasses = metadata?.num_classes ?? model?.num_classes ?? health?.num_classes ?? "—";
  const imageSize = metadata?.image_size ?? model?.image_size;
  const device = metadata?.device ?? model?.device ?? "—";
  const metrics = metadata?.validation_metrics ?? {};

  const rows: Array<[string, string]> = [
    ["Architecture", arch],
    ["Runtime", backend.toUpperCase()],
    ["Classes", String(numClasses)],
    ["Input size", imageSize ? `${imageSize} × ${imageSize}` : "—"],
    ["Device", device],
    ["API version", health?.version ?? "—"],
  ];

  const metricEntries = Object.entries(metrics).filter(([, v]) => typeof v === "number");

  return (
    <section className="rounded-2xl border border-gray-700 bg-gray-900/80 shadow-xl p-5">
      {/* Header */}
      <div className="flex items-center justify-between gap-3 mb-4">
        <div>
          <span className="text-xs font-bold uppercase tracking-widest px-3 py-1 rounded-full bg-gray-800 text-gray-400 border border-gray-700">
            Model
          </span>
          <h3 className="mt-2 text-base font-semibold text-white">Model information</h3>
        </div>
        <span
          className={`w-3 h-3 rounded-full flex-shrink-0 ${
            health?.model_loaded
              ? "bg-emerald-400 shadow-[0_0_6px_2px_rgba(52,211,153,0.4)]"
              : "bg-yellow-500"
          }`}
          aria-hidden="true"
        />
      </div>

      {/* Core info grid */}
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 mb-4">
        {rows.map(([label, value]) => (
          <div key={label}>
            <dt className="text-[11px] uppercase tracking-wider text-gray-500 font-semibold">
              {label}
            </dt>
            <dd className="mt-0.5 text-sm font-semibold text-gray-200 break-words">{value}</dd>
          </div>
        ))}
      </dl>

      {/* Validation metrics — only shown when metadata is available */}
      {metricEntries.length > 0 && (
        <>
          <div className="border-t border-gray-800 pt-4 mb-3">
            <p className="text-xs uppercase tracking-widest text-gray-500 font-semibold mb-3">
              Validation metrics (held-out test set)
            </p>
            <div className="grid grid-cols-2 gap-x-4 gap-y-3">
              {metricEntries.map(([key, val]) => (
                <MetricBadge
                  key={key}
                  label={key
                    .replace(/_/g, " ")
                    .replace(/\b\w/g, (c) => c.toUpperCase())
                    .replace("F1 Macro", "F1-Macro")}
                  value={val}
                />
              ))}
            </div>
          </div>
        </>
      )}

      {/* Fetch error — non-fatal */}
      {fetchError && (
        <p className="text-xs text-yellow-500 mt-3">
          Could not load extended metadata from <code>/model/metadata</code>.
        </p>
      )}

      {/* Warning from health */}
      {health?.message && (
        <p className="mt-3 text-sm text-yellow-300 bg-yellow-900/20 border border-yellow-700/40 rounded-xl px-4 py-2.5">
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
