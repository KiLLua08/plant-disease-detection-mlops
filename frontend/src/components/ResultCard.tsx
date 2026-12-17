import { useEffect, useRef } from "react";
import type { PredictionResponse } from "../types";

interface ResultCardProps {
  result: PredictionResponse;
  clientLatencyMs: number | null;
}

export function humanizeClassName(raw: string): string {
  return raw.replace(/___/g, " — ").replace(/_/g, " ");
}

function confidenceLabel(confidence: number): { label: string; color: string } {
  if (confidence >= 0.9) return { label: "Very high", color: "text-emerald-400" };
  if (confidence >= 0.7) return { label: "High", color: "text-lime-400" };
  if (confidence >= 0.5) return { label: "Moderate", color: "text-yellow-400" };
  return { label: "Low", color: "text-red-400" };
}

function getSeverityColor(className: string): string {
  const lower = className.toLowerCase();
  if (lower.includes("healthy")) return "from-emerald-500 to-lime-400";
  return "from-red-500 to-orange-400";
}

interface AnimatedBarProps {
  pct: number;
  colorClass: string;
  delay?: number;
}

function AnimatedBar({ pct, colorClass, delay = 0 }: AnimatedBarProps) {
  const ref = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    if (!ref.current) return;
    const el = ref.current;
    el.style.width = "0%";
    const id = setTimeout(() => {
      el.style.transition = "width 0.65s cubic-bezier(0.4,0,0.2,1)";
      el.style.width = `${Math.max(1, pct)}%`;
    }, delay);
    return () => clearTimeout(id);
  }, [pct, delay]);

  return (
    <span
      ref={ref}
      className={`block h-full rounded-full bg-gradient-to-r ${colorClass}`}
      style={{ width: "0%" }}
    />
  );
}

export default function ResultCard({ result, clientLatencyMs }: ResultCardProps) {
  const { label: confLabel, color: confColor } = confidenceLabel(result.confidence);
  const isHealthy = result.predicted_class.toLowerCase().includes("healthy");

  return (
    <section
      className="rounded-2xl border border-gray-700 bg-gray-900/80 shadow-xl p-5"
      aria-live="polite"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-3 mb-4">
        <span className="text-xs font-bold uppercase tracking-widest px-3 py-1 rounded-full bg-emerald-900/60 text-emerald-400 border border-emerald-700/50">
          Prediction
        </span>
        <div className="flex items-center gap-3 text-xs text-gray-500">
          {clientLatencyMs !== null && (
            <span className="flex items-center gap-1">
              <svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor" className="text-sky-400">
                <path d="M8 1a7 7 0 1 0 0 14A7 7 0 0 0 8 1zm.5 3.5v4.25l3.25 1.95-.75 1.3-3.75-2.25V4.5h1.25z" />
              </svg>
              <span className="text-sky-400 font-semibold">{clientLatencyMs.toFixed(0)} ms</span>
              <span>client</span>
            </span>
          )}
          <span className="flex items-center gap-1">
            <svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor" className="text-purple-400">
              <path d="M2 3a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v2a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V3zm0 6a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v2a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V9z" />
            </svg>
            <span className="text-purple-400 font-semibold">{result.processing_time_ms.toFixed(1)} ms</span>
            <span>server</span>
          </span>
        </div>
      </div>

      {/* Disease name + status badge */}
      <div className="flex items-start gap-3 mb-4">
        <div
          className={`mt-1 flex-shrink-0 w-3 h-3 rounded-full ${isHealthy ? "bg-emerald-400" : "bg-red-400"}`}
        />
        <h2 className="text-xl font-bold text-white leading-tight">
          {humanizeClassName(result.predicted_class)}
        </h2>
      </div>

      {/* Top confidence bar */}
      <div className="mb-5">
        <div className="flex items-baseline justify-between mb-2">
          <span className={`text-3xl font-bold tabular-nums ${confColor}`}>
            {(result.confidence * 100).toFixed(1)}%
          </span>
          <span className={`text-sm font-semibold px-2 py-0.5 rounded-full bg-gray-800 ${confColor}`}>
            {confLabel} confidence
          </span>
        </div>
        <div
          className="h-3 rounded-full bg-gray-700/80 overflow-hidden"
          role="progressbar"
          aria-valuenow={Math.round(result.confidence * 100)}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <AnimatedBar
            pct={result.confidence * 100}
            colorClass={getSeverityColor(result.predicted_class)}
            delay={50}
          />
        </div>
      </div>

      {/* Top-5 predictions */}
      <div>
        <h3 className="text-xs uppercase tracking-widest text-gray-500 font-semibold mb-3">
          Top {result.top_predictions.length} predictions
        </h3>
        <ol className="space-y-2.5">
          {result.top_predictions.map((row, index) => {
            const pct = row.confidence * 100;
            const isTop = index === 0;
            return (
              <li key={row.class_name} className="grid items-center gap-2" style={{ gridTemplateColumns: "1.2rem minmax(0,1.6fr) 1fr 3.2rem" }}>
                <span className="text-xs text-gray-600 tabular-nums font-semibold">{index + 1}</span>
                <span className={`text-sm truncate ${isTop ? "font-bold text-white" : "text-gray-400"}`}>
                  {humanizeClassName(row.class_name)}
                </span>
                <div className="h-2 rounded-full bg-gray-700/80 overflow-hidden">
                  <AnimatedBar
                    pct={pct}
                    colorClass={isTop ? "from-emerald-500 to-lime-400" : "from-gray-500 to-gray-400"}
                    delay={120 + index * 70}
                  />
                </div>
                <span className="text-xs text-right tabular-nums text-gray-500">
                  {pct.toFixed(1)}%
                </span>
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
