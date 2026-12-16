import type { PredictionResponse } from "../types";

interface ResultCardProps {
  result: PredictionResponse;
}

export function humanizeClassName(raw: string): string {
  return raw.replace(/___/g, " — ").replace(/_/g, " ");
}

function confidenceLabel(confidence: number): string {
  if (confidence >= 0.9) return "Very high";
  if (confidence >= 0.7) return "High";
  if (confidence >= 0.5) return "Moderate";
  return "Low";
}

export default function ResultCard({ result }: ResultCardProps) {
  return (
    <section className="card result-card" aria-live="polite">
      <header className="card__header">
        <span className="pill pill--success">Prediction</span>
        <span className="muted tiny">{result.processing_time_ms.toFixed(0)} ms</span>
      </header>

      <h2 className="result-card__class">{humanizeClassName(result.predicted_class)}</h2>

      <div className="confidence">
        <div className="confidence__row">
          <span className="confidence__value">
            {(result.confidence * 100).toFixed(1)}%
          </span>
          <span className="pill pill--soft">{confidenceLabel(result.confidence)} confidence</span>
        </div>
        <div
          className="confidence__bar"
          role="progressbar"
          aria-valuenow={Math.round(result.confidence * 100)}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <span style={{ width: `${Math.max(2, result.confidence * 100)}%` }} />
        </div>
      </div>

      <div className="top-predictions">
        <h3>Top {result.top_predictions.length} predictions</h3>
        <ol>
          {result.top_predictions.map((row, index) => (
            <li key={row.class_name} className={index === 0 ? "is-top" : ""}>
              <span className="top-predictions__rank">{index + 1}</span>
              <span className="top-predictions__name">{humanizeClassName(row.class_name)}</span>
              <span className="top-predictions__bar">
                <span style={{ width: `${Math.max(1, row.confidence * 100)}%` }} />
              </span>
              <span className="top-predictions__value">
                {(row.confidence * 100).toFixed(1)}%
              </span>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
