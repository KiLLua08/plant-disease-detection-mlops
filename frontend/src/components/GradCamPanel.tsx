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
    <section className="rounded-2xl border border-gray-700 bg-gray-900/80 shadow-xl p-5">
      {/* Header */}
      <div className="flex items-start justify-between gap-3 mb-4">
        <div>
          <span className="text-xs font-bold uppercase tracking-widest px-3 py-1 rounded-full bg-violet-900/60 text-violet-300 border border-violet-700/50">
            Grad-CAM
          </span>
          <h3 className="mt-2 text-base font-semibold text-white">Why this prediction?</h3>
        </div>
        <div>
          {gradcamUrl ? (
            <button
              type="button"
              onClick={onReset}
              className="px-3 py-1.5 rounded-xl border border-gray-600 bg-gray-800 text-gray-300 text-sm font-semibold hover:bg-gray-700 transition-colors"
            >
              Hide
            </button>
          ) : (
            <button
              type="button"
              onClick={onExplain}
              disabled={loading}
              className="flex items-center gap-2 px-4 py-1.5 rounded-xl bg-violet-700 hover:bg-violet-600 text-white text-sm font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? (
                <>
                  <div className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Computing…
                </>
              ) : (
                <>
                  <svg viewBox="0 0 20 20" width="14" height="14" fill="currentColor">
                    <path d="M10 2a8 8 0 1 0 0 16A8 8 0 0 0 10 2zm0 2a6 6 0 1 1 0 12A6 6 0 0 1 10 4zm-1 3v4l3.5 2-.5.87L8 12.5V7h1z"/>
                  </svg>
                  Explain prediction
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Image grid */}
      <div className="grid grid-cols-2 gap-3 mb-4">
        <figure className="m-0">
          <div className="relative rounded-xl overflow-hidden border border-gray-700 aspect-square bg-gray-800">
            <img src={originalUrl} alt="Uploaded leaf" className="w-full h-full object-cover" />
          </div>
          <figcaption className="mt-1.5 text-xs text-center text-gray-500">Input image</figcaption>
        </figure>
        <figure className="m-0">
          <div className="relative rounded-xl overflow-hidden border border-gray-700 aspect-square bg-gray-800 flex items-center justify-center">
            {gradcamUrl ? (
              <img src={gradcamUrl} alt="Grad-CAM heatmap" className="w-full h-full object-cover" />
            ) : loading ? (
              <div className="flex flex-col items-center gap-2">
                <div className="w-8 h-8 border-2 border-gray-600 border-t-violet-400 rounded-full animate-spin" />
                <p className="text-xs text-gray-500">Computing heatmap…</p>
              </div>
            ) : (
              <p className="text-xs text-gray-600">No heatmap yet</p>
            )}
          </div>
          <figcaption className="mt-1.5 text-xs text-center text-gray-500">
            {targetLayer ? `Heatmap · ${targetLayer}` : "Grad-CAM heatmap"}
          </figcaption>
        </figure>
      </div>

      {error && (
        <p className="text-sm text-red-400 bg-red-900/20 border border-red-800/40 rounded-xl px-4 py-2.5 mb-3">
          {error}
        </p>
      )}

      <p className="text-xs text-gray-500 leading-relaxed">
        Red areas pushed the model toward the predicted class; blue areas pushed it away.
        Grad-CAM reads gradients at the last convolutional layer, upsampled to the input resolution.
      </p>
    </section>
  );
}
