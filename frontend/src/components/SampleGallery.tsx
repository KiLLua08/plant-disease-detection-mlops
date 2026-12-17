import type { SampleImage } from "../types";

const SAMPLES: SampleImage[] = [
  {
    id: "healthy-tomato",
    label: "Healthy Tomato",
    url: "https://images.unsplash.com/photo-1591857177580-dc82b9ac4e10?w=400",
    hint: "Healthy",
  },
  {
    id: "late-blight",
    label: "Tomato Late Blight",
    url: "https://images.unsplash.com/photo-1598257006458-087169a1f08d?w=400",
    hint: "Diseased",
  },
  {
    id: "pepper-leaf",
    label: "Pepper Leaf",
    url: "https://images.unsplash.com/photo-1615484477778-ca3b77940c25?w=400",
    hint: "Test",
  },
  {
    id: "apple-leaf",
    label: "Apple Leaf",
    url: "https://images.unsplash.com/photo-1570913149827-d2ac84ab3f9a?w=400",
    hint: "Test",
  },
];

interface SampleGalleryProps {
  onSelect: (file: File) => void;
  disabled?: boolean;
  loading: string | null; // id of sample being fetched
  onLoading: (id: string | null) => void;
}

export default function SampleGallery({ onSelect, disabled, loading, onLoading }: SampleGalleryProps) {
  async function handleSample(sample: SampleImage) {
    if (disabled || loading) return;
    onLoading(sample.id);
    try {
      const res = await fetch(sample.url);
      const blob = await res.blob();
      const ext = blob.type.split("/")[1] ?? "jpg";
      const file = new File([blob], `${sample.id}.${ext}`, { type: blob.type });
      onSelect(file);
    } catch {
      // silently fail — user sees nothing loaded
    } finally {
      onLoading(null);
    }
  }

  return (
    <div>
      <p className="text-xs uppercase tracking-widest text-gray-500 font-semibold mb-3">
        Sample Gallery — click to test in one click
      </p>
      <div className="grid grid-cols-4 gap-2">
        {SAMPLES.map((s) => (
          <button
            key={s.id}
            type="button"
            onClick={() => void handleSample(s)}
            disabled={!!disabled || !!loading}
            className="group relative rounded-xl overflow-hidden border-2 border-transparent hover:border-emerald-500 focus:border-emerald-500 focus:outline-none transition-all duration-150 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <img
              src={s.url}
              alt={s.label}
              className="w-full aspect-square object-cover"
              loading="lazy"
            />
            {/* Overlay */}
            <div className="absolute inset-0 bg-gradient-to-t from-black/70 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity duration-150" />
            <div className="absolute bottom-0 left-0 right-0 p-2 opacity-0 group-hover:opacity-100 transition-opacity duration-150">
              <p className="text-white text-xs font-semibold leading-tight truncate">{s.label}</p>
            </div>
            {/* Loading spinner */}
            {loading === s.id && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/50 rounded-xl">
                <div className="w-6 h-6 border-2 border-gray-400 border-t-emerald-400 rounded-full animate-spin" />
              </div>
            )}
            {/* Hint badge */}
            <span className={[
              "absolute top-1.5 right-1.5 text-[10px] font-bold px-1.5 py-0.5 rounded-full",
              s.hint === "Healthy" ? "bg-emerald-500/90 text-white" :
              s.hint === "Diseased" ? "bg-red-500/90 text-white" :
              "bg-gray-700/90 text-gray-200"
            ].join(" ")}>
              {s.hint}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
