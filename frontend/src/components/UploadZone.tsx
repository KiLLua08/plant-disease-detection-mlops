import { useCallback, useRef, useState } from "react";

interface UploadZoneProps {
  onSelect: (file: File) => void;
  disabled?: boolean;
  hasImage: boolean;
}

const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/bmp"];

export default function UploadZone({ onSelect, disabled, hasImage }: UploadZoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [hint, setHint] = useState<string | null>(null);

  const pick = useCallback(
    (file: File | undefined) => {
      if (!file) return;
      if (!ACCEPTED.includes(file.type)) {
        setHint("Please choose a JPEG, PNG, WEBP or BMP image.");
        return;
      }
      setHint(null);
      onSelect(file);
    },
    [onSelect],
  );

  return (
    <div
      className={[
        "relative flex flex-col items-center justify-center gap-3",
        "border-2 border-dashed rounded-2xl p-8 text-center cursor-pointer select-none",
        "transition-all duration-150",
        dragging
          ? "border-emerald-400 bg-emerald-900/30 scale-[1.01]"
          : "border-gray-600 hover:border-emerald-500 bg-gray-800/50 hover:bg-gray-800",
        disabled ? "opacity-50 pointer-events-none" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      onDragOver={(e) => { e.preventDefault(); if (!disabled) setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => { e.preventDefault(); setDragging(false); if (!disabled) pick(e.dataTransfer.files?.[0]); }}
      onClick={() => !disabled && inputRef.current?.click()}
      role="button"
      tabIndex={0}
      aria-label="Upload a leaf image"
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          if (!disabled) inputRef.current?.click();
        }
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED.join(",")}
        hidden
        onChange={(e) => pick(e.target.files?.[0])}
      />
      {/* Upload icon */}
      <div className="flex items-center justify-center w-14 h-14 rounded-full bg-emerald-900/60 text-emerald-400">
        <svg viewBox="0 0 24 24" width="28" height="28" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
        </svg>
      </div>
      <p className="font-semibold text-gray-200">
        {hasImage ? "Choose a different image" : "Drop a leaf photo here"}
      </p>
      <p className="text-sm text-gray-400">or click to browse · JPEG, PNG, WEBP · max 10 MB</p>
      {hint && <p className="text-sm text-red-400 mt-1">{hint}</p>}
    </div>
  );
}
