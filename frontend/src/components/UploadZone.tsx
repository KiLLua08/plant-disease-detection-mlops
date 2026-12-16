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
      className={`upload-zone${dragging ? " upload-zone--active" : ""}${
        disabled ? " upload-zone--disabled" : ""
      }`}
      onDragOver={(event) => {
        event.preventDefault();
        if (!disabled) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        if (!disabled) pick(event.dataTransfer.files?.[0]);
      }}
      onClick={() => !disabled && inputRef.current?.click()}
      role="button"
      tabIndex={0}
      aria-label="Upload a leaf image"
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          if (!disabled) inputRef.current?.click();
        }
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED.join(",")}
        hidden
        onChange={(event) => pick(event.target.files?.[0])}
      />
      <div className="upload-zone__icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor">
          <path
            d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"
            strokeWidth="1.7"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </div>
      <p className="upload-zone__title">
        {hasImage ? "Choose a different leaf image" : "Drop a leaf photo here"}
      </p>
      <p className="upload-zone__subtitle">or click to browse · JPEG, PNG, WEBP, BMP · max 10 MB</p>
      {hint && <p className="upload-zone__hint">{hint}</p>}
    </div>
  );
}
