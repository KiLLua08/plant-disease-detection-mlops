import { useCallback, useRef, useState } from "react";
import Webcam from "react-webcam";

interface WebcamCaptureProps {
  onCapture: (file: File) => void;
  disabled?: boolean;
}

export default function WebcamCapture({ onCapture, disabled }: WebcamCaptureProps) {
  const webcamRef = useRef<Webcam>(null);
  const [open, setOpen] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const capture = useCallback(() => {
    const imageSrc = webcamRef.current?.getScreenshot();
    if (!imageSrc) return;
    // Convert base64 data URL to File
    const arr = imageSrc.split(",");
    const mime = arr[0].match(/:(.*?);/)?.[1] ?? "image/jpeg";
    const bstr = atob(arr[1]);
    const n = bstr.length;
    const u8arr = new Uint8Array(n);
    for (let i = 0; i < n; i++) u8arr[i] = bstr.charCodeAt(i);
    const file = new File([u8arr], "webcam-capture.jpg", { type: mime });
    onCapture(file);
    setOpen(false);
  }, [onCapture]);

  if (!open) {
    return (
      <button
        type="button"
        onClick={() => { setCameraError(null); setOpen(true); }}
        disabled={disabled}
        className="flex items-center gap-2 px-4 py-2.5 rounded-xl border border-gray-600 bg-gray-800 text-gray-300 text-sm font-semibold hover:bg-gray-700 hover:border-emerald-500 hover:text-emerald-400 transition-all duration-150 disabled:opacity-50 disabled:cursor-not-allowed"
      >
        {/* Camera icon */}
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
          <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
          <circle cx="12" cy="13" r="4" />
        </svg>
        Use Webcam
      </button>
    );
  }

  return (
    <div className="rounded-2xl overflow-hidden border border-gray-700 bg-gray-900">
      {cameraError ? (
        <div className="p-6 text-center">
          <p className="text-red-400 text-sm mb-3">{cameraError}</p>
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="px-4 py-2 rounded-xl bg-gray-700 text-gray-300 text-sm font-semibold hover:bg-gray-600 transition-colors"
          >
            Close
          </button>
        </div>
      ) : (
        <>
          <Webcam
            ref={webcamRef}
            audio={false}
            screenshotFormat="image/jpeg"
            videoConstraints={{ facingMode: "environment", width: 640, height: 480 }}
            onUserMediaError={(err) => {
              const msg = err instanceof Error ? err.message : String(err);
              setCameraError(`Camera unavailable: ${msg}`);
            }}
            className="w-full block"
          />
          <div className="flex items-center justify-between gap-3 p-3 bg-gray-900">
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="px-4 py-2 rounded-xl border border-gray-600 bg-gray-800 text-gray-300 text-sm font-semibold hover:bg-gray-700 transition-colors"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={capture}
              className="flex items-center gap-2 px-5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-semibold transition-colors"
            >
              <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor">
                <circle cx="12" cy="12" r="8" />
              </svg>
              Capture
            </button>
          </div>
        </>
      )}
    </div>
  );
}
