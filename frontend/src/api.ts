import type {
  ClassesResponse,
  ExplainResponse,
  HealthResponse,
  MetadataResponse,
  PredictionResponse,
} from "./types";

export const API_URL: string =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ??
  "http://localhost:8000";

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function readError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (body.detail) return JSON.stringify(body.detail);
  } catch {
    // fall through to status text
  }
  return response.statusText || `Request failed with status ${response.status}`;
}

async function handle<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new ApiError(await readError(response), response.status);
  }
  return (await response.json()) as T;
}

export async function getHealth(): Promise<HealthResponse> {
  return handle<HealthResponse>(await fetch(`${API_URL}/health`));
}

export async function getMetadata(): Promise<MetadataResponse> {
  return handle<MetadataResponse>(await fetch(`${API_URL}/model/metadata`));
}

/** @deprecated Use getMetadata() — kept for any legacy callers. */
export async function getClasses(): Promise<ClassesResponse> {
  return handle<ClassesResponse>(await fetch(`${API_URL}/classes`));
}

export async function predict(file: File, topK = 5): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  return handle<PredictionResponse>(
    await fetch(`${API_URL}/predict?top_k=${topK}`, { method: "POST", body: form }),
  );
}

export async function predictWithExplanation(
  file: File,
  topK = 5,
): Promise<ExplainResponse> {
  const form = new FormData();
  form.append("file", file);
  return handle<ExplainResponse>(
    await fetch(`${API_URL}/predict/visualize?top_k=${topK}`, {
      method: "POST",
      body: form,
    }),
  );
}

/** Fetch a sample image URL and convert it to a File object */
export async function urlToFile(url: string, filename: string): Promise<File> {
  const response = await fetch(url);
  const blob = await response.blob();
  const ext = blob.type.split("/")[1] ?? "jpg";
  return new File([blob], `${filename}.${ext}`, { type: blob.type });
}
