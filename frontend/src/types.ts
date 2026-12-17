export interface ClassPrediction {
  class_name: string;
  confidence: number;
}

export interface ModelInfo {
  architecture: string;
  backend: "onnx" | "torch";
  num_classes: number;
  image_size: number;
  device: string;
}

export interface PredictionResponse {
  predicted_class: string;
  class_index: number;
  confidence: number;
  top_predictions: ClassPrediction[];
  model: ModelInfo;
  processing_time_ms: number;
}

export interface PredictionSummary {
  predicted_class: string;
  class_index: number;
  confidence: number;
  top_predictions: ClassPrediction[];
}

export interface ExplainResponse {
  prediction: PredictionSummary;
  gradcam_image: string;
  target_layer: string;
  model: ModelInfo;
  processing_time_ms: number;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  model_loaded: boolean;
  backend: string | null;
  architecture: string | null;
  num_classes: number | null;
  version: string;
  message: string | null;
}

export interface MetadataResponse {
  name: string;
  architecture: string;
  backend: string;
  num_classes: number;
  image_size: number;
  device: string;
  class_names: string[];
  validation_metrics: Record<string, number>;
}

export interface ClassesResponse {
  num_classes: number;
  class_names: string[];
}

export interface SampleImage {
  id: string;
  label: string;
  url: string;
  hint: string;
}
