import type { TrajectoryPoint } from './types';

export type LabDrawing = {
  item_type: 'LETTER' | 'SHAPE';
  item_label: string;
  source: 'reference' | 'trajectory';
  trajectory?: TrajectoryPoint[];
  canvas_width: number;
  canvas_height: number;
};
export type SaliencyMode = 'none' | 'predicted' | 'target' | 'both';
export type ModelStatus = {
  loaded: boolean;
  checkpoint_filename: string;
  model_version: number | null;
  preprocessing_version: number;
  device: string | null;
  num_classes: number;
  evaluation_artifacts_available: boolean;
  initialization_error: string | null;
};
export type Checkpoint = {
  status: 'available' | 'missing' | 'incompatible';
  preprocessing_version: number;
  architecture_version?: number;
  filename?: string;
  sha256?: string;
  best_epoch?: number;
  training_protocol?: string;
  dataset_version?: number;
  seed?: number;
  training_torch?: string;
  validation_macro_f1?: number;
};
export type Layer = {
  name: string; type: string; input_shape: number[]; output_shape: number[];
  parameters: number; explanation: string;
};
export type Prediction = { label: string; confidence: number };
export type Activation = { shape: number[]; min: number; max: number } & (
  { kind: 'maps'; values_base64: string } |
  { kind: 'vector'; mean: number; nonzero: number; strongest: { index: number; value: number }[] }
);
export type Inspection = {
  architecture: { name: string; version: number; parameters: number; layers: Layer[] };
  checkpoint: Checkpoint;
  input: { image: string; shape: number[]; pixels_base64: string; pixel_divisor: number };
  original: string; geometric_overlay: string | null; target: string; reason: string | null;
  inspection: {
    activation: Activation | null; top_five: Prediction[]; target_confidence: number | null;
    saliency: Partial<Record<'predicted' | 'target', { label: string; image: string; max_abs_gradient: number }>>;
  } | null;
};
export type Perturbation = Record<'rotation' | 'translate_x' | 'translate_y' | 'scale' | 'jitter' | 'missing' | 'deformation' | 'seed', number>;
export type ComparisonSide = {
  image: string; overlay: string | null; quality: number; structure: number; completeness: number;
  points: number; prediction: Prediction | null; target_confidence: number | null;
};
export type Comparison = {
  original: ComparisonSide; perturbed: ComparisonSide; checkpoint: Checkpoint; seed: number; target: string;
  delta: Record<'quality' | 'structure' | 'completeness' | 'target_confidence' | 'top_confidence', number | null>;
  changes: { clipped_points: number; removed_points: number };
};
type Metrics = { samples: number; accuracy: number; macro_f1: number; balanced_accuracy?: number; weighted_f1?: number };
export type Evaluation = { status: 'unavailable'; reason: string } | {
  status: 'available'; checkpoint_match: boolean | null; active_checkpoint: Checkpoint; plots: string[];
  metrics: { protocol: 'full' | 'smoke'; overall: Metrics; letters?: Metrics; shapes?: Metrics; test_source?: string;
    checkpoint_sha256?: string; validation_selection?: { epoch?: number; macro_f1?: number };
    calibration?: { expected_calibration_error: number; multiclass_brier: number; negative_log_likelihood: number };
    confusion_matrix?: number[][]; class_order?: string[];
  };
  history: { epoch: number; learning_rate?: number; train?: { loss: number }; validation?: { loss: number; macro_f1: number } }[];
  per_class: { class: string; support: number; precision: number; recall: number; f1: number }[];
  robustness: { source?: string; severity_levels?: ({ corruption: string; level: string } & Metrics)[];
    rejection_challenges?: Record<string, { samples: number; false_accept_rate: number }>;
  } | null;
};
