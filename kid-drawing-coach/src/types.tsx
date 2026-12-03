// src/types.ts

export type TrajectoryPoint = {
  x: number;
  y: number;
  t: number;
  stroke_id?: number | null;
};

export const DRAWING_CANVAS = { canvas_width: 500, canvas_height: 300 };
export type TrackingState = 'permission' | 'permission_denied' | 'initializing' | 'ready' | 'tracked'
  | 'lost' | 'pointer' | 'unavailable' | 'interrupted' | 'stopped' | 'completed';
export type TrackingEvent = { t: number; state: TrackingState; during_stroke?: boolean };
export type InputMode = 'camera' | 'pointer' | 'mouse' | 'touch' | 'pen';
export type Recommendation = { code: string; message: string; evidence: Record<string, number | string> };

export interface InteractionResult {
  version: string;
  score: number | null;
  category: 'unavailable' | 'low' | 'moderate' | 'high';
  components: Record<string, number | null>;
  evidence_coverage: number;
  available_signals: string[];
  unavailable_signals: string[];
  contributing_factors: string[];
  metrics: Record<string, number | null>;
  tracking_status: 'observed' | 'limited' | 'unavailable' | 'not_applicable' | 'unknown';
  camera_state?: TrackingState | null;
  input_mode?: InputMode | 'mixed' | null;
  input_modes?: InputMode[] | null;
  unavailable_reasons?: Record<string, string>;
  recommendations: Recommendation[];
}

export interface PracticeInsights {
  scoring_version: string;
  comparable_attempts: number;
  recent_quality: number | null;
  recognition_success_rate: number | null;
  average_corrections: number | null;
  common_errors: { code: string; count: number }[];
  recurring_difficulties: { item_type: string; label: string; code: string; count: number; attempts: number }[];
  item_trends: { item_type: string; label: string; attempts: number; quality_change: number | null; difficulty_change: number | null }[];
  tracking_attempts: number;
  tracking_issue_attempts: number;
  recommendations: Recommendation[];
}

export interface StudentInsightsResponse {
  avg_score: number;
  practice?: PracticeInsights;
  gamification: { level: number; stars: number; badges: string[]; today_attempts: number };
}

export interface AttemptCreatePayload {
  user_name: string;
  user_age: number | null;
  item_type: 'LETTER' | 'SHAPE';
  item_label: string;
  started_at: string;
  ended_at: string;
  num_corrections: number;
  num_undos: number;
  face_mood: string | null;
  drawing_base64: string | null;
  face_snapshots: string[];
  face_expression_consent?: boolean;
  interaction_input?: {
    corrections: number; undos: number; restarts: number;
    tracking_events: TrackingEvent[]; input_mode: InputMode | 'mixed' | null;
    input_modes?: InputMode[]; tracking_events_complete?: boolean;
  };
  trajectory: TrajectoryPoint[];
  canvas_width?: number;
  canvas_height?: number;
}

export interface AttemptResponse {
  recognition?: { predicted_label: string; predicted_confidence: number; target_confidence: number } | null;
  id: number;
  score: number;
  success: boolean;
  predicted_mood: string | null;
  stress_level: number;
  coach_comment: string | null;
  evaluation?: DrawingAssessment;
  interaction?: InteractionResult;
  experimental_expression?: string | null;
}

export type ScoringDimension = 'structural_similarity' | 'stroke_completeness' |
  'proportion_accuracy' | 'stroke_smoothness' | 'excess_ink_control';

export interface DrawingAssessment {
  scoring_version: string;
  target_type: string;
  target_label: string;
  status: 'correct' | 'incorrect' | 'uncertain';
  predicted_label: string | null;
  predicted_confidence: number | null;
  target_confidence: number | null;
  quality: number;
  components: Record<ScoringDimension, number>;
  metrics: Record<string, number>;
  errors: { code: string; message: string; region: string | null; coverage: number | null }[];
  original_image: string;
  reference_image: string | null;
  overlay_image: string | null;
}

export interface SummaryStats {
  total_attempts: number;
  total_time_seconds: number;
  avg_score: number;
  success_rate: number;
  mood_counts: Record<string, number>;
}

export interface ProgressPoint {
  date: string;
  avg_score: number;
  total_attempts: number;
  total_time_seconds: number;
  avg_stress_level: number;
  comparable_avg_score?: number | null;
  comparable_attempts?: number;
  avg_interaction_difficulty?: number | null;
}

export interface ProgressStats {
  points: ProgressPoint[];
}

export interface ItemStats {
  item_type: string;
  label: string;
  attempts: number;
  avg_score: number;
  success_rate: number;
  avg_duration_seconds: number;
  avg_stress_level: number;
}

export interface ItemsStatsResponse {
  items: ItemStats[];
}

export interface UserSummary {
  name: string;
  age: number | null;
  created_at: string;
  total_attempts: number;
  avg_score: number;
  avg_stress_level: number;
  last_attempt_at: string | null;
  comparable_avg_score?: number | null;
}

export interface AttemptHistoryItem {
  id: number;
  user_name: string;
  item_type: string;
  item_label: string;
  started_at: string;
  ended_at: string;
  duration_seconds: number;
  score: number;
  success: boolean;
  predicted_mood: string | null;
  stress_level: number;
  scoring_version?: string;
  interaction?: InteractionResult | null;
}
