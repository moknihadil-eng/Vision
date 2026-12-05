// src/api.ts
import type {
  AttemptCreatePayload,
  AttemptResponse,
  SummaryStats,
  ProgressStats,
  ItemsStatsResponse,
  UserSummary,
  AttemptHistoryItem,
  StudentInsightsResponse,
} from './types';
import { consentedSnapshots } from './drawing/captureConsent';
import type { Comparison, Evaluation, Inspection, LabDrawing, ModelStatus, Perturbation, SaliencyMode } from './visionLabTypes';

const API_BASE = (import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000').replace(/\/$/, '');

export async function getModelStatus(signal: AbortSignal) {
  return handleResponse<ModelStatus>(await fetch(`${API_BASE}/api/model/status`, { signal }));
}

async function labPost<T>(action: 'inspect' | 'compare', payload: object): Promise<T> {
  const res = await fetch(`${API_BASE}/api/vision/${action}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === 'string' ? body.detail : body.detail?.[0]?.msg;
    throw new Error(detail ?? `Vision Lab request failed (${res.status}).`);
  }
  return res.json() as Promise<T>;
}

export function inspectDrawing(drawing: LabDrawing, layer: string, saliency: SaliencyMode) {
  return labPost<Inspection>('inspect', { ...drawing, layer, saliency });
}

export function compareDrawings(drawing: LabDrawing, perturbation: Perturbation) {
  return labPost<Comparison>('compare', { ...drawing, perturbation });
}

export async function getVisionEvaluation() {
  return handleResponse<Evaluation>(await fetch(`${API_BASE}/api/vision/evaluation`));
}

export const visionPlotUrl = (name: string) => `${API_BASE}/api/vision/evaluation/plot/${encodeURIComponent(name)}`;

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API error ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export async function createAttempt(
  payload: AttemptCreatePayload
): Promise<AttemptResponse> {
  const res = await fetch(`${API_BASE}/api/attempts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      ...payload,
      face_snapshots: consentedSnapshots(payload.face_expression_consent === true, payload.face_snapshots),
    }),
  });
  return handleResponse<AttemptResponse>(res);
}

export async function getStudentInsights(userName: string): Promise<StudentInsightsResponse | null> {
  const url = new URL(`${API_BASE}/api/insights/student`);
  url.searchParams.set('user_name', userName);
  const response = await fetch(url);
  return response.status === 404 ? null : handleResponse<StudentInsightsResponse>(response);
}

export async function getFeatures() {
  return handleResponse<{ experimental_expression: boolean }>(await fetch(`${API_BASE}/api/features`));
}

export async function getSummary(userName?: string): Promise<SummaryStats> {
  const url = new URL(`${API_BASE}/api/stats/summary`);
  if (userName) url.searchParams.set('user_name', userName);
  const res = await fetch(url.toString());
  return handleResponse<SummaryStats>(res);
}

export async function getProgress(userName?: string): Promise<ProgressStats> {
  const url = new URL(`${API_BASE}/api/stats/progress`);
  if (userName) url.searchParams.set('user_name', userName);
  const res = await fetch(url.toString());
  return handleResponse<ProgressStats>(res);
}

export async function getItemStats(userName?: string): Promise<ItemsStatsResponse> {
  const url = new URL(`${API_BASE}/api/stats/by-item`);
  if (userName) url.searchParams.set('user_name', userName);
  const res = await fetch(url.toString());
  return handleResponse<ItemsStatsResponse>(res);
}

export async function getUsersWithStats(): Promise<UserSummary[]> {
  const res = await fetch(`${API_BASE}/api/users/with-stats`);
  return handleResponse<UserSummary[]>(res);
}

export async function getAttemptsHistory(
  userName?: string
): Promise<AttemptHistoryItem[]> {
  const url = new URL(`${API_BASE}/api/attempts/history`);
  if (userName) url.searchParams.set('user_name', userName);
  const res = await fetch(url.toString());
  return handleResponse<AttemptHistoryItem[]>(res);
}
