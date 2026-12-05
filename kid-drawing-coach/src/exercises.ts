import type { AttemptHistoryItem } from './types';

export type Exercise = { type: 'LETTER' | 'SHAPE'; label: string };
export const letters: Exercise[] = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'].map(label => ({ type: 'LETTER', label }));
export const shapes: Exercise[] = ['CIRCLE', 'SQUARE', 'TRIANGLE', 'STAR'].map(label => ({ type: 'SHAPE', label }));
export const exercises = [...letters, ...shapes];
export const DAILY_GOAL = 5;

export const exerciseName = ({ type, label }: Exercise) => type === 'LETTER' ? label : label[0] + label.slice(1).toLowerCase();
export const exerciseKey = ({ type, label }: Exercise) => `${type}:${label.toUpperCase()}`;
export const attemptKey = (attempt: AttemptHistoryItem) => `${attempt.item_type.toUpperCase()}:${attempt.item_label.toUpperCase()}`;
export const isCurrent = (attempt: AttemptHistoryItem) => attempt.scoring_version === 'geometry-v1';

export function exerciseProgress(history: AttemptHistoryItem[]) {
  const recent = new Map<string, AttemptHistoryItem[]>();
  for (const attempt of history) {
    if (!isCurrent(attempt)) continue;
    const key = attemptKey(attempt);
    const list = recent.get(key) ?? [];
    if (list.length < 3) recent.set(key, [...list, attempt]);
  }
  const mastered = new Set([...recent].filter(([, rows]) => rows.filter(row => row.success).length >= 2).map(([key]) => key));
  return { recent, mastered };
}

export function nextPractice(history: AttemptHistoryItem[]) {
  const { recent, mastered } = exerciseProgress(history);
  const last = history.find(isCurrent);
  const lastExercise = last && exercises.find(item => exerciseKey(item) === attemptKey(last));
  if (lastExercise && !mastered.has(exerciseKey(lastExercise))) {
    return { exercise: lastExercise, reason: 'Keep practicing your last challenge.' };
  }
  const next = exercises.find(item => !recent.has(exerciseKey(item))) ?? exercises.find(item => !mastered.has(exerciseKey(item)));
  return {
    exercise: next ?? letters[0],
    reason: !recent.size ? 'Start with A and draw your first lines.' :
      next ? (recent.has(exerciseKey(next)) ? 'Revisit a challenge as you build mastery.' : 'Try a challenge you haven’t practiced yet.') :
        'You’ve mastered every challenge. Pick a favorite to practice again.',
  };
}

export function adjacentExercise(exercise: Exercise, direction: number) {
  const group = exercise.type === 'LETTER' ? letters : shapes;
  const index = group.findIndex(item => item.label === exercise.label);
  return group[(index + direction + group.length) % group.length];
}
