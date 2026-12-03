export const MAX_FACE_SNAPSHOTS = 3;
export const MAX_FACE_ENCODED_LENGTH = 128 * 1024;

export function consentedSnapshots(consent: boolean, snapshots: string[]): string[] {
  return consent ? snapshots.filter(frame => frame.length <= MAX_FACE_ENCODED_LENGTH &&
    /^data:image\/(jpeg|png);base64,/.test(frame)).slice(0, MAX_FACE_SNAPSHOTS) : [];
}
