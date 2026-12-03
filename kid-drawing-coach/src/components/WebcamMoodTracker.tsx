import { useEffect, type RefObject } from 'react';
import { consentedSnapshots, MAX_FACE_SNAPSHOTS } from '../drawing/captureConsent';

type Props = {
  active: boolean;
  consent: boolean;
  resetKey: number;
  videoRef: RefObject<HTMLVideoElement | null>;
  onSnapshotsChange: (frames: string[]) => void;
};

export default function WebcamMoodTracker({ active, consent, resetKey, videoRef, onSnapshotsChange }: Props) {
  useEffect(() => {
    if (!active || !consent) return;
    // Reuse the hand-tracking camera and keep the collection in memory for this attempt.
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    let frames: string[] = [];
    const timer = window.setInterval(() => {
      const video = videoRef.current;
      if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
      const scale = Math.min(320 / video.videoWidth, 240 / video.videoHeight, 1);
      canvas.width = Math.max(1, Math.floor(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.floor(video.videoHeight * scale));
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      frames = consentedSnapshots(consent, [...frames, canvas.toDataURL('image/jpeg', .5)]);
      onSnapshotsChange(frames);
      if (frames.length >= MAX_FACE_SNAPSHOTS) window.clearInterval(timer);
    }, 1500);
    return () => window.clearInterval(timer);
  }, [active, consent, resetKey, videoRef, onSnapshotsChange]);
  return null;
}
