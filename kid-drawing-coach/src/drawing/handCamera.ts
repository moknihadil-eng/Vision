import { Hands, type Results } from '@mediapipe/hands';

export type CameraOptions = { detection: number; tracking: number };
export type CameraStage = 'off' | 'permission' | 'loading' | 'ready' | 'error';
type CameraFailure = 'permission_denied' | 'unavailable' | 'interrupted';

type Hooks = {
  options: () => CameraOptions;
  stage: (stage: CameraStage, message?: string, failure?: CameraFailure) => void;
  frame: (results: Results, capturedAt: number, inferenceMs: number) => void;
};

// One owner of the stream, frame callback and MediaPipe instance. No overlapping sends.
export function openHandCamera(video: HTMLVideoElement, hooks: Hooks, previous: Promise<void>) {
  let stopped = false;
  let stream: MediaStream | undefined;
  let hands: Hands | undefined;
  let frameHandle: number | undefined;
  let inFlight = Promise.resolve();
  let release: Promise<void> | undefined;
  let capturedAt = 0;
  let resultsForFrame = false;
  let emptyCallbacks = 0;
  let lastVideoTime = -1;
  let applied: CameraOptions | undefined;
  let ready = false;
  const nativeFrames = typeof video.requestVideoFrameCallback === 'function';

  function applyOptions() {
    const options = hooks.options();
    if (applied?.detection === options.detection && applied.tracking === options.tracking) return;
    hands?.setOptions({ maxNumHands: 1, selfieMode: false, modelComplexity: 0,
      minDetectionConfidence: options.detection, minTrackingConfidence: options.tracking });
    applied = { ...options };
  }

  function fail(context: string, error: unknown) {
    if (stopped) return;
    const detail = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    console.error(`[Hand camera] ${context}`, error);
    const failure = ready ? 'interrupted' : error instanceof Error &&
      (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') ? 'permission_denied' : 'unavailable';
    hooks.stage('error', `${context}. ${detail}`, failure);
    void dispose();
  }

  function schedule() {
    if (!stopped) frameHandle = nativeFrames ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  }

  async function send(now: number) {
    if (video.readyState < 2 || !video.videoWidth || video.currentTime === lastVideoTime) return;
    lastVideoTime = video.currentTime;
    capturedAt = now;
    resultsForFrame = false;
    applyOptions();
    await hands!.send({ image: video });
    emptyCallbacks = resultsForFrame ? 0 : emptyCallbacks + 1;
    if (emptyCallbacks >= 3) throw new Error('MediaPipe processed frames without returning results');
  }

  function tick(now: number) {
    if (stopped) return;
    frameHandle = undefined;
    inFlight = send(now).then(schedule, error => fail('Hand inference failed', error));
  }

  const started = (async () => {
    await previous;
    if (stopped) return;
    let context = 'Camera access failed';
    try {
      hooks.stage('permission');
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Use localhost or an HTTPS page with camera access');
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: {
        width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 },
      } });
      if (stopped) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      stream.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        fail('Camera disconnected', new Error('The video track ended'));
      }, { once: true }));
      video.srcObject = stream;
      await video.play();
      if (stopped) return;
      context = 'MediaPipe initialization failed';
      hooks.stage('loading');
      hands = new Hands({ locateFile: file => `${import.meta.env.BASE_URL}mediapipe/hands/${file}` });
      applyOptions();
      hands.onResults(results => {
        if (stopped) return;
        resultsForFrame = true;
        hooks.frame(results, capturedAt, Math.max(0, performance.now() - capturedAt));
      });
      await hands.initialize();
      if (stopped) return;
      ready = true;
      hooks.stage('ready');
      schedule();
    } catch (error) {
      fail(context, error);
    }
  })();

  function dispose() {
    if (release) return release;
    stopped = true;
    if (frameHandle !== undefined) {
      if (nativeFrames) video.cancelVideoFrameCallback(frameHandle);
      else cancelAnimationFrame(frameHandle);
    }
    stream?.getTracks().forEach(track => track.stop());
    if (stream && video.srcObject === stream) video.srcObject = null;
    release = started.then(() => inFlight).then(async () => {
      if (hands) await hands.close();
    }).catch(error => console.warn('[Hand camera] Cleanup failed', error));
    return release;
  }

  return dispose;
}
