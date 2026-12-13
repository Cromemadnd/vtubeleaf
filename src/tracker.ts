import { invoke } from '@tauri-apps/api/core';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';
import type {
  FaceLandmarker,
  HandLandmarker,
  NormalizedLandmark,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import { projectedArmAngles, type ArmGeometryHistory } from './arm-angles.ts';
import { fromHands, type HandSignals } from './hands.ts';
import { fromNvidia } from './nvidia.ts';
import { t } from './i18n.ts';
import { openTrackingCamera } from './camera-devices.ts';
import { startFrameLoop } from './frame-loop.ts';
import {
  fromMediaPipe,
  fromPose,
  visiblePosePoint,
  isFace,
  type Face,
  type Settings,
  type UpperBody,
} from './state.ts';

type CoremlPreview = {
  aspect: number;
  face?: [number, number][];
  pose?: Record<string, [number, number]>;
  hands?: ([number, number] | null)[][];
  forearms?: [[number, number], [number, number]][];
  estimated?: [[number, number], [number, number]][];
};

/** When pose and hand inference are next due, and which goes first when both are due. */
export type PoseHandDue = { pose: number; hand: number; handFirst: boolean };

// Due times, not run times, set each cadence, so a run deferred by a tick keeps its configured
// average rate; one that fell a whole interval behind restarts its cadence instead of bursting.
// When both fall due on one tick and each rate leaves every other tick free, one runs and the
// other waits a tick (taking turns), so no tick runs face, pose and hand back to back.
// A rate of 0 means that model is off.
export function duePoseHand(
  due: PoseHandDue,
  now: number,
  tickFps: number,
  poseFps: number,
  handFps: number,
) {
  // Slack for a tracking loop whose ticks land slightly early.
  let pose = poseFps > 0 && now >= due.pose - 4;
  let hand = handFps > 0 && now >= due.hand - 4;
  if (pose && hand && Math.max(poseFps, handFps) * 2 <= tickFps) {
    pose = !due.handFirst;
    hand = due.handFirst;
    due.handFirst = !due.handFirst;
  }
  const next = (at: number, fps: number) =>
    at + 1000 / fps > now ? at + 1000 / fps : now + 1000 / fps;
  if (pose) due.pose = next(due.pose, poseFps);
  if (hand) due.hand = next(due.hand, handFps);
  return { pose, hand };
}

export class Tracker {
  private video: HTMLVideoElement;
  private receive: (face: Partial<Face>) => void;
  private fail: (message: string) => void;
  private preview?: HTMLCanvasElement;
  private stream?: MediaStream;
  private landmarker?: FaceLandmarker;
  private pose?: PoseLandmarker;
  private hand?: HandLandmarker;
  private body: UpperBody = {};
  private hands?: HandSignals;
  private armHistory: ArmGeometryHistory = [];
  private armPose: NormalizedLandmark[] = [];
  private poseLandmarks: NormalizedLandmark[] = [];
  private handLandmarks: NormalizedLandmark[][] = [];
  private due: PoseHandDue = { pose: -Infinity, hand: -Infinity, handFirst: false };
  private trackingFps = 24;
  private cameraFps = Infinity;
  private bodyFps = 10;
  private handFps = 10;
  bodyStatus = t('tracker.bodyPending');
  handStatus = t('tracker.handOff');
  cameraLabel = '';
  cameraSettings = '';
  private unlisten: UnlistenFn[] = [];
  private stopFrames?: () => void;
  private generation = 0;
  private paused = false;
  private previousTime = -1;
  private input?: CanvasRenderingContext2D;
  private lastDetection = 0;
  private engine?: Settings['engine'];
  private nativeOperation: Promise<unknown> = Promise.resolve();
  private drawPreview?: (landmarks: NormalizedLandmark[]) => void;

  // Plain fields rather than parameter properties keep this module loadable by Node's type stripping.
  constructor(
    video: HTMLVideoElement,
    receive: (face: Partial<Face>) => void,
    fail: (message: string) => void,
    preview?: HTMLCanvasElement,
  ) {
    this.video = video;
    this.receive = receive;
    this.fail = fail;
    this.preview = preview;
  }

  async start(s: Settings) {
    const stopped = this.stop();
    const generation = this.generation;
    await stopped;
    if (generation !== this.generation) return false;
    this.engine = s.engine;
    this.paused = false;
    this.bodyStatus =
      s.engine !== 'mediapipe' && s.engine !== 'coreml'
        ? t('tracker.bodyFaceOnly')
        : s.upperBody
          ? t('tracker.bodyPending')
          : t('tracker.bodyOff');
    this.handStatus =
      s.engine !== 'mediapipe' && s.engine !== 'coreml'
        ? t('tracker.handUnsupported')
        : s.handTracking
          ? t('tracker.handPending')
          : t('tracker.handOff');
    this.trackingFps = s.trackingFps;
    this.bodyFps = s.bodyFps;
    this.handFps = s.handFps;
    try {
      if (s.engine !== 'mediapipe') {
        const engine = s.engine;
        const unlisten = await listen<unknown>(`${engine}-frame`, (event) => {
          let face: Partial<Face> | null = null;
          if (engine === 'nvidia') {
            face = fromNvidia(event.payload);
          } else if (engine === 'coreml') {
            if (
              event.payload &&
              typeof event.payload === 'object' &&
              !Array.isArray(event.payload)
            ) {
              const { _preview, ...incoming } = event.payload as Partial<Face> & {
                _preview?: CoremlPreview;
              };
              face = incoming;
              if (_preview && generation === this.generation && !this.paused)
                this.drawCoremlPreview(_preview);
              if (s.upperBody) {
                this.bodyStatus =
                  incoming.shoulderAngleLeft !== undefined ||
                  incoming.shoulderAngleRight !== undefined ||
                  incoming.bodyRoll !== undefined
                    ? t('tracker.bodyFound')
                    : t('tracker.shouldersNotSeen');
              }
              if (s.handTracking) {
                this.handStatus =
                  incoming.handLeftFound || incoming.handRightFound
                    ? t('tracker.handsFound')
                    : t('tracker.handsNotSeen');
              }
            }
          } else if (isFace(event.payload)) {
            face = event.payload;
          }
          if (generation === this.generation && !this.paused && face) this.receive(face);
        });
        if (generation !== this.generation) {
          unlisten();
          return false;
        }
        this.unlisten.push(unlisten);
        const unlistenError = await listen<string>(`${engine}-error`, (event) => {
          if (generation !== this.generation) return;
          void this.stop().catch(() => {});
          this.fail(
            engine === 'nvidia'
              ? t('tracker.nvidiaError', {
                  message:
                    typeof event.payload === 'string' ? event.payload : t('tracker.nvidiaCrashed'),
                })
              : typeof event.payload === 'string'
                ? event.payload
                : engine === 'phone'
                  ? t('tracker.phoneStopped')
                  : engine === 'coreml'
                    ? t('tracker.coremlStopped')
                    : t('tracker.openSeeFaceExited'),
          );
        });
        if (generation !== this.generation) {
          unlistenError();
          return false;
        }
        this.unlisten.push(unlistenError);
        this.nativeOperation = this.nativeOperation
          .catch(() => {})
          .then(() => {
            if (generation === this.generation)
              return invoke(
                `start_${engine}`,
                engine === 'nvidia'
                  ? {
                      executable: s.nvidiaPath,
                      modelDir: s.nvidiaModelDir,
                      camera: s.camera,
                      fps: s.trackingFps,
                      resolution: s.cameraResolution,
                    }
                  : engine === 'phone'
                    ? {}
                    : engine === 'coreml'
                      ? {
                          camera: s.camera,
                          fps: s.trackingFps,
                          bodyFps: s.bodyFps,
                          handFps: s.handFps,
                          upperBody: s.upperBody,
                          handTracking: s.handTracking,
                        }
                      : {
                          port: s.port,
                          mode: s.openseefaceMode,
                          camera: s.camera,
                          pythonPath: s.pythonPath || null,
                          scriptPath: s.scriptPath || null,
                        },
              );
          });
        await this.nativeOperation;
      } else {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error(t('tracker.noCameraApi'));
        // Load the models while the camera opens; a camera failure still wins over a model one.
        const loading = this.loadMediaPipe(s, generation);
        loading.catch(() => {});
        const [width, height] =
          s.cameraResolution === '1080p'
            ? [1920, 1080]
            : s.cameraResolution === '720p'
              ? [1280, 720]
              : [640, 360];
        const stream = await openTrackingCamera(
          s.deviceId,
          {
            width: { ideal: width },
            height: { ideal: height },
            frameRate: { ideal: s.trackingFps, max: s.trackingFps },
          },
          () => generation !== this.generation,
        );
        if (!stream) return false;
        if (generation !== this.generation) {
          stream.getTracks().forEach((track) => track.stop());
          return false;
        }
        this.stream = stream;
        const videoTrack = stream.getVideoTracks()[0];
        this.cameraLabel = videoTrack.label || t('tracker.cameraNameUnavailable');
        const actual = videoTrack.getSettings();
        this.cameraFps = actual.frameRate ? Math.round(actual.frameRate) : Infinity;
        this.cameraSettings = [
          actual.width && actual.height ? `${actual.width}×${actual.height}` : '',
          actual.frameRate ? `${Math.round(actual.frameRate)} FPS` : '',
        ]
          .filter(Boolean)
          .join(' · ');
        this.video.srcObject = stream;
        videoTrack.addEventListener('ended', () => {
          if (generation === this.generation) {
            void this.stop();
            this.fail(t('tracker.cameraDisconnected'));
          }
        });
        await this.video.play();
        if (generation !== this.generation) return false;
        const { FaceLandmarker, HandLandmarker } = await loading;
        if (generation !== this.generation) return false;
        const canvas = this.preview;
        const context = canvas?.getContext('2d');
        if (canvas && context) {
          // The mesh lists each inner edge once per triangle, so twice. Stroked one by one, the
          // two 0x66 layers added up to 0xa3; one path draws each edge once at that alpha instead.
          const mesh = [
            ...new Map(
              FaceLandmarker.FACE_LANDMARKS_TESSELATION.map((edge) => [
                Math.min(edge.start, edge.end) * 1000 + Math.max(edge.start, edge.end),
                edge,
              ]),
            ).values(),
          ];
          // One path per set rather than ~2,700 separate strokes a frame.
          const lines = (
            points: NormalizedLandmark[],
            connections: { start: number; end: number }[],
            color: string,
            lineWidth: number,
          ) => {
            context.beginPath();
            for (const { start, end } of connections) {
              const from = points[start];
              const to = points[end];
              if (!from || !to) continue;
              context.moveTo(from.x * canvas.width, from.y * canvas.height);
              context.lineTo(to.x * canvas.width, to.y * canvas.height);
            }
            context.strokeStyle = color;
            context.lineWidth = lineWidth;
            context.stroke();
          };
          // Filled and outlined at 1px, as MediaPipe's DrawingUtils draws landmarks.
          const dots = (points: NormalizedLandmark[], color: string, radius: number) => {
            context.beginPath();
            for (const { x, y } of points) {
              context.moveTo(x * canvas.width + radius, y * canvas.height);
              context.arc(x * canvas.width, y * canvas.height, radius, 0, 2 * Math.PI);
            }
            context.fillStyle = context.strokeStyle = color;
            context.lineWidth = 1;
            context.fill();
            context.stroke();
          };
          let shown = false;
          this.drawPreview = (landmarks) => {
            // A hidden preview skips each frame's work but is still left blank for when it shows.
            if (!canvas.getClientRects().length) {
              if (shown) this.clearPreview();
              shown = false;
              return;
            }
            shown = true;
            this.clearPreview();
            if (
              canvas.width !== this.video.videoWidth ||
              canvas.height !== this.video.videoHeight
            ) {
              canvas.width = this.video.videoWidth;
              canvas.height = this.video.videoHeight;
            }
            lines(landmarks, mesh, '#a7f3d0a3', 1);
            lines(landmarks, FaceLandmarker.FACE_LANDMARKS_CONTOURS, '#6ee7b7', 2);
            dots(landmarks, '#ffffff', 1);
            const body = this.poseLandmarks;
            const connections = [
              [11, 12],
              [11, 13],
              [13, 15],
              [12, 14],
              [14, 16],
              [11, 23],
              [12, 24],
              [23, 24],
            ]
              .map(([start, end]) => ({ start, end }))
              .filter(
                ({ start, end }) => visiblePosePoint(body[start]) && visiblePosePoint(body[end]),
              );
            lines(body, connections, '#fbbf24', 3);
            dots(
              [11, 12, 13, 14, 15, 16, 23, 24].map((id) => body[id]).filter(visiblePosePoint),
              '#fef3c7',
              3,
            );
            for (const hand of this.handLandmarks) {
              lines(hand, HandLandmarker.HAND_CONNECTIONS, '#60a5fa', 3);
              dots(hand, '#dbeafe', 3);
            }
          };
        }
        this.previousTime = -1;
        this.stopFrames = startFrameLoop(
          () => this.tick(generation),
          () => this.trackingFps,
        );
      }
      return generation === this.generation;
    } catch (error) {
      if (generation !== this.generation) return false;
      await this.stop();
      if (error instanceof DOMException) {
        const messages: Record<string, string> = {
          NotAllowedError: t('tracker.cameraDenied'),
          NotFoundError: t('tracker.cameraNotFound'),
          NotReadableError: t('tracker.cameraBusy'),
          OverconstrainedError: t('tracker.cameraGone'),
        };
        throw new Error(messages[error.name] ?? t('tracker.cameraFailed'));
      }
      if (s.engine === 'openseeface' || s.engine === 'phone')
        throw new Error(
          typeof error === 'string'
            ? error
            : t(s.engine === 'phone' ? 'tracker.phoneFailed' : 'tracker.openSeeFaceFailed'),
        );
      if (error instanceof Error && error.message === t('tracker.noCameraApi')) throw error;
      throw new Error(
        s.engine === 'mediapipe' && s.trackingDelegate === 'GPU'
          ? t('tracker.gpuFailed')
          : t('tracker.assetsFailed'),
      );
    }
  }

  // Creates the enabled landmarkers together. Each belongs to this tracker, so stop() closes it,
  // only while its start is current; one that finishes after a stop or restart closes itself.
  private async loadMediaPipe(s: Settings, generation: number) {
    const vision = await import('@mediapipe/tasks-vision');
    const { FaceLandmarker, HandLandmarker, PoseLandmarker, FilesetResolver } = vision;
    const fileset = await FilesetResolver.forVisionTasks('/runtime/mediapipe/wasm');
    if (generation !== this.generation) return vision;
    const current = (landmarker: { close(): void }) => {
      if (generation === this.generation) return true;
      landmarker.close();
      return false;
    };
    await Promise.all([
      FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: '/runtime/mediapipe/face_landmarker.task',
          delegate: s.trackingDelegate,
        },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      }).then((landmarker) => {
        if (current(landmarker)) this.landmarker = landmarker;
      }),
      s.upperBody &&
        PoseLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: '/runtime/mediapipe/pose_landmarker_lite.task',
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.6,
          minPosePresenceConfidence: 0.6,
          minTrackingConfidence: 0.6,
          outputSegmentationMasks: false,
        }).then(
          (pose) => {
            if (current(pose)) this.pose = pose;
          },
          () => {
            if (generation === this.generation) this.bodyStatus = t('tracker.bodyLoadFailed');
          },
        ),
      s.handTracking &&
        HandLandmarker.createFromOptions(fileset, {
          baseOptions: {
            modelAssetPath: '/runtime/mediapipe/hand_landmarker.task',
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.6,
          minHandPresenceConfidence: 0.6,
          minTrackingConfidence: 0.6,
        }).then(
          (hand) => {
            if (current(hand)) this.hand = hand;
          },
          () => {
            if (generation === this.generation) this.handStatus = t('tracker.handLoadFailed');
          },
        ),
    ]);
    return vision;
  }

  private tick(generation: number) {
    if (generation !== this.generation) return;
    // ponytail: inference stays synchronous; move it to workers only if profiling justifies it.
    const started = performance.now();
    try {
      if (!this.paused && this.landmarker && this.video.readyState >= 2) {
        const input = (this.input ??= document.createElement('canvas').getContext('2d')!);
        if (
          input.canvas.width !== this.video.videoWidth ||
          input.canvas.height !== this.video.videoHeight
        ) {
          input.canvas.width = this.video.videoWidth;
          input.canvas.height = this.video.videoHeight;
        }
        // WebKit pauses hidden videos read only through WebGL (MediaPipe's input path).
        // Drawing to 2D keeps capture playback active, including when resuming in the background.
        // Do this before checking currentTime: a suspended video's clock cannot advance yet.
        input.drawImage(this.video, 0, 0);
        if (this.video.currentTime === this.previousTime) return;
        this.previousTime = this.video.currentTime;
        const result = this.landmarker.detectForVideo(input.canvas, started);
        const matrix = result.facialTransformationMatrixes[0]?.data;
        const face = matrix && fromMediaPipe(result.faceBlendshapes[0]?.categories ?? [], matrix);
        // A camera slower than the tracking rate leaves fewer ticks to spread pose and hand over.
        const due = duePoseHand(
          this.due,
          started,
          Math.min(this.trackingFps, this.cameraFps),
          this.pose ? this.bodyFps : 0,
          this.hand ? this.handFps : 0,
        );
        if (this.pose && due.pose) {
          try {
            const pose = this.pose.detectForVideo(input.canvas, started);
            this.armPose = pose.landmarks[0] ?? [];
            this.body = fromPose(this.armPose, pose.worldLandmarks[0] ?? []);
            this.poseLandmarks = this.body.bodyYaw === undefined ? [] : pose.landmarks[0];
            this.bodyStatus =
              this.body.bodyYaw === undefined
                ? t('tracker.shouldersNotSeen')
                : this.body.bodyPitch === undefined
                  ? t('tracker.shouldersOnly')
                  : t('tracker.bodyFound');
          } catch {
            this.pose.close();
            this.pose = undefined;
            this.body = {};
            this.armHistory = [];
            this.armPose = [];
            this.poseLandmarks = [];
            this.bodyStatus = t('tracker.bodyInterrupted');
          }
        }
        if (this.hand && due.hand) {
          try {
            const result = this.hand.detectForVideo(input.canvas, started);
            this.hands = fromHands(
              result.landmarks,
              result.worldLandmarks,
              result.handedness,
              input.canvas.width / input.canvas.height,
            );
            this.handLandmarks = result.landmarks;
            this.handStatus =
              this.hands.handLeftFound || this.hands.handRightFound
                ? t('tracker.handsFound')
                : t('tracker.handsNotSeen');
          } catch {
            this.hand.close();
            this.hand = undefined;
            this.handLandmarks = [];
            this.hands = fromHands([], [], []);
            this.handStatus = t('tracker.handInterrupted');
          }
        }
        const angles = projectedArmAngles(
          this.armPose,
          this.handLandmarks,
          input.canvas.width / input.canvas.height,
          result.faceLandmarks[0]?.[152],
          this.armHistory,
        );
        if (face || this.body.bodyYaw !== undefined || this.hands || Object.keys(angles).length)
          this.receive({ ...face, ...this.body, ...this.hands, ...angles });
        this.lastDetection = performance.now() - started;
        this.drawPreview?.(result.faceLandmarks[0] ?? []);
      }
    } catch {
      void this.stop();
      this.fail(t('tracker.trackingInterrupted'));
      return;
    }
  }

  get inferenceMs() {
    return this.lastDetection;
  }

  /** Ends the paired phone's session and issues a new pairing code, keeping the link open. */
  async relink() {
    if (this.engine !== 'phone') return;
    this.nativeOperation = this.nativeOperation.catch(() => {}).then(() => invoke('start_phone'));
    await this.nativeOperation;
  }

  pause(paused: boolean) {
    this.paused = paused;
    if (paused) {
      this.clearPreview();
      this.body = {};
      this.hands = undefined;
      this.armHistory = [];
      this.armPose = [];
      this.poseLandmarks = [];
      this.handLandmarks = [];
      this.due.pose = this.due.hand = -Infinity;
    }
  }

  private clearPreview() {
    const canvas = this.preview;
    if (canvas) canvas.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height);
  }

  private drawCoremlPreview(data: CoremlPreview) {
    const canvas = this.preview;
    if (!canvas) return;
    if (!canvas.getClientRects().length) return;
    const aspect = Number.isFinite(data.aspect) && data.aspect > 0 ? data.aspect : 16 / 9;
    const targetW = 640;
    const targetH = Math.max(240, Math.round(targetW / aspect));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const w = canvas.width;
    const h = canvas.height;

    if (Array.isArray(data.face) && data.face.length) {
      ctx.beginPath();
      for (const [x, y] of data.face) {
        ctx.moveTo(x * w + 1.5, y * h);
        ctx.arc(x * w, y * h, 1.5, 0, 2 * Math.PI);
      }
      ctx.fillStyle = '#6ee7b7';
      ctx.fill();
    }

    const pose = data.pose ?? {};
    const poseEdges: [string, string][] = [
      ['11', '12'],
      ['11', '13'],
      ['12', '14'],
      ['11', '23'],
      ['12', '24'],
      ['23', '24'],
    ];
    ctx.beginPath();
    for (const [a, b] of poseEdges) {
      const pa = pose[a];
      const pb = pose[b];
      if (!pa || !pb) continue;
      ctx.moveTo(pa[0] * w, pa[1] * h);
      ctx.lineTo(pb[0] * w, pb[1] * h);
    }
    for (const seg of data.forearms ?? []) {
      ctx.moveTo(seg[0][0] * w, seg[0][1] * h);
      ctx.lineTo(seg[1][0] * w, seg[1][1] * h);
    }
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 2.5;
    ctx.stroke();

    ctx.beginPath();
    for (const pt of Object.values(pose)) {
      ctx.moveTo(pt[0] * w + 3.5, pt[1] * h);
      ctx.arc(pt[0] * w, pt[1] * h, 3.5, 0, 2 * Math.PI);
    }
    ctx.fillStyle = '#fbbf24';
    ctx.fill();

    if (Array.isArray(data.estimated) && data.estimated.length) {
      ctx.beginPath();
      for (const seg of data.estimated) {
        ctx.moveTo(seg[0][0] * w, seg[0][1] * h);
        ctx.lineTo(seg[1][0] * w, seg[1][1] * h);
      }
      ctx.strokeStyle = '#3b82f6';
      ctx.lineWidth = 3.5;
      ctx.stroke();
    }

    const handEdges: [number, number][] = [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
      [0, 5],
      [5, 6],
      [6, 7],
      [7, 8],
      [5, 9],
      [9, 10],
      [10, 11],
      [11, 12],
      [9, 13],
      [13, 14],
      [14, 15],
      [15, 16],
      [13, 17],
      [17, 18],
      [18, 19],
      [19, 20],
      [0, 17],
    ];
    for (const hand of data.hands ?? []) {
      ctx.beginPath();
      for (const [a, b] of handEdges) {
        const pa = hand[a];
        const pb = hand[b];
        if (!pa || !pb) continue;
        ctx.moveTo(pa[0] * w, pa[1] * h);
        ctx.lineTo(pb[0] * w, pb[1] * h);
      }
      ctx.strokeStyle = '#60a5fa';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.beginPath();
      for (const pt of hand) {
        if (!pt) continue;
        ctx.moveTo(pt[0] * w + 2, pt[1] * h);
        ctx.arc(pt[0] * w, pt[1] * h, 2, 0, 2 * Math.PI);
      }
      ctx.fillStyle = '#93c5fd';
      ctx.fill();
    }
  }

  async stop() {
    ++this.generation;
    this.clearPreview();
    this.drawPreview = undefined;
    this.stopFrames?.();
    this.stopFrames = undefined;
    this.unlisten.forEach((unlisten) => unlisten());
    this.unlisten = [];
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = undefined;
    this.cameraLabel = '';
    this.cameraSettings = '';
    this.video.pause();
    this.video.srcObject = null;
    this.input = undefined;
    this.landmarker?.close();
    this.landmarker = undefined;
    this.pose?.close();
    this.pose = undefined;
    this.hand?.close();
    this.hand = undefined;
    this.body = {};
    this.hands = undefined;
    this.armHistory = [];
    this.armPose = [];
    this.poseLandmarks = [];
    this.handLandmarks = [];
    this.due.pose = this.due.hand = -Infinity;
    const engine = this.engine;
    this.engine = undefined;
    if (engine && engine !== 'mediapipe')
      this.nativeOperation = this.nativeOperation
        .catch(() => {})
        .then(() => invoke(`stop_${engine}`));
    await this.nativeOperation;
  }
}
