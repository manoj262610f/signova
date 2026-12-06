import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';

export type ModelInitState = 'idle' | 'loading' | 'ready' | 'unavailable' | 'error';

export interface MediaPipeStatusSnapshot {
  mediapipeStatus: 'idle' | 'initializing' | 'ready' | 'error';
  handModelStatus: ModelInitState;
  faceModelStatus: ModelInitState;
  poseModelStatus: ModelInitState;
  error: string | null;
}

class MediaPipeSingletonService {
  private handLandmarker: HandLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private initPromise: Promise<void> | null = null;

  private status: MediaPipeStatusSnapshot = {
    mediapipeStatus: 'idle',
    handModelStatus: 'idle',
    faceModelStatus: 'idle',
    poseModelStatus: 'idle',
    error: null,
  };

  private listeners = new Set<(status: MediaPipeStatusSnapshot) => void>();

  public getStatus(): MediaPipeStatusSnapshot {
    return { ...this.status };
  }

  public subscribe(listener: (status: MediaPipeStatusSnapshot) => void): () => void {
    this.listeners.add(listener);
    listener(this.getStatus());
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(patch: Partial<MediaPipeStatusSnapshot>) {
    this.status = { ...this.status, ...patch };
    const snap = this.getStatus();
    this.listeners.forEach((fn) => fn(snap));
  }

  public getHandLandmarker(): HandLandmarker | null {
    return this.handLandmarker;
  }

  public getFaceLandmarker(): FaceLandmarker | null {
    return this.faceLandmarker;
  }

  public getPoseLandmarker(): PoseLandmarker | null {
    return this.poseLandmarker;
  }

  public isReady(): boolean {
    return this.handLandmarker !== null;
  }

  public async ensureInitialized(): Promise<{
    handLandmarker: HandLandmarker;
    faceLandmarker: FaceLandmarker | null;
    poseLandmarker: PoseLandmarker | null;
  }> {
    if (this.handLandmarker) {
      return {
        handLandmarker: this.handLandmarker,
        faceLandmarker: this.faceLandmarker,
        poseLandmarker: this.poseLandmarker,
      };
    }

    if (this.initPromise) {
      await this.initPromise;
      if (!this.handLandmarker) {
        throw new Error(this.status.error || 'MediaPipe initialization did not produce a HandLandmarker.');
      }
      return {
        handLandmarker: this.handLandmarker,
        faceLandmarker: this.faceLandmarker,
        poseLandmarker: this.poseLandmarker,
      };
    }

    this.emit({
      mediapipeStatus: 'initializing',
      handModelStatus: 'loading',
      faceModelStatus: 'loading',
      poseModelStatus: 'loading',
      error: null,
    });

    const promise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');

        // 1. HandLandmarker (required core graph)
        if (!this.handLandmarker) {
          let handLm: HandLandmarker;
          try {
            handLm = await HandLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: '/mediapipe/hand_landmarker.task', delegate: 'GPU' },
              runningMode: 'VIDEO',
              numHands: 2,
              minHandDetectionConfidence: 0.5,
              minHandPresenceConfidence: 0.5,
              minTrackingConfidence: 0.5,
            });
          } catch {
            handLm = await HandLandmarker.createFromOptions(vision, {
              baseOptions: { modelAssetPath: '/mediapipe/hand_landmarker.task', delegate: 'CPU' },
              runningMode: 'VIDEO',
              numHands: 2,
              minHandDetectionConfidence: 0.5,
              minHandPresenceConfidence: 0.5,
              minTrackingConfidence: 0.5,
            });
          }
          this.handLandmarker = handLm;
        }
        this.emit({ handModelStatus: 'ready' });

        // 2. FaceLandmarker (optional channel graph)
        if (!this.faceLandmarker) {
          try {
            let faceLm: FaceLandmarker;
            try {
              faceLm = await FaceLandmarker.createFromOptions(vision, {
                baseOptions: { modelAssetPath: '/mediapipe/face_landmarker.task', delegate: 'GPU' },
                runningMode: 'VIDEO',
                numFaces: 1,
                minFaceDetectionConfidence: 0.5,
                minFacePresenceConfidence: 0.5,
                minTrackingConfidence: 0.5,
                outputFaceBlendshapes: true,
                outputFacialTransformationMatrixes: true,
              });
            } catch {
              faceLm = await FaceLandmarker.createFromOptions(vision, {
                baseOptions: { modelAssetPath: '/mediapipe/face_landmarker.task', delegate: 'CPU' },
                runningMode: 'VIDEO',
                numFaces: 1,
                minFaceDetectionConfidence: 0.5,
                minFacePresenceConfidence: 0.5,
                minTrackingConfidence: 0.5,
                outputFaceBlendshapes: true,
                outputFacialTransformationMatrixes: true,
              });
            }
            this.faceLandmarker = faceLm;
            this.emit({ faceModelStatus: 'ready' });
          } catch (faceErr) {
            console.warn('FaceLandmarker initialization unavailable:', faceErr);
            this.emit({ faceModelStatus: 'unavailable' });
          }
        } else {
          this.emit({ faceModelStatus: 'ready' });
        }

        // 3. PoseLandmarker (optional channel graph)
        if (!this.poseLandmarker) {
          try {
            let poseLm: PoseLandmarker;
            try {
              poseLm = await PoseLandmarker.createFromOptions(vision, {
                baseOptions: {
                  modelAssetPath: '/mediapipe/pose_landmarker_lite.task',
                  delegate: 'GPU',
                },
                runningMode: 'VIDEO',
                numPoses: 1,
                minPoseDetectionConfidence: 0.5,
                minPosePresenceConfidence: 0.5,
                minTrackingConfidence: 0.5,
              });
            } catch {
              poseLm = await PoseLandmarker.createFromOptions(vision, {
                baseOptions: {
                  modelAssetPath: '/mediapipe/pose_landmarker_lite.task',
                  delegate: 'CPU',
                },
                runningMode: 'VIDEO',
                numPoses: 1,
                minPoseDetectionConfidence: 0.5,
                minPosePresenceConfidence: 0.5,
                minTrackingConfidence: 0.5,
              });
            }
            this.poseLandmarker = poseLm;
            this.emit({ poseModelStatus: 'ready' });
          } catch (poseErr) {
            console.warn('PoseLandmarker initialization unavailable:', poseErr);
            this.emit({ poseModelStatus: 'unavailable' });
          }
        } else {
          this.emit({ poseModelStatus: 'ready' });
        }

        this.emit({
          mediapipeStatus: 'ready',
          error: null,
        });
      } catch (err) {
        const msg =
          err instanceof Error
            ? err.message
            : 'Failed to initialize local MediaPipe WASM runtime.';
        this.emit({
          mediapipeStatus: 'error',
          handModelStatus: 'error',
          error: msg,
        });
        throw err;
      } finally {
        this.initPromise = null;
      }
    })();

    this.initPromise = promise;
    await promise;

    if (!this.handLandmarker) {
      throw new Error(this.status.error || 'HandLandmarker unavailable after initialization.');
    }

    return {
      handLandmarker: this.handLandmarker,
      faceLandmarker: this.faceLandmarker,
      poseLandmarker: this.poseLandmarker,
    };
  }

  public disposeAll(): void {
    if (this.handLandmarker) {
      this.handLandmarker.close();
      this.handLandmarker = null;
    }
    if (this.faceLandmarker) {
      this.faceLandmarker.close();
      this.faceLandmarker = null;
    }
    if (this.poseLandmarker) {
      this.poseLandmarker.close();
      this.poseLandmarker = null;
    }
    this.initPromise = null;
    this.emit({
      mediapipeStatus: 'idle',
      handModelStatus: 'idle',
      faceModelStatus: 'idle',
      poseModelStatus: 'idle',
      error: null,
    });
  }
}

export const mediaPipeService = new MediaPipeSingletonService();
