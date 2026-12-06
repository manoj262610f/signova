import * as tf from '@tensorflow/tfjs';
import type {
  GestureKind,
  InputChannel,
  NeuralModelStatus,
  PerClassEvaluation,
  RecognitionPrediction,
  TrackedHand,
  TrainedModelMeta,
  TrainingProgressPoint,
  TrainingSample,
} from '../types/signova';
import {
  extractDynamicSequenceFeatures,
  extractFeatureVector,
  FEATURE_VECTOR_LENGTH,
  type MultimodalFeatureContext,
  type TemporalFrame,
} from './handFeatures';
import { saveModelMeta } from './storageService';

const TFJS_MODEL_STORAGE_URL = 'indexeddb://signova-tfjs-model-v3';

export interface TrainOptions {
  epochs: number;
  learningRate: number;
  augmentData: boolean;
}

class NeuralSignClassifier {
  private model: tf.LayersModel | null = null;
  private meta: TrainedModelMeta | null = null;

  public getBackendInfo(): string {
    return `${tf.getBackend()} (tfjs ${tf.version.tfjs})`;
  }

  public isTrained(): boolean {
    return (
      this.model !== null &&
      this.meta !== null &&
      this.meta.labels.length >= 2 &&
      this.meta.featureDim === FEATURE_VECTOR_LENGTH
    );
  }

  public getMeta(): TrainedModelMeta | null {
    return this.meta;
  }

  public getModelStatus(samples: TrainingSample[]): NeuralModelStatus {
    const validByLabel = new Map<string, number>();
    for (const s of samples) {
      if (s.features?.length === FEATURE_VECTOR_LENGTH) {
        validByLabel.set(s.label, (validByLabel.get(s.label) ?? 0) + 1);
      }
    }
    if (this.isTrained()) return 'trained';
    if (validByLabel.size === 0) return 'not_trained';
    const readyClasses = Array.from(validByLabel.values()).filter((c) => c >= 6).length;
    if (readyClasses < 2) return 'insufficient_data';
    return 'not_trained';
  }

  public async tryLoadFromIndexedDB(savedMeta: TrainedModelMeta | null): Promise<boolean> {
    if (
      !savedMeta ||
      savedMeta.labels.length < 2 ||
      savedMeta.featureDim !== FEATURE_VECTOR_LENGTH
    ) {
      this.model = null;
      this.meta = null;
      return false;
    }
    try {
      const loaded = await tf.loadLayersModel(TFJS_MODEL_STORAGE_URL);
      this.model = loaded;
      this.meta = savedMeta;
      return true;
    } catch (err) {
      console.warn('No compatible TF.js model found in IndexedDB:', err);
      this.model = null;
      this.meta = null;
      return false;
    }
  }

  public async train(
    samples: TrainingSample[],
    options: TrainOptions,
    onProgress: (point: TrainingProgressPoint) => void
  ): Promise<TrainedModelMeta> {
    const byLabel = new Map<string, TrainingSample[]>();
    for (const s of samples) {
      if (!s.features || s.features.length !== FEATURE_VECTOR_LENGTH) continue;
      const list = byLabel.get(s.label) ?? [];
      list.push(s);
      byLabel.set(s.label, list);
    }

    const labels = Array.from(byLabel.keys()).sort();
    if (labels.length < 2) {
      throw new Error(
        'INSUFFICIENT TRAINING DATA: Collect samples for at least 2 distinct gestures or expressions.'
      );
    }

    for (const label of labels) {
      const count = byLabel.get(label)?.length ?? 0;
      if (count < 6) {
        throw new Error(
          `INSUFFICIENT TRAINING DATA: "${label}" has ${count} samples; at least 6 samples are required for a clean train/test split.`
        );
      }
    }

    const spokenMap: Record<string, string> = {};
    const sampleCounts: Record<string, number> = {};
    const gestureTypes: Record<string, GestureKind> = {};
    const channels: Record<string, InputChannel> = {};

    const trainRows: Array<{ features: number[]; labelIdx: number }> = [];
    const testRows: Array<{ features: number[]; labelIdx: number; label: string }> = [];
    const trainCountPerLabel: Record<string, number> = {};

    labels.forEach((label, labelIdx) => {
      const group = [...(byLabel.get(label) ?? [])];
      sampleCounts[label] = group.length;
      spokenMap[label] = group[group.length - 1]?.spokenPhrase || label;
      gestureTypes[label] = group[group.length - 1]?.gestureType ?? 'static';
      channels[label] = group[group.length - 1]?.channel ?? 'hand';

      for (let i = group.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [group[i], group[j]] = [group[j], group[i]];
      }

      const testSize = Math.max(2, Math.floor(group.length * 0.25));
      const heldOutTest = group.slice(0, testSize);
      const rawTrain = group.slice(testSize);
      trainCountPerLabel[label] = rawTrain.length;

      for (const s of heldOutTest) {
        testRows.push({ features: s.features, labelIdx, label });
      }

      for (const s of rawTrain) {
        trainRows.push({ features: s.features, labelIdx });
        if (options.augmentData) {
          for (let aug = 0; aug < 2; aug++) {
            const scaleJitter = 0.96 + Math.random() * 0.08;
            const augFeatures = s.features.map((v, idx) => {
              const noise = (Math.random() - 0.5) * 0.03;
              if (idx < 63) return v * scaleJitter + noise;
              if (idx < 68) return Math.max(0.05, v * scaleJitter + noise * 0.5);
              if (idx < 73) return Math.max(-1, Math.min(1, v + noise * 0.4));
              if (idx < 81) return Math.max(0, v * scaleJitter + noise * 0.5);
              if (idx >= 91 && idx < 102) return v + noise * 0.25; // mild context jitter
              return v;
            });
            trainRows.push({ features: augFeatures, labelIdx });
          }
        }
      }
    });

    for (let i = trainRows.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [trainRows[i], trainRows[j]] = [trainRows[j], trainRows[i]];
    }

    const xsTrain = tf.tensor2d(
      trainRows.map((r) => r.features),
      [trainRows.length, FEATURE_VECTOR_LENGTH]
    );
    const ysTrainInt = tf.tensor1d(
      trainRows.map((r) => r.labelIdx),
      'int32'
    );
    const ysTrainOneHot = tf.oneHot(ysTrainInt, labels.length);
    ysTrainInt.dispose();

    if (this.model) {
      this.model.dispose();
      this.model = null;
    }

    const model = tf.sequential();
    model.add(
      tf.layers.dense({
        inputShape: [FEATURE_VECTOR_LENGTH],
        units: 128,
        activation: 'relu',
        kernelInitializer: 'heNormal',
      })
    );
    model.add(tf.layers.dropout({ rate: 0.2 }));
    model.add(
      tf.layers.dense({
        units: 64,
        activation: 'relu',
        kernelInitializer: 'heNormal',
      })
    );
    model.add(
      tf.layers.dense({
        units: labels.length,
        activation: 'softmax',
      })
    );

    model.compile({
      optimizer: tf.train.adam(options.learningRate),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });

    let lastLoss = 0;
    let lastTrainAcc = 0;

    try {
      await model.fit(xsTrain, ysTrainOneHot, {
        epochs: options.epochs,
        batchSize: Math.min(16, Math.max(4, Math.floor(trainRows.length / 4))),
        shuffle: true,
        callbacks: {
          onEpochEnd: async (epoch, logs) => {
            lastLoss = Number(logs?.loss ?? 0);
            lastTrainAcc = Number(logs?.acc ?? logs?.accuracy ?? 0);
            onProgress({
              epoch: epoch + 1,
              loss: lastLoss,
              accuracy: lastTrainAcc,
            });
            await tf.nextFrame();
          },
        },
      });
    } finally {
      xsTrain.dispose();
      ysTrainOneHot.dispose();
    }

    const perClassCorrect: Record<string, number> = {};
    const perClassTotal: Record<string, number> = {};
    for (const l of labels) {
      perClassCorrect[l] = 0;
      perClassTotal[l] = 0;
    }

    let totalCorrect = 0;
    if (testRows.length > 0) {
      const predictedIndices = tf.tidy(() => {
        const xsTest = tf.tensor2d(
          testRows.map((r) => r.features),
          [testRows.length, FEATURE_VECTOR_LENGTH]
        );
        const preds = model.predict(xsTest) as tf.Tensor;
        return Array.from(preds.argMax(-1).dataSync());
      });

      testRows.forEach((row, idx) => {
        perClassTotal[row.label] += 1;
        if (predictedIndices[idx] === row.labelIdx) {
          perClassCorrect[row.label] += 1;
          totalCorrect += 1;
        }
      });
    }

    const perClassEval: PerClassEvaluation[] = labels.map((label) => {
      const testCount = perClassTotal[label];
      const correctCount = perClassCorrect[label];
      return {
        label,
        trainCount: trainCountPerLabel[label],
        testCount,
        correctCount,
        testAccuracy: testCount > 0 ? Number((correctCount / testCount).toFixed(3)) : null,
      };
    });

    const overallTestAcc =
      testRows.length > 0 ? Number((totalCorrect / testRows.length).toFixed(4)) : null;

    this.model = model;
    const meta: TrainedModelMeta = {
      trainedAt: Date.now(),
      epochs: options.epochs,
      finalLoss: Number(lastLoss.toFixed(4)),
      trainAccuracy: Number(lastTrainAcc.toFixed(4)),
      testAccuracy: overallTestAcc,
      totalTrainSamples: trainRows.length,
      totalTestSamples: testRows.length,
      labels,
      channels,
      gestureTypes,
      spokenMap,
      sampleCounts,
      perClassEval,
      featureDim: FEATURE_VECTOR_LENGTH,
    };
    this.meta = meta;
    saveModelMeta(meta);

    try {
      await model.save(TFJS_MODEL_STORAGE_URL);
    } catch (err) {
      console.warn('Could not persist TF.js model to IndexedDB (non-browser env?):', err);
    }
    return meta;
  }

  public predict(
    hands: TrackedHand[],
    temporalWindow?: TemporalFrame[],
    context?: MultimodalFeatureContext
  ): RecognitionPrediction[] {
    if (!this.isTrained() || !this.model || !this.meta) return [];

    const staticVec = extractFeatureVector(hands, undefined, context);
    if (!staticVec || staticVec.length !== FEATURE_VECTOR_LENGTH) return [];

    const dynamicVec =
      temporalWindow && temporalWindow.length >= 6
        ? extractDynamicSequenceFeatures(temporalWindow, context)
        : null;

    const now = Date.now();
    const labels = this.meta.labels;
    const spokenMap = this.meta.spokenMap;
    const gestureTypes = this.meta.gestureTypes;
    const channels = this.meta.channels ?? {};

    const staticProbs = tf.tidy(() => {
      const input = tf.tensor2d([staticVec], [1, FEATURE_VECTOR_LENGTH]);
      const output = this.model!.predict(input) as tf.Tensor;
      return Array.from(output.dataSync());
    });

    const dynamicProbs = dynamicVec
      ? tf.tidy(() => {
          const input = tf.tensor2d([dynamicVec], [1, FEATURE_VECTOR_LENGTH]);
          const output = this.model!.predict(input) as tf.Tensor;
          return Array.from(output.dataSync());
        })
      : null;

    const results: RecognitionPrediction[] = labels
      .map((label, idx) => {
        const gType = gestureTypes[label] ?? 'static';
        const ch = channels[label] ?? 'hand';
        const prob =
          gType === 'dynamic' && dynamicProbs ? dynamicProbs[idx] : staticProbs[idx];
        return {
          id: `tfjs_${label.toLowerCase().replace(/[^a-z0-9]+/g, '_')}`,
          label,
          spokenText: spokenMap[label] ?? label,
          confidence: Number(prob.toFixed(3)),
          gestureType: gType,
          channel: ch,
          modelSource: (gType === 'dynamic' ? 'tfjs_dynamic' : 'tfjs_static') as
            | 'tfjs_dynamic'
            | 'tfjs_static',
          verificationStatus: 'custom_user_trained' as const,
          reasoning: `TF.js ${ch} ${gType} model (${labels.length} classes)`,
          timestamp: now,
        };
      })
      .sort((a, b) => b.confidence - a.confidence)
      .slice(0, 3);

    return results;
  }

  public predictVector(vec: number[]): Array<{ label: string; phrase: string; confidence: number }> {
    if (!this.isTrained() || !this.model || !this.meta || vec.length !== FEATURE_VECTOR_LENGTH) {
      return [];
    }
    const probs = tf.tidy(() => {
      const input = tf.tensor2d([vec], [1, FEATURE_VECTOR_LENGTH]);
      const output = this.model!.predict(input) as tf.Tensor;
      return Array.from(output.dataSync());
    });
    return this.meta.labels
      .map((label, idx) => ({
        label,
        phrase: this.meta!.spokenMap[label] ?? label,
        confidence: Number(probs[idx].toFixed(3)),
      }))
      .sort((a, b) => b.confidence - a.confidence);
  }

  public async clearModel(): Promise<void> {
    if (this.model) {
      this.model.dispose();
      this.model = null;
    }
    this.meta = null;
    saveModelMeta(null);
    try {
      await tf.io.removeModel(TFJS_MODEL_STORAGE_URL);
    } catch (err) {
      console.warn('TF.js model removal skipped:', err);
    }
  }
}

export const neuralClassifier = new NeuralSignClassifier();
