# SIGNOVA AI

**Tagline:** *Your Hands Speak. AI Gives Them a Voice.*

SIGNOVA AI is a 100% browser-local, standalone multimodal Indian Sign Language (ISL) and accessibility communication platform built with React, TypeScript, Vite, Tailwind CSS, MediaPipe Tasks Vision, TensorFlow.js, IndexedDB, `localStorage`, and Web Speech APIs.

---

## Architecture & Privacy Model

- **Zero External Backends or Cloud AI:** No Firebase, Firestore, SQL databases, authentication servers, paid APIs, or external inference calls are connected in this standalone prototype.
- **Self-Hosted MediaPipe Assets:** All MediaPipe WASM runtimes and `.task` model files live locally under `public/mediapipe/`:
  - `public/mediapipe/hand_landmarker.task`
  - `public/mediapipe/face_landmarker.task`
  - `public/mediapipe/pose_landmarker_lite.task`
  - `public/mediapipe/wasm/vision_wasm_internal.{js,wasm}`
  - `public/mediapipe/wasm/vision_wasm_module_internal.{js,wasm}`
- **Browser-Local Persistence:** Custom neural weights are saved in IndexedDB (`signova-tfjs-model-v3`), while settings, transcripts, phrasebooks, custom rules, dictionary progress, and the local-only user profile prototype are saved in `localStorage`.

---

## Implemented Modules (14 Views)

1. **Live Interpreter** — Real-time webcam tracking, 5-stage pipeline telemetry, channel toggles, visual confirmation & conflict resolution prompts, and camera-free Pose Test Bench.
2. **Multimodal Hub** — Live channel breakdown, 1.6s temporal fusion buffer inspector, conflict monitor, and fusion rule management.
3. **Hand Gesture Lab** — Dedicated single-hand & two-hand 21-point landmark geometry inspector.
4. **Face & Head Lab** — 4x4 transformation matrix head-pose estimator (pitch/yaw/roll with neutral reset gating) and facial blendshape monitor.
5. **Mouth Movement Lab** — Scale-invariant mouth geometry & sustained articulation trigger detector (explicitly marked as a rule-based movement adapter, not general lip-reading).
6. **Train Studio** — 107-dimensional multimodal TensorFlow.js MLP trainer with leak-free 75/25 train/validation split and IndexedDB persistence.
7. **Custom Gesture Builder** — No-code custom gesture/shortcut rule builder with live evaluation monitor.
8. **ISL Dictionary & Learning Studio** — All 13 ISL categories, favorites, practice mode, live recognition test, and local progress tracking.
9. **Two-Way Communication** — Signer-to-Speaker & Listener Reply interface with optional browser `SpeechRecognition` (when supported).
10. **Emergency Panel** — High-contrast instant-speech urgent phrases (local voice output only; does not dial emergency services).
11. **Transcript & Phrasebook** — Timestamped history with channel metadata, replay/copy/favorite/reuse actions, and `.txt` / `.csv` export.
12. **Local Profile Prototype** — Browser-local accessibility preferences & quick personalization (no cloud auth or passwords).
13. **Settings & Accessibility** — Font scaling, high contrast, reduced motion, channel toggles, confirmation mode, and speech voice/rate/pitch/volume/language settings.
14. **System Diagnostics** — Live hardware/model/asset/TF.js/IndexedDB/Speech health checks and interactive pipeline acceptance tests.

---

## Local Development & Static Build

```bash
npm install
npm run dev      # Starts Vite dev server on port 3000
npm run lint     # Runs TypeScript type-checking (tsc --noEmit)
npm run build    # Produces static production bundle in dist/
```

To deploy or host statically (or export to GitHub and import into another AI Studio workspace), ensure `public/mediapipe/` is included untouched so `.task` and `.wasm` assets serve cleanly from `/mediapipe/`.
