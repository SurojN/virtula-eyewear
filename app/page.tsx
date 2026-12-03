"use client";

import { useEffect, useRef, useState, type CSSProperties } from "react";
import type {
  FaceLandmarker,
  ImageSegmenter as ImageSegmenterType,
  NormalizedLandmark,
  PoseLandmarker,
} from "@mediapipe/tasks-vision";
import {
  createFaceMeshIndices,
  estimateFaceFitAnchors,
  estimateHeadRotation,
} from "@/lib/face-geometry";
import Glasses3D, {
  type EarAnchor,
  type EarLandmarks,
  type FacePose,
  type FaceSupportPoint,
} from "@/app/components/Glasses3D";
import type { ScanScaleProfiles } from "@/lib/glasses-calibration";
import { detectEarContour } from "@/lib/ear-landmarks";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const POSE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const HAIR_SEGMENTER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
type FrameProduct = {
  name: string;
  style: string;
  shape: string;
  color: string;
  modelUrl: string;
  templeMeshNames?: readonly string[];
};
const FRAMES: FrameProduct[] = [
  {
    name: "Classic Aviator",
    style: "Metal frame · blue smoke lenses",
    shape: "Aviator",
    color: "#b08b4d",
    modelUrl: "/frames/classic_aviator.glb",
    templeMeshNames: [
      "left_thin_temple_0", "left_thin_temple_1", "left_thin_temple_2", "left_thin_temple_3", "left_black_ear_tip",
      "right_thin_temple_0", "right_thin_temple_1", "right_thin_temple_2", "right_thin_temple_3", "right_black_ear_tip",
    ],
  },
  {
    name: "Classic Wayfarer",
    style: "Dark acetate · smoke lenses",
    shape: "Wayfarer",
    color: "#252525",
    modelUrl: "/frames/classic_wayfarer.glb",
    templeMeshNames: [
      "left_temple_arm_0", "left_temple_arm_1", "left_temple_arm_2", "left_temple_arm_3", "left_ear_tip",
      "right_temple_arm_0", "right_temple_arm_1", "right_temple_arm_2", "right_temple_arm_3", "right_ear_tip",
    ],
  },
  {
    name: "Everest Glacier",
    style: "Full coverage · glacier lens",
    shape: "Shield",
    color: "#384d60",
    modelUrl: "/frames/everest_glacier.glb",
    templeMeshNames: [
      "left_temple_arm_0", "left_temple_arm_1", "left_temple_arm_2", "left_temple_arm_3",
      "right_temple_arm_0", "right_temple_arm_1", "right_temple_arm_2", "right_temple_arm_3",
    ],
  },
  {
    name: "Sunglasses Try-On",
    style: "Sport frame · blue tint",
    shape: "Sport",
    color: "#394958",
    modelUrl: "/frames/sunglasses_tryon.glb",
    templeMeshNames: [
      "left_temple_0", "left_temple_1", "left_temple_2", "left_temple_3", "left_temple_tip",
      "right_temple_0", "right_temple_1", "right_temple_2", "right_temple_3", "right_temple_tip",
    ],
  },
  {
    name: "Glasses 1",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#514a40",
    modelUrl: "/frames/glasses-1-.glb",
  },
  {
    name: "Glasses 5B",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#8b7554",
    modelUrl: "/frames/glasses-5b.glb",
  },
  {
    name: "Glasses 5C",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#544c48",
    modelUrl: "/frames/glasses-5c.glb",
  },
  {
    name: "Glasses 6",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#a6843f",
    modelUrl: "/frames/glasses-6.glb",
  },
  {
    name: "Glasses 7",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#9d4f67",
    modelUrl: "/frames/glasses-7.glb",
  },
  {
    name: "Glasses 7B",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#253b58",
    modelUrl: "/frames/glasses-7b.glb",
  },
  {
    name: "Glasses 7C",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#253b58",
    modelUrl: "/frames/glasses-7c.glb",
  },
  {
    name: "Glasses 8B",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#9d8149",
    modelUrl: "/frames/glasses-8b.glb",
    templeMeshNames: ["Object_3"],
  },
  {
    name: "Glasses 8C",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#9d8149",
    modelUrl: "/frames/glasses-8c.glb",
    templeMeshNames: ["Object_3"],
  },
  {
    name: "Glasses 9B",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#574d42",
    modelUrl: "/frames/glasses-9b.glb",
  },
  {
    name: "Glasses 9C",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#574d42",
    modelUrl: "/frames/glasses-9c.glb",
  },
  {
    name: "Glasses 10",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#514a40",
    modelUrl: "/frames/glasses-10.glb",
  },
  {
    name: "Glasses 11B",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#345e91",
    modelUrl: "/frames/glasses-11b.glb",
    templeMeshNames: ["Object_2", "Object_5"],
  },
  {
    name: "Glasses 11C",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#345e91",
    modelUrl: "/frames/glasses-11c.glb",
    templeMeshNames: ["Object_5"],
  },
  {
    name: "Glasses 12",
    style: "3D eyewear · GLB model",
    shape: "Frame",
    color: "#9f3333",
    modelUrl: "/frames/glasses-12.glb",
  },
];
const DEFAULT_MODEL_URL = FRAMES[0].modelUrl;

type ScanStep = "front" | "left" | "right" | "complete";
type ScanCapture = {
  yaw: number;
  eyeDistance: number;
  depth: number;
  landmarks: Float32Array;
  capturedAt: number;
};
type ScanCaptures = Partial<Record<Exclude<ScanStep, "complete">, ScanCapture>>;

const SCAN_STEPS: Exclude<ScanStep, "complete">[] = ["front", "left", "right"];
const FACE_GUIDE_CONTOUR = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
  400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
  54, 103, 67, 109,
];
const LEFT_EYE_CONTOUR = [362, 385, 387, 263, 373, 380, 362];
const RIGHT_EYE_CONTOUR = [33, 160, 158, 133, 153, 144, 33];
const LEFT_BROW_CONTOUR = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336];
const RIGHT_BROW_CONTOUR = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107];
const NOSE_CONTOUR = [168, 6, 197, 195, 5, 4, 1];
const UPPER_FOREHEAD_CONTOUR = [
  10, 338, 297, 332, 284, 251, 389, 356, 127, 162, 21, 54, 103, 67, 109, 10,
];
const CHIN_CONTOUR = [
  234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365,
  397, 288, 361, 323, 454,
];
const LIP_CONTOUR = [
  61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84,
  181, 91, 146, 61,
];
const LEFT_CHEEK_CONTOUR = [
  116, 117, 118, 119, 120, 121, 128, 126, 142, 36, 205, 187, 123, 116,
];
const RIGHT_CHEEK_CONTOUR = [
  345, 346, 347, 348, 349, 350, 357, 355, 371, 266, 425, 411, 352, 345,
];
const EAR_OUTER_HELIX = Array.from({ length: 20 }, (_, index) => index);
const EAR_INNER_HELIX = Array.from({ length: 15 }, (_, index) => index + 20);
const EAR_CONCHA = Array.from({ length: 15 }, (_, index) => index + 35);
const EAR_SUPERIOR_CRUS = Array.from({ length: 5 }, (_, index) => index + 50);
const SCAN_COPY: Record<ScanStep, { title: string; instruction: string }> = {
  front: {
    title: "Front profile",
    instruction: "Look straight ahead and hold still for a moment.",
  },
  left: {
    title: "Left profile",
    instruction:
      "Turn about 45° left until your ear is visible, then hold still.",
  },
  right: {
    title: "Right profile",
    instruction:
      "Turn about 45° right until your ear is visible, then hold still.",
  },
  complete: {
    title: "3 view scan complete",
    instruction: "Your front and side profiles are ready for fitting.",
  },
};

function blendAngle(from: number, to: number, amount: number) {
  const shortestDelta = ((((to - from + 540) % 360) + 360) % 360) - 180;
  return from + shortestDelta * amount;
}

function blendQuaternion(
  from: { x: number; y: number; z: number; w: number },
  to: { x: number; y: number; z: number; w: number },
  amount: number,
) {
  let target = to;
  let cosine = from.x * to.x + from.y * to.y + from.z * to.z + from.w * to.w;
  if (cosine < 0) {
    cosine = -cosine;
    target = { x: -to.x, y: -to.y, z: -to.z, w: -to.w };
  }
  if (cosine > 0.9995) {
    const x = from.x + (target.x - from.x) * amount;
    const y = from.y + (target.y - from.y) * amount;
    const z = from.z + (target.z - from.z) * amount;
    const w = from.w + (target.w - from.w) * amount;
    const length = Math.hypot(x, y, z, w) || 1;
    return { x: x / length, y: y / length, z: z / length, w: w / length };
  }
  const angle = Math.acos(Math.min(1, cosine));
  const sine = Math.sin(angle);
  const fromWeight = Math.sin((1 - amount) * angle) / sine;
  const toWeight = Math.sin(amount * angle) / sine;
  return {
    x: from.x * fromWeight + target.x * toWeight,
    y: from.y * fromWeight + target.y * toWeight,
    z: from.z * fromWeight + target.z * toWeight,
    w: from.w * fromWeight + target.w * toWeight,
  };
}

function smoothFacePose(
  previous: FacePose,
  next: NonNullable<FacePose>,
  amount: number,
): NonNullable<FacePose> {
  if (!previous) return next;
  const blend = (from: number, to: number) => from + (to - from) * amount;
  const blendPoint = (
    from: { x: number; y: number; z: number },
    to: { x: number; y: number; z: number },
  ) => ({
    x: blend(from.x, to.x),
    y: blend(from.y, to.y),
    z: blend(from.z, to.z),
  });
  return {
    ...next,
    x: blend(previous.x, next.x),
    y: blend(previous.y, next.y),
    depth: blend(previous.depth, next.depth),
    eyeDistance: blend(previous.eyeDistance, next.eyeDistance),
    yaw: blendAngle(previous.yaw, next.yaw, amount),
    pitch: blendAngle(previous.pitch, next.pitch, amount),
    roll: blendAngle(previous.roll, next.roll, amount),
    leftEye: blendPoint(previous.leftEye, next.leftEye),
    rightEye: blendPoint(previous.rightEye, next.rightEye),
    noseBridge: blendPoint(previous.noseBridge, next.noseBridge),
    faceCenter: blendPoint(previous.faceCenter, next.faceCenter),
    orientation: blendQuaternion(previous.orientation, next.orientation, amount),
  };
}

function averageFacePoint(
  landmarks: NormalizedLandmark[] | undefined,
  indices: number[],
): (FaceSupportPoint & { confidence: number }) | null {
  if (!landmarks) return null;
  const points = indices
    .map((index) => landmarks[index])
    .filter((point) => point && Number.isFinite(point.x + point.y));
  if (points.length < Math.ceil(indices.length * 0.6)) return null;
  return {
    x: points.reduce((sum, point) => sum + point.x, 0) / points.length,
    y: points.reduce((sum, point) => sum + point.y, 0) / points.length,
    confidence:
      points.reduce((sum, point) => sum + (point.presence ?? 1), 0) /
      points.length,
  };
}

function getEarAnchor(
  landmark: NormalizedLandmark | undefined,
  poseLandmarks: NormalizedLandmark[] | undefined,
  faceLandmarks: NormalizedLandmark[] | undefined,
  side: "left" | "right",
  frameTime: number,
): EarAnchor | null {
  if (!landmark || !Number.isFinite(landmark.x + landmark.y)) return null;
  const earConfidence = landmark.visibility ?? landmark.presence ?? 0;
  if (!Number.isFinite(earConfidence) || earConfidence < 0.35) return null;

  const groups =
    side === "left"
      ? {
          eye: [263, 249, 466, 390, 388, 387],
          temple: [356, 389, 251],
          cheek: [
            345, 346, 347, 348, 349, 350, 357, 355, 371, 266, 425, 411, 352,
          ],
          jaw: [454, 323, 361, 288, 397],
        }
      : {
          eye: [33, 7, 246, 163, 161, 160],
          temple: [127, 162, 54],
          cheek: [
            116, 117, 118, 119, 120, 121, 128, 126, 142, 36, 205, 187, 123,
          ],
          jaw: [234, 93, 132, 58, 172],
        };
  const eye = averageFacePoint(faceLandmarks, groups.eye);
  const temple = averageFacePoint(faceLandmarks, groups.temple);
  const cheek = averageFacePoint(faceLandmarks, groups.cheek);
  const jaw = averageFacePoint(faceLandmarks, groups.jaw);
  const nose = averageFacePoint(faceLandmarks, [168, 6, 197, 195, 5, 4, 1]);
  const forehead = averageFacePoint(
    faceLandmarks,
    [10, 338, 297, 332, 284, 251, 389, 356, 127, 162, 21, 54, 103, 67, 109],
  );
  const chin = averageFacePoint(
    faceLandmarks,
    [
      152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 454, 323, 361, 288, 397,
      365, 379, 378, 400, 377,
    ],
  );
  if (!eye || !temple || !cheek || !jaw || !nose || !forehead || !chin)
    return null;

  const poseEye = poseLandmarks?.[side === "left" ? 3 : 6];
  const poseEyeConfidence = poseEye?.visibility ?? poseEye?.presence ?? 0;
  const eyeWeight =
    poseEye && poseEyeConfidence >= 0.35
      ? Math.min(0.28, poseEyeConfidence * 0.28)
      : 0;
  const alignedEye = {
    x: eye.x * (1 - eyeWeight) + (poseEye?.x ?? eye.x) * eyeWeight,
    y: eye.y * (1 - eyeWeight) + (poseEye?.y ?? eye.y) * eyeWeight,
  };
  const poseNose = poseLandmarks?.[0];
  const poseNoseConfidence = poseNose?.visibility ?? poseNose?.presence ?? 0;
  const noseWeight =
    poseNose && poseNoseConfidence >= 0.35
      ? Math.min(0.2, poseNoseConfidence * 0.2)
      : 0;
  const alignedNose = {
    x: nose.x * (1 - noseWeight) + (poseNose?.x ?? nose.x) * noseWeight,
    y: nose.y * (1 - noseWeight) + (poseNose?.y ?? nose.y) * noseWeight,
  };
  const supportConfidence = Math.min(
    eye.confidence,
    temple.confidence,
    cheek.confidence,
    jaw.confidence,
    nose.confidence,
    forehead.confidence,
    chin.confidence,
  );
  return {
    x: landmark.x,
    y: landmark.y,
    eye: alignedEye,
    temple,
    cheek,
    jaw,
    nose: alignedNose,
    forehead,
    chin,
    confidence: earConfidence * 0.72 + supportConfidence * 0.28,
    detectedAt: frameTime,
  };
}

function retainRecentEar(
  candidate: EarAnchor | null,
  previous: EarAnchor | null,
  frameTime: number,
) {
  if (candidate) {
    if (
      !previous?.contour ||
      !previous.armRest ||
      frameTime - previous.detectedAt >= 350
    )
      return candidate;
    const shiftX = candidate.x - previous.x;
    const shiftY = candidate.y - previous.y;
    return {
      ...candidate,
      contour: previous.contour.map((point) => ({
        x: point.x + shiftX,
        y: point.y + shiftY,
      })),
      armRest: {
        x: previous.armRest.x + shiftX,
        y: previous.armRest.y + shiftY,
      },
      contourConfidence: previous.contourConfidence,
    };
  }
  return previous && frameTime - previous.detectedAt < 500 ? previous : null;
}

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hairCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const listenerRef = useRef<{
    track: MediaStreamTrack;
    handler: () => void;
  } | null>(null);
  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const poseLandmarkerRef = useRef<PoseLandmarker | null>(null);
  const hairSegmenterRef = useRef<ImageSegmenterType | null>(null);
  const animationRef = useRef<number | null>(null);
  const operationRef = useRef(0);
  const startingRef = useRef(false);
  const smoothedRef = useRef<Float32Array | null>(null);
  const poseRef = useRef<FacePose>(null);
  const earLandmarksRef = useRef<EarLandmarks>(null);
  const faceMeshIndicesRef = useRef<Uint16Array | null>(null);
  const scanStepRef = useRef<ScanStep>("front");
  const scanHoldRef = useRef<{
    start: number;
    yaw: number;
    eyeDistance: number;
  } | null>(null);
  const scanCapturesRef = useRef<ScanCaptures>({});
  const lastScanProgressUpdateRef = useRef(0);
  const audioGuidanceRef = useRef(true);
  const scanAudioContextRef = useRef<AudioContext | null>(null);
  const scanCueTimerRef = useRef<number | null>(null);
  const [experienceStep, setExperienceStep] = useState<"welcome" | "scan" | "ready" | "tryon">(
    "welcome",
  );
  const [cameraActive, setCameraActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [faceDetected, setFaceDetected] = useState(false);
  const [earDetected, setEarDetected] = useState(false);
  const [earTrackingReady, setEarTrackingReady] = useState(false);
  const [earTrackingFailed, setEarTrackingFailed] = useState(false);
  const [scanStep, setScanStep] = useState<ScanStep>("front");
  const [scanProgress, setScanProgress] = useState(0);
  const [scanCaptures, setScanCaptures] = useState<ScanCaptures>({});
  const [audioGuidance, setAudioGuidance] = useState(true);
  const [status, setStatus] = useState("Ready when you are");
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(0);
  const [showUploadControls, setShowUploadControls] = useState(false);
  const [scale, setScale] = useState(1);
  const [offsetY, setOffsetY] = useState(0);
  const [depthOffset, setDepthOffset] = useState(0);
  const [rotationOffset, setRotationOffset] = useState({
    pitch: 0,
    yaw: 0,
    roll: 0,
  });
  const [fullScreen, setFullScreen] = useState(false);
  const [captured, setCaptured] = useState<string | null>(null);
  const [debugMode, setDebugMode] = useState(false);
  const [debugFacePose, setDebugFacePose] = useState<FacePose>(null);
  const [debugTransform, setDebugTransform] = useState<{
    position: { x: number; y: number; z: number };
    rotation: { x: number; y: number; z: number };
    scale: number;
    nearTempleSide: "left" | "right" | null;
  } | null>(null);
  const [debugEarConfidence, setDebugEarConfidence] = useState<{
    left: number | null;
    right: number | null;
  }>({ left: null, right: null });
  const [debugEarAnchors, setDebugEarAnchors] = useState<{
    left: FaceSupportPoint | null;
    right: FaceSupportPoint | null;
  }>({ left: null, right: null });
  const [modelUrl, setModelUrl] = useState(DEFAULT_MODEL_URL);
  useEffect(() => {
    if (experienceStep !== "tryon" || !videoRef.current || !streamRef.current)
      return;
    videoRef.current.srcObject = streamRef.current;
    void videoRef.current.play().catch(() => undefined);
  }, [experienceStep]);

  const [modelStatus, setModelStatus] = useState("Loading GLB frame model…");
  const modelFileRef = useRef<HTMLInputElement>(null);

  function prepareScanAudio() {
    if (!audioGuidanceRef.current || typeof window === "undefined") return;
    try {
      const AudioContextConstructor = window.AudioContext;
      if (!AudioContextConstructor) return;
      if (!scanAudioContextRef.current)
        scanAudioContextRef.current = new AudioContextConstructor();
      if (scanAudioContextRef.current.state === "suspended") {
        void scanAudioContextRef.current.resume().catch(() => undefined);
      }
    } catch {
      // Spoken prompts can still work when the browser does not allow Web Audio.
    }
  }

  function announceScanStep(step: ScanStep) {
    if (!audioGuidanceRef.current || typeof window === "undefined") return;
    const announcement =
      step === "front"
        ? "Scan starting. Face the camera, look straight ahead, and hold still until you hear the tone."
        : step === "left"
          ? "Front view saved. Turn your head to your left about 45 degrees. Keep your left ear visible; I will save the profile when I detect it. Hold still until the tone."
          : step === "right"
            ? "Left view saved. Turn your head to your right about 45 degrees. Keep your right ear visible; I will save the profile when I detect it. Hold still until the tone."
            : "Right view saved. Your three view scan is complete. You can now choose your glasses.";

    if (scanCueTimerRef.current !== null)
      window.clearTimeout(scanCueTimerRef.current);
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    const context = scanAudioContextRef.current;
    if (context?.state === "running") {
      try {
        const oscillator = context.createOscillator();
        const gain = context.createGain();
        const now = context.currentTime;
        oscillator.type = "sine";
        oscillator.frequency.setValueAtTime(
          step === "complete" ? 660 : 880,
          now,
        );
        oscillator.frequency.setValueAtTime(
          step === "complete" ? 880 : 1174,
          now + 0.11,
        );
        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.exponentialRampToValueAtTime(0.16, now + 0.015);
        gain.gain.setValueAtTime(0.12, now + 0.12);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.23);
        oscillator.connect(gain);
        gain.connect(context.destination);
        oscillator.start(now);
        oscillator.stop(now + 0.24);
      } catch {
        // Continue with voice guidance if a browser cannot play the confirmation tone.
      }
    }
    if (
      !("speechSynthesis" in window) ||
      typeof SpeechSynthesisUtterance === "undefined"
    )
      return;
    scanCueTimerRef.current = window.setTimeout(() => {
      scanCueTimerRef.current = null;
      if (!audioGuidanceRef.current) return;
      const utterance = new SpeechSynthesisUtterance(announcement);
      utterance.rate = 0.95;
      utterance.pitch = 1;
      utterance.volume = 1;
      window.speechSynthesis.speak(utterance);
    }, 260);
  }

  function toggleAudioGuidance() {
    const enabled = !audioGuidanceRef.current;
    audioGuidanceRef.current = enabled;
    setAudioGuidance(enabled);
    if (enabled) {
      prepareScanAudio();
      if (cameraActive) announceScanStep(scanStepRef.current);
    } else {
      if (scanCueTimerRef.current !== null)
        window.clearTimeout(scanCueTimerRef.current);
      scanCueTimerRef.current = null;
      if (typeof window !== "undefined" && "speechSynthesis" in window)
        window.speechSynthesis.cancel();
    }
  }

  function recordScanProgress(
    frameTime: number,
    pose: FacePose,
    landmarks: Float32Array,
  ) {
    if (!pose || scanStepRef.current === "complete") return;
    const step = scanStepRef.current;
    const yaw = pose.yaw;
    const pitchAndRollAreLevel =
      Math.abs(pose.pitch) < 20 && Math.abs(pose.roll) < 20;
    const confident = pose.confidence >= 0.45;
    const inTargetPose =
      step === "front"
        ? Math.abs(yaw) <= 12
        : step === "left"
          ? yaw >= 28 && yaw <= 68
          : yaw <= -28 && yaw >= -68;
    const nearEar =
      step === "left"
        ? earLandmarksRef.current?.left
        : step === "right"
          ? earLandmarksRef.current?.right
          : null;
    const earReady =
      step === "front" || Boolean(nearEar && nearEar.confidence >= 0.35);
    if (!inTargetPose || !pitchAndRollAreLevel || !confident || !earReady) {
      scanHoldRef.current = null;
      if (frameTime - lastScanProgressUpdateRef.current > 100) {
        lastScanProgressUpdateRef.current = frameTime;
        setScanProgress(0);
      }
      return;
    }

    let hold = scanHoldRef.current;
    if (
      hold &&
      (Math.abs(yaw - hold.yaw) > 5 ||
        Math.abs(pose.eyeDistance / hold.eyeDistance - 1) > 0.09)
    ) {
      hold = null;
      scanHoldRef.current = null;
    }
    if (!hold) {
      hold = { start: frameTime, yaw, eyeDistance: pose.eyeDistance };
      scanHoldRef.current = hold;
    }
    const progress = Math.min(100, ((frameTime - hold.start) / 1000) * 100);
    if (frameTime - lastScanProgressUpdateRef.current > 90) {
      lastScanProgressUpdateRef.current = frameTime;
      setScanProgress(progress);
    }
    if (progress < 100) return;

    const capture: ScanCapture = {
      yaw,
      eyeDistance: pose.eyeDistance,
      depth: pose.depth,
      landmarks: new Float32Array(landmarks),
      capturedAt: Date.now(),
    };
    scanCapturesRef.current = { ...scanCapturesRef.current, [step]: capture };
    setScanCaptures(scanCapturesRef.current);
    const nextStep =
      step === "front" ? "left" : step === "left" ? "right" : "complete";
    scanStepRef.current = nextStep;
    scanHoldRef.current = null;
    setScanProgress(0);
    setScanStep(nextStep);
    setStatus(
      nextStep === "complete"
        ? "3 view scan complete"
        : nextStep === "left"
          ? "Front saved · turn your head left"
          : "Left saved · turn your head right",
    );
    announceScanStep(nextStep);
  }

  function restartScan() {
    scanStepRef.current = "front";
    scanHoldRef.current = null;
    scanCapturesRef.current = {};
    earLandmarksRef.current = null;
    setEarDetected(false);
    setScanCaptures({});
    setScanStep("front");
    setScanProgress(0);
    setStatus(
      cameraActive
        ? "Scan started · look straight ahead"
        : "Ready to scan your face",
    );
    if (cameraActive) announceScanStep("front");
  }

  function releaseCameraResources() {
    if (animationRef.current !== null)
      cancelAnimationFrame(animationRef.current);
    animationRef.current = null;
    landmarkerRef.current?.close();
    landmarkerRef.current = null;
    poseLandmarkerRef.current?.close();
    poseLandmarkerRef.current = null;
    hairSegmenterRef.current?.close();
    hairSegmenterRef.current = null;
    earLandmarksRef.current = null;
    const listener = listenerRef.current;
    if (listener) {
      listener.track.removeEventListener("ended", listener.handler);
      listenerRef.current = null;
    }
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    smoothedRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const canvas = canvasRef.current;
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    const hairCanvas = hairCanvasRef.current;
    hairCanvas?.getContext("2d")?.clearRect(0, 0, hairCanvas.width, hairCanvas.height);
  }

  async function startCamera() {
    if (startingRef.current || cameraActive) return;
    const showFaceDebug =
      process.env.NODE_ENV !== "production" &&
      new URLSearchParams(window.location.search).get("debugFace") === "1";
    if (showFaceDebug) setDebugMode(true);
    prepareScanAudio();
    startingRef.current = true;
    setStarting(true);
    setError("");
    setStatus("Requesting camera access…");
    const operation = ++operationRef.current;
    try {
      if (!navigator.mediaDevices?.getUserMedia)
        throw new Error(
          "Camera access needs a modern browser over HTTPS or localhost.",
        );
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      if (operation !== operationRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      const track = stream.getVideoTracks()[0];
      if (!track) throw new Error("No camera video track was provided.");
      const handleEnded = () => {
        if (operation !== operationRef.current) return;
        scanHoldRef.current = null;
        setScanProgress(0);
        earLandmarksRef.current = null;
        operationRef.current++;
        startingRef.current = false;
        poseRef.current = null;
        faceMeshIndicesRef.current = null;
        releaseCameraResources();
        setStarting(false);
        setCameraActive(false);
        setFaceDetected(false);
        setEarDetected(false);
        setEarTrackingReady(false);
        setEarTrackingFailed(false);
        setError("The camera disconnected. Reconnect it to continue.");
        setStatus("Camera disconnected");
      };
      track.addEventListener("ended", handleEnded, { once: true });
      listenerRef.current = { track, handler: handleEnded };
      const video = videoRef.current;
      if (!video) throw new Error("Camera preview is unavailable.");
      video.srcObject = stream;
      await video.play();
      if (operation !== operationRef.current) return;
      setStatus("Loading face tracking…");
      const { FilesetResolver, FaceLandmarker, PoseLandmarker, ImageSegmenter } =
        await import("@mediapipe/tasks-vision");
      const vision = await FilesetResolver.forVisionTasks(WASM_URL);
      if (operation !== operationRef.current) return;
      faceMeshIndicesRef.current = createFaceMeshIndices(
        FaceLandmarker.FACE_LANDMARKS_TESSELATION,
      );
      const options = {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" as const },
        runningMode: "VIDEO" as const,
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFacialTransformationMatrixes: true,
      };
      let landmarker: FaceLandmarker;
      try {
        landmarker = await FaceLandmarker.createFromOptions(vision, options);
      } catch (gpuError) {
        console.warn(
          "GPU face tracking unavailable; retrying on CPU.",
          gpuError,
        );
        landmarker = await FaceLandmarker.createFromOptions(vision, {
          ...options,
          baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
        });
      }
      if (operation !== operationRef.current) {
        landmarker.close();
        return;
      }
      landmarkerRef.current = landmarker;
      setCameraActive(true);
      setStatus("Scan started · look straight ahead");
      setEarTrackingReady(false);
      setEarTrackingFailed(false);
      setEarDetected(false);
      earLandmarksRef.current = null;
      announceScanStep(scanStepRef.current);
      const overlay = canvasRef.current;
      const context = overlay?.getContext("2d");
      if (!overlay || !context)
        throw new Error("Face tracking overlay could not be initialized.");
      let lastVideoTime = -1,
        lastPoseVideoTime = -1,
        lastPoseInferenceAt = 0,
        lastHairInferenceAt = 0,
        previousFrameTime = 0,
        hadFace = false,
        lostAt: number | null = null;
      let earContourInferenceInFlight = false;
      let earContourRequestId = 0;
      let lastDebugAt = 0;
      const hairMaskCanvas = document.createElement("canvas");
      let hairMaskReady = false;
      let hairLabels: string[] = [];
      let poseLandmarkerLoading = false;
      let hairSegmenterLoading = false;
      let poseLandmarkerAttempted = false;
      let hairSegmenterAttempted = false;
      function drawHairOcclusion(video: HTMLVideoElement) {
        const hairCanvas = hairCanvasRef.current;
        if (!hairCanvas) return;
        const width = video.videoWidth;
        const height = video.videoHeight;
        if (hairCanvas.width !== width || hairCanvas.height !== height) {
          hairCanvas.width = width;
          hairCanvas.height = height;
        }
        const hairContext = hairCanvas.getContext("2d");
        if (!hairContext) return;
        hairContext.clearRect(0, 0, width, height);
        if (!hairMaskReady) return;
        hairContext.drawImage(video, 0, 0, width, height);
        hairContext.globalCompositeOperation = "destination-in";
        hairContext.drawImage(hairMaskCanvas, 0, 0, width, height);
        hairContext.globalCompositeOperation = "destination-out";
        const face = smoothedRef.current;
        if (face && face.length >= 478 * 3) {
          hairContext.beginPath();
          FACE_GUIDE_CONTOUR.forEach((landmarkIndex, index) => {
            const offset = landmarkIndex * 3;
            const x = face[offset] * width;
            const y = face[offset + 1] * height;
            if (index === 0) hairContext.moveTo(x, y);
            else hairContext.lineTo(x, y);
          });
          hairContext.closePath();
          hairContext.fill();
        }
        hairContext.globalCompositeOperation = "source-over";
      }
      async function loadSideTrackingModels() {
        if (
          poseLandmarkerRef.current ||
          poseLandmarkerLoading ||
          poseLandmarkerAttempted
        ) return;
        poseLandmarkerAttempted = true;
        poseLandmarkerLoading = true;
        try {
          const poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: "CPU" },
            runningMode: "VIDEO",
            numPoses: 1,
            minPoseDetectionConfidence: 0.4,
            minPosePresenceConfidence: 0.4,
            minTrackingConfidence: 0.4,
          });
          if (operation !== operationRef.current) {
            poseLandmarker.close();
            return;
          }
          poseLandmarkerRef.current = poseLandmarker;
          setEarTrackingReady(true);
        } catch (poseError) {
          console.warn(
            "Ear tracking model unavailable; continuing with face tracking only.",
            poseError,
          );
          if (operation === operationRef.current) {
            setEarTrackingReady(false);
            setEarTrackingFailed(true);
          }
        } finally {
          poseLandmarkerLoading = false;
        }
      }
      async function loadHairSegmenter() {
        if (
          hairSegmenterRef.current ||
          hairSegmenterLoading ||
          hairSegmenterAttempted
        ) return;
        hairSegmenterAttempted = true;
        hairSegmenterLoading = true;
        const options = {
          baseOptions: {
            modelAssetPath: HAIR_SEGMENTER_MODEL_URL,
            delegate: "GPU" as const,
          },
          runningMode: "VIDEO" as const,
          outputCategoryMask: true,
          outputConfidenceMasks: false,
        };
        let segmenter: ImageSegmenterType | null = null;
        try {
          try {
            segmenter = await ImageSegmenter.createFromOptions(vision, options);
          } catch (gpuError) {
            console.warn(
              "GPU hair segmentation unavailable; retrying on CPU.",
              gpuError,
            );
            segmenter = await ImageSegmenter.createFromOptions(vision, {
              ...options,
              baseOptions: {
                modelAssetPath: HAIR_SEGMENTER_MODEL_URL,
                delegate: "CPU",
              },
            });
          }
          if (operation !== operationRef.current) {
            segmenter.close();
            return;
          }
          hairSegmenterRef.current = segmenter;
        } catch (segmenterError) {
          console.warn(
            "Hair occlusion unavailable; continuing with face tracking only.",
            segmenterError,
          );
        } finally {
          hairSegmenterLoading = false;
        }
      }
      function drawHints(
        points: NormalizedLandmark[],
        width: number,
        height: number,
        alpha: number,
      ) {
        const values = smoothedRef.current;
        if (!values) return;
        context!.save();
        // The video is mirrored with CSS; detector and ear coordinates remain
        // in raw camera space, so mirror this diagnostic canvas once as well.
        context!.translate(width, 0);
        context!.scale(-1, 1);
        context!.globalAlpha = alpha;
        context!.strokeStyle = "rgba(212,179,120,.62)";
        context!.fillStyle = "#e4c58f";
        context!.lineWidth = Math.max(1, width / 1000);
        const trace = (indices: number[], close = false) => {
          context!.beginPath();
          indices.forEach((index, pointIndex) => {
            const offset = index * 3;
            if (offset + 1 >= values.length) return;
            if (pointIndex === 0)
              context!.moveTo(
                values[offset] * width,
                values[offset + 1] * height,
              );
            else
              context!.lineTo(
                values[offset] * width,
                values[offset + 1] * height,
              );
          });
          if (close) context!.closePath();
          context!.stroke();
        };
        trace(FACE_GUIDE_CONTOUR, true);
        trace(LEFT_EYE_CONTOUR, true);
        trace(RIGHT_EYE_CONTOUR, true);
        trace(LEFT_BROW_CONTOUR);
        trace(RIGHT_BROW_CONTOUR);
        trace(LEFT_CHEEK_CONTOUR);
        trace(RIGHT_CHEEK_CONTOUR);
        trace(UPPER_FOREHEAD_CONTOUR);
        trace(NOSE_CONTOUR);
        trace(CHIN_CONTOUR);
        trace(LIP_CONTOUR, true);
        for (const index of [33, 133, 362, 263, 1, 6, 168, 152, 234, 454]) {
          const pos = index * 3;
          if (pos >= values.length) continue;
          context!.beginPath();
          context!.arc(
            values[pos] * width,
            values[pos + 1] * height,
            [1, 6, 168, 152].includes(index) ? 2.6 : 2,
            0,
            Math.PI * 2,
          );
          context!.fill();
        }
        const markCenter = (indices: number[], color: string, radius: number) => {
          const valid = indices.filter((index) => index * 3 + 1 < values.length);
          if (!valid.length) return;
          const center = valid.reduce(
            (sum, index) => ({
              x: sum.x + values[index * 3] / valid.length,
              y: sum.y + values[index * 3 + 1] / valid.length,
            }),
            { x: 0, y: 0 },
          );
          context!.beginPath();
          context!.arc(center.x * width, center.y * height, radius, 0, Math.PI * 2);
          context!.fillStyle = color;
          context!.fill();
        };
        markCenter(LEFT_EYE_CONTOUR, "#3787ff", Math.max(3, width / 250));
        markCenter(RIGHT_EYE_CONTOUR, "#ff465f", Math.max(3, width / 250));
        markCenter([168, 6], "#ffffff", Math.max(3, width / 260));
        markCenter([10, 152], "#f4d36e", Math.max(3, width / 280));
        const ears = earLandmarksRef.current;
        for (const [side, ear] of [
          ["left", ears?.left],
          ["right", ears?.right],
        ] as const) {
          if (!ear || ear.confidence < 0.35) continue;
          const sideColor = side === "left" ? "#3787ff" : "#ff465f";
          context!.strokeStyle = sideColor;
          context!.fillStyle = sideColor;
          context!.beginPath();
          context!.moveTo(ear.eye.x * width, ear.eye.y * height);
          context!.lineTo(ear.temple.x * width, ear.temple.y * height);
          context!.lineTo(ear.cheek.x * width, ear.cheek.y * height);
          context!.lineTo(ear.x * width, ear.y * height);
          context!.lineTo(ear.jaw.x * width, ear.jaw.y * height);
          context!.stroke();
          for (const support of [
            ear.eye,
            ear.temple,
            ear.cheek,
            ear.nose,
            ear.forehead,
            ear.chin,
            ear.jaw,
          ]) {
            context!.beginPath();
            context!.arc(
              support.x * width,
              support.y * height,
              2.2,
              0,
              Math.PI * 2,
            );
            context!.fill();
          }
          context!.beginPath();
          context!.arc(
            ear.x * width,
            ear.y * height,
            Math.max(4, width / 180),
            0,
            Math.PI * 2,
          );
          context!.stroke();
          if (ear.contour?.length === 55) {
            const traceEar = (indices: number[], color: string) => {
              context!.strokeStyle = color;
              context!.lineWidth = Math.max(1.3, width / 1250);
              context!.beginPath();
              indices.forEach((index, pointIndex) => {
                const point = ear.contour?.[index];
                if (!point) return;
                if (pointIndex === 0)
                  context!.moveTo(point.x * width, point.y * height);
                else context!.lineTo(point.x * width, point.y * height);
              });
              context!.stroke();
            };
            traceEar(EAR_OUTER_HELIX, sideColor);
            traceEar(EAR_INNER_HELIX, sideColor);
            traceEar(EAR_CONCHA, sideColor);
            traceEar(EAR_SUPERIOR_CRUS, sideColor);
            context!.fillStyle = "rgba(251, 226, 171, .95)";
            for (const point of ear.contour) {
              context!.beginPath();
              context!.arc(
                point.x * width,
                point.y * height,
                1.15,
                0,
                Math.PI * 2,
              );
              context!.fill();
            }
            if (ear.armRest) {
              context!.fillStyle = "#fff1c6";
              context!.beginPath();
              context!.arc(
                ear.armRest.x * width,
                ear.armRest.y * height,
                3.3,
                0,
                Math.PI * 2,
              );
              context!.fill();
            }
          }
        }
        context!.restore();
        void points;
      }
      function detect(frameTime: number) {
        if (operation !== operationRef.current) return;
        try {
          const current = videoRef.current,
            detector = landmarkerRef.current;
          if (
            current &&
            detector &&
            current.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
            current.videoWidth > 0 &&
            current.currentTime !== lastVideoTime
          ) {
            lastVideoTime = current.currentTime;
            const results = detector.detectForVideo(current, frameTime);
            const width = current.videoWidth,
              height = current.videoHeight;
            const points = results.faceLandmarks[0];
            const sideAngle = Math.abs(poseRef.current?.yaw ?? 0);
            if (points && sideAngle >= 16) {
              void loadSideTrackingModels();
              void loadHairSegmenter();
            } else if (sideAngle < 12) {
              hairMaskReady = false;
            }
            const hairSegmenter = hairSegmenterRef.current;
            if (
              hairSegmenter &&
              points &&
              sideAngle >= 18 &&
              frameTime - lastHairInferenceAt >= 280
            ) {
              lastHairInferenceAt = frameTime;
              try {
                if (!hairLabels.length) hairLabels = hairSegmenter.getLabels();
                hairSegmenter.segmentForVideo(current, frameTime, (result) => {
                  try {
                    const mask = result.categoryMask;
                    if (!mask) return;
                    const categories = mask.getAsUint8Array();
                    const hairIndex = hairLabels.indexOf("hair");
                    if (hairIndex < 0) return;
                    if (
                      hairMaskCanvas.width !== mask.width ||
                      hairMaskCanvas.height !== mask.height
                    ) {
                      hairMaskCanvas.width = mask.width;
                      hairMaskCanvas.height = mask.height;
                    }
                    const maskContext = hairMaskCanvas.getContext("2d");
                    if (!maskContext) return;
                    const image = maskContext.createImageData(mask.width, mask.height);
                    for (let pixel = 0; pixel < categories.length; pixel += 1) {
                      const offset = pixel * 4;
                      image.data[offset] = 255;
                      image.data[offset + 1] = 255;
                      image.data[offset + 2] = 255;
                      image.data[offset + 3] = categories[pixel] === hairIndex ? 255 : 0;
                    }
                    maskContext.putImageData(image, 0, 0);
                    hairMaskReady = true;
                  } finally {
                    result.close();
                  }
                });
              } catch (hairError) {
                console.warn("Hair segmentation paused; continuing with face tracking.", hairError);
                hairSegmenterRef.current?.close();
                hairSegmenterRef.current = null;
              }
            }
            drawHairOcclusion(current);
            const earDetector = poseLandmarkerRef.current;
            if (
              earDetector &&
              scanStepRef.current !== "front" &&
              sideAngle >= 14 &&
              frameTime - lastPoseInferenceAt >= 140 &&
              current.currentTime !== lastPoseVideoTime
            ) {
              lastPoseInferenceAt = frameTime;
              lastPoseVideoTime = current.currentTime;
              try {
                const earResult = earDetector.detectForVideo(
                  current,
                  frameTime,
                );
                const poseLandmarks = earResult.landmarks[0];
                const previousEars = earLandmarksRef.current;
                const ears: EarLandmarks = {
                  left: retainRecentEar(
                    getEarAnchor(
                      poseLandmarks?.[7],
                      poseLandmarks,
                      points,
                      "left",
                      frameTime,
                    ),
                    previousEars?.left ?? null,
                    frameTime,
                  ),
                  right: retainRecentEar(
                    getEarAnchor(
                      poseLandmarks?.[8],
                      poseLandmarks,
                      points,
                      "right",
                      frameTime,
                    ),
                    previousEars?.right ?? null,
                    frameTime,
                  ),
                };
                earLandmarksRef.current = ears.left || ears.right ? ears : null;
                const step = scanStepRef.current;
                const observedNearSide =
                  !ears.left
                    ? "right"
                    : !ears.right
                      ? "left"
                      : ears.left.confidence >= ears.right.confidence
                        ? "left"
                        : "right";
                const nearEar =
                  step === "left"
                    ? ears.left
                    : step === "right"
                      ? ears.right
                      : ears[observedNearSide];
                setEarDetected(Boolean(nearEar));
                const nearSide =
                  step === "left"
                    ? "left"
                    : step === "right"
                      ? "right"
                      : observedNearSide;
                const forehead = averageFacePoint(
                  points,
                  [
                    10, 338, 297, 332, 284, 251, 389, 356, 127, 162, 21, 54,
                    103, 67, 109,
                  ],
                );
                const chin = averageFacePoint(
                  points,
                  [
                    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 454, 323,
                    361, 288, 397, 365, 379, 378, 400, 377,
                  ],
                );
                const faceHeightPixels =
                  forehead && chin
                    ? Math.hypot(
                        (forehead.x - chin.x) * width,
                        (forehead.y - chin.y) * height,
                      )
                    : 0;
                if (
                  nearEar &&
                  faceHeightPixels >= 48 &&
                  !earContourInferenceInFlight
                ) {
                  const requestEar = nearEar;
                  earContourInferenceInFlight = true;
                  const requestId = ++earContourRequestId;
                  void detectEarContour(
                    current,
                    { x: requestEar.x, y: requestEar.y },
                    faceHeightPixels,
                  )
                    .then((contour) => {
                      if (
                        !contour ||
                        operation !== operationRef.current ||
                        requestId !== earContourRequestId
                      )
                        return;
                      const latestEars = earLandmarksRef.current;
                      const latestEar = latestEars?.[nearSide];
                      if (
                        !latestEars ||
                        !latestEar ||
                        Math.abs(latestEar.detectedAt - requestEar.detectedAt) >
                          350
                      )
                        return;
                      const shiftX = latestEar.x - requestEar.x;
                      const shiftY = latestEar.y - requestEar.y;
                      const points = contour.points.map((point, index) => {
                        const previous = latestEar.contour?.[index];
                        const x = point.x + shiftX;
                        const y = point.y + shiftY;
                        return previous
                          ? {
                              x: previous.x * 0.45 + x * 0.55,
                              y: previous.y * 0.45 + y * 0.55,
                            }
                          : { x, y };
                      });
                      const armRest = {
                        x: contour.armRest.x + shiftX,
                        y: contour.armRest.y + shiftY,
                      };
                      earLandmarksRef.current = {
                        ...latestEars,
                        [nearSide]: {
                          ...latestEar,
                          contour: points,
                          armRest: latestEar.armRest
                            ? {
                                x:
                                  latestEar.armRest.x * 0.45 + armRest.x * 0.55,
                                y:
                                  latestEar.armRest.y * 0.45 + armRest.y * 0.55,
                              }
                            : armRest,
                          contourConfidence: contour.confidence,
                        },
                      };
                    })
                    .catch((earContourError: unknown) => {
                      console.warn(
                        "55-point ear contour is unavailable; keeping the pose ear anchor.",
                        earContourError,
                      );
                    })
                    .finally(() => {
                      earContourInferenceInFlight = false;
                    });
                }
              } catch (earError) {
                console.warn(
                  "Ear tracking paused while face tracking continues.",
                  earError,
                );
                poseLandmarkerRef.current?.close();
                poseLandmarkerRef.current = null;
                earLandmarksRef.current = null;
                setEarTrackingReady(false);
                setEarTrackingFailed(true);
                setEarDetected(false);
              }
            }
            if (overlay!.width !== width || overlay!.height !== height) {
              overlay!.width = width;
              overlay!.height = height;
            }
            context!.clearRect(0, 0, width, height);
            const delta = previousFrameTime
              ? frameTime - previousFrameTime
              : 1000 / 30;
            previousFrameTime = frameTime;
            const smoothing = 1 - Math.exp(-Math.max(0, delta) / 30);
            if (points) {
              let values = smoothedRef.current;
              if (!values || values.length !== points.length * 3) {
                values = new Float32Array(points.length * 3);
                smoothedRef.current = values;
                for (let i = 0; i < points.length; i++) {
                  const p = i * 3;
                  values[p] = points[i].x;
                  values[p + 1] = points[i].y;
                  values[p + 2] = points[i].z;
                }
              } else
                for (let i = 0; i < points.length; i++) {
                  const p = i * 3;
                  values[p] += (points[i].x - values[p]) * smoothing;
                  values[p + 1] += (points[i].y - values[p + 1]) * smoothing;
                  values[p + 2] += (points[i].z - values[p + 2]) * smoothing;
                }
              if (showFaceDebug) drawHints(points, width, height, 1);
              lostAt = null;
              const anchors = estimateFaceFitAnchors(points, width, height);
              if (anchors) {
                const headPose = estimateHeadRotation(
                  results.facialTransformationMatrixes[0],
                );
                const fallbackRoll = (-anchors.roll * Math.PI) / 180;
                const nextPose: NonNullable<FacePose> = {
                  ...anchors,
                  videoWidth: width,
                  videoHeight: height,
                  // The quaternion is already reflected into the selfie-view
                  // basis. These angles remain for scan guidance and debug only.
                  roll: -(headPose?.roll ?? anchors.roll),
                  yaw: -(headPose?.yaw ?? 0),
                  pitch: -(headPose?.pitch ?? 0),
                  orientation: headPose?.quaternion ?? {
                    x: 0,
                    y: 0,
                    z: Math.sin(fallbackRoll / 2),
                    w: Math.cos(fallbackRoll / 2),
                  },
                };
                const poseSmoothing = 1 - Math.exp(-Math.max(1, delta) / 75);
                const currentPose = smoothFacePose(
                  poseRef.current,
                  nextPose,
                  poseSmoothing,
                );
                poseRef.current = currentPose;
                if (showFaceDebug && frameTime - lastDebugAt >= 100) {
                  lastDebugAt = frameTime;
                  setDebugFacePose(currentPose);
                  setDebugEarConfidence({
                    left: earLandmarksRef.current?.left?.confidence ?? null,
                    right: earLandmarksRef.current?.right?.confidence ?? null,
                  });
                  setDebugEarAnchors({
                    left: earLandmarksRef.current?.left ?? null,
                    right: earLandmarksRef.current?.right ?? null,
                  });
                }
                recordScanProgress(frameTime, currentPose, values);
              } else {
                poseRef.current = null;
                setDebugFacePose(null);
                earLandmarksRef.current = null;
                setEarDetected(false);

                scanHoldRef.current = null;
                if (scanStepRef.current !== "complete") setScanProgress(0);
                if (hadFace) {
                  hadFace = false;
                  setFaceDetected(false);

                  setStatus("Center your full face in view…");
                }
              }
              if (!hadFace) {
                hadFace = true;
                setFaceDetected(true);
                setStatus("Face tracking active");
              }
            } else {
              if (showFaceDebug) setDebugFacePose(null);
              scanHoldRef.current = null;
              earLandmarksRef.current = null;
              setEarDetected(false);
              if (scanStepRef.current !== "complete") setScanProgress(0);
              if (hadFace) {
                hadFace = false;
                lostAt = frameTime;
                poseRef.current = null;
                setFaceDetected(false);
                setStatus("Looking for your face…");
              }
              const timeLost = lostAt === null ? Infinity : frameTime - lostAt;
              if (showFaceDebug && timeLost < 350)
                drawHints([], width, height, 1 - timeLost / 350);
              else if (timeLost >= 350) smoothedRef.current = null;
            }
          }
          animationRef.current = requestAnimationFrame(detect);
        } catch (trackingError) {
          console.error("Face tracking stopped:", trackingError);
          animationRef.current = null;
          poseRef.current = null;
          setError(
            trackingError instanceof Error
              ? trackingError.message
              : "Face tracking stopped unexpectedly.",
          );
          setStatus("Tracking stopped");
          setFaceDetected(false);
        }
      }
      animationRef.current = requestAnimationFrame(detect);
    } catch (startError) {
      if (operation !== operationRef.current) return;
      console.error("Unable to start camera and face tracking:", startError);
      releaseCameraResources();
      setCameraActive(false);
      setError(describeCameraError(startError));
      setStatus("Unable to start camera");
    } finally {
      if (operation === operationRef.current) {
        startingRef.current = false;
        setStarting(false);
      }
    }
  }

  function stopCamera() {
    operationRef.current++;
    startingRef.current = false;
    scanHoldRef.current = null;
    setScanProgress(0);
    poseRef.current = null;
    faceMeshIndicesRef.current = null;
    releaseCameraResources();
    setStarting(false);
    setCameraActive(false);
    setFaceDetected(false);
    setEarDetected(false);
    setEarTrackingReady(false);
    setEarTrackingFailed(false);
    setError("");
    setStatus("Ready when you are");
    if (scanCueTimerRef.current !== null)
      window.clearTimeout(scanCueTimerRef.current);
    scanCueTimerRef.current = null;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
  }
  useEffect(
    () => () => {
      operationRef.current++;
      startingRef.current = false;
      releaseCameraResources();
      if (scanCueTimerRef.current !== null)
        window.clearTimeout(scanCueTimerRef.current);
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      void scanAudioContextRef.current?.close();
      scanAudioContextRef.current = null;
    },
    [],
  );
  useEffect(() => {
    if (!modelUrl.startsWith("blob:")) return;
    return () => URL.revokeObjectURL(modelUrl);
  }, [modelUrl]);

  useEffect(() => {
    if (!fullScreen) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setFullScreen(false);
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [fullScreen]);

  function resetCalibration() {
    setScale(1);
    setOffsetY(0);
    setDepthOffset(0);
    setRotationOffset({ pitch: 0, yaw: 0, roll: 0 });
  }

  async function uploadModel(file?: File) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".glb")) {
      setError("Choose a .glb model with its textures embedded.");
      return;
    }
    if (file.size > 50 * 1024 * 1024) {
      setError("3D models must be smaller than 50 MB.");
      return;
    }
    try {
      const header = new DataView(await file.slice(0, 12).arrayBuffer());
      if (
        file.size < 12 ||
        header.getUint32(0, true) !== 0x46546c67 ||
        header.getUint32(4, true) !== 2 ||
        header.getUint32(8, true) !== file.size
      ) {
        setError("This is not a valid binary glTF 2.0 (.glb) file.");
        return;
      }
    } catch (modelError) {
      console.error("Unable to validate uploaded GLB:", modelError);
      setError("That model could not be read. Choose a valid GLB 2.0 file.");
      return;
    }
    resetCalibration();
    setModelUrl(URL.createObjectURL(file));
    setError("");
    setShowUploadControls(true);
  }
  function capture() {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return;
    const shot = document.createElement("canvas");
    shot.width = video.videoWidth;
    shot.height = video.videoHeight;
    const ctx = shot.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.translate(shot.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0);
    if (canvasRef.current)
      ctx.drawImage(canvasRef.current, 0, 0, shot.width, shot.height);
    ctx.restore();
    const glassesCanvas = document.querySelector<HTMLCanvasElement>(
      ".glasses-3d-layer canvas",
    );
    if (glassesCanvas)
      ctx.drawImage(glassesCanvas, 0, 0, shot.width, shot.height);
    const hairCanvas = hairCanvasRef.current;
    if (hairCanvas) {
      ctx.save();
      ctx.translate(shot.width, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(hairCanvas, 0, 0, shot.width, shot.height);
      ctx.restore();
    }
    setCaptured(shot.toDataURL("image/jpeg", 0.9));
  }
  const frame = FRAMES[selected];
  const customModel = !FRAMES.some((item) => item.modelUrl === modelUrl);
  const scanComplete = scanStep === "complete";
  const scanScaleProfiles: ScanScaleProfiles = {
    front: scanCaptures.front,
    left: scanCaptures.left,
    right: scanCaptures.right,
  };
  const cameraStatusTitle = starting
    ? "Preparing your fitting room"
    : cameraActive
      ? faceDetected
        ? scanComplete
          ? "Live fitting is ready"
          : "Face found"
        : scanComplete
          ? "Find your face to continue"
          : "Center your face in view"
      : status;
  const cameraStatusDetail = !cameraActive
    ? scanComplete
      ? "Start the camera to see the frame move with you."
      : "A quick three-view scan helps the frame follow you naturally."
    : !faceDetected
      ? scanComplete
        ? "Your frame will return when your face is back in view."
        : "Keep your full face in view while we scan."
      : scanComplete
        ? "Turn naturally to check how the frame sits from every angle."
        : scanStep === "front"
          ? SCAN_COPY.front.instruction
          : earTrackingFailed
            ? "Side-view tracking is unavailable. Restart the scan to try again."
            : earDetected
              ? "Your ear is in view. Hold still while we save this side."
              : earTrackingReady
                ? "Turn until your ear is visible, then hold still."
                : "Side-view tracking is getting ready.";

  return (
    <main className={fullScreen ? "tryon-app is-fullscreen" : "tryon-app"}>
      {!fullScreen && (
        <header className="tryon-header">
          <div className="tryon-brand">
            <span className="brand-symbol">◉</span>
            <span>VIRTUAL TRY-ON</span>
          </div>
          <div className="header-caption">3D EYEWEAR FITTING</div>
          <div className="header-live">
            <i className={cameraActive ? "live-dot active" : "live-dot"} />
            {cameraActive ? "CAMERA ACTIVE" : "READY TO FIT"}
          </div>
        </header>
      )}

      {experienceStep === "welcome" ? (
        <section className="welcome-experience" aria-labelledby="welcome-title">
          <div className="welcome-orbit" aria-hidden="true"><div className="welcome-frame"><i /><b /><span /></div><div className="welcome-spark welcome-spark-one" /><div className="welcome-spark welcome-spark-two" /></div>
          <span className="workspace-kicker">A NEW WAY TO FIND YOUR FRAME</span>
          <h1 id="welcome-title">Discover your <em>perfect frames.</em></h1>
          <p>See how they look on you — instantly. A quick guided face scan helps every pair follow your movements.</p>
          {error && <p role="alert" className="error-message welcome-error">{error}</p>}
          <button className="primary-action welcome-start" type="button" onClick={() => { setExperienceStep("scan"); void startCamera(); }} disabled={starting}>{starting ? "Preparing your camera…" : "Start virtual try-on"}<span>↗</span></button>
          <div className="welcome-assurances"><span>◈ Camera stays on this device</span><span>◷ About 20 seconds</span></div>
        </section>
      ) : experienceStep === "scan" ? (
        <section className="scan-experience" aria-label="Face scan setup">
          <div className="scan-intro">
            <span className="workspace-kicker">
              PERSONAL FITTING SEQUENCE · STEP 01
            </span>
            <h1>
              Find your <em>perfect fit.</em>
            </h1>
            <p>
              Look into the camera. We’ll map your face so every frame feels
              made for you.
            </p>
          </div>
          <div className="scan-stage">
            <div className="scan-camera" id="camera-view">
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="camera-video"
              />
              <canvas ref={canvasRef} className="tracking-canvas" />
              <canvas
                ref={hairCanvasRef}
                className="hair-occlusion-canvas"
                aria-hidden="true"
              />
              {!cameraActive && (
                <div className="scan-placeholder">
                  <div className="placeholder-orbit">
                    <div className="placeholder-head">
                      <span />
                      <i />
                      <b />
                    </div>
                  </div>
                  <strong>Your fitting starts here</strong>
                  <small>Enable your camera to begin the face scan</small>
                </div>
              )}
              <div
                className={`face-guide ${faceDetected ? "face-guide-active" : ""}`}
              >
                <span />
                <i />
                <b />
              </div>
              {cameraActive && (
                <div className="scan-instruction-chip">
                  <span className="face-pulse" />
                  {faceDetected
                    ? SCAN_COPY[scanStep].title
                    : "Position your face inside the guide"}
                </div>
              )}
              {starting && (
                <div className="camera-loading">
                  <span className="spinner" /> Preparing camera…
                </div>
              )}
              <div className="scan-checklist">
                <div
                  className={
                    cameraActive && faceDetected
                      ? "check-item is-ok"
                      : "check-item"
                  }
                >
                  <span>{cameraActive && faceDetected ? "✓" : "01"}</span>
                  <small>Face detected</small>
                </div>
                <div
                  className={
                    scanCaptures.front ? "check-item is-ok" : "check-item"
                  }
                >
                  <span>{scanCaptures.front ? "✓" : "02"}</span>
                  <small>Look straight</small>
                </div>
                <div
                  className={
                    scanCaptures.left && scanCaptures.right
                      ? "check-item is-ok"
                      : "check-item"
                  }
                >
                  <span>
                    {scanCaptures.left && scanCaptures.right ? "✓" : "03"}
                  </span>
                  <small>Side profile</small>
                </div>
              </div>
            </div>
            <div className="scan-side">
              <div className="scan-side-top">
                <span className="workspace-kicker">FACE SCAN</span>
                <strong>{Math.round(scanProgress)}%</strong>
              </div>
              <h2>
                {scanComplete
                  ? "You’re all set."
                  : cameraActive
                    ? SCAN_COPY[scanStep].title
                    : "A better fit starts with you."}
              </h2>
              <p>
                {scanComplete
                  ? "Your face profile is ready. Continue to explore the collection and see frames on your face in real time."
                  : cameraActive
                    ? SCAN_COPY[scanStep].instruction
                    : "A quick three-angle scan helps the virtual frames follow your face as you move."}
              </p>
              <div className="scan-progress-track">
                <div
                  style={{ width: `${scanComplete ? 100 : scanProgress}%` }}
                />
              </div>
              <div className="scan-step-list">
                {SCAN_STEPS.map((step, index) => (
                  <div
                    key={step}
                    className={
                      scanCaptures[step]
                        ? "scan-step is-done"
                        : step === scanStep
                          ? "scan-step is-current"
                          : "scan-step"
                    }
                  >
                    <span>{scanCaptures[step] ? "✓" : `0${index + 1}`}</span>
                    <div>
                      <strong>
                        {step === "front"
                          ? "Front view"
                          : step === "left"
                            ? "Left profile"
                            : "Right profile"}
                      </strong>
                      <small>
                        {scanCaptures[step]
                          ? "Captured"
                          : step === scanStep
                            ? "In progress"
                            : "Up next"}
                      </small>
                    </div>
                  </div>
                ))}
              </div>
              {error && (
                <p role="alert" className="error-message">
                  {error}
                </p>
              )}
              {earTrackingFailed && cameraActive && !scanComplete && (
                <p role="alert" className="error-message">
                  Side-view tracking is unavailable. Please try again.
                </p>
              )}
              {!cameraActive ? (
                <button
                  className="camera-button primary-action"
                  type="button"
                  onClick={startCamera}
                  disabled={starting}
                >
                  {starting ? "Connecting…" : "Start face scan"} <span>↗</span>
                </button>
              ) : scanComplete ? (
                <button
                  className="camera-button primary-action"
                  type="button"
                  onClick={() => setExperienceStep("ready")}
                >
                  Finish scan <span>→</span>
                </button>
              ) : (
                <button
                  className="camera-button secondary-action"
                  type="button"
                  onClick={restartScan}
                >
                  Restart scan ↻
                </button>
              )}
              <div className="scan-privacy">
                <span>◈</span>
                <div>
                  <strong>Your privacy matters</strong>
                  <small>
                    Face tracking runs locally in your browser. Your camera feed
                    is not uploaded.
                  </small>
                </div>
              </div>
              <button
                type="button"
                className="sound-toggle"
                onClick={toggleAudioGuidance}
                aria-pressed={audioGuidance}
              >
                {audioGuidance ? "Sound guidance: on" : "Sound guidance: off"}
              </button>
            </div>
          </div>
        </section>
      ) : experienceStep === "ready" ? (
        <section className="ready-experience" aria-labelledby="ready-title">
          <div className="ready-mark" aria-hidden="true">✓</div>
          <span className="workspace-kicker">FACE PROFILE COMPLETE</span>
          <h1 id="ready-title">You’re all set.<br /><em>Let’s find your look.</em></h1>
          <p>Your scan is ready. The camera stays active while you explore and switch frames.</p>
          <button className="primary-action welcome-start" type="button" onClick={() => setExperienceStep("tryon")}>Explore glasses <span>→</span></button>
        </section>
      ) : (
        <section
          className="tryon-workspace"
          aria-label="Virtual eyewear try-on"
        >
          <div className="workspace-heading">
            <div>
              <span className="workspace-kicker">
                YOUR VIRTUAL FITTING ROOM
              </span>
              <h1>
                Try it <em>on.</em>
              </h1>
            </div>
            <p>
              Select a frame, start your camera and see how it looks from every
              angle.
            </p>
          </div>

          <div className="tryon-layout">
            <section
              className="preview-column"
              aria-label="Live camera preview"
            >
              <div className="preview-shell">
                <div className="preview-toolbar">
                  <span>
                    <i
                      className={cameraActive ? "live-dot active" : "live-dot"}
                    />
                    {cameraActive ? "LIVE PREVIEW" : "CAMERA PREVIEW"}
                  </span>
                  <span>
                    {String(selected + 1).padStart(2, "0")} /{" "}
                    {String(FRAMES.length).padStart(2, "0")}
                  </span>
                </div>
                <div className="camera-view" id="camera-view">
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="camera-video"
                  />
                  <canvas ref={canvasRef} className="tracking-canvas" />
                  <canvas
                    ref={hairCanvasRef}
                    className="hair-occlusion-canvas"
                    aria-hidden="true"
                  />
                  <Glasses3D
                    poseRef={poseRef}
                    landmarksRef={smoothedRef}
                    faceMeshIndicesRef={faceMeshIndicesRef}
                    modelUrl={modelUrl}
                    templeMeshNames={customModel ? undefined : frame.templeMeshNames}
                    scanProfiles={scanScaleProfiles}
                    cameraActive={cameraActive}
                    debugMode={debugMode}
                    onDebugUpdate={setDebugTransform}
                    scale={scale}
                    offsetY={offsetY}
                    depthOffset={depthOffset}
                    rotationOffset={rotationOffset}
                    onModelStatus={setModelStatus}
                  />
                  {cameraActive && faceDetected && (
                    <div className="face-label">
                      <span className="face-pulse" />{" "}
                      {scanComplete ? "LIVE TRY-ON" : "FACE TRACKING"}{" "}
                      <span>·</span>{" "}
                      {scanComplete
                        ? "TURN TO PREVIEW"
                        : SCAN_COPY[scanStep].title.toUpperCase()}
                    </div>
                  )}
                  {debugMode && debugFacePose && (
                    <div className="tracking-debug" aria-live="off">
                      <strong>DEV TRACKING</strong>
                      <span>Anatomical eyes L/R: {debugFacePose.leftEye.x.toFixed(3)}, {debugFacePose.leftEye.y.toFixed(3)} / {debugFacePose.rightEye.x.toFixed(3)}, {debugFacePose.rightEye.y.toFixed(3)}</span>
                      <span>Face center: {debugFacePose.faceCenter.x.toFixed(3)}, {debugFacePose.faceCenter.y.toFixed(3)} · fit confidence {debugFacePose.confidence.toFixed(2)}</span>
                      <span>Nose bridge: {debugFacePose.noseBridge.x.toFixed(3)}, {debugFacePose.noseBridge.y.toFixed(3)}</span>
                      <span>Mirrored preview: on · detector input: raw · overlay X mirrored once</span>
                      <span>Pose yaw {debugFacePose.yaw.toFixed(1)}° ({debugFacePose.yaw > 4 ? "turn left" : debugFacePose.yaw < -4 ? "turn right" : "front"}) · pitch {debugFacePose.pitch.toFixed(1)}° · roll {debugFacePose.roll.toFixed(1)}°</span>
                      <span>Anatomical ears L/R confidence: {debugEarConfidence.left?.toFixed(2) ?? "—"} / {debugEarConfidence.right?.toFixed(2) ?? "—"}</span>
                      <span>Anatomical ears L/R position: {debugEarAnchors.left ? `${debugEarAnchors.left.x.toFixed(3)}, ${debugEarAnchors.left.y.toFixed(3)}` : "—"} / {debugEarAnchors.right ? `${debugEarAnchors.right.x.toFixed(3)}, ${debugEarAnchors.right.y.toFixed(3)}` : "—"}</span>
                      <span>Marker colors: anatomical left blue · anatomical right red</span>
                      <span>Temple near camera: anatomical {debugTransform?.nearTempleSide ?? "—"} · L blue / R red</span>
                      {debugTransform && <span>3D pos {debugTransform.position.x.toFixed(1)}, {debugTransform.position.y.toFixed(1)}, {debugTransform.position.z.toFixed(1)} · rot {debugTransform.rotation.x.toFixed(1)}°, {debugTransform.rotation.y.toFixed(1)}°, {debugTransform.rotation.z.toFixed(1)}° · scale {debugTransform.scale.toFixed(2)}</span>}
                    </div>
                  )}
                  {!cameraActive && (
                    <div className="camera-placeholder">
                      <div className="placeholder-face">
                        <span />
                      </div>
                      <div className="placeholder-copy">
                        <strong>Your preview appears here</strong>
                        <small>
                          Allow camera access to try on frames in real time.
                        </small>
                      </div>
                    </div>
                  )}
                  {starting && (
                    <div className="camera-loading">
                      <span className="spinner" /> Starting camera…
                    </div>
                  )}
                  <div className="camera-corners">
                    <i />
                    <i />
                    <i />
                    <i />
                  </div>
                  <button
                    className="expand-button"
                    type="button"
                    onClick={() => setFullScreen(!fullScreen)}
                    aria-label={
                      fullScreen ? "Exit full screen" : "Enter full screen"
                    }
                    aria-pressed={fullScreen}
                  >
                    {fullScreen ? "↙" : "⛶"}
                  </button>
                </div>
                <div className="preview-controls">
                  <div className="preview-status">
                    <span
                      className={
                        faceDetected ? "status-orb detected" : "status-orb"
                      }
                    />
                    <div>
                      <strong>{cameraStatusTitle}</strong>
                      <small>{cameraStatusDetail}</small>
                    </div>
                  </div>
                  <div className="preview-actions">
                    {cameraActive ? (
                      <>
                        {scanComplete && (
                          <button
                            className="capture-button"
                            type="button"
                            onClick={capture}
                            aria-label="Save fitting photo"
                          >
                            ◎
                          </button>
                        )}
                        <button
                          className="camera-button stop-button"
                          type="button"
                          onClick={stopCamera}
                        >
                          Stop camera <span>×</span>
                        </button>
                      </>
                    ) : (
                      <button
                        className="camera-button"
                        type="button"
                        onClick={startCamera}
                        disabled={starting}
                      >
                        {starting ? "Starting…" : "Start camera"}
                        <span>↗</span>
                      </button>
                    )}
                  </div>
                </div>
              </div>

              <div className={`scan-card ${scanComplete ? "scan-done" : ""}`}>
                <div className="scan-card-top">
                  <div>
                    <span className="workspace-kicker">
                      BETTER FIT, ALL ANGLES
                    </span>
                    <strong>{SCAN_COPY[scanStep].title}</strong>
                  </div>
                  <div className="scan-card-actions">
                    <button
                      type="button"
                      className="sound-toggle"
                      onClick={toggleAudioGuidance}
                      aria-pressed={audioGuidance}
                    >
                      {audioGuidance ? "Sound on" : "Sound off"}
                    </button>
                    {scanComplete ? (
                      <button
                        type="button"
                        className="rescan-button"
                        onClick={restartScan}
                      >
                        Scan again ↻
                      </button>
                    ) : (
                      <span>
                        {SCAN_STEPS.indexOf(
                          scanStep as Exclude<ScanStep, "complete">,
                        ) + 1}{" "}
                        of 3
                      </span>
                    )}
                  </div>
                </div>
                <p>
                  {scanComplete
                    ? "Your three views are ready. Turn your head to check the frame from different angles."
                    : cameraActive
                      ? SCAN_COPY[scanStep].instruction
                      : "Start the camera to follow the simple front, left and right scan."}
                </p>
                {!scanComplete && (
                  <div className="scan-progress-track">
                    <div style={{ width: `${scanProgress}%` }} />
                  </div>
                )}
                <div className="scan-steps">
                  {SCAN_STEPS.map((step) => (
                    <span
                      key={step}
                      className={
                        scanCaptures[step]
                          ? "captured"
                          : step === scanStep
                            ? "current"
                            : ""
                      }
                    >
                      <i>{scanCaptures[step] ? "✓" : "○"}</i>
                      {step}
                    </span>
                  ))}
                </div>
              </div>
              {error && (
                <p role="alert" className="error-message">
                  {error}
                </p>
              )}
              {earTrackingFailed && cameraActive && !scanComplete && (
                <p role="alert" className="error-message">
                  Side-view tracking could not start. Check your camera and try
                  again.
                </p>
              )}
              <p className="privacy-note">
                <span>◈</span> Camera processing stays on this device. Your
                fitting images are not uploaded.
              </p>
            </section>

            <aside className="frame-panel" aria-label="Choose your eyewear">
              <div className="frame-panel-heading">
                <div>
                  <span className="workspace-kicker">FRAME SELECTION</span>
                  <h2>Choose your frame</h2>
                </div>
                <span className="frame-count">{FRAMES.length} STYLES</span>
              </div>
              <div className="active-frame-card">
                <div
                  className="active-frame-art"
                  style={{ "--frame-tone": frame.color } as CSSProperties}
                >
                  <span />
                  <i />
                  <b />
                </div>
                <div>
                  <strong>
                    {customModel ? "Custom GLB model" : frame.name}
                  </strong>
                  <small>
                    {customModel ? "Uploaded 3D model" : frame.style}
                  </small>
                </div>
                <span className="active-check">✓</span>
              </div>
              <div className="frame-list-label">
                <span>AVAILABLE FRAMES</span>
                <span>SELECT TO PREVIEW</span>
              </div>
              <div className="frame-list">
                {FRAMES.map((item, index) => (
                  <button
                    type="button"
                    key={item.modelUrl}
                    className={`frame-list-item ${selected === index && !customModel ? "is-selected" : ""}`}
                    aria-pressed={selected === index && !customModel}
                    onClick={() => {
                      setSelected(index);
                      setModelUrl(item.modelUrl);
                      resetCalibration();
                      setError("");
                    }}
                  >
                    <span className="frame-list-index">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span
                      className="frame-list-swatch"
                      style={{ "--frame-tone": item.color } as CSSProperties}
                    >
                      <i />
                      <b />
                    </span>
                    <span className="frame-list-copy">
                      <strong>{item.name}</strong>
                      <small>{item.shape}</small>
                    </span>
                    <span className="frame-list-arrow">
                      {selected === index && !customModel ? "✓" : "＋"}
                    </span>
                  </button>
                ))}
              </div>

              <div className="panel-tools">
                <input
                  ref={modelFileRef}
                  type="file"
                  accept=".glb,model/gltf-binary"
                  hidden
                  onChange={(event) => {
                    void uploadModel(event.target.files?.[0]);
                    event.currentTarget.value = "";
                  }}
                />
                <button
                  className="upload-model-button"
                  type="button"
                  onClick={() => modelFileRef.current?.click()}
                >
                  <span>＋</span> Upload a GLB model
                </button>
                {customModel && (
                  <button
                    className="reset-frame-button"
                    type="button"
                    onClick={() => {
                      setModelUrl(frame.modelUrl);
                      resetCalibration();
                    }}
                  >
                    Return to selected frame
                  </button>
                )}
                <button
                  className="adjust-button"
                  type="button"
                  onClick={() => setShowUploadControls(!showUploadControls)}
                  aria-expanded={showUploadControls}
                >
                  {showUploadControls
                    ? "Hide fit adjustments −"
                    : "Adjust frame fit ＋"}
                </button>
              </div>
              {showUploadControls && (
                <div className="calibration-panel">
                  <div className="calibration-heading">
                    <strong>Fit adjustments</strong>
                    <button type="button" onClick={resetCalibration}>
                      Reset
                    </button>
                  </div>
                  <label>
                    Scale{" "}
                    <input
                      type="range"
                      min=".6"
                      max="1.5"
                      step=".01"
                      value={scale}
                      onChange={(e) => setScale(Number(e.target.value))}
                    />
                  </label>
                  <label>
                    Vertical position{" "}
                    <input
                      type="range"
                      min="-50"
                      max="50"
                      value={offsetY}
                      onChange={(e) => setOffsetY(Number(e.target.value))}
                    />
                  </label>
                  <label>
                    Bridge depth{" "}
                    <input
                      type="range"
                      min="-80"
                      max="80"
                      value={depthOffset}
                      onChange={(e) => setDepthOffset(Number(e.target.value))}
                    />
                  </label>
                  <label>
                    Yaw alignment{" "}
                    <input
                      type="range"
                      min="-180"
                      max="180"
                      value={rotationOffset.yaw}
                      onChange={(e) =>
                        setRotationOffset({
                          ...rotationOffset,
                          yaw: Number(e.target.value),
                        })
                      }
                    />
                  </label>
                  <label>
                    Pitch alignment{" "}
                    <input
                      type="range"
                      min="-90"
                      max="90"
                      value={rotationOffset.pitch}
                      onChange={(e) =>
                        setRotationOffset({
                          ...rotationOffset,
                          pitch: Number(e.target.value),
                        })
                      }
                    />
                  </label>
                  <label>
                    Roll alignment{" "}
                    <input
                      type="range"
                      min="-45"
                      max="45"
                      value={rotationOffset.roll}
                      onChange={(e) =>
                        setRotationOffset({
                          ...rotationOffset,
                          roll: Number(e.target.value),
                        })
                      }
                    />
                  </label>
                </div>
              )}
              <div className="model-status">
                <span>◈</span>
                {modelStatus}
              </div>
            </aside>
          </div>
        </section>
      )}

      {captured && (
        <div
          className="capture-overlay"
          role="dialog"
          aria-modal="true"
          aria-label="Your fitting photo"
          onClick={() => setCaptured(null)}
        >
          <div
            className="capture-dialog"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              className="capture-close"
              type="button"
              onClick={() => setCaptured(null)}
              aria-label="Close"
            >
              ×
            </button>
            <img src={captured} alt="Your virtual eyewear fitting" />
            <div className="capture-dialog-copy">
              <strong>Your fitting photo is ready</strong>
              <span>This preview has not been uploaded.</span>
              <a href={captured} download="eyewear-fitting.jpg">
                Save photo ↗
              </a>
            </div>
          </div>
        </div>
      )}
    </main>
  );
}

function describeCameraError(error: unknown) {
  if (error instanceof Error) {
    if (error.name === "NotAllowedError" || error.name === "SecurityError")
      return "Camera permission was denied. Allow access in your browser settings, then try again.";
    if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError")
      return "No camera was found. Connect a camera and try again.";
    if (error.name === "NotReadableError" || error.name === "TrackStartError")
      return "The camera could not start. It may be in use by another app.";
    return error.message;
  }
  return "Unable to start the camera.";
}
