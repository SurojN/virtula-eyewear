import type {
  Matrix,
  NormalizedLandmark,
} from "@mediapipe/tasks-vision";

export type FaceMeasurements = {
  faceWidth: number;
  faceHeight: number;
  eyeSpacing: number;
  eyeLineAngle: number;
  pitch: number | null;
  yaw: number | null;
  roll: number | null;
};

export type FaceFitAnchors = {
  x: number;
  y: number;
  depth: number;
  eyeDistance: number;
  leftEye: { x: number; y: number; z: number };
  rightEye: { x: number; y: number; z: number };
  noseBridge: { x: number; y: number; z: number };
  faceCenter: { x: number; y: number; z: number };
  roll: number;
  confidence: number;
};

const LEFT_EYE_RIM = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398];
const RIGHT_EYE_RIM = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173];
const NOSE_BRIDGE = [168, 6];
const FOREHEAD_CONTOUR = [10, 338, 297, 332, 284, 251, 389, 356, 127, 162, 21, 54, 103, 67, 109];
const CHIN_CONTOUR = [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377];

function averageLandmarks(landmarks: NormalizedLandmark[], indices: number[]) {
  const points = indices
    .map((index) => landmarks[index])
    .filter(
      (point): point is NormalizedLandmark =>
        Boolean(point) &&
        [point.x, point.y, point.z].every(Number.isFinite),
    );
  if (points.length === 0) return null;
  const sum = points.reduce(
    (total, point) => ({ x: total.x + point.x, y: total.y + point.y, z: total.z + point.z }),
    { x: 0, y: 0, z: 0 },
  );
  return {
    x: sum.x / points.length,
    y: sum.y / points.length,
    z: sum.z / points.length,
  };
}

export function estimateLandmarkConfidence(
  landmarks: NormalizedLandmark[],
  indices: number[],
) {
  const scores = indices
    .map((index) => landmarks[index]?.presence)
    .filter(
      (score): score is number =>
        typeof score === "number" && Number.isFinite(score),
    );
  if (scores.length === 0) return 1;
  return scores.reduce((sum, score) => sum + score, 0) / scores.length;
}

export function estimateFaceFitAnchors(
  landmarks: NormalizedLandmark[],
  width: number,
  height: number,
): FaceFitAnchors | null {
  const required = [...LEFT_EYE_RIM, ...RIGHT_EYE_RIM, ...NOSE_BRIDGE, ...FOREHEAD_CONTOUR, ...CHIN_CONTOUR, 234, 454];
  if (
    width <= 0 ||
    height <= 0 ||
    required.some((index) => {
      const point = landmarks[index];
      return !point || ![point.x, point.y, point.z].every(Number.isFinite);
    })
  ) {
    return null;
  }

  const point = (index: number) => landmarks[index];
  // Eye names are anatomical. The input points themselves remain in the
  // unmirrored camera image, where anatomical left is usually on image-right.
  const leftEye = averageLandmarks(landmarks, LEFT_EYE_RIM);
  const rightEye = averageLandmarks(landmarks, RIGHT_EYE_RIM);
  const bridgeRoot = averageLandmarks(landmarks, NOSE_BRIDGE);
  // Landmark 168 sits at the top of the nasal root. Averaging it with 6
  // pulls the frame down toward the middle of the nose, especially in profile.
  const bridge = landmarks[168] && [landmarks[168].x, landmarks[168].y, landmarks[168].z].every(Number.isFinite)
    ? { x: landmarks[168].x, y: landmarks[168].y, z: landmarks[168].z }
    : bridgeRoot;
  const chin = averageLandmarks(landmarks, CHIN_CONTOUR);
  const forehead = averageLandmarks(landmarks, FOREHEAD_CONTOUR);
  if (!leftEye || !rightEye || !bridge || !chin || !forehead) return null;
  const eyeMidpoint = {
    x: (leftEye.x + rightEye.x) / 2,
    y: (leftEye.y + rightEye.y) / 2,
    z: (leftEye.z + rightEye.z) / 2,
  };
  // Measure the eye line from image-left to image-right so this keeps the
  // existing roll sign while the anchors use anatomical left/right names.
  const eyeDx = (leftEye.x - rightEye.x) * width;
  const eyeDy = (leftEye.y - rightEye.y) * height;
  const eyeDistance = distance(leftEye, rightEye, width, height);
  const faceWidth = distance(point(234), point(454), width, height);
  const faceHeight = distance(forehead, chin, width, height);
  if (eyeDistance <= 0 || faceWidth <= 0 || faceHeight <= 0) return null;

  const detectorConfidence = estimateLandmarkConfidence(landmarks, required);
  const faceCoverage = Math.min(
    1,
    faceWidth / (width * 0.1),
    faceHeight / (height * 0.18),
  );
  const confidence = detectorConfidence * 0.72 + faceCoverage * 0.28;
  return {
    // Center the frame horizontally from both eye anchors, while using only
    // the upper nasal root for vertical/depth placement. Including nose tip
    // landmarks here pulled the bridge down the face and made it drift in yaw.
    x: eyeMidpoint.x,
    y: bridge.y,
    depth: bridge.z,
    eyeDistance,
    leftEye,
    rightEye,
    noseBridge: bridge,
    faceCenter: {
      x: (forehead.x + chin.x) / 2,
      y: (forehead.y + chin.y) / 2,
      z: (forehead.z + chin.z) / 2,
    },
    roll: angleInDegrees(Math.atan2(eyeDy, eyeDx)),
    confidence,
  };
}

export type FaceMeshConnection = {
  start: number;
  end: number;
};

export function createFaceMeshIndices(
  connections: FaceMeshConnection[],
  landmarkCount = 478,
) {
  const neighbors = Array.from(
    { length: landmarkCount },
    () => new Set<number>(),
  );
  for (const { start, end } of connections) {
    if (
      start >= 0 &&
      end >= 0 &&
      start < landmarkCount &&
      end < landmarkCount &&
      start !== end
    ) {
      neighbors[start].add(end);
      neighbors[end].add(start);
    }
  }

  const triangles: number[] = [];
  for (let first = 0; first < landmarkCount; first += 1) {
    for (const second of neighbors[first]) {
      if (second <= first) continue;
      for (const third of neighbors[first]) {
        if (third > second && neighbors[second].has(third)) {
          triangles.push(first, second, third);
        }
      }
    }
  }
  return Uint16Array.from(triangles);
}

function distance(
  first: Pick<NormalizedLandmark, "x" | "y">,
  second: Pick<NormalizedLandmark, "x" | "y">,
  width: number,
  height: number,
) {
  return Math.hypot(
    (first.x - second.x) * width,
    (first.y - second.y) * height,
  );
}

function angleInDegrees(radians: number) {
  return radians === 0 ? 0 : (radians * 180) / Math.PI;
}

export function estimateHeadRotation(matrix?: Matrix): {
  pitch: number;
  yaw: number;
  roll: number;
  quaternion: { x: number; y: number; z: number; w: number };
} | null {
  if (
    !matrix ||
    matrix.rows !== 4 ||
    matrix.columns !== 4 ||
    matrix.data.length < 16
  ) {
    return null;
  }

  const values = matrix.data;
  const scaleX = Math.hypot(values[0], values[1], values[2]);
  const scaleY = Math.hypot(values[4], values[5], values[6]);
  const scaleZ = Math.hypot(values[8], values[9], values[10]);
  if (
    ![scaleX, scaleY, scaleZ].every(Number.isFinite) ||
    scaleX < 1e-6 ||
    scaleY < 1e-6 ||
    scaleZ < 1e-6
  ) return null;

  // The matrix is a scaled 3D face transform. Normalize its basis columns
  // before extracting XYZ Euler angles so scale cannot leak into head pose.
  const r00 = values[0] / scaleX;
  const r10 = values[1] / scaleX;
  const r20 = values[2] / scaleX;
  const r01 = values[4] / scaleY;
  const r11 = values[5] / scaleY;
  const r21 = values[6] / scaleY;
  const r02 = values[8] / scaleZ;
  const r12 = values[9] / scaleZ;
  const r22 = values[10] / scaleZ;
  const sinYaw = Math.max(-1, Math.min(1, -r20));
  const yaw = Math.asin(sinYaw);
  const cosYaw = Math.cos(yaw);
  const pitch = Math.abs(cosYaw) > 1e-5
    ? Math.atan2(r21, r22)
    : Math.atan2(-r12, r11);
  const roll = Math.abs(cosYaw) > 1e-5 ? Math.atan2(r10, r00) : 0;

  if (![pitch, yaw, roll].every(Number.isFinite)) {
    return null;
  }

  // MediaPipe gives the rotation in the unmirrored camera basis. Reflecting
  // both sides of the rotation (S * R * S, S = diag(-1, 1, 1)) maps it to the
  // selfie preview without losing coupled yaw/pitch/roll information.
  const mirrored = [
    r00, -r01, -r02,
    -r10, r11, r12,
    -r20, r21, r22,
  ];
  const trace = mirrored[0] + mirrored[4] + mirrored[8];
  let qx: number;
  let qy: number;
  let qz: number;
  let qw: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    qw = 0.25 * s;
    qx = (mirrored[7] - mirrored[5]) / s;
    qy = (mirrored[2] - mirrored[6]) / s;
    qz = (mirrored[3] - mirrored[1]) / s;
  } else if (mirrored[0] > mirrored[4] && mirrored[0] > mirrored[8]) {
    const s = Math.sqrt(1 + mirrored[0] - mirrored[4] - mirrored[8]) * 2;
    qw = (mirrored[7] - mirrored[5]) / s;
    qx = 0.25 * s;
    qy = (mirrored[1] + mirrored[3]) / s;
    qz = (mirrored[2] + mirrored[6]) / s;
  } else if (mirrored[4] > mirrored[8]) {
    const s = Math.sqrt(1 + mirrored[4] - mirrored[0] - mirrored[8]) * 2;
    qw = (mirrored[2] - mirrored[6]) / s;
    qx = (mirrored[1] + mirrored[3]) / s;
    qy = 0.25 * s;
    qz = (mirrored[5] + mirrored[7]) / s;
  } else {
    const s = Math.sqrt(1 + mirrored[8] - mirrored[0] - mirrored[4]) * 2;
    qw = (mirrored[3] - mirrored[1]) / s;
    qx = (mirrored[2] + mirrored[6]) / s;
    qy = (mirrored[5] + mirrored[7]) / s;
    qz = 0.25 * s;
  }
  const quaternionLength = Math.hypot(qx, qy, qz, qw);
  if (!Number.isFinite(quaternionLength) || quaternionLength < 1e-6) {
    return null;
  }

  return {
    pitch: angleInDegrees(pitch),
    yaw: angleInDegrees(yaw),
    roll: angleInDegrees(roll),
    quaternion: {
      x: qx / quaternionLength,
      y: qy / quaternionLength,
      z: qz / quaternionLength,
      w: qw / quaternionLength,
    },
  };
}

export function measureFace(
  landmarks: NormalizedLandmark[],
  width: number,
  height: number,
  matrix?: Matrix,
): FaceMeasurements | null {
  const requiredIndices = [10, 152, 234, 454, ...LEFT_EYE_RIM, ...RIGHT_EYE_RIM, ...FOREHEAD_CONTOUR, ...CHIN_CONTOUR];
  if (
    width <= 0 ||
    height <= 0 ||
    requiredIndices.some((index) => !landmarks[index])
  ) {
    return null;
  }

  const cheekLeft = landmarks[234];
  const cheekRight = landmarks[454];
  const top = averageLandmarks(landmarks, FOREHEAD_CONTOUR) ?? landmarks[10];
  const chin = averageLandmarks(landmarks, CHIN_CONTOUR) ?? landmarks[152];
  const leftEye = averageLandmarks(landmarks, LEFT_EYE_RIM) ?? landmarks[263];
  const rightEye = averageLandmarks(landmarks, RIGHT_EYE_RIM) ?? landmarks[33];
  const rotation = estimateHeadRotation(matrix);

  return {
    faceWidth: distance(cheekLeft, cheekRight, width, height),
    faceHeight: distance(top, chin, width, height),
    eyeSpacing: distance(leftEye, rightEye, width, height),
    eyeLineAngle: angleInDegrees(
      Math.atan2(
        (leftEye.y - rightEye.y) * height,
        (leftEye.x - rightEye.x) * width,
      ),
    ),
    pitch: rotation?.pitch ?? null,
    yaw: rotation?.yaw ?? null,
    roll: rotation?.roll ?? null,
  };
}
