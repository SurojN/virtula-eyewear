export type EarContourPoint = { x: number; y: number };

export type EarContour = {
  points: EarContourPoint[];
  armRest: EarContourPoint;
  confidence: number;
};

const MODEL_URL = "/models/ear-landmarker.onnx";
const MODEL_SIZE = 192;
const EAR_MODEL_WASM_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

type OrtModule = typeof import("onnxruntime-web/wasm");
type EarSession = Awaited<ReturnType<OrtModule["InferenceSession"]["create"]>>;

let runtimePromise: Promise<OrtModule> | null = null;
let sessionPromise: Promise<{ ort: OrtModule; session: EarSession }> | null = null;
let cropCanvas: HTMLCanvasElement | null = null;

function loadRuntime() {
  if (!runtimePromise) {
    runtimePromise = import("onnxruntime-web/wasm").then((ort) => {
      ort.env.wasm.wasmPaths = EAR_MODEL_WASM_URL;
      ort.env.wasm.numThreads = 1;
      return ort;
    });
  }
  return runtimePromise;
}

function loadSession() {
  if (!sessionPromise) {
    sessionPromise = loadRuntime().then(async (ort) => ({
      ort,
      session: await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      }),
    }));
    sessionPromise.catch(() => {
      sessionPromise = null;
    });
  }
  return sessionPromise;
}

function getCropCanvas() {
  if (!cropCanvas) {
    cropCanvas = document.createElement("canvas");
    cropCanvas.width = MODEL_SIZE;
    cropCanvas.height = MODEL_SIZE;
  }
  return cropCanvas;
}

function createImageTensor(
  ort: OrtModule,
  video: HTMLVideoElement,
  centerX: number,
  centerY: number,
  cropSize: number,
) {
  const canvas = getCropCanvas();
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) return null;

  const left = centerX - cropSize / 2;
  const top = centerY - cropSize / 2;
  context.fillStyle = "rgb(128, 128, 128)";
  context.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);

  const sourceLeft = Math.max(0, left);
  const sourceTop = Math.max(0, top);
  const sourceRight = Math.min(video.videoWidth, left + cropSize);
  const sourceBottom = Math.min(video.videoHeight, top + cropSize);
  if (sourceRight <= sourceLeft || sourceBottom <= sourceTop) return null;

  const destinationScale = MODEL_SIZE / cropSize;
  context.drawImage(
    video,
    sourceLeft,
    sourceTop,
    sourceRight - sourceLeft,
    sourceBottom - sourceTop,
    (sourceLeft - left) * destinationScale,
    (sourceTop - top) * destinationScale,
    (sourceRight - sourceLeft) * destinationScale,
    (sourceBottom - sourceTop) * destinationScale,
  );

  const rgba = context.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
  const planeSize = MODEL_SIZE * MODEL_SIZE;
  const data = new Float32Array(planeSize * 3);
  for (let pixel = 0; pixel < planeSize; pixel += 1) {
    const offset = pixel * 4;
    data[pixel] = rgba[offset] / 127.5 - 1;
    data[planeSize + pixel] = rgba[offset + 1] / 127.5 - 1;
    data[planeSize * 2 + pixel] = rgba[offset + 2] / 127.5 - 1;
  }

  const tensor = new ort.Tensor("float32", data, [1, 3, MODEL_SIZE, MODEL_SIZE]);
  return { tensor, left, top };
}

export async function detectEarContour(
  video: HTMLVideoElement,
  earCenter: EarContourPoint,
  faceHeightPixels: number,
): Promise<EarContour | null> {
  if (
    video.videoWidth <= 0 ||
    video.videoHeight <= 0 ||
    !Number.isFinite(earCenter.x + earCenter.y + faceHeightPixels) ||
    faceHeightPixels <= 0
  ) return null;

  // Ears are roughly half of the forehead-to-chin span. This keeps them near
  // the 0.78 crop occupancy used to train the 55-point regressor.
  const cropSize = Math.min(
    Math.max(faceHeightPixels * 0.52, 64),
    Math.min(video.videoWidth, video.videoHeight) * 0.9,
  );
  if (cropSize < 32) return null;

  const { ort, session } = await loadSession();
  const crop = createImageTensor(
    ort,
    video,
    earCenter.x * video.videoWidth,
    earCenter.y * video.videoHeight,
    cropSize,
  );
  if (!crop) return null;

  try {
    const inputName = session.inputNames[0];
    const outputs = await session.run({ [inputName]: crop.tensor });
    const coordinatesName = session.outputNames.find((name) => /landmark|coord/i.test(name))
      ?? session.outputNames[0];
    const confidenceName = session.outputNames.find((name) => /confidence/i.test(name));
    const coordinates = outputs[coordinatesName]?.data;
    if (!coordinates || coordinates.length < 55 * 2) return null;

    const points = Array.from({ length: 55 }, (_, index) => ({
      x: (crop.left + Number(coordinates[index * 2]) * cropSize) / video.videoWidth,
      y: (crop.top + Number(coordinates[index * 2 + 1]) * cropSize) / video.videoHeight,
    }));
    if (points.some((point) => !Number.isFinite(point.x + point.y))) return null;

    const confidenceValues = outputs[confidenceName ?? ""]?.data;
    let confidence = 0.75;
    if (confidenceValues && confidenceValues.length >= 55) {
      let confidenceTotal = 0;
      for (let index = 0; index < 55; index += 1) confidenceTotal += Number(confidenceValues[index]);
      confidence = confidenceTotal / 55;
    }
    if (!Number.isFinite(confidence) || confidence < 0.15) return null;

    // Indices 0–3 trace the ascending upper helix. Their average is a stable
    // contact target for the end of the glasses temple arm.
    const upperHelix = points.slice(0, 4);
    const armRest = upperHelix.reduce(
      (sum, point) => ({ x: sum.x + point.x / upperHelix.length, y: sum.y + point.y / upperHelix.length }),
      { x: 0, y: 0 },
    );
    return { points, armRest, confidence };
  } finally {
    crop.tensor.dispose();
  }
}
