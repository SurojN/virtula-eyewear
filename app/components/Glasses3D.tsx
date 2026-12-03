"use client";

import { useEffect, useRef } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import {
  calibrateModelBounds,
  estimateScannedFrameScale,
  type ScanScaleProfiles,
} from "@/lib/glasses-calibration";
import {
  anatomicalSideFromModelX,
  nearestTempleSide,
  nearestTemplePathDepth,
  triangleIntersectsTemplePath,
  type AnatomicalSide,
  type TemplePathSegment,
} from "@/lib/temple-side";
import { projectFaceDepth, projectMirroredPoint } from "@/lib/rendering";

export type FacePose = {
  x: number;
  y: number;
  depth: number;
  eyeDistance: number;
  leftEye: { x: number; y: number; z: number };
  rightEye: { x: number; y: number; z: number };
  noseBridge: { x: number; y: number; z: number };
  faceCenter: { x: number; y: number; z: number };
  orientation: { x: number; y: number; z: number; w: number };
  videoWidth: number;
  videoHeight: number;
  roll: number;
  yaw: number;
  pitch: number;
  confidence: number;
} | null;

export type FaceSupportPoint = { x: number; y: number };

export type EarAnchor = {
  x: number;
  y: number;
  armRest?: FaceSupportPoint;
  contour?: FaceSupportPoint[];
  contourConfidence?: number;
  eye: FaceSupportPoint;
  temple: FaceSupportPoint;
  cheek: FaceSupportPoint;
  jaw: FaceSupportPoint;
  nose: FaceSupportPoint;
  forehead: FaceSupportPoint;
  chin: FaceSupportPoint;
  confidence: number;
  detectedAt: number;
};

export type EarLandmarks = {
  left: EarAnchor | null;
  right: EarAnchor | null;
} | null;

type Props = {
  poseRef: { current: FacePose };
  landmarksRef: { current: Float32Array | null };
  faceMeshIndicesRef: { current: Uint16Array | null };
  modelUrl: string;
  templeMeshNames?: readonly string[];
  scanProfiles: ScanScaleProfiles;
  cameraActive: boolean;
  scale: number;
  offsetY: number;
  depthOffset: number;
  rotationOffset: { pitch: number; yaw: number; roll: number };
  debugMode: boolean;
  onDebugUpdate?: (transform: {
    position: { x: number; y: number; z: number };
    rotation: { x: number; y: number; z: number };
    scale: number;
    nearTempleSide: AnatomicalSide | null;
  }) => void;
  onModelStatus: (message: string) => void;
};

type TempleOverlay = {
  mesh: THREE.Mesh | null;
  side: AnatomicalSide;
  hingePosition: THREE.Vector3;
  pathPositions: THREE.Vector3[];
  originalColor: THREE.Color | null;
};

// A typical 140 mm frame maps to 3.55 scene units. Temple meshes are commonly
// authored short for product renders; extend only their distal ends by about
// 28 mm so they reach behind the ear instead of stopping at the sideburn.
// Keep this name-gated to avoid changing rims or unclassified custom models.
const TEMPLE_FIT_OFFSET = new THREE.Vector3(0, 0.045, -0.72);
const CALIBRATED_MODEL_WIDTH = 3.55;
// The visible cheek span includes skin outside the eyewear. A 0.9 ratio made
// frames roughly 10% oversized; optical frames should follow the eye/temple
// width and leave a little margin inside the face silhouette.
const TARGET_FACE_WIDTH_RATIO = 0.82;

function adjustTempleFit(
  model: THREE.Group,
  glassesRoot: THREE.Group,
  meshNames: readonly string[] | undefined,
) {
  if (!meshNames?.length) return;
  model.updateWorldMatrix(true, true);
  glassesRoot.updateWorldMatrix(true, false);
  const armPoints: THREE.Vector3[] = [];
  model.traverse((child) => {
    if (!(child instanceof THREE.Mesh) || !meshNames.includes(child.name)) return;
    const positions = child.geometry.getAttribute("position");
    if (!positions) return;
    for (let index = 0; index < positions.count; index += 1) {
      armPoints.push(
        glassesRoot.worldToLocal(
          child.localToWorld(
            new THREE.Vector3().fromBufferAttribute(positions, index),
          ),
        ),
      );
    }
  });
  if (!armPoints.length) return;
  let hingeDepth = -Infinity;
  let tipDepth = Infinity;
  for (const point of armPoints) {
    hingeDepth = Math.max(hingeDepth, point.z);
    tipDepth = Math.min(tipDepth, point.z);
  }

  model.traverse((child) => {
    if (!(child instanceof THREE.Mesh) || !meshNames.includes(child.name) || !child.parent) return;
    const sourcePositions = child.geometry.getAttribute("position");
    if (!sourcePositions) return;
    child.geometry = child.geometry.clone();
    const positions = child.geometry.getAttribute("position");
    if (!positions) return;
    const localToRoot = new THREE.Matrix4()
      .copy(glassesRoot.matrixWorld)
      .invert()
      .multiply(child.matrixWorld);
    const rootToLocal = localToRoot.clone().invert();
    const localPoint = new THREE.Vector3();
    const rootPoint = new THREE.Vector3();
    for (let index = 0; index < positions.count; index += 1) {
      localPoint.fromBufferAttribute(sourcePositions, index);
      rootPoint.copy(localPoint).applyMatrix4(localToRoot);
      const progress = THREE.MathUtils.clamp(
        (hingeDepth - rootPoint.z) / Math.max(1e-6, hingeDepth - tipDepth),
        0,
        1,
      );
      rootPoint.addScaledVector(TEMPLE_FIT_OFFSET, progress);
      localPoint.copy(rootPoint).applyMatrix4(rootToLocal);
      positions.setXYZ(index, localPoint.x, localPoint.y, localPoint.z);
    }
    positions.needsUpdate = true;
    child.geometry.computeVertexNormals();
    child.geometry.computeBoundingBox();
    child.geometry.computeBoundingSphere();
  });
}

function splitTrianglesByModelSide(mesh: THREE.Mesh) {
  const geometry = mesh.geometry;
  const position = geometry.getAttribute("position");
  if (!position) return null;
  const index = geometry.index?.array;
  const sourceIndices = index
    ? Array.from(index)
    : Array.from({ length: position.count }, (_, vertex) => vertex);
  if (
    sourceIndices.length < 3 ||
    sourceIndices.length % 3 !== 0 ||
    Array.isArray(mesh.material) ||
    geometry.groups.length > 1
  ) return null;

  const sides: Record<"left" | "right", number[]> = { left: [], right: [] };
  for (let offset = 0; offset < sourceIndices.length; offset += 3) {
    const a = sourceIndices[offset];
    const b = sourceIndices[offset + 1];
    const c = sourceIndices[offset + 2];
    const centerX =
      (position.getX(a) + position.getX(b) + position.getX(c)) / 3;
    // Projection already places the 3D scene in mirrored selfie coordinates.
    sides[anatomicalSideFromModelX(centerX)].push(a, b, c);
  }
  return sides;
}

function prepareTempleOverlays(
  model: THREE.Group,
  glassesRoot: THREE.Group,
  meshNames: readonly string[] | undefined,
) {
  if (!meshNames?.length) return [];
  const overlays: TempleOverlay[] = [];
  model.traverse((child) => {
    if (!(child instanceof THREE.Mesh) || !meshNames.includes(child.name)) return;
    const sideIndices = splitTrianglesByModelSide(child);
    if (!sideIndices || !child.parent) return;
    const overlayCountBefore = overlays.length;
    for (const side of ["left", "right"] as const) {
      const indices = sideIndices[side];
      if (indices.length < 12) continue;
      const sourcePositions = child.geometry.getAttribute("position");
      const rootPoints = indices.map((index) =>
        glassesRoot.worldToLocal(
          child.localToWorld(
            new THREE.Vector3().fromBufferAttribute(sourcePositions, index),
          ),
        ),
      );
      let maxZ = -Infinity;
      let minZ = Infinity;
      for (const point of rootPoints) {
        maxZ = Math.max(maxZ, point.z);
        minZ = Math.min(minZ, point.z);
      }
      const hingePoints = rootPoints.filter(
        (point) => point.z >= maxZ - (maxZ - minZ) * 0.12,
      );
      const hingePosition = averagePoints(hingePoints, new THREE.Vector3());
      const pathBins = Array.from({ length: 12 }, () => [] as THREE.Vector3[]);
      const depthRange = maxZ - minZ;
      if (depthRange > 1e-6) {
        for (const point of rootPoints) {
          const progress = THREE.MathUtils.clamp(
            (maxZ - point.z) / depthRange,
            0,
            1,
          );
          const bin = Math.min(pathBins.length - 1, Math.floor(progress * pathBins.length));
          pathBins[bin].push(point);
        }
      }
      const pathPositions = pathBins
        .filter((points) => points.length > 0)
        .map((points) => averagePoints(points, new THREE.Vector3()));
      const geometry = child.geometry.clone();
      geometry.setIndex(indices);
      geometry.clearGroups();
      geometry.computeBoundingBox();
      geometry.computeBoundingSphere();
      const sourceMaterial = child.material as THREE.Material;
      const material = sourceMaterial.clone();
      material.transparent = true;
      material.opacity = 0;
      material.depthTest = true;
      material.depthWrite = false;
      material.depthFunc = THREE.LessEqualDepth;
      material.needsUpdate = true;
      const overlay = new THREE.Mesh(geometry, material);
      overlay.name = `${child.name}_${side}_temple_visibility_pass`;
      overlay.position.copy(child.position);
      overlay.quaternion.copy(child.quaternion);
      overlay.scale.copy(child.scale);
      overlay.matrix.copy(child.matrix);
      overlay.matrixAutoUpdate = child.matrixAutoUpdate;
      overlay.renderOrder = 4;
      overlay.frustumCulled = false;
      child.parent.add(overlay);
      const overlayMaterial = material as THREE.Material & { color?: THREE.Color };
      overlays.push({
        mesh: overlay,
        side,
        hingePosition,
        pathPositions,
        originalColor: overlayMaterial.color?.clone() ?? null,
      });
    }
    const expectedOverlayCount = Object.values(sideIndices).filter(
      (indices) => indices.length >= 12,
    ).length;
    if (
      expectedOverlayCount > 0 &&
      overlays.length - overlayCountBefore === expectedOverlayCount
    ) {
      child.visible = false;
    }
  });
  return overlays;
}

function inferTemplePaths(
  model: THREE.Group,
  glassesRoot: THREE.Group,
  alreadyCovered: ReadonlySet<AnatomicalSide>,
): TempleOverlay[] {
  model.updateWorldMatrix(true, true);
  glassesRoot.updateWorldMatrix(true, false);
  const bounds = new THREE.Box3();
  const meshes: THREE.Mesh[] = [];
  model.traverse((child) => {
    if (child instanceof THREE.Mesh) meshes.push(child);
  });
  const toRoot = (mesh: THREE.Mesh, index: number) =>
    glassesRoot.worldToLocal(
      mesh.localToWorld(
        new THREE.Vector3().fromBufferAttribute(
          mesh.geometry.getAttribute("position"),
          index,
        ),
      ),
    );
  for (const mesh of meshes) {
    const positions = mesh.geometry.getAttribute("position");
    if (!positions) continue;
    for (let index = 0; index < positions.count; index += 1) {
      bounds.expandByPoint(toRoot(mesh, index));
    }
  }
  if (bounds.isEmpty()) return [];
  const size = bounds.getSize(new THREE.Vector3());
  const depthRange = size.z;
  if (depthRange <= 1e-5 || size.x <= 1e-5) return [];

  const frontCutoff = bounds.max.z - depthRange * 0.16;
  const sideThreshold = size.x * 0.16;
  // Calibration places the bridge/model centerline at root X = 0.
  const centerX = 0;
  const candidates: Record<AnatomicalSide, THREE.Vector3[]> = {
    left: [],
    right: [],
  };
  for (const mesh of meshes) {
    const positions = mesh.geometry.getAttribute("position");
    if (!positions) continue;
    for (let index = 0; index < positions.count; index += 1) {
      const point = toRoot(mesh, index);
      if (point.z >= frontCutoff) continue;
      const distanceFromCenter = point.x - centerX;
      if (Math.abs(distanceFromCenter) < sideThreshold) continue;
      const side = anatomicalSideFromModelX(point.x);
      if (!alreadyCovered.has(side)) candidates[side].push(point);
    }
  }

  const paths: TempleOverlay[] = [];
  for (const side of ["left", "right"] as const) {
    const points = candidates[side];
    if (points.length < 8) continue;
    let hingeDepth = -Infinity;
    let tipDepth = Infinity;
    for (const point of points) {
      hingeDepth = Math.max(hingeDepth, point.z);
      tipDepth = Math.min(tipDepth, point.z);
    }
    const range = hingeDepth - tipDepth;
    if (range <= 1e-5) continue;
    const bins = Array.from({ length: 12 }, () => ({
      sum: new THREE.Vector3(),
      count: 0,
    }));
    for (const point of points) {
      const progress = THREE.MathUtils.clamp(
        (hingeDepth - point.z) / range,
        0,
        1,
      );
      const bin = Math.min(11, Math.floor(progress * bins.length));
      bins[bin].sum.add(point);
      bins[bin].count += 1;
    }
    const pathPositions = bins
      .filter((bin) => bin.count > 0)
      .map((bin) => bin.sum.multiplyScalar(1 / bin.count));
    if (pathPositions.length < 2) continue;
    paths.push({
      mesh: null,
      side,
      hingePosition: pathPositions[0].clone(),
      pathPositions,
      originalColor: null,
    });
  }
  return paths;
}

function makeDebugMarker(position: THREE.Vector3, color: number, radius: number) {
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry(radius, 10, 8),
    new THREE.MeshBasicMaterial({ color, depthTest: false, depthWrite: false }),
  );
  marker.position.copy(position);
  marker.renderOrder = 6;
  return marker;
}

function createModelDebugHelpers(
  model: THREE.Group,
  glassesRoot: THREE.Group,
  templeMeshNames: readonly string[] | undefined,
) {
  const helpers: THREE.Object3D[] = [];
  model.updateWorldMatrix(true, true);
  glassesRoot.updateWorldMatrix(true, false);
  const toRoot = (point: THREE.Vector3) =>
    glassesRoot.worldToLocal(point.clone());
  const modelBounds = new THREE.Box3();
  const modelMeshes: THREE.Mesh[] = [];
  model.traverse((child) => {
    if (child instanceof THREE.Mesh) modelMeshes.push(child);
  });
  for (const mesh of modelMeshes) {
    const positions = mesh.geometry.getAttribute("position");
    for (let index = 0; index < positions.count; index += 1) {
      modelBounds.expandByPoint(
        toRoot(mesh.localToWorld(new THREE.Vector3().fromBufferAttribute(positions, index))),
      );
    }
  }
  if (!modelBounds.isEmpty()) {
    const boundsHelper = new THREE.Box3Helper(modelBounds, 0x45d9f2);
    boundsHelper.renderOrder = 6;
    helpers.push(boundsHelper);
  }
  helpers.push(makeDebugMarker(new THREE.Vector3(), 0xffd166, 0.045));

  // Transparent lens meshes are the clearest available lens-center reference
  // for generic GLBs whose node names were removed by export.
  for (const mesh of modelMeshes) {
    if (mesh.name.endsWith("_temple_visibility_pass")) continue;
    const material = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
    if (!material.transparent && !/lens|glass/i.test(mesh.name)) continue;
    const sidePoints: Record<"left" | "right", THREE.Vector3[]> = { left: [], right: [] };
    const positions = mesh.geometry.getAttribute("position");
    for (let index = 0; index < positions.count; index += 1) {
      const point = toRoot(mesh.localToWorld(new THREE.Vector3().fromBufferAttribute(positions, index)));
      sidePoints[point.x >= 0 ? "left" : "right"].push(point);
    }
    for (const side of ["left", "right"] as const) {
      const points = sidePoints[side];
      if (points.length < 8) continue;
      const center = points.reduce((sum, point) => sum.add(point), new THREE.Vector3()).multiplyScalar(1 / points.length);
      helpers.push(makeDebugMarker(center, 0x65f0d3, 0.035));
    }
    break;
  }

  for (const mesh of modelMeshes) {
    if (!templeMeshNames?.includes(mesh.name)) continue;
    const sides = splitTrianglesByModelSide(mesh);
    const positions = mesh.geometry.getAttribute("position");
    if (!sides) continue;
    for (const side of ["left", "right"] as const) {
      const indices = sides[side];
      if (indices.length < 12) continue;
      const points = indices.map((index) =>
        toRoot(mesh.localToWorld(new THREE.Vector3().fromBufferAttribute(positions, index))),
      );
      const maxZ = Math.max(...points.map((point) => point.z));
      const minZ = Math.min(...points.map((point) => point.z));
      const range = maxZ - minZ;
      const hingePoints = points.filter((point) => point.z >= maxZ - range * 0.12);
      const endPoints = points.filter((point) => point.z <= minZ + range * 0.12);
      if (!hingePoints.length || !endPoints.length) continue;
      const hinge = hingePoints.reduce((sum, point) => sum.add(point), new THREE.Vector3()).multiplyScalar(1 / hingePoints.length);
      const tip = endPoints.reduce((sum, point) => sum.add(point), new THREE.Vector3()).multiplyScalar(1 / endPoints.length);
      const sideColor = side === "left" ? 0x3787ff : 0xff465f;
      helpers.push(makeDebugMarker(hinge, sideColor, 0.05));
      const direction = tip.clone().sub(hinge);
      if (direction.lengthSq() > 1e-6) {
        const arrow = new THREE.ArrowHelper(
          direction.clone().normalize(),
          hinge,
          direction.length(),
          sideColor,
          Math.min(0.18, direction.length() * 0.15),
          Math.min(0.1, direction.length() * 0.1),
        );
        arrow.renderOrder = 6;
        helpers.push(arrow);
      }
    }
  }
  return helpers;
}

function disposeHelpers(helpers: THREE.Object3D[]) {
  for (const helper of helpers) {
    if (helper instanceof THREE.Mesh || helper instanceof THREE.Line) {
      helper.geometry.dispose();
      const materials = Array.isArray(helper.material)
        ? helper.material
        : [helper.material];
      materials.forEach((material) => material.dispose());
    } else if (helper instanceof THREE.ArrowHelper) {
      helper.line.geometry.dispose();
      (Array.isArray(helper.line.material)
        ? helper.line.material
        : [helper.line.material]
      ).forEach((material) => material.dispose());
      helper.cone.geometry.dispose();
      (Array.isArray(helper.cone.material)
        ? helper.cone.material
        : [helper.cone.material]
      ).forEach((material) => material.dispose());
    } else if (helper instanceof THREE.Box3Helper) {
      helper.geometry.dispose();
      const materials = Array.isArray(helper.material)
        ? helper.material
        : [helper.material];
      materials.forEach((material) => material.dispose());
    }
    helper.parent?.remove(helper);
  }
}

function disposeObject(root: THREE.Object3D) {
  root.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;
    child.geometry.dispose();
    const materials = Array.isArray(child.material)
      ? child.material
      : [child.material];
    for (const material of materials) {
      for (const value of Object.values(material)) {
        if (value instanceof THREE.Texture) value.dispose();
      }
      material.dispose();
    }
  });
}

function buildFaceOccluder() {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.BufferAttribute(new Float32Array(478 * 3), 3).setUsage(
      THREE.DynamicDrawUsage,
    ),
  );
  const material = new THREE.MeshBasicMaterial({
    colorWrite: false,
    depthTest: true,
    depthWrite: true,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1;
  return mesh;
}

function averagePoints(points: THREE.Vector3[], fallback: THREE.Vector3) {
  if (!points.length) return fallback;
  return points.reduce((sum, point) => sum.add(point), new THREE.Vector3())
    .multiplyScalar(1 / points.length);
}

function projectTemplePath(
  pathPositions: THREE.Vector3[],
  glassesRoot: THREE.Group,
  camera: THREE.Camera,
  width: number,
  height: number,
): TemplePathSegment[] {
  const points = pathPositions.map((position) => {
    const world = glassesRoot.localToWorld(position.clone());
    const ndc = world.clone().project(camera);
    return {
      x: (ndc.x * 0.5 + 0.5) * width,
      y: (0.5 - ndc.y * 0.5) * height,
      z: world.z,
    };
  });
  return points.slice(1).map((end, index) => ({
    start: points[index],
    end,
  }));
}

function updateTempleOcclusionCorridor(
  positions: THREE.BufferAttribute,
  index: THREE.BufferAttribute,
  originalIndices: number[],
  pathSegments: TemplePathSegment[],
  corridorRadius: number,
  width: number,
  height: number,
) {
  const indices = index.array as Uint16Array | Uint32Array;
  const pathBounds = pathSegments.map((segment) => ({
    minX: Math.min(segment.start.x, segment.end.x) - corridorRadius,
    maxX: Math.max(segment.start.x, segment.end.x) + corridorRadius,
    minY: Math.min(segment.start.y, segment.end.y) - corridorRadius,
    maxY: Math.max(segment.start.y, segment.end.y) + corridorRadius,
  }));
  for (let offset = 0; offset < originalIndices.length; offset += 3) {
    const a = originalIndices[offset];
    const b = originalIndices[offset + 1];
    const c = originalIndices[offset + 2];
    const ax = positions.getX(a) + width / 2;
    const ay = height / 2 - positions.getY(a);
    const bx = positions.getX(b) + width / 2;
    const by = height / 2 - positions.getY(b);
    const cx = positions.getX(c) + width / 2;
    const cy = height / 2 - positions.getY(c);
    const minX = Math.min(ax, bx, cx);
    const maxX = Math.max(ax, bx, cx);
    const minY = Math.min(ay, by, cy);
    const maxY = Math.max(ay, by, cy);
    let mayIntersect = false;
    for (const bounds of pathBounds) {
      if (
        maxX >= bounds.minX && minX <= bounds.maxX &&
        maxY >= bounds.minY && minY <= bounds.maxY
      ) {
        mayIntersect = true;
        break;
      }
    }
    let clearForTemple = false;
    if (mayIntersect && pathSegments.length) {
      const triangle = [a, b, c].map((vertex) => ({
        x: positions.getX(vertex) + width / 2,
        y: height / 2 - positions.getY(vertex),
        z: positions.getZ(vertex),
      })) as [TemplePathSegment["start"], TemplePathSegment["start"], TemplePathSegment["start"]];
      const centerX = (ax + bx + cx) / 3;
      const centerY = (ay + by + cy) / 3;
      const armDepth = nearestTemplePathDepth(centerX, centerY, pathSegments);
      const faceDepth = (positions.getZ(a) + positions.getZ(b) + positions.getZ(c)) / 3;
      clearForTemple = armDepth !== null && faceDepth > armDepth.z &&
        triangleIntersectsTemplePath(triangle, pathSegments, corridorRadius);
    }
    if (clearForTemple) {
      indices[offset] = a;
      indices[offset + 1] = a;
      indices[offset + 2] = a;
    } else {
      indices[offset] = a;
      indices[offset + 1] = b;
      indices[offset + 2] = c;
    }
  }
  index.needsUpdate = true;
}

function findBridgeAnchor(model: THREE.Group, modelBounds: THREE.Box3) {
  const modelWidth = modelBounds.max.x - modelBounds.min.x;
  const candidates: Array<{ anchor: THREE.Vector3; score: number }> = [];
  model.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;
    const name = child.name.toLowerCase();
    if (!/(nose|bridge)/.test(name) || /(pad|support|arm)/.test(name)) return;
    const score =
      name === "bridge"
        ? 10
        : name.includes("nose")
          ? 8
          : name.includes("bridge")
            ? 7
            : 0;
    if (score === 0) return;
    const partBounds = new THREE.Box3().setFromObject(child);
    const partSize = partBounds.getSize(new THREE.Vector3());
    if (!Number.isFinite(partSize.x) || partSize.x > modelWidth * 0.6) return;
    candidates.push({
      anchor: partBounds.getCenter(new THREE.Vector3()),
      score,
    });
  });
  candidates.sort((first, second) => second.score - first.score);
  if (candidates[0]) return candidates[0].anchor;

  // Unnamed GLBs still have a measurable bridge: use vertices near the
  // centerline on the front plane instead of anchoring the face to the model's
  // bounding-box center (which can be far behind the lenses because of arms).
  const centerX = (modelBounds.min.x + modelBounds.max.x) / 2;
  const depth = modelBounds.max.z - modelBounds.min.z;
  const frontThreshold = modelBounds.max.z - depth * 0.16;
  const centerBand = modelWidth * 0.1;
  const bridgePoints: THREE.Vector3[] = [];
  model.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;
    const positions = child.geometry.getAttribute("position");
    if (!positions) return;
    for (let index = 0; index < positions.count; index += 1) {
      const point = child.localToWorld(
        new THREE.Vector3().fromBufferAttribute(positions, index),
      );
      if (
        Math.abs(point.x - centerX) <= centerBand &&
        point.z >= frontThreshold
      ) {
        bridgePoints.push(point);
      }
    }
  });
  if (bridgePoints.length >= 4) {
    return averagePoints(
      bridgePoints,
      modelBounds.getCenter(new THREE.Vector3()),
    );
  }
  return modelBounds.getCenter(new THREE.Vector3());
}

export default function Glasses3D({
  poseRef,
  landmarksRef,
  faceMeshIndicesRef,
  modelUrl,
  templeMeshNames,
  scanProfiles,
  cameraActive,
  scale,
  offsetY,
  depthOffset,
  rotationOffset,
  debugMode,
  onDebugUpdate,
  onModelStatus,
}: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const statusRef = useRef(onModelStatus);
  const scanProfilesRef = useRef(scanProfiles);
  const templeMeshNamesRef = useRef(templeMeshNames);
  const adjustmentRef = useRef({ scale, offsetY, depthOffset, rotationOffset });
  const cameraActiveRef = useRef(cameraActive);
  const debugModeRef = useRef(debugMode);
  const debugUpdateRef = useRef(onDebugUpdate);
  const loadModelRef = useRef<((url: string) => void) | null>(null);
  useEffect(() => {
    cameraActiveRef.current = cameraActive;
  }, [cameraActive]);
  useEffect(() => {
    debugModeRef.current = debugMode;
  }, [debugMode]);
  useEffect(() => {
    statusRef.current = onModelStatus;
  }, [onModelStatus]);
  useEffect(() => {
    scanProfilesRef.current = scanProfiles;
  }, [scanProfiles]);
  useEffect(() => {
    templeMeshNamesRef.current = templeMeshNames;
  }, [templeMeshNames]);
  useEffect(() => {
    adjustmentRef.current = { scale, offsetY, depthOffset, rotationOffset };
  }, [scale, offsetY, depthOffset, rotationOffset]);
  useEffect(() => {
    debugUpdateRef.current = onDebugUpdate;
  }, [onDebugUpdate]);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const renderHost = host;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: "high-performance",
        preserveDrawingBuffer: true,
      });
    } catch (error) {
      statusRef.current(
        error instanceof Error
          ? `3D renderer unavailable: ${error.message}`
          : "3D renderer unavailable on this device.",
      );
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(host.clientWidth, host.clientHeight, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    renderer.domElement.style.transition = "opacity 120ms linear";
    host.appendChild(renderer.domElement);
    renderer.domElement.setAttribute("aria-hidden", "true");

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      35,
      host.clientWidth / Math.max(1, host.clientHeight),
      0.1,
      10000,
    );
    camera.position.z =
      host.clientHeight / (2 * Math.tan(THREE.MathUtils.degToRad(35) / 2));
    scene.add(new THREE.AmbientLight(0xffffff, 2.2));
    const key = new THREE.DirectionalLight(0xffffff, 3.2);
    key.position.set(-140, 180, 360);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xd8e4ff, 1.2);
    fill.position.set(180, 20, 100);
    scene.add(fill);

    const glassesRoot = new THREE.Group();
    glassesRoot.renderOrder = 1;
    scene.add(glassesRoot);
    const faceOccluder = buildFaceOccluder();
    scene.add(faceOccluder);
    const axesHelper = new THREE.AxesHelper(0.42);
    axesHelper.visible = false;
    glassesRoot.add(axesHelper);
    glassesRoot.visible = false;
    let hasModel = false;

    let model: THREE.Group | null = null;
    let templeOverlays: TempleOverlay[] = [];
    let modelDebugHelpers: THREE.Object3D[] = [];
    let faceOccluderIndex: THREE.BufferAttribute | null = null;
    let faceOccluderBaseIndices: number[] | null = null;
    let raf = 0;
    let disposed = false;
    let lastWidth = 0;
    let lastHeight = 0;
    let lastPoseAt = 0;
    let hasPose = false;
    let hasTrackedPose = false;
    let missingPoseAt: number | null = null;
    let lastDebugUpdateAt = 0;
    const targetPosition = new THREE.Vector3();
    const targetScale = new THREE.Vector3();
    const offsetEuler = new THREE.Euler(0, 0, 0, "XYZ");
    const offsetRotation = new THREE.Quaternion();
    const targetRotation = new THREE.Quaternion();

    let modelLoadGeneration = 0;
    async function loadModel(url: string) {
      const generation = ++modelLoadGeneration;
      hasModel = false;
      glassesRoot.visible = false;
      disposeHelpers(modelDebugHelpers);
      modelDebugHelpers = [];
      templeOverlays = [];
      if (model) {
        glassesRoot.remove(model);
        disposeObject(model);
        model = null;
      }
      if (!url) {
        statusRef.current("Choose a GLB frame model to begin fitting.");
        return;
      }
      statusRef.current("Loading 3D frame model…");
      try {
        const gltf = await new GLTFLoader().loadAsync(url);
        const nextModel = gltf.scene;
        if (disposed || generation !== modelLoadGeneration) {
          disposeObject(nextModel);
          return;
        }
        nextModel.updateMatrixWorld(true);
        const bounds = new THREE.Box3().setFromObject(nextModel);
        const bridgeAnchor = findBridgeAnchor(nextModel, bounds);
        const calibration = calibrateModelBounds(
          { min: bounds.min, max: bounds.max },
          3.55,
          bridgeAnchor,
        );
        if (!calibration) {
          disposeObject(nextModel);
          throw new Error("Model has invalid or empty dimensions.");
        }
        nextModel.scale.setScalar(calibration.scale);
        nextModel.position.set(
          calibration.position.x,
          calibration.position.y,
          calibration.position.z,
        );
        model = nextModel;
        glassesRoot.add(nextModel);
        nextModel.updateWorldMatrix(true, true);
        adjustTempleFit(
          nextModel,
          glassesRoot,
          templeMeshNamesRef.current,
        );
        nextModel.updateWorldMatrix(true, true);
        templeOverlays = prepareTempleOverlays(
          nextModel,
          glassesRoot,
          templeMeshNamesRef.current,
        );
        const coveredTempleSides = new Set(
          templeOverlays
            .filter((overlay) => overlay.pathPositions.length >= 2)
            .map((overlay) => overlay.side),
        );
        templeOverlays.push(
          ...inferTemplePaths(nextModel, glassesRoot, coveredTempleSides),
        );
        modelDebugHelpers = createModelDebugHelpers(
          nextModel,
          glassesRoot,
          templeMeshNamesRef.current,
        );
        modelDebugHelpers.forEach((helper) => {
          helper.visible = debugModeRef.current;
          glassesRoot.add(helper);
        });
        hasModel = true;
        statusRef.current("3D model ready · adjust fit for this frame");
      } catch (error) {
        if (!disposed && generation === modelLoadGeneration) {
          statusRef.current(
            error instanceof Error
              ? `Model load failed: ${error.message}`
              : "Could not load this GLB. Use a valid model with embedded textures.",
          );
        }
      }
    }
    loadModelRef.current = (url) => void loadModel(url);

    const resizeObserver = new ResizeObserver(() => {
      if (!host) return;
      lastWidth = host.clientWidth;
      lastHeight = host.clientHeight;
      renderer.setSize(lastWidth, lastHeight, false);
      camera.aspect = lastWidth / Math.max(1, lastHeight);
      camera.position.z =
        lastHeight / (2 * Math.tan(THREE.MathUtils.degToRad(35) / 2));
      camera.updateProjectionMatrix();
    });
    resizeObserver.observe(host);

    function render(frameTime: number) {
      const active = cameraActiveRef.current;
      const pose = active ? poseRef.current : null;
      const width = renderHost.clientWidth;
      const height = renderHost.clientHeight;
      if (width !== lastWidth || height !== lastHeight) {
        lastWidth = width;
        lastHeight = height;
        renderer.setSize(width, height, false);
        camera.aspect = width / Math.max(height, 1);
        camera.position.z =
          height / (2 * Math.tan(THREE.MathUtils.degToRad(35) / 2));
        camera.updateProjectionMatrix();
      }

      if (pose && width > 0 && height > 0) {
        hasTrackedPose = true;
        const centerProjection = projectMirroredPoint(
          pose.x,
          pose.y,
          pose.videoWidth,
          pose.videoHeight,
          width,
          height,
        );
        if (!centerProjection) {
          renderer.domElement.style.opacity = "0";
          renderer.render(scene, camera);
          raf = requestAnimationFrame(render);
          return;
        }
        const coverScale = centerProjection.coverScale;
        const bridgeDepth = projectFaceDepth(
          pose.depth,
          pose.videoWidth,
          coverScale,
        );
        if (bridgeDepth === null) {
          renderer.domElement.style.opacity = "0";
          renderer.render(scene, camera);
          raf = requestAnimationFrame(render);
          return;
        }
        const renderedWidth = pose.videoWidth * coverScale;
        const renderedHeight = pose.videoHeight * coverScale;
        const cropX = (width - renderedWidth) / 2;
        const cropY = (height - renderedHeight) / 2;
        const eyePx = pose.eyeDistance * coverScale;
        const landmarks = landmarksRef.current;
        const positions = faceOccluder.geometry.getAttribute(
          "position",
        ) as THREE.BufferAttribute;
        const faceIndices = faceMeshIndicesRef.current;
        if (faceIndices?.length && !faceOccluder.geometry.index) {
          faceOccluder.geometry.setIndex(Array.from(faceIndices));
          const createdIndex = faceOccluder.geometry.getIndex();
          if (createdIndex) {
            faceOccluderIndex = createdIndex;
            faceOccluderBaseIndices = Array.from(faceIndices);
          }
        }

        if (
          landmarks &&
          landmarks.length >= 478 * 3 &&
          faceIndices?.length &&
          faceOccluder.geometry.index
        ) {
          let validFaceMesh = true;
          for (let index = 0; index < 478; index += 1) {
            const source = index * 3;
            const screenX =
              width - (landmarks[source] * renderedWidth + cropX) - width / 2;
            const y =
              height / 2 - (landmarks[source + 1] * renderedHeight + cropY);
            const z = projectFaceDepth(
              landmarks[source + 2],
              pose.videoWidth,
              coverScale,
            );
            if (z === null) {
              validFaceMesh = false;
              break;
            }
            // Bias the invisible face surface slightly behind the glasses.
            // This prevents tiny GLB/face-mesh depth differences from clipping
            // frame rims while still allowing the mesh to hide temple arms.
            positions.setXYZ(index, screenX, y, z - eyePx * 0.025);
          }
          positions.needsUpdate = true;
          faceOccluder.visible = validFaceMesh;
        } else {
          faceOccluder.visible = false;
        }
        const settings = adjustmentRef.current;
        const bridgeProjection = projectMirroredPoint(
          pose.noseBridge.x,
          pose.noseBridge.y,
          pose.videoWidth,
          pose.videoHeight,
          width,
          height,
        );
        targetPosition.set(
          bridgeProjection?.x ?? centerProjection.x,
          (bridgeProjection?.y ?? centerProjection.y) + settings.offsetY,
          bridgeDepth + eyePx * 0.12 + settings.depthOffset,
        );
        let fittedFrameScale: number | null = null;
        if (landmarks && landmarks.length >= 455 * 3) {
          const leftCheek = 234 * 3;
          const rightCheek = 454 * 3;
          const faceWidthPixels = Math.hypot(
            (landmarks[leftCheek] - landmarks[rightCheek]) * pose.videoWidth,
            (landmarks[leftCheek + 1] - landmarks[rightCheek + 1]) * pose.videoHeight,
          ) * coverScale;
          const yawProjection = Math.max(
            0.45,
            Math.abs(Math.cos(THREE.MathUtils.degToRad(pose.yaw))),
          );
          if (Number.isFinite(faceWidthPixels) && faceWidthPixels > 0) {
            fittedFrameScale =
              (faceWidthPixels * TARGET_FACE_WIDTH_RATIO) /
              (CALIBRATED_MODEL_WIDTH * yawProjection) *
              settings.scale;
          }
        }
        const profileFrameScale = estimateScannedFrameScale(
          eyePx,
          pose.yaw,
          settings.scale,
          scanProfilesRef.current,
        );
        let frameScale =
          fittedFrameScale ??
          profileFrameScale ??
          (eyePx / 2) * 1.3 * settings.scale;
        if (fittedFrameScale !== null && profileFrameScale !== null) {
          const profileProgress = THREE.MathUtils.clamp(
            (Math.abs(pose.yaw) - 12) / 28,
            0,
            1,
          );
          const profileWeight =
            profileProgress * profileProgress * (3 - 2 * profileProgress);
          frameScale = THREE.MathUtils.lerp(
            fittedFrameScale,
            profileFrameScale,
            profileWeight,
          );
        }
        targetScale.setScalar(frameScale);
        targetRotation.set(
          pose.orientation.x,
          pose.orientation.y,
          pose.orientation.z,
          pose.orientation.w,
        ).normalize();
        offsetEuler.set(
          THREE.MathUtils.degToRad(settings.rotationOffset.pitch),
          THREE.MathUtils.degToRad(settings.rotationOffset.yaw),
          THREE.MathUtils.degToRad(settings.rotationOffset.roll),
          "XYZ",
        );
        offsetRotation.setFromEuler(offsetEuler);
        targetRotation.multiply(offsetRotation).normalize();

        const smoothing = hasPose
          ? 1 - Math.exp(-Math.max(1, frameTime - lastPoseAt) / 26)
          : 1;
        if (hasPose) {
          glassesRoot.position.lerp(targetPosition, smoothing);
          glassesRoot.scale.lerp(targetScale, smoothing);
          glassesRoot.quaternion.slerp(targetRotation, smoothing);
        } else {
          glassesRoot.position.copy(targetPosition);
          glassesRoot.scale.copy(targetScale);
          glassesRoot.quaternion.copy(targetRotation);
          hasPose = true;
        }

        glassesRoot.updateMatrixWorld(true);
        axesHelper.visible = debugModeRef.current;
        for (const helper of modelDebugHelpers)
          helper.visible = debugModeRef.current;
        const turnAmount = THREE.MathUtils.clamp((Math.abs(pose.yaw) - 24) / 24, 0, 1);
        const templeReveal = turnAmount * turnAmount * (3 - 2 * turnAmount);
        camera.updateMatrixWorld(true);
        const templeDepths = { left: null, right: null } as Record<
          AnatomicalSide,
          number | null
        >;
        for (const overlay of templeOverlays) {
          const worldHinge = glassesRoot.localToWorld(
            overlay.hingePosition.clone(),
          );
          templeDepths[overlay.side] = camera.worldToLocal(worldHinge).z;
        }
        const cameraNearSide = nearestTempleSide(
          templeDepths.left,
          templeDepths.right,
        );
        const nearSide = templeReveal > 0.01 ? cameraNearSide : null;
        for (const overlay of templeOverlays) {
          if (!overlay.mesh) continue;
          const material = overlay.mesh.material as THREE.Material & {
            color?: THREE.Color;
            opacity?: number;
          };
          const isDebug = debugModeRef.current;
          const reveal = isDebug
            ? 0.96
            : nearSide === null
              ? 1
              : overlay.side === nearSide
                ? templeReveal
                : 1;
          overlay.mesh.visible = reveal > 0.01;
          if (material.color) {
            if (isDebug) {
              material.color.setHex(
                overlay.side === "left" ? 0x3787ff : 0xff465f,
              );
            } else if (overlay.originalColor) {
              material.color.copy(overlay.originalColor);
            }
          }
          if (typeof material.opacity === "number") material.opacity = reveal;
        }
        // In a frontal view both temples follow the sides of the face, so both
        // need a narrow depth-clearance corridor. Once yaw identifies the near
        // temple, clear only that path to keep the far arm naturally occluded.
        // In frontal and three-quarter views the face mesh must remain in front
        // of temple arms. Clearing a corridor through it makes the arms appear
        // as detached strokes across the cheek. Only clear the near arm once
        // the wearer is turned far enough that depth ordering becomes ambiguous.
        const corridorOverlays =
          debugModeRef.current
            ? templeOverlays
            : Math.abs(pose.yaw) >= 38 && nearSide !== null
              ? templeOverlays.filter((overlay) => overlay.side === nearSide)
              : [];
        const templePathSegments = corridorOverlays.flatMap((overlay) =>
          projectTemplePath(
            overlay.pathPositions,
            glassesRoot,
            camera,
            width,
            height,
          ),
        );
        if (faceOccluderIndex && faceOccluderBaseIndices) {
          const facePositions = faceOccluder.geometry.getAttribute(
            "position",
          ) as THREE.BufferAttribute;
          updateTempleOcclusionCorridor(
            facePositions,
            faceOccluderIndex,
            faceOccluderBaseIndices,
            faceOccluder.visible ? templePathSegments : [],
            Math.max(5, eyePx * 0.022),
            width,
            height,
          );
        }
        if (debugModeRef.current && frameTime - lastDebugUpdateAt >= 100) {
          lastDebugUpdateAt = frameTime;
          debugUpdateRef.current?.({
            position: {
              x: glassesRoot.position.x,
              y: glassesRoot.position.y,
              z: glassesRoot.position.z,
            },
            rotation: {
              x: THREE.MathUtils.radToDeg(glassesRoot.rotation.x),
              y: THREE.MathUtils.radToDeg(glassesRoot.rotation.y),
              z: THREE.MathUtils.radToDeg(glassesRoot.rotation.z),
            },
            scale: glassesRoot.scale.x,
            nearTempleSide: nearSide,
          });
        }


        lastPoseAt = frameTime;
        missingPoseAt = null;
        glassesRoot.visible = hasModel;
        renderer.domElement.style.opacity = String(
          THREE.MathUtils.lerp(
            0.72,
            1,
            THREE.MathUtils.clamp(pose.confidence, 0, 1),
          ),
        );
      } else {
        faceOccluder.visible = false;
        if (!active) {
          missingPoseAt = null;
          hasPose = false;
          glassesRoot.visible = false;
          renderer.domElement.style.opacity = "1";
        } else if (!hasTrackedPose) {
          missingPoseAt = null;
          glassesRoot.visible = false;
        } else {
          if (missingPoseAt === null) missingPoseAt = frameTime;
          const timeWithoutPose = frameTime - missingPoseAt;
          renderer.domElement.style.opacity = String(
            Math.max(0, 1 - timeWithoutPose / 350),
          );
          if (timeWithoutPose > 350) {
            glassesRoot.visible = false;
            hasPose = false;
          }
        }
      }

      renderer.render(scene, camera);
      raf = requestAnimationFrame(render);
    }
    raf = requestAnimationFrame(render);

    return () => {
      disposed = true;
      modelLoadGeneration += 1;
      loadModelRef.current = null;
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      if (model) disposeObject(model);
      disposeHelpers(modelDebugHelpers);
      disposeObject(faceOccluder);
      axesHelper.geometry.dispose();
      const axisMaterial = axesHelper.material;
      if (Array.isArray(axisMaterial))
        axisMaterial.forEach((material) => material.dispose());
      else axisMaterial.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [
    faceMeshIndicesRef,
    landmarksRef,
    poseRef,
  ]);

  useEffect(() => {
    loadModelRef.current?.(modelUrl);
  }, [modelUrl]);

  return (
    <div
      ref={hostRef}
      className="glasses-3d-layer"
      aria-label="Three dimensional glasses preview"
    />
  );
}
