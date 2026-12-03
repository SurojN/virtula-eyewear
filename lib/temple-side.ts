export type AnatomicalSide = "left" | "right";

export type TemplePathPoint = { x: number; y: number; z: number };
export type TemplePathSegment = {
  start: TemplePathPoint;
  end: TemplePathPoint;
};

/**
 * The fitting canvas is not CSS-mirrored: its projected X already maps to the
 * mirrored selfie video. With a front-facing (+Z) GLB, model +X is therefore
 * the wearer's anatomical left. Do not apply the video mirror a second time.
 */
export function anatomicalSideFromModelX(x: number): AnatomicalSide {
  if (!Number.isFinite(x)) {
    throw new RangeError("Model X must be finite to classify a temple side.");
  }
  return x >= 0 ? "left" : "right";
}

/**
 * Three.js camera space looks down -Z, so the larger camera-space Z value is
 * closer to the camera. A tie means there is no stable near side (front view).
 */
export function nearestTempleSide(
  leftCameraSpaceZ: number | null,
  rightCameraSpaceZ: number | null,
): AnatomicalSide | null {
  if (
    leftCameraSpaceZ === null ||
    rightCameraSpaceZ === null ||
    !Number.isFinite(leftCameraSpaceZ) ||
    !Number.isFinite(rightCameraSpaceZ)
  ) {
    return null;
  }
  if (Math.abs(leftCameraSpaceZ - rightCameraSpaceZ) < 1e-5) return null;
  return leftCameraSpaceZ > rightCameraSpaceZ ? "left" : "right";
}

function pointToSegment(point: TemplePathPoint, segment: TemplePathSegment) {
  const dx = segment.end.x - segment.start.x;
  const dy = segment.end.y - segment.start.y;
  const lengthSquared = dx * dx + dy * dy;
  const amount = lengthSquared > 1e-8
    ? Math.max(0, Math.min(1, ((point.x - segment.start.x) * dx + (point.y - segment.start.y) * dy) / lengthSquared))
    : 0;
  const x = segment.start.x + dx * amount;
  const y = segment.start.y + dy * amount;
  return {
    distance: Math.hypot(point.x - x, point.y - y),
    z: segment.start.z + (segment.end.z - segment.start.z) * amount,
  };
}

function orientation(a: TemplePathPoint, b: TemplePathPoint, c: TemplePathPoint) {
  return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

function segmentsIntersect(first: TemplePathSegment, second: TemplePathSegment) {
  const epsilon = 1e-7;
  const o1 = orientation(first.start, first.end, second.start);
  const o2 = orientation(first.start, first.end, second.end);
  const o3 = orientation(second.start, second.end, first.start);
  const o4 = orientation(second.start, second.end, first.end);
  return (
    ((o1 > epsilon && o2 < -epsilon) || (o1 < -epsilon && o2 > epsilon)) &&
    ((o3 > epsilon && o4 < -epsilon) || (o3 < -epsilon && o4 > epsilon))
  );
}

function pointInTriangle(
  point: TemplePathPoint,
  triangle: readonly [TemplePathPoint, TemplePathPoint, TemplePathPoint],
) {
  const first = orientation(triangle[0], triangle[1], point);
  const second = orientation(triangle[1], triangle[2], point);
  const third = orientation(triangle[2], triangle[0], point);
  const hasNegative = first < 0 || second < 0 || third < 0;
  const hasPositive = first > 0 || second > 0 || third > 0;
  return !(hasNegative && hasPositive);
}

/** True only when a face triangle crosses the narrow screen-space temple path. */
export function triangleIntersectsTemplePath(
  triangle: readonly [TemplePathPoint, TemplePathPoint, TemplePathPoint],
  pathSegments: readonly TemplePathSegment[],
  corridorRadius: number,
) {
  if (!Number.isFinite(corridorRadius) || corridorRadius < 0) return false;
  const edges: TemplePathSegment[] = [
    { start: triangle[0], end: triangle[1] },
    { start: triangle[1], end: triangle[2] },
    { start: triangle[2], end: triangle[0] },
  ];
  return pathSegments.some((path) => {
    if (pointInTriangle(path.start, triangle) || pointInTriangle(path.end, triangle)) {
      return true;
    }
    return edges.some((edge) => {
      if (segmentsIntersect(path, edge)) return true;
      return Math.min(
        pointToSegment(path.start, edge).distance,
        pointToSegment(path.end, edge).distance,
        pointToSegment(edge.start, path).distance,
        pointToSegment(edge.end, path).distance,
      ) <= corridorRadius;
    });
  });
}

/** Return the closest path depth at a screen point, for face-vs-arm depth. */
export function nearestTemplePathDepth(
  x: number,
  y: number,
  pathSegments: readonly TemplePathSegment[],
) {
  if (!Number.isFinite(x + y)) return null;
  const point = { x, y, z: 0 };
  let nearest: { distance: number; z: number } | null = null;
  for (const segment of pathSegments) {
    const candidate = pointToSegment(point, segment);
    if (!nearest || candidate.distance < nearest.distance) nearest = candidate;
  }
  return nearest;
}
