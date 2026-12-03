import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  anatomicalSideFromModelX,
  nearestTemplePathDepth,
  nearestTempleSide,
  triangleIntersectsTemplePath,
} from "./temple-side.ts";
import { estimateFaceFitAnchors } from "./face-geometry.ts";

function getNearSideAtTurn(turnDegrees) {
  // Model X labels stay anatomical because the GLB itself is not mirrored.
  const yaw = THREE.MathUtils.degToRad(-turnDegrees);
  const rotation = new THREE.Quaternion().setFromAxisAngle(
    new THREE.Vector3(0, 1, 0),
    yaw,
  );
  const leftX = 1;
  const rightX = -leftX;
  const leftHinge = new THREE.Vector3(leftX, 0, 0).applyQuaternion(rotation);
  const rightHinge = new THREE.Vector3(rightX, 0, 0).applyQuaternion(rotation);
  return nearestTempleSide(leftHinge.z, rightHinge.z);
}

test("GLB model X labels stay anatomical after selfie projection", () => {
  assert.equal(anatomicalSideFromModelX(1), "left");
  assert.equal(anatomicalSideFromModelX(-1), "right");
  assert.equal(anatomicalSideFromModelX(0), "left");
  assert.throws(() => anatomicalSideFromModelX(Number.NaN), RangeError);
});

test("face fit anchors keep anatomical eye labels on raw camera landmarks", () => {
  const landmarks = Array.from({ length: 478 }, () => ({
    x: 0.5,
    y: 0.5,
    z: 0,
    presence: 1,
  }));
  for (const index of [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]) {
    landmarks[index] = { x: 0.65, y: 0.42, z: 0, presence: 1 };
  }
  for (const index of [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]) {
    landmarks[index] = { x: 0.35, y: 0.42, z: 0, presence: 1 };
  }
  landmarks[234] = { x: 0.2, y: 0.5, z: 0, presence: 1 };
  landmarks[454] = { x: 0.8, y: 0.5, z: 0, presence: 1 };
  landmarks[10] = { x: 0.5, y: 0.2, z: 0, presence: 1 };
  landmarks[152] = { x: 0.5, y: 0.8, z: 0, presence: 1 };

  const anchors = estimateFaceFitAnchors(landmarks, 640, 480);

  assert.ok(anchors);
  assert.ok(anchors.leftEye.x > anchors.rightEye.x);
});

test("the near temple follows camera-space depth for left turns", () => {
  for (const turn of [30, 60, 90]) {
    assert.equal(getNearSideAtTurn(turn), "left", `${turn}°`);
  }
});

test("the near temple follows camera-space depth for right turns", () => {
  for (const turn of [-30, -60, -90]) {
    assert.equal(getNearSideAtTurn(turn), "right", `${turn}°`);
  }
});

test("frontal and invalid depths do not invent a near side", () => {
  assert.equal(getNearSideAtTurn(0), null);
  assert.equal(nearestTempleSide(0.25, -0.25), "left");
  assert.equal(nearestTempleSide(null, 0), null);
  assert.equal(nearestTempleSide(Number.NaN, 0), null);
});

test("temple clearance is limited to face triangles along the arm path", () => {
  const path = [{
    start: { x: 10, y: 10, z: -4 },
    end: { x: 40, y: 10, z: -8 },
  }];
  const onPath = [
    { x: 20, y: 8, z: 0 },
    { x: 26, y: 14, z: 0 },
    { x: 32, y: 8, z: 0 },
  ];
  const awayFromPath = [
    { x: 20, y: 30, z: 0 },
    { x: 26, y: 35, z: 0 },
    { x: 32, y: 30, z: 0 },
  ];

  assert.equal(triangleIntersectsTemplePath(onPath, path, 2), true);
  assert.equal(triangleIntersectsTemplePath(awayFromPath, path, 2), false);
  assert.deepEqual(nearestTemplePathDepth(25, 12, path), {
    distance: 2,
    z: -6,
  });
});
