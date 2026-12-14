import assert from 'node:assert/strict';
import { test } from 'node:test';
import { projectedArmAngles, type ArmGeometryHistory } from '../src/arm-angles.ts';
import { fromHands } from '../src/hands.ts';
import { defaults, FaceMapper, NEUTRAL, normalizedFace } from '../src/state.ts';

function landmarks() {
  const pose = Array.from({ length: 17 }, () => ({ x: NaN, y: NaN }));
  pose[0] = { x: 0.5, y: 0.2 };
  for (const [side, sign] of [
    [0, 1],
    [1, -1],
  ] as const) {
    pose[11 + side] = { x: 0.5 + sign * 0.1, y: 0.4 };
    pose[13 + side] = { x: 0.5 + sign * 0.15, y: 0.5 };
    pose[15 + side] = { x: 0.5 + sign * 0.2, y: 0.5 };
  }
  // The hand detector reports its own wrist origin, offset from the pose wrist.
  const hand = Array.from({ length: 21 }, () => ({ x: 0.72, y: 0.55 }));
  hand[0] = { x: 0.72, y: 0.5 };
  return { pose, hand };
}

test('projected shoulder, elbow and wrist angles use camera aspect and independent segments', () => {
  const { pose, hand } = landmarks();
  const angles = projectedArmAngles(pose, [hand], 2);
  assert.deepEqual(
    Object.fromEntries(Object.entries(angles).map(([key, value]) => [key, Math.round(value)])),
    {
      shoulderAngleLeft: 45,
      elbowAngleLeft: 45,
      wristAngleLeft: -90,
      shoulderAngleRight: 45,
      elbowAngleRight: 45,
    },
  );
  const mirrored = normalizedFace(angles, { ...defaults, motionMirror: true });
  assert.equal(mirrored.wristAngleRight, angles.wristAngleLeft);
  assert.equal(mirrored.wristAngleLeft, undefined);
});

test('invalid or collapsed geometry omits only angles that depend on it', () => {
  const { pose, hand } = landmarks();
  pose[11] = pose[13];
  assert.deepEqual(Object.keys(projectedArmAngles(pose, [hand], 2)), [
    'wristAngleLeft',
    'shoulderAngleRight',
    'elbowAngleRight',
  ]);
  pose[15] = { x: NaN, y: NaN };
  // Keep the missing pose wrist separate from the hand's own coordinates.
  assert.equal(projectedArmAngles(pose, [], 2).wristAngleLeft, undefined);
  assert.deepEqual(projectedArmAngles(pose, [], NaN), {});
});

test('Skeleton Model parameters respond to tracked joints and fingers without a saved profile', () => {
  const parameters = [
    { id: 'LeftUpperArmRotation', min: -30, max: 30, default: 0 },
    { id: 'LeftForearmRotation', min: -30, max: 30, default: 0 },
    { id: 'HandLeftAngleZ', min: -90, max: 90, default: 0 },
    { id: 'HandLeftFinger_5_Pinky', min: 0, max: 1, default: 1 },
  ];
  const settings = { ...defaults, motionMirror: false, headSmooth: 0 };
  const result = new FaceMapper().map(
    { shoulderAngleLeft: 15, elbowAngleLeft: -15, wristAngleLeft: 30, handLeftLittle: 0.25 },
    parameters,
    settings,
    1 / 60,
  );
  assert.deepEqual(result, {
    LeftUpperArmRotation: 15,
    LeftForearmRotation: -15,
    HandLeftAngleZ: 45,
    HandLeftFinger_5_Pinky: 0.25,
  });
});

test('CopartiperLancity defaults drive its custom arm, visibility and finger parameters', () => {
  const parameters = [
    { id: 'ParamHandLFound', min: 0, max: 1, default: 1 },
    { id: 'ParamArmLShoulder', min: -45, max: 130, default: 0 },
    { id: 'ParamArmLElbow', min: -10, max: 155, default: 0 },
    { id: 'ParamHandLAngleZ', min: -85, max: 85, default: 0 },
    { id: 'ParamHandLFinger2', min: 0, max: 1, default: 0.85 },
  ];
  const result = new FaceMapper().map(
    {
      handLeftFound: 1,
      shoulderAngleLeft: 70,
      elbowAngleLeft: 82,
      wristAngleLeft: 45,
      handLeftIndex: 0.25,
    },
    parameters,
    { ...defaults, motionMirror: false, headSmooth: 0 },
    1 / 60,
  );
  assert.deepEqual(
    Object.fromEntries(Object.entries(result).map(([id, value]) => [id, Number(value.toFixed(3))])),
    {
      ParamHandLFound: 1,
      ParamArmLShoulder: 70,
      ParamArmLElbow: 82,
      ParamHandLAngleZ: 40,
      ParamHandLFinger2: 0.25,
    },
  );
});

test('neutral calibration drives a one-sided shrug independently of arm rotation', () => {
  const { pose } = landmarks();
  const chin = { x: 0.5, y: 0.3 };
  const neutral = projectedArmAngles(pose, [], 2, chin);
  pose[11] = { ...pose[11], y: 0.36 };
  pose[13] = { ...pose[13], y: 0.46 };
  const raised = projectedArmAngles(pose, [], 2, chin);
  assert.equal(raised.shoulderAngleLeft?.toFixed(3), neutral.shoulderAngleLeft?.toFixed(3));
  const settings = {
    ...defaults,
    motionMirror: false,
    neutral: { ...NEUTRAL, ...neutral },
    headSmooth: 0,
  };
  const parameters = [{ id: 'ParamShoulderLUp', min: -1, max: 1, default: 0 }];
  const mapper = new FaceMapper();
  assert.equal(mapper.map(neutral, parameters, settings, 1 / 60).ParamShoulderLUp, 0);
  assert.ok(mapper.map(raised, parameters, settings, 1 / 60).ParamShoulderLUp > 0.9);
});

test('elbow fallback keeps the observed bend branch and yields to a visible elbow', () => {
  const { pose, hand } = landmarks();
  const history: ArmGeometryHistory = [];
  const observed = projectedArmAngles(pose, [hand], 2, undefined, history);
  const visibleElbow = pose[13];
  // The hand tracker has a separate wrist origin. Align it here to isolate the elbow solve.
  const offset = hand[0].x - pose[15].x;
  hand.forEach((point) => {
    point.x -= offset;
  });
  pose[13] = { x: 1.1, y: 0.5 };
  const predicted = projectedArmAngles(pose, [hand], 2, undefined, history);
  assert.ok(Math.abs(predicted.elbowAngleLeft! - observed.elbowAngleLeft!) < 1e-9);
  assert.ok(Math.abs(predicted.shoulderAngleLeft! - observed.shoulderAngleLeft!) < 1e-9);
  assert.equal(projectedArmAngles(pose, [hand], 2, undefined, []).elbowAngleLeft, undefined);
  pose[13] = { ...visibleElbow, y: 0.45 };
  const recovered = projectedArmAngles(pose, [hand], 2, undefined, history);
  assert.notEqual(recovered.elbowAngleLeft, predicted.elbowAngleLeft);
  assert.equal(recovered.elbowAngleLeft, projectedArmAngles(pose, [hand], 2).elbowAngleLeft);
});

test('turning a hand over flips the model palm parameter even with motion mirroring', () => {
  const hand = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  hand[0].y = 0.7;
  hand[5].x = 0.6;
  hand[17].x = 0.4;
  const handedness = [[{ categoryName: 'Right', score: 1 }]];
  const settings = { ...defaults, motionMirror: true, headSmooth: 0 };
  const params = [{ id: 'ParamHandLPalmFlip', min: -1, max: 1, default: -1 }];
  const mapper = new FaceMapper();
  const palm = fromHands([hand], [], handedness);
  assert.equal(mapper.map(palm, params, settings, 1 / 60).ParamHandLPalmFlip, -1);
  [hand[5], hand[17]] = [hand[17], hand[5]];
  const back = fromHands([hand], [], handedness);
  assert.equal(mapper.map(back, params, settings, 1 / 60).ParamHandLPalmFlip, 1);
});

test('CopartiperLancity compensates for mirrored back-of-hand wrist deformation', () => {
  const settings = { ...defaults, motionMirror: false, headSmooth: 0 };
  const params = [
    { id: 'ParamHandLAngleZ', min: -85, max: 85, default: 0 },
    { id: 'ParamHandRAngleZ', min: -85, max: 85, default: 0 },
  ];
  for (const bend of [-45, 45]) {
    for (const facing of [-1, 0, 1]) {
      const result = new FaceMapper().map(
        {
          wristAngleLeft: bend,
          wristAngleRight: bend,
          handLeftPalmFacing: facing,
          handRightPalmFacing: facing,
        },
        params,
        settings,
        1 / 60,
      );
      const expected = (bend / 45) * (facing > 0 ? -1 : 1) * 40;
      assert.deepEqual(result, { ParamHandLAngleZ: expected, ParamHandRAngleZ: expected });
    }
  }
});

test('a too-distant hand still supplies wrist bend when the elbow is cropped', () => {
  const { pose, hand } = landmarks();
  const history: ArmGeometryHistory = [];
  projectedArmAngles(pose, [hand], 2, undefined, history);
  pose[13] = { x: 1.1, y: 0.5 };
  pose[15] = { x: 0.88, y: 0.5 };
  hand.forEach((point) => {
    point.x += 0.16;
  });
  const angles = projectedArmAngles(pose, [hand], 2, undefined, history);
  assert.ok(Number.isFinite(angles.wristAngleLeft));
  assert.ok(Math.abs(angles.elbowAngleLeft!) < 1e-9);
});

test('upper body moves between render frames independently of head smoothing', () => {
  const settings = { ...defaults, motionMirror: false, headSmooth: 0.01 };
  const mapper = new FaceMapper();
  const params = [{ id: 'ParamArmLShoulder', min: -45, max: 130, default: 0 }];
  const frame = { shoulderAngleLeft: 90 };
  const first = mapper.map(frame, params, settings, 1 / 60).ParamArmLShoulder;
  const second = mapper.map(frame, params, settings, 1 / 60).ParamArmLShoulder;
  assert.ok(0 < first && first < second && second < 90);
  assert.equal(
    new FaceMapper().map(frame, params, { ...settings, headSmooth: 0.5 }, 1 / 60).ParamArmLShoulder,
    first,
  );
});

test('lost arm and hand tracking holds briefly then eases down smoothly instead of snapping', () => {
  const settings = { ...defaults, motionMirror: false, headSmooth: 0, lostMode: 'neutral' as const };
  const mapper = new FaceMapper();
  const params = [
    { id: 'ParamArmLShoulder', min: -45, max: 130, default: 0 },
    { id: 'ParamArmLElbow', min: -10, max: 155, default: 0 },
    { id: 'ParamHandLFound', min: 0, max: 1, default: 0 },
  ];
  const active = mapper.map(
    { shoulderAngleLeft: 90, elbowAngleLeft: 100, handLeftFound: 1 },
    params,
    settings,
    1 / 30,
  );
  assert.equal(active.ParamArmLShoulder, 90);
  assert.equal(active.ParamArmLElbow, 100);
  assert.equal(active.ParamHandLFound, 1);

  // Losing hand/arm eases down smoothly (tau = 0.45s for angles, 0.35s for hand visibility).
  const lost1 = mapper.map({ handLeftFound: 0 }, params, settings, 0.05);
  assert.ok(lost1.ParamArmLShoulder > 75 && lost1.ParamArmLShoulder < 90);
  assert.ok(lost1.ParamArmLElbow > 85 && lost1.ParamArmLElbow < 100);
  assert.ok(lost1.ParamHandLFound > 0.7 && lost1.ParamHandLFound < 1);

  // Over ~2.5 seconds, arm settles gently to rest.
  let settled = lost1;
  for (let i = 0; i < 25; i++) settled = mapper.map({ handLeftFound: 0 }, params, settings, 0.1);
  assert.ok(settled.ParamArmLShoulder < 1);
  assert.ok(settled.ParamArmLElbow < 1);
  assert.ok(settled.ParamHandLFound < 0.01);
});
