import type { UpperBody } from './state.ts';

type Point = { x: number; y: number };

function finite(point: Point | undefined): point is Point {
  return !!point && Number.isFinite(point.x) && Number.isFinite(point.y);
}

function direction(from: Point | undefined, to: Point | undefined) {
  if (!from || !to) return;
  const x = to.x - from.x;
  const y = to.y - from.y;
  if (x !== 0 || y !== 0) return { x, y };
}

function signedAngle(from: Point, to: Point) {
  return Math.atan2(from.x * to.y - from.y * to.x, from.x * to.x + from.y * to.y) * (180 / Math.PI);
}

type ArmGeometry = { upper: number; lower: number; bendSide: number };
export type ArmGeometryHistory = [ArmGeometry?, ArmGeometry?];

function inFrame(point: Point | undefined): point is Point {
  return finite(point) && point.x >= 0 && point.x <= 1 && point.y >= 0 && point.y <= 1;
}

function resolveElbow(
  shoulder: Point,
  wrist: Point,
  geometry: ArmGeometry,
  palm: Point | undefined,
): { elbow: Point; wrist: Point } | undefined {
  const line = direction(shoulder, wrist);
  if (!line) return;
  const reach = Math.hypot(line.x, line.y);
  const { upper, lower, bendSide } = geometry;
  // Projected limb lengths can change with depth. Solve to the nearest reachable wrist.
  const minimum = Math.abs(upper - lower);
  const maximum = upper + lower;
  const target = Math.min(maximum, Math.max(minimum, reach));
  if (target === 0) return;
  const along = (target * target + upper * upper - lower * lower) / (2 * target);
  const offset =
    target === minimum || target === maximum
      ? 0
      : Math.sqrt(Math.max(0, upper * upper - along * along));
  const x = line.x / reach;
  const y = line.y / reach;
  // Wrist orientation can break a tie if the last observed arm was straight.
  const side = bendSide || (palm && Math.sign(y * palm.x - x * palm.y));
  if (!side && offset !== 0) return;
  return {
    elbow: {
      x: shoulder.x + along * x - offset * (side || 0) * y,
      y: shoulder.y + along * y + offset * (side || 0) * x,
    },
    wrist: { x: shoulder.x + target * x, y: shoulder.y + target * y },
  };
}

export function projectedArmAngles(
  pose: readonly Point[],
  hands: readonly (readonly Point[])[],
  aspect: number,
  chin?: Point,
  armHistory?: ArmGeometryHistory,
): UpperBody {
  const nose = pose[0];
  const leftShoulder = pose[11];
  const rightShoulder = pose[12];
  if (
    !finite(nose) ||
    !finite(leftShoulder) ||
    !finite(rightShoulder) ||
    !(aspect > 0) ||
    !Number.isFinite(aspect)
  )
    return {};
  const width = Math.hypot(
    (leftShoulder.x - rightShoulder.x) * aspect,
    leftShoulder.y - rightShoulder.y,
  );
  if (!(width > 0) || !Number.isFinite(width)) return {};

  const project = (point: Point | undefined) =>
    finite(point)
      ? { x: ((point.x - nose.x) * aspect) / width, y: (point.y - nose.y) / width }
      : undefined;
  const wrists = [project(pose[15]), project(pose[16])];
  const nearestHands: (
    { distance: number; palm: Point; wrist: Point; inFrame: boolean } | undefined
  )[] = [];
  for (const hand of hands) {
    const wrist = project(hand[0]);
    const roots = [5, 9, 13, 17].map((index) => project(hand[index]));
    if (!wrist || !roots.every((root) => root !== undefined)) continue;
    const center = roots.reduce((sum, root) => ({ x: sum.x + root.x, y: sum.y + root.y }), wrist);
    const palm = direction(wrist, { x: center.x / 5, y: center.y / 5 });
    if (!palm) continue;
    const [left, right] = wrists.map((point) =>
      point ? Math.hypot(point.x - wrist.x, point.y - wrist.y) : Infinity,
    );
    // Match each hand to its nearest pose wrist in the same camera frame.
    if (left === right) continue;
    const side = left < right ? 0 : 1;
    const distance = Math.min(left, right);
    if (distance < (nearestHands[side]?.distance ?? Infinity))
      nearestHands[side] = { distance, palm, wrist, inFrame: inFrame(hand[0]) };
  }

  const angles: UpperBody = {};
  const projectedChin = project(chin);
  if (projectedChin) {
    const left = project(leftShoulder)!;
    const right = project(rightShoulder)!;
    const hips = [project(pose[23]), project(pose[24])];
    const midpoint = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
    const torso =
      hips[0] && hips[1] && direction(midpoint(left, right), midpoint(hips[0], hips[1]));
    const down = torso || { x: 0, y: 1 };
    const length = Math.hypot(down.x, down.y);
    const height = (shoulder: Point) =>
      ((projectedChin.x - shoulder.x) * down.x + (projectedChin.y - shoulder.y) * down.y) / length;
    angles.shoulderShrugLeft = height(left);
    angles.shoulderShrugRight = height(right);
  }
  for (const [side, sign, shoulderKey, elbowKey, wristKey] of [
    [0, -1, 'shoulderAngleLeft', 'elbowAngleLeft', 'wristAngleLeft'],
    [1, 1, 'shoulderAngleRight', 'elbowAngleRight', 'wristAngleRight'],
  ] as const) {
    const shoulder = project(pose[11 + side]);
    const rawElbow = pose[13 + side];
    const rawWrist = pose[15 + side];
    const hand = nearestHands[side];
    let elbow = project(rawElbow);
    let wrist = wrists[side];

    if (armHistory && shoulder && inFrame(pose[11 + side])) {
      if (inFrame(rawElbow) && inFrame(rawWrist) && elbow && wrist) {
        const upper = direction(shoulder, elbow);
        const lower = direction(elbow, wrist);
        if (upper && lower) {
          const bendSide = Math.sign(lower.x * upper.y - lower.y * upper.x);
          armHistory[side] = {
            upper: Math.hypot(upper.x, upper.y),
            lower: Math.hypot(lower.x, lower.y),
            bendSide: bendSide || armHistory[side]?.bendSide || 0,
          };
        }
      } else if (!inFrame(rawElbow)) {
        // The pose wrist gives the hand association even when the elbow leaves the frame.
        wrist = hand?.inFrame ? hand.wrist : inFrame(rawWrist) ? wrist : undefined;
        const geometry = armHistory[side];
        const solved =
          geometry && wrist ? resolveElbow(shoulder, wrist, geometry, hand?.palm) : undefined;
        elbow = solved?.elbow;
        wrist = solved?.wrist;
      }
    }

    const upperArm = direction(shoulder, elbow);
    const forearm = direction(elbow, wrist);
    if (upperArm) angles[shoulderKey] = sign * signedAngle({ x: 0, y: 1 }, upperArm);
    if (upperArm && forearm) angles[elbowKey] = sign * signedAngle(upperArm, forearm);
    if (forearm && hand) angles[wristKey] = sign * signedAngle(forearm, hand.palm);
  }
  return angles;
}
