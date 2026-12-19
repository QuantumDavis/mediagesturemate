import type { HandLandmark } from './gestureEngine';

/**
 * Hand-joint / bone structural system recognition.
 * MediaPipe gives 21 landmarks; this layer recognizes them as an anatomical
 * structure: five finger chains hanging off a palm frame, bones with lengths,
 * joints with flexion angles, and a validity check that the detected points
 * actually form a plausible hand before control logic trusts them.
 */
export const FINGER_CHAINS: { name: string; joints: number[] }[] = [
  { name: 'Thumb', joints: [1, 2, 3, 4] },
  { name: 'Index', joints: [5, 6, 7, 8] },
  { name: 'Middle', joints: [9, 10, 11, 12] },
  { name: 'Ring', joints: [13, 14, 15, 16] },
  { name: 'Pinky', joints: [17, 18, 19, 20] },
];

// Palm frame bones + finger bones: the full structural skeleton.
export const BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

export type FingerStructure = {
  name: string;
  /** 0 = fully extended, 1 = fully curled into the palm. */
  curl: number;
  /** Flexion angle at each interior joint, degrees (180 = straight). */
  jointAngles: number[];
  /** Bone lengths normalized by palm size (wrist -> middle knuckle). */
  boneLengths: number[];
};

export type HandStructure = {
  fingers: FingerStructure[];
  /** Palm width / palm length; a real palm sits roughly 0.7–1.1. */
  palmRatio: number;
  /** 0..1 anatomical plausibility of the detected structure. */
  validity: number;
  /** Extended-finger count from curl, thumb excluded. */
  extendedCount: number;
};

const dist = (a: HandLandmark, b: HandLandmark) =>
  Math.hypot(a.x - b.x, a.y - b.y, (a.z ?? 0) - (b.z ?? 0));

function angleAt(a: HandLandmark, joint: HandLandmark, b: HandLandmark): number {
  const v1 = [a.x - joint.x, a.y - joint.y, (a.z ?? 0) - (joint.z ?? 0)];
  const v2 = [b.x - joint.x, b.y - joint.y, (b.z ?? 0) - (joint.z ?? 0)];
  const dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
  const mag = Math.hypot(...v1) * Math.hypot(...v2);
  if (mag < 1e-9) return 180;
  return (Math.acos(Math.max(-1, Math.min(1, dot / mag))) * 180) / Math.PI;
}

export function recognizeHandStructure(hand: readonly HandLandmark[]): HandStructure | null {
  if (hand.length < 21) return null;
  const palmLength = dist(hand[0], hand[9]);
  if (!Number.isFinite(palmLength) || palmLength < 0.025) return null;
  const palmWidth = dist(hand[5], hand[17]);
  const palmRatio = palmWidth / palmLength;

  const fingers = FINGER_CHAINS.map(chain => {
    const pts = chain.joints.map(j => hand[j]);
    const boneLengths = pts.slice(1).map((p, i) => dist(pts[i], p) / palmLength);
    const jointAngles = pts.slice(1, -1).map((p, i) => angleAt(pts[i], p, pts[i + 2]));
    // Curl from mean flexion: straight joints read ~180, folded ~40-80.
    const meanAngle = jointAngles.reduce((s, a) => s + a, 0) / jointAngles.length;
    const curl = Math.max(0, Math.min(1, (175 - meanAngle) / 115));
    return { name: chain.name, curl, jointAngles, boneLengths };
  });

  // Anatomical validity: palm proportions, no collapsed/overlong bones,
  // fingertips reachable from their knuckles.
  let validity = 1;
  if (palmRatio < 0.55 || palmRatio > 1.35) validity -= 0.35;
  for (const finger of fingers) {
    for (const len of finger.boneLengths) {
      if (len < 0.04 || len > 0.85) validity -= 0.08;
    }
  }
  validity = Math.max(0, Math.min(1, validity));

  const extendedCount = fingers.slice(1).filter(f => f.curl < 0.35).length;
  return { fingers, palmRatio, validity, extendedCount };
}
