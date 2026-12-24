/**
 * Small, local-only gesture matching engine.
 * A calibration captures a normalized pairwise landmark-distance template.
 * Pairwise distances ignore image translation, scale, and in-plane rotation,
 * making the learned pose less dependent on camera framing and hand size.
 */
export type HandLandmark = { x: number; y: number; z?: number };

export type ShortcutName =
  | 'alt_tab' | 'copy' | 'paste' | 'select_all' | 'task_view' | 'show_desktop'
  | 'maximize_window' | 'minimize_window' | 'escape' | 'enter' | 'tab'
  | 'space' | 'backspace' | 'volume_up' | 'volume_down' | 'mute'
  | 'play_pause' | 'next_track' | 'previous_track'
  | 'home_page' | 'browser_back' | 'browser_forward' | 'browser_refresh' | 'home_key';

export type GestureAction =
  | { type: 'click'; button: 'left' | 'right' | 'middle'; double?: boolean }
  | { type: 'scroll'; steps: number }
  | { type: 'shortcut'; action: ShortcutName }
  | { type: 'type'; text: string };

export type GestureDefinition = {
  id: string;
  name: string;
  template: number[];
  // Independent bone/joint combination assigned to this calibration.
  // Absent = full 21-joint structure (legacy calibrations).
  joints?: number[];
  // Total samples folded into the template; grows with progressive training.
  sampleCount?: number;
  actions: GestureAction[];
  holdMs: number;
  cooldownMs: number;
  enabled: boolean;
  createdAt: number;
};

const LANDMARK_COUNT = 21;
const NORMALIZATION_PAIR: [number, number] = [0, 9];
export const TEMPLATE_TOLERANCE = 0.24;

export const JOINT_GROUPS: { name: string; joints: number[] }[] = [
  { name: 'Wrist', joints: [0] },
  { name: 'Thumb', joints: [1, 2, 3, 4] },
  { name: 'Index', joints: [5, 6, 7, 8] },
  { name: 'Middle', joints: [9, 10, 11, 12] },
  { name: 'Ring', joints: [13, 14, 15, 16] },
  { name: 'Pinky', joints: [17, 18, 19, 20] },
];

export function describeHand(landmarks: readonly HandLandmark[], joints?: readonly number[]): number[] | null {
  if (landmarks.length < LANDMARK_COUNT) return null;
  const anchorA = landmarks[NORMALIZATION_PAIR[0]];
  const anchorB = landmarks[NORMALIZATION_PAIR[1]];
  const scale = distance3(anchorA, anchorB);
  if (!Number.isFinite(scale) || scale < 0.025) return null;

  const selected = joints && joints.length >= 2
    ? [...new Set(joints)].filter(j => j >= 0 && j < LANDMARK_COUNT).sort((a, b) => a - b)
    : Array.from({ length: LANDMARK_COUNT }, (_, i) => i);
  if (selected.length < 2) return null;
  const descriptor: number[] = [];
  for (let i = 0; i < selected.length; i += 1) {
    for (let j = i + 1; j < selected.length; j += 1) {
      descriptor.push(distance3(landmarks[selected[i]], landmarks[selected[j]]) / scale);
    }
  }
  return descriptor;
}

function distance3(a: HandLandmark, b: HandLandmark): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z ?? 0) - (b.z ?? 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function averageDescriptors(samples: readonly number[][]): number[] | null {
  if (samples.length === 0) return null;
  const length = samples[0].length;
  if (length === 0 || samples.some(sample => sample.length !== length)) return null;
  const average = new Array<number>(length).fill(0);
  for (const sample of samples) {
    for (let i = 0; i < length; i += 1) average[i] += sample[i];
  }
  return average.map(value => value / samples.length);
}

/** Returns a 0..1 pose similarity score; this is a matching score, not biometric confidence. */
export function scoreTemplate(template: readonly number[], current: readonly number[]): number {
  if (template.length === 0 || template.length !== current.length) return 0;
  let squaredError = 0;
  for (let i = 0; i < template.length; i += 1) {
    const delta = template[i] - current[i];
    squaredError += delta * delta;
  }
  const rmsError = Math.sqrt(squaredError / template.length);
  return Math.max(0, Math.min(1, 1 - rmsError / TEMPLATE_TOLERANCE));
}

export function isGestureDefinition(value: unknown): value is GestureDefinition {
  if (!value || typeof value !== 'object') return false;
  const item = value as Partial<GestureDefinition>;
  return typeof item.id === 'string'
    && typeof item.name === 'string'
    && Array.isArray(item.template) && item.template.length >= 1
    && (item.joints === undefined || (Array.isArray(item.joints) && item.joints.length >= 2
      && item.joints.every(j => Number.isInteger(j) && j >= 0 && j < LANDMARK_COUNT)
      && item.template.length === (item.joints.length * (item.joints.length - 1)) / 2))
    && item.template.every(n => typeof n === 'number' && Number.isFinite(n))
    && Array.isArray(item.actions) && item.actions.length >= 1 && item.actions.length <= 5
    && typeof item.holdMs === 'number' && item.holdMs >= 300 && item.holdMs <= 3000
    && typeof item.cooldownMs === 'number' && item.cooldownMs >= 500 && item.cooldownMs <= 10000
    && typeof item.enabled === 'boolean'
    && typeof item.createdAt === 'number';
}

export function describeAction(action: GestureAction): string {
  switch (action.type) {
    case 'click': return `${action.double ? 'Double ' : ''}${action.button} click`;
    case 'scroll': return action.steps < 0 ? 'Scroll up' : 'Scroll down';
    case 'shortcut': return action.action.replaceAll('_', ' ');
    case 'type': return `Type “${action.text.slice(0, 24)}${action.text.length > 24 ? '…' : ''}”`;
  }
}
