import { Component, useEffect, useRef, useState, type ReactNode } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { emit, listen } from '@tauri-apps/api/event';
import { Camera, CameraOff, Hand, ShieldCheck, Activity, Settings, CircleStop, MousePointer2, Mouse, Keyboard, Volume2, Power, ShieldAlert } from 'lucide-react';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { averageDescriptors, describeAction, describeHand, isGestureDefinition, JOINT_GROUPS, scoreTemplate, type GestureAction, type GestureDefinition, type HandLandmark } from './gestureEngine';
import { BONES, recognizeHandStructure } from './handStructure';

type AppInfo = { name: string; version: string; platform_target: string; desktop_control_available: boolean; status: string };
type MouseOverrideStatus = { enabled: boolean; active: boolean; supported: boolean };

// Build 27: model + WASM bundled locally under public/mediapipe/ — no CDN
// fetch at runtime. (Prior WASM_URL pinned @mediapipe/tasks-vision@0.10.22,
// a version that does not exist; the CDN 404 surfaced as "[object Event]"
// and hand tracking never loaded.)
const MODEL_URL = '/mediapipe/hand_landmarker.task';
const WASM_URL = '/mediapipe/wasm';

function describeError(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof Event !== 'undefined' && error instanceof Event) {
    const target = error.target as { src?: string; href?: string } | null;
    const src = target?.src ?? target?.href ?? '';
    return `${error.type} event${src ? ` loading ${src}` : ''}`;
  }
  try { return JSON.stringify(error) ?? String(error); } catch { return String(error); }
}


// Section isolation: a fault in any one section must not take down the
// integrated accessibility modules (slider, keyboard overlay, guards,
// drag, resting) or the camera overlay with it. Each section renders
// inside its own boundary and reports its own failure in place.
class SectionBoundary extends Component<{ name: string; children: ReactNode }, { error: string | null }> {
  state = { error: null as string | null };
  static getDerivedStateFromError(error: unknown) { return { error: String(error) }; }
  render() {
    if (this.state.error) {
      return <section className="panel"><div className="mini-status">Section "{this.props.name}" failed to load: {this.state.error}. Other sections and accessibility modules remain available.</div>
      <button className="secondary-button" onClick={() => this.setState({ error: null })}>Retry section</button></section>;
    }
    return this.props.children;
  }
}

// Build 28: full-screen area-of-engagement. Hand positions are handled in
// mirrored display coordinates (x = 1 - palm.x, matching the preview), so
// calibration corners read as the user sees them. Default gain maps the
// central ~56% of the camera frame onto the entire display; pushing past
// the boundary clamps (pins) at the screen edge instead of losing the
// pointer. A calibrated quad (palm positions captured at the 4 screen
// corners) replaces the default with a bilinear quad -> full-screen map.
type EngagementPoint = { x: number; y: number };
type EngagementQuad = { tl: EngagementPoint; tr: EngagementPoint; br: EngagementPoint; bl: EngagementPoint };
const ENGAGEMENT_INSET = 0.22; // (1 - 2*0.22) = 0.56 of frame -> full display
// Hovering-keyboard panel rect in full-display 0-1 coords. MUST match
// KEYBOARD_PANEL in overlay.tsx: main uses it to suppress pointer/touch
// clicks while a hand is over the keyboard (pinch there selects a key).
const KEYBOARD_PANEL = { left: 0.14, top: 0.60, right: 0.86, bottom: 0.97 };
const overKeyboardPanel = (p: EngagementPoint) =>
  p.x >= KEYBOARD_PANEL.left && p.x <= KEYBOARD_PANEL.right &&
  p.y >= KEYBOARD_PANEL.top && p.y <= KEYBOARD_PANEL.bottom;
function clamp01(v: number) { return Math.max(0, Math.min(1, v)); }
function mapEngagement(px: number, py: number, quad: EngagementQuad | null): EngagementPoint {
  if (!quad) {
    return { x: clamp01((px - ENGAGEMENT_INSET) / (1 - 2 * ENGAGEMENT_INSET)),
             y: clamp01((py - ENGAGEMENT_INSET) / (1 - 2 * ENGAGEMENT_INSET)) };
  }
  // Inverse bilinear: solve quad(u,v) = (px,py) by Newton iteration from
  // the default-gain estimate, then clamp so out-of-quad hands pin to edges.
  let u = clamp01((px - ENGAGEMENT_INSET) / (1 - 2 * ENGAGEMENT_INSET));
  let v = clamp01((py - ENGAGEMENT_INSET) / (1 - 2 * ENGAGEMENT_INSET));
  for (let i = 0; i < 8; i += 1) {
    const topX = quad.tl.x + (quad.tr.x - quad.tl.x) * u;
    const botX = quad.bl.x + (quad.br.x - quad.bl.x) * u;
    const topY = quad.tl.y + (quad.tr.y - quad.tl.y) * u;
    const botY = quad.bl.y + (quad.br.y - quad.bl.y) * u;
    const fx = topX + (botX - topX) * v - px;
    const fy = topY + (botY - topY) * v - py;
    const dxdu = (quad.tr.x - quad.tl.x) * (1 - v) + (quad.br.x - quad.bl.x) * v;
    const dxdv = botX - topX;
    const dydu = (quad.tr.y - quad.tl.y) * (1 - v) + (quad.br.y - quad.bl.y) * v;
    const dydv = botY - topY;
    const det = dxdu * dydv - dxdv * dydu;
    if (Math.abs(det) < 1e-9) break;
    u -= (fx * dydv - fy * dxdv) / det;
    v -= (fy * dxdu - fx * dydu) / det;
  }
  return { x: clamp01(u), y: clamp01(v) };
}
function loadEngagementQuad(): EngagementQuad | null {
  try {
    const raw = JSON.parse(localStorage.getItem('mediagesturemate.engagementQuad.v1') ?? 'null') as EngagementQuad | null;
    if (raw && ['tl','tr','br','bl'].every(k => Number.isFinite((raw as never)[k]?.x) && Number.isFinite((raw as never)[k]?.y))) return raw;
  } catch { /* fall through to default gain */ }
  return null;
}
// Guided tour: plain-language steps, each spotlighting a real UI region.
// Done-states come from live app state only (no simulation); Next is
// always available so the tour never traps the user.
const TOUR_STEPS: { anchor: string; title: string; body: string; check?: string }[] = [
  { anchor: 'welcome', title: 'Welcome to MediaGestureMate', body: 'This app turns your hand movements, seen by your camera, into pointer and keyboard control of Windows. This tour walks through each part in order. You can skip or leave at any time and restart the tour later.' },
  { anchor: 'camera', title: 'Start the camera', body: 'Nothing tracks until you allow the camera and press Start camera. Processing is local on this PC. Try it now if you like — the tour waits, and Next works either way.', check: 'Camera is on' },
  { anchor: 'skeleton', title: 'Hand detection and the skeleton', body: 'Hold a hand up to the camera. Green dots are your finger joints (nodes), yellow lines are the bones between them, drawn over your hand. When the tag says HANDS CONFIRMED, the app is confident enough to use that hand.', check: 'Hand detected' },
  { anchor: 'arm', title: 'Arm desktop control (safety)', body: 'Recognizing gestures and controlling Windows are separate. Nothing is sent to other apps until you press Arm desktop control. Disarm or Emergency Stop ends control instantly.', check: 'Desktop control armed' },
  { anchor: 'cursor', title: 'Hand cursor and engagement area', body: 'Enable hand cursor and move your palm: the middle of the camera view maps to your whole screen. If corners feel hard to reach, Calibrate engagement area records your own reachable corners and maps those to the full display.', check: 'Hand cursor enabled' },
  { anchor: 'pinch', title: 'Pinch to click and drag', body: 'Touch thumb tip to index fingertip: a short pinch is a left click, holding the pinch grabs for drag, releasing drops. Enable pinch-click here first (needs camera on and desktop armed).', check: 'Pinch registered' },
  { anchor: 'dual', title: 'Two hands, two pointers', body: 'Enable dual pointers to see a labeled ring for each hand on a see-through overlay: teal for left, yellow for right. Your first hand drives the real pointer; the second hand interacts on its own (touch where available, otherwise an announced click fallback).', check: 'Dual pointers enabled' },
  { anchor: 'bindings', title: 'Define gestures, bind shortcuts', body: 'Pick a pose form, capture it with the 15-sample calibration or a still photo, then bind that gesture to an action — a shortcut, click, scroll, or media key. Bindings ship empty; you decide what each gesture does.', check: 'At least one binding saved' },
  { anchor: 'sensitivity', title: 'Sensitivity and hold duration', body: 'Each gesture has a match threshold that adapts as you use it: confirmed firings make it a little more sensitive, corrections make it stricter. The hold slider sets how long you must hold the pose before it triggers — 0 ms is immediate, longer is deliberate.' },
  { anchor: 'keyboard', title: 'Hovering keyboard', body: 'Show hovering keyboard puts a translucent keyboard at the bottom of your screen — you can see through it while typing. Hover a key with either hand ring and pinch to type into whichever text field is selected. Glide-typing (optional) lets you pinch-drag across letters and release to type the word.', check: 'Keyboard shown' },
  { anchor: 'guards', title: 'Guards and taking back control', body: 'Moving your real mouse pauses hand control immediately. The ASL/video guard pauses gestures so signing or video hands are never treated as input. Emergency Stop (in the arm toolbar) disarms everything at once.' },
  { anchor: 'start-tour', title: 'You are set — finding this tutorial again', body: 'Status lines throughout the app say what is happening: loop/model diagnostics by the camera, pointer and second-hand mode in the hand cursor card, last fired binding and last typed key in their cards. To replay this tutorial anytime, press the Start tour button highlighted here, in the intro at the top of the app under "Your hands are the controller." There is also a Start tour button in the Live diagnostics panel by the camera. The caption beside the button reads: Tutorial: Start tour — replay anytime.' },
];

const ENGAGEMENT_CORNERS = ['top-left', 'top-right', 'bottom-right', 'bottom-left'] as const;

// Build 28 feature 5: gesture-shortcut bindings. A binding links a defined
// gesture (recognition form / calibrated pose / still-photo template) to
// one desktop action. Ships EMPTY — no built-in bindings; Christian defines
// his own (e.g. a flat palm bound to Home Page is his to create, not ours).
type ShortcutBinding = { id: string; gestureId: string; actionId: string; enabled: boolean; createdAt: number };
const BINDING_ACTIONS: { id: string; label: string; action: GestureAction }[] = [
  { id: 'home_page', label: 'Home Page (browser home)', action: { type: 'shortcut', action: 'home_page' } },
  { id: 'browser_back', label: 'Browser back', action: { type: 'shortcut', action: 'browser_back' } },
  { id: 'browser_forward', label: 'Browser forward', action: { type: 'shortcut', action: 'browser_forward' } },
  { id: 'browser_refresh', label: 'Browser refresh', action: { type: 'shortcut', action: 'browser_refresh' } },
  { id: 'home_key', label: 'Home key', action: { type: 'shortcut', action: 'home_key' } },
  { id: 'alt_tab', label: 'Window switching (Alt+Tab)', action: { type: 'shortcut', action: 'alt_tab' } },
  { id: 'task_view', label: 'Task View', action: { type: 'shortcut', action: 'task_view' } },
  { id: 'show_desktop', label: 'Show desktop', action: { type: 'shortcut', action: 'show_desktop' } },
  { id: 'maximize_window', label: 'Maximize window', action: { type: 'shortcut', action: 'maximize_window' } },
  { id: 'minimize_window', label: 'Minimize window', action: { type: 'shortcut', action: 'minimize_window' } },
  { id: 'volume_up', label: 'Volume up', action: { type: 'shortcut', action: 'volume_up' } },
  { id: 'volume_down', label: 'Volume down', action: { type: 'shortcut', action: 'volume_down' } },
  { id: 'mute', label: 'Mute', action: { type: 'shortcut', action: 'mute' } },
  { id: 'play_pause', label: 'Play / pause', action: { type: 'shortcut', action: 'play_pause' } },
  { id: 'next_track', label: 'Next track', action: { type: 'shortcut', action: 'next_track' } },
  { id: 'previous_track', label: 'Previous track', action: { type: 'shortcut', action: 'previous_track' } },
  { id: 'copy', label: 'Copy (Ctrl+C)', action: { type: 'shortcut', action: 'copy' } },
  { id: 'paste', label: 'Paste (Ctrl+V)', action: { type: 'shortcut', action: 'paste' } },
  { id: 'select_all', label: 'Select all (Ctrl+A)', action: { type: 'shortcut', action: 'select_all' } },
  { id: 'escape', label: 'Escape', action: { type: 'shortcut', action: 'escape' } },
  { id: 'enter', label: 'Enter', action: { type: 'shortcut', action: 'enter' } },
  { id: 'tab', label: 'Tab', action: { type: 'shortcut', action: 'tab' } },
  { id: 'space', label: 'Space', action: { type: 'shortcut', action: 'space' } },
  { id: 'backspace', label: 'Backspace', action: { type: 'shortcut', action: 'backspace' } },
  { id: 'left_click', label: 'Left click', action: { type: 'click', button: 'left' } },
  { id: 'right_click', label: 'Right click', action: { type: 'click', button: 'right' } },
  { id: 'middle_click', label: 'Middle click', action: { type: 'click', button: 'middle' } },
  { id: 'double_click', label: 'Double click', action: { type: 'click', button: 'left', double: true } },
  { id: 'scroll_up', label: 'Scroll up', action: { type: 'scroll', steps: -2 } },
  { id: 'scroll_down', label: 'Scroll down', action: { type: 'scroll', steps: 2 } },
];
// Build 28 feature 6: adaptive sensitivity. Per-gesture match threshold,
// bounded 0.65-0.95, default 0.82. Confirmed firing lowers it 0.005 (more
// sensitive); a user correction raises it 0.02 (less sensitive). Extra
// training samples lower the EFFECTIVE threshold 0.01 per extra 15 samples,
// capped at -0.05. Manual slider sets the stored threshold; reset restores
// 0.82 and clears counts. All persisted per gesture; no unbounded drift.
type Sensitivity = { threshold: number; successes: number; corrections: number; holdMs?: number };
const SENSITIVITY_MIN = 0.65;
const SENSITIVITY_MAX = 0.95;
const SENSITIVITY_DEFAULT = 0.82;
// Build 28 amendment (Dec 23, 2026): gesture-hold duration sensitivity.
// Per-gesture hold override (ms) stored in the sensitivity record; absent =
// the definition's own holdMs (850 ms calibrated / 300 ms still-photo), so
// current behavior is the default. 0 = trigger immediately on first match
// frame; up to 2000 = pose must match continuously that long before firing.
const HOLD_MIN_MS = 0;
const HOLD_MAX_MS = 2000;
function effectiveHoldMs(definition: GestureDefinition, sensitivity: Record<string, Sensitivity>): number {
  const stored = sensitivity[definition.id]?.holdMs;
  const hold = typeof stored === 'number' && Number.isFinite(stored) ? stored : definition.holdMs;
  return Math.max(HOLD_MIN_MS, Math.min(HOLD_MAX_MS, hold));
}
function effectiveThreshold(definition: GestureDefinition, sensitivity: Record<string, Sensitivity>): number {
  const stored = sensitivity[definition.id]?.threshold ?? SENSITIVITY_DEFAULT;
  const extraBlocks = Math.max(0, Math.floor(((definition.sampleCount ?? 15) - 15) / 15));
  const sampleBonus = Math.min(0.05, extraBlocks * 0.01);
  return Math.max(SENSITIVITY_MIN, Math.min(SENSITIVITY_MAX, stored - sampleBonus));
}

const NODE_NAMES = ["Wrist", "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb tip", "Index MCP", "Index PIP", "Index DIP", "Index tip", "Middle MCP", "Middle PIP", "Middle DIP", "Middle tip", "Ring MCP", "Ring PIP", "Ring DIP", "Ring tip", "Pinky MCP", "Pinky PIP", "Pinky DIP", "Pinky tip"];

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const lastVideoTime = useRef(-1);
  const lastMetricsUpdate = useRef(0);
  const lastPointerUpdate = useRef(0);
  const lastPointerError = useRef(0);
  const pointerVelocityRef = useRef<{ vx: number; vy: number; t: number } | null>(null);
  // Build 28 dual pointers: second hand, overlay markers, engagement quad.
  const dualPointersRef = useRef(false);
  const secondSmoothRef = useRef<{ x: number; y: number } | null>(null);
  const secondPinchRef = useRef<{ downAt: number; x: number; y: number } | null>(null);
  const secondModeRef = useRef<'unknown' | 'touch' | 'fallback'>('unknown');
  const lastSecondUpdate = useRef(0);
  const lastOverlayEmit = useRef(0);
  const engagementQuadRef = useRef<EngagementQuad | null>(null);
  const latestPalmRef = useRef<EngagementPoint | null>(null);
  const calibCornerRef = useRef<number | null>(null);
  const calibPartialRef = useRef<Partial<EngagementQuad>>({});
  const pinchStartedAt = useRef<number | null>(null);
  const pinchFired = useRef(false);
  const lastPinchClick = useRef(0);
  const gestureDefinitionsRef = useRef<GestureDefinition[]>([]);
  const gestureActionsRef = useRef<GestureAction[]>([{ type: 'click', button: 'left' }]);
  const calibrationSamplesRef = useRef<number[][]>([]);
  const calibrationLastCapture = useRef(0);
  const calibrationActiveRef = useRef(false);
  const calibrationNameRef = useRef('My gesture');
  const calibrationJointsRef = useRef<number[]>(Array.from({ length: 21 }, (_, i) => i));
  // Progressive training target: when set, new samples fold into that
  // gesture's existing template instead of creating a new gesture.
  const trainingTargetRef = useRef<string | null>(null);
  const calibrationActionsRef = useRef<GestureAction[]>([{ type: 'click', button: 'left' }]);
  const activeGestureRef = useRef<{ id: string; startedAt: number } | null>(null);
  const firedGestureRef = useRef<string | null>(null);
  const lastGestureExecution = useRef<Record<string, number>>({});
  const gestureExecutionBusyRef = useRef(false);
  const executingGestureIdRef = useRef<string | null>(null);
  const mouseOverrideActiveRef = useRef(false);
  const trackingLostRef = useRef(true);
  const [cameraOn, setCameraOn] = useState(false);
  // Camera consent gate: 'consent' -> (accept) probe -> 'ready' | 'failed';
  // decline -> 'exit' confirmation. Nothing camera-related runs before consent.
  const [consentStage, setConsentStage] = useState<'consent' | 'probing' | 'ready' | 'failed' | 'exit' | 'done'>(() =>
    localStorage.getItem('mediagesturemate.cameraConsent.v1') === 'accepted' ? 'done' : 'consent');
  const cameraProbeRef = useRef<Promise<boolean> | null>(null);
  const [cameraError, setCameraError] = useState('');
  const [tracking, setTracking] = useState(false);
  // Hands' confirmed utilization inside the operating window: each hand is
  // confirmed only after sustained detection at/above the confidence gate.
  const [confirmedHands, setConfirmedHands] = useState<{ side: string; score: number }[]>([]);
  // Projected interface: hand position inside the operable gesture range
  // (inset 10% each side), as 0-1 coordinates for cursor/text placement.
  const [projectedCursor, setProjectedCursor] = useState<{ x: number; y: number } | null>(null);
  const lastCursorUpdate = useRef(0);
  const handConfirmRef = useRef<Record<string, number>>({});
  const [confidence, setConfidence] = useState(0);
  const [landmarkCount, setLandmarkCount] = useState(0);
  const [structureReadout, setStructureReadout] = useState('—');
  const [proportionReadout, setProportionReadout] = useState(() => localStorage.getItem('mediagesturemate.proportionProfile.v1') ? 'Proportion correction: profile saved' : 'Proportion correction: no profile — open palm to camera, then save');
  const latestStructureRef = useRef<ReturnType<typeof recognizeHandStructure>>(null);
  const [modelReady, setModelReady] = useState(false);
  const [modelLoading, setModelLoading] = useState(false);
  const [appInfo, setAppInfo] = useState<AppInfo | null>(null);
  const [desktopArmed, setDesktopArmed] = useState(false);
  const [pointerFollow, setPointerFollow] = useState(false);
  const [pointerStatus, setPointerStatus] = useState('Hand cursor off.');
  const [delegateUsed, setDelegateUsed] = useState('—');
  const [perfReadout, setPerfReadout] = useState('');
  const frameTimesRef = useRef<number[]>([]);
  const delegateUsedRef = useRef('—');
  const [pinchClickEnabled, setPinchClickEnabled] = useState(false);
  const [dualPointers, setDualPointers] = useState(false);
  const [secondMode, setSecondMode] = useState<'unknown' | 'touch' | 'fallback'>('unknown');
  const [engagementQuad, setEngagementQuad] = useState<EngagementQuad | null>(() => loadEngagementQuad());
  engagementQuadRef.current = engagementQuad;
  const [calibCorner, setCalibCorner] = useState<number | null>(null);
  const [calibStatus, setCalibStatus] = useState('Engagement area: default gain (central 56% of frame = full display).');
  const [aslGuard, setAslGuard] = useState(false);
  const [keyboardOverlay, setKeyboardOverlay] = useState(false);
  const keyboardOverlayRef = useRef(false);
  const [keyboardDwell, setKeyboardDwell] = useState(false);
  const keyboardDwellRef = useRef(false);
  // Glide-typing option (Christian, Dec 23): default OFF, persisted.
  // Pinch-drag across letter keys, release types the traced letters
  // literally — no dictionary/autocorrect.
  const [keyboardGlide, setKeyboardGlide] = useState<boolean>(() => {
    try { return localStorage.getItem('mediagesturemate.keyboardGlide.v1') === '1'; } catch { return false; }
  });
  const keyboardGlideRef = useRef(keyboardGlide);
  // Keyboard-only translucency (Christian, Dec 23): slider 20-90%,
  // default 50%, persisted; sent to overlay in keyboard payload.
  const [keyboardOpacity, setKeyboardOpacity] = useState<number>(() => {
    try { const v = Number(localStorage.getItem('mediagesturemate.keyboardOpacity.v1')); return v >= 20 && v <= 90 ? v : 50; } catch { return 50; }
  });
  const keyboardOpacityRef = useRef(keyboardOpacity);
  const [lastKeyboardKey, setLastKeyboardKey] = useState('—');
  const [tourPaused, setTourPaused] = useState<boolean>(() => {
    try { const v = JSON.parse(localStorage.getItem('mediagesturemate.tourDone.v1') ?? 'null') as { status?: string } | null; return v?.status === 'paused'; } catch { return false; }
  });
  const [tourOpen, setTourOpen] = useState<boolean>(() => {
    try { const v = JSON.parse(localStorage.getItem('mediagesturemate.tourDone.v1') ?? 'null') as { status?: string } | null; return v?.status === 'paused'; } catch { return false; }
  });
  const [tourStep, setTourStep] = useState<number>(() => {
    try { const v = JSON.parse(localStorage.getItem('mediagesturemate.tourDone.v1') ?? 'null') as { step?: number } | null;
      return v && typeof v.step === 'number' ? Math.min(TOUR_STEPS.length - 1, Math.max(0, v.step)) : 0; } catch { return 0; }
  });
  const [tourOffer, setTourOffer] = useState<boolean>(() => {
    try { return !localStorage.getItem('mediagesturemate.tourDone.v1'); } catch { return false; }
  });
  const [tourPinchSeen, setTourPinchSeen] = useState(false);
  const [tourPulse, setTourPulse] = useState(false);
  const [displayHeight, setDisplayHeight] = useState(400);
  const [loopDiagnostics, setLoopDiagnostics] = useState('Loop: not started · frames 0 · last detect: —');
  const frameCountRef = useRef(0);
  const lastTimestampRef = useRef(0);
  const detectErrorCountRef = useRef(0);
  const lastPingRef = useRef(0);
  // Audible ping paired with failure text (Christian, Dec 21): throttled
  // to once per 10s so per-frame errors never spam sound.
  function failurePing() {
    const now = performance.now();
    if (now - lastPingRef.current < 10000) return;
    lastPingRef.current = now;
    try {
      const ctx = new AudioContext();
      const osc = ctx.createOscillator(); const gain = ctx.createGain();
      osc.frequency.value = 880; gain.gain.value = 0.08;
      osc.connect(gain); gain.connect(ctx.destination);
      osc.start(); osc.stop(ctx.currentTime + 0.18);
    } catch { /* audio unavailable; text alert still shows */ }
  }
  const [stillPhoto, setStillPhoto] = useState<string|null>(null);
  const lastHandRef = useRef<HandLandmark[]|null>(null);
  const [boneFrom, setBoneFrom] = useState(0);
  const [boneTo, setBoneTo] = useState(8);
  const [customBones, setCustomBones] = useState<[number,number][]>(() => { try { return JSON.parse(localStorage.getItem('mediagesturemate.bones.v1') ?? 'null') ?? BONES; } catch { return BONES; } });
  const customBonesRef = useRef<[number,number][]>(BONES); customBonesRef.current = customBones;
  const [removedJoints, setRemovedJoints] = useState<number[]>(() => { try { return JSON.parse(localStorage.getItem('mediagesturemate.removedJoints.v1') ?? '[]'); } catch { return []; } });
  const removedJointsRef = useRef<number[]>([]); removedJointsRef.current = removedJoints;
  const [insertedJoints, setInsertedJoints] = useState<{id:number;parent:number;name:string}[]>(() => { try { return JSON.parse(localStorage.getItem('mediagesturemate.insertedJoints.v1') ?? '[]'); } catch { return []; } });
  const [selectedNode, setSelectedNode] = useState(8);
  const [nodeDefinitions, setNodeDefinitions] = useState<Record<number,string>>(() => { try { return JSON.parse(localStorage.getItem('mediagesturemate.nodes.v1') ?? '{}'); } catch { return {}; } });
  const [sliderReadout, setSliderReadout] = useState('Slider gesture idle: index+middle extended, move vertically.');
  const aslGuardRef = useRef(false); aslGuardRef.current = aslGuard;
  const smoothPointerRef = useRef<{x:number;y:number}|null>(null);
  const dragActiveRef = useRef(false);
  const sliderAnchorRef = useRef<number|null>(null);
  const handRestRef = useRef<Record<string,{x:number;y:number;stillSince:number;resting:boolean}>>({});
  const lastSliderStepRef = useRef(0);
  const [desktopMessage, setDesktopMessage] = useState('Desktop control is disarmed.');
  const [textToType, setTextToType] = useState('MediaGestureMate test');
  const [physicalMouseBreakEnabled, setPhysicalMouseBreakEnabled] = useState(true);
  const [physicalMouseBreakActive, setPhysicalMouseBreakActive] = useState(false);
  const [gestureDefinitions, setGestureDefinitions] = useState<GestureDefinition[]>(() => {
    try {
      const stored = JSON.parse(localStorage.getItem('mediagesturemate.gestures.v1') ?? '[]') as unknown[];
      return stored.filter(isGestureDefinition);
    } catch { return []; }
  });
  const [gestureName, setGestureName] = useState('My gesture');
  const [selectedJoints, setSelectedJoints] = useState<number[]>(Array.from({ length: 21 }, (_, i) => i));
  const [gestureActions, setGestureActions] = useState<GestureAction[]>([{ type: 'click', button: 'left' }]);
  const [actionPreset, setActionPreset] = useState('left_click');
  const [calibrationActive, setCalibrationActive] = useState(false);
  const [calibrationCount, setCalibrationCount] = useState(0);
  const [gestureMatchName, setGestureMatchName] = useState('No calibrated gesture matched');
  const [gestureMatchScore, setGestureMatchScore] = useState(0);
  const [shortcutBindings, setShortcutBindings] = useState<ShortcutBinding[]>(() => {
    try {
      const stored = JSON.parse(localStorage.getItem('mediagesturemate.shortcutBindings.v1') ?? '[]') as ShortcutBinding[];
      return Array.isArray(stored) ? stored.filter(b => b && typeof b.gestureId === 'string' && BINDING_ACTIONS.some(a => a.id === b.actionId)) : [];
    } catch { return []; }
  });
  const shortcutBindingsRef = useRef<ShortcutBinding[]>([]);
  shortcutBindingsRef.current = shortcutBindings;
  const [bindingGestureId, setBindingGestureId] = useState('');
  const [bindingActionId, setBindingActionId] = useState('alt_tab');
  const [lastFiredBinding, setLastFiredBinding] = useState<{ gestureId: string; text: string } | null>(null);
  const [sensitivity, setSensitivity] = useState<Record<string, Sensitivity>>(() => {
    try { return JSON.parse(localStorage.getItem('mediagesturemate.sensitivity.v1') ?? '{}') as Record<string, Sensitivity>; }
    catch { return {}; }
  });
  const sensitivityRef = useRef<Record<string, Sensitivity>>({});
  sensitivityRef.current = sensitivity;
  const [globalHoldMs, setGlobalHoldMs] = useState(850);
  const desktopArmedRef = useRef(false);
  const pointerFollowRef = useRef(false);
  const pinchClickEnabledRef = useRef(false);
  desktopArmedRef.current = desktopArmed;
  pointerFollowRef.current = pointerFollow;
  pinchClickEnabledRef.current = pinchClickEnabled;
  dualPointersRef.current = dualPointers;
  gestureDefinitionsRef.current = gestureDefinitions;
  gestureActionsRef.current = gestureActions;
  mouseOverrideActiveRef.current = physicalMouseBreakActive;

  useEffect(() => {
    invoke<AppInfo>('app_info').then(setAppInfo).catch(() => undefined);
    let alive = true;
    invoke<MouseOverrideStatus>('set_physical_mouse_override', { enabled: true })
      .then(status => { if (alive) applyMouseOverrideStatus(status); })
      .catch(error => { if (alive) setDesktopMessage(`Physical mouse override unavailable: ${String(error)}`); });
    const poll = window.setInterval(() => {
      invoke<MouseOverrideStatus>('physical_mouse_override_status')
        .then(status => { if (alive) applyMouseOverrideStatus(status); })
        .catch(() => undefined);
    }, 180);
    return () => { alive = false; window.clearInterval(poll); };
  }, []);

  function applyMouseOverrideStatus(status: MouseOverrideStatus) {
    setPhysicalMouseBreakEnabled(status.enabled);
    setPhysicalMouseBreakActive(status.active);
    if (status.active) {
      setPointerFollow(false);
      setPinchClickEnabled(false);
      pinchStartedAt.current = null;
      pinchFired.current = false;
    }
  }

  async function togglePhysicalMouseBreak(enabled: boolean) {
    try {
      const status = await invoke<MouseOverrideStatus>('set_physical_mouse_override', { enabled });
      applyMouseOverrideStatus(status);
      setDesktopMessage(enabled
        ? 'Physical mouse override enabled. Moving or clicking the real mouse pauses gesture-generated actions.'
        : 'Physical mouse override disabled. Gesture control will not pause automatically for physical mouse activity.');
    } catch (error) {
      setDesktopMessage(`Could not change physical mouse override: ${String(error)}`);
    }
  }

  async function resumeGestureControl() {
    try {
      const status = await invoke<MouseOverrideStatus>('resume_gesture_control');
      applyMouseOverrideStatus(status);
      setDesktopMessage('Physical mouse override cleared. Hand-driven control can resume.');
    } catch (error) { setDesktopMessage(String(error)); }
  }

  async function runDesktopAction(command: string, args?: Record<string, unknown>) {
    try {
      const message = await invoke<string>(command, args);
      if (message) setDesktopMessage(message);
      return true;
    } catch (error) {
      setDesktopMessage(error instanceof Error ? error.message : String(error));
      return false;
    }
  }

  function setSecondModeBoth(mode: 'unknown' | 'touch' | 'fallback') {
    if (secondModeRef.current !== mode) { secondModeRef.current = mode; setSecondMode(mode); }
  }
  async function toggleDualPointers() {
    const next = !dualPointers;
    setDualPointers(next);
    dualPointersRef.current = next;
    if (!next) { secondPinchRef.current = null; secondSmoothRef.current = null; }
    try { await invoke('set_overlay_visible', { visible: next || keyboardOverlayRef.current }); }
    catch (error) { setDesktopMessage(`Overlay window unavailable: ${String(error)}`); }
    setDesktopMessage(next
      ? 'Dual pointers on: primary hand drives the Windows pointer; second hand gets its own point-of-interaction (touch injection, or overlay + click fallback).'
      : keyboardOverlayRef.current ? 'Dual pointers off. Overlay stays up for the hovering keyboard.' : 'Dual pointers off. Overlay hidden.');
  }
  // Hovering keyboard lives in the overlay window (non-activating, so the
  // target app keeps focus). Overlay hit-tests hand markers against keys
  // and emits 'overlay-key'; main types it here under armed + guards.
  async function syncOverlayWindow() {
    const visible = dualPointersRef.current || keyboardOverlayRef.current;
    try { await invoke('set_overlay_visible', { visible }); }
    catch (error) { setDesktopMessage(`Overlay window unavailable: ${String(error)}`); }
    void emit('overlay-keyboard', keyboardPayload()).catch(() => undefined);
  }
  function keyboardPayload() {
    return { visible: keyboardOverlayRef.current, dwell: keyboardDwellRef.current, opacity: keyboardOpacityRef.current / 100, glide: keyboardGlideRef.current };
  }
  function changeKeyboardOpacity(value: number) {
    const clamped = Math.max(20, Math.min(90, value));
    keyboardOpacityRef.current = clamped; setKeyboardOpacity(clamped);
    try { localStorage.setItem('mediagesturemate.keyboardOpacity.v1', String(clamped)); } catch { /* storage unavailable */ }
    void emit('overlay-keyboard', keyboardPayload()).catch(() => undefined);
  }
  async function toggleKeyboardOverlay() {
    const next = !keyboardOverlayRef.current;
    keyboardOverlayRef.current = next; setKeyboardOverlay(next);
    await syncOverlayWindow();
    setDesktopMessage(next
      ? 'Hovering keyboard shown on the overlay. Hover a key with either hand and pinch to type into the focused app; desktop control must be armed.'
      : 'Hovering keyboard hidden.');
  }
  async function toggleKeyboardGlide() {
    const next = !keyboardGlideRef.current;
    keyboardGlideRef.current = next; setKeyboardGlide(next);
    try { localStorage.setItem('mediagesturemate.keyboardGlide.v1', next ? '1' : '0'); } catch { /* storage unavailable */ }
    void emit('overlay-keyboard', keyboardPayload()).catch(() => undefined);
    setDesktopMessage(next
      ? 'Glide-typing on: pinch down on a letter, drag across the letters of the word, release to type it. Literal traced letters only — no dictionary or autocorrect. Single-key pinch and dwell are off while glide is on.'
      : 'Glide-typing off. Pinch (and dwell, if enabled) select single keys again.');
  }
  async function toggleKeyboardDwell() {
    const next = !keyboardDwellRef.current;
    keyboardDwellRef.current = next; setKeyboardDwell(next);
    void emit('overlay-keyboard', keyboardPayload()).catch(() => undefined);
  }
  function persistTour(status: string, step: number) {
    try { localStorage.setItem('mediagesturemate.tourDone.v1', JSON.stringify({ status, step, at: Date.now() })); } catch { /* session-only */ }
  }
  function startTour() {
    let step = tourStep;
    try { const v = JSON.parse(localStorage.getItem('mediagesturemate.tourDone.v1') ?? 'null') as { status?: string; step?: number } | null;
      step = v && (v.status === 'in-progress' || v.status === 'paused') && typeof v.step === 'number' ? Math.min(TOUR_STEPS.length - 1, Math.max(0, v.step)) : 0; } catch { step = 0; }
    setTourStep(step); setTourOffer(false); setTourPaused(false); setTourOpen(true); persistTour('in-progress', step);
  }
  function goTourStep(next: number) {
    const clamped = Math.min(TOUR_STEPS.length - 1, Math.max(0, next));
    setTourStep(clamped); persistTour('in-progress', clamped);
  }
  function pauseTour() { setTourPaused(true); persistTour('paused', tourStep); }
  function resumeTour() { setTourPaused(false); persistTour('in-progress', tourStep); }
  function endTour(status: 'completed' | 'skipped') {
    persistTour(status, status === 'completed' ? TOUR_STEPS.length - 1 : tourStep);
    setTourOpen(false); setTourPaused(false); setTourOffer(false);
    // Show where the tutorial lives: scroll to and pulse the Start tour
    // button once, so it can be found again later.
    setTourPulse(true);
    window.setTimeout(() => {
      document.querySelector('[data-tour="start-tour"]')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }, 60);
    window.setTimeout(() => setTourPulse(false), 4200);
  }
  useEffect(() => {
    document.querySelectorAll('.tour-spotlight').forEach(el => el.classList.remove('tour-spotlight'));
    if (!tourOpen || tourPaused) return;
    const el = document.querySelector(`[data-tour="${TOUR_STEPS[tourStep].anchor}"]`);
    if (el) { el.classList.add('tour-spotlight'); el.scrollIntoView({ behavior: 'smooth', block: 'center' }); }
    return () => { document.querySelectorAll('.tour-spotlight').forEach(node => node.classList.remove('tour-spotlight')); };
  }, [tourOpen, tourPaused, tourStep]);
  useEffect(() => {
    if (!tourOpen || tourPaused) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') endTour('skipped'); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [tourOpen, tourPaused, tourStep]);
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    listen<{ key: string; action?: string; via?: string }>('overlay-key', event => {
      const { key, action, via } = event.payload ?? { key: '' };
      if (!key || !keyboardOverlayRef.current) return;
      if (key === 'Shift') { setLastKeyboardKey('Shift (toggled in overlay)'); return; }
      if (!desktopArmedRef.current) {
        setLastKeyboardKey(`${key} (not typed — desktop control not armed)`);
        setDesktopMessage('Hovering keyboard: arm desktop control to type into the focused app.');
        return;
      }
      if (mouseOverrideActiveRef.current || aslGuardRef.current) {
        setLastKeyboardKey(`${key} (not typed — guard active)`);
        return;
      }
      // Synthetic keystrokes go to the foreground window's focused
      // text field (SendInput in Rust; overlay is WS_EX_NOACTIVATE).
      // Only claim "sent" after the invoke actually succeeds.
      void (async () => {
        const ok = action
          ? await runDesktopAction('desktop_shortcut', { action })
          : await runDesktopAction('desktop_type_text', { text: key });
        const shown = via === 'glide' ? `Glided "${key}"` : key;
        setLastKeyboardKey(ok ? `${shown} — sent to active text field` : `${shown} — send failed (see message above)`);
      })();
    }).then(fn => { unlisten = fn; }).catch(() => undefined);
    return () => { unlisten?.(); };
    // runDesktopAction/refs are stable enough for this listener's lifetime.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  function captureEngagementCorner() {
    const corner = calibCornerRef.current;
    const palm = latestPalmRef.current;
    if (corner === null) return;
    if (!palm) { setCalibStatus('No hand in frame — hold your palm toward the camera, then capture.'); return; }
    const keys = ['tl', 'tr', 'br', 'bl'] as const;
    calibPartialRef.current[keys[corner]] = { ...palm };
    if (corner < 3) {
      calibCornerRef.current = corner + 1; setCalibCorner(corner + 1);
      setCalibStatus(`Captured ${ENGAGEMENT_CORNERS[corner]}. Move your palm to the ${ENGAGEMENT_CORNERS[corner + 1]} corner of the screen and capture.`);
    } else {
      const quad = calibPartialRef.current as EngagementQuad;
      calibPartialRef.current = {}; calibCornerRef.current = null; setCalibCorner(null);
      setEngagementQuad(quad); engagementQuadRef.current = quad;
      try { localStorage.setItem('mediagesturemate.engagementQuad.v1', JSON.stringify(quad)); } catch { /* session-only */ }
      setCalibStatus('Engagement area calibrated: your four corner positions now map to the full display.');
    }
  }
  function resetEngagementArea() {
    calibPartialRef.current = {}; calibCornerRef.current = null; setCalibCorner(null);
    setEngagementQuad(null); engagementQuadRef.current = null;
    localStorage.removeItem('mediagesturemate.engagementQuad.v1');
    setCalibStatus('Engagement area reset to default gain (central 56% of frame = full display).');
  }

  function persistBindings(next: ShortcutBinding[]) {
    shortcutBindingsRef.current = next;
    setShortcutBindings(next);
    try { localStorage.setItem('mediagesturemate.shortcutBindings.v1', JSON.stringify(next)); }
    catch (error) { setDesktopMessage(`Could not save shortcut bindings: ${String(error)}`); }
  }
  function persistSensitivity(next: Record<string, Sensitivity>) {
    sensitivityRef.current = next;
    setSensitivity(next);
    try { localStorage.setItem('mediagesturemate.sensitivity.v1', JSON.stringify(next)); } catch { /* session-only */ }
  }
  function adaptSensitivity(gestureId: string, kind: 'success' | 'correction') {
    const current = sensitivityRef.current[gestureId]
      ?? { threshold: SENSITIVITY_DEFAULT, successes: 0, corrections: 0 };
    const next: Sensitivity = kind === 'success'
      ? { ...current, threshold: Math.max(SENSITIVITY_MIN, current.threshold - 0.005),
          successes: current.successes + 1 }
      : { ...current, threshold: Math.min(SENSITIVITY_MAX, current.threshold + 0.02),
          corrections: current.corrections + 1 };
    persistSensitivity({ ...sensitivityRef.current, [gestureId]: next });
  }
  async function executeBinding(binding: ShortcutBinding, gestureName: string) {
    const entry = BINDING_ACTIONS.find(a => a.id === binding.actionId);
    if (!entry || !desktopArmedRef.current || mouseOverrideActiveRef.current || trackingLostRef.current) return;
    const action = entry.action;
    let command = ''; let args: Record<string, unknown> = {};
    if (action.type === 'click') { command = 'gesture_click'; args = { button: action.button, double: Boolean(action.double) }; }
    else if (action.type === 'scroll') { command = 'gesture_scroll'; args = { steps: action.steps }; }
    else if (action.type === 'shortcut') { command = 'gesture_shortcut'; args = { action: action.action }; }
    else if (action.type === 'type') { command = 'gesture_type_text'; args = { text: action.text }; }
    const ok = await runDesktopAction(command, args);
    if (ok) {
      setLastFiredBinding({ gestureId: binding.gestureId, text: `${gestureName} -> ${entry.label} at ${new Date().toLocaleTimeString()}` });
      adaptSensitivity(binding.gestureId, 'success');
    }
  }

  async function toggleDesktopArm() {
    if (desktopArmedRef.current) {
      const ok = await runDesktopAction('disarm_desktop_control');
      if (ok) {
        setDesktopArmed(false); setPointerFollow(false); setPinchClickEnabled(false);
        secondPinchRef.current = null;
      }
      return;
    }
    const ok = await runDesktopAction('arm_desktop_control');
    if (ok) setDesktopArmed(true);
  }

  async function stopDesktopControl() {
    await runDesktopAction('emergency_stop');
    setDesktopArmed(false); setPointerFollow(false); setPinchClickEnabled(false);
    pinchStartedAt.current = null; pinchFired.current = false;
    secondPinchRef.current = null;
  }

  function persistGestureDefinitions(next: GestureDefinition[]) {
    gestureDefinitionsRef.current = next;
    setGestureDefinitions(next);
    try { localStorage.setItem('mediagesturemate.gestures.v1', JSON.stringify(next)); }
    catch (error) { setDesktopMessage(`Could not save the local gesture library: ${String(error)}`); }
  }

  function addGestureAction() {
    if (gestureActions.length >= 5) { setDesktopMessage('A gesture sequence can contain up to five actions.'); return; }
    const presets: Record<string, GestureAction> = {
      left_click: { type: 'click', button: 'left' },
      right_click: { type: 'click', button: 'right' },
      double_click: { type: 'click', button: 'left', double: true },
      scroll_down: { type: 'scroll', steps: 2 },
      scroll_up: { type: 'scroll', steps: -2 },
      alt_tab: { type: 'shortcut', action: 'alt_tab' },
      show_desktop: { type: 'shortcut', action: 'show_desktop' },
      play_pause: { type: 'shortcut', action: 'play_pause' },
      type_text: { type: 'type', text: textToType.slice(0, 280) },
    };
    const action = presets[actionPreset];
    if (!action) return;
    const next = [...gestureActions, action];
    gestureActionsRef.current = next;
    setGestureActions(next);
  }

  function removeGestureAction(index: number) {
    const next = gestureActions.filter((_, i) => i !== index);
    gestureActionsRef.current = next;
    setGestureActions(next);
  }

  function beginCalibration() {
    if (!cameraOn) { setDesktopMessage('Start the camera before calibrating a gesture.'); return; }
    if (desktopArmedRef.current) { setDesktopMessage('Disarm desktop control before calibration so calibration poses cannot trigger actions.'); return; }
    if (!gestureName.trim() || gestureActions.length === 0) { setDesktopMessage('Enter a gesture name and add at least one action.'); return; }
    calibrationNameRef.current = gestureName.trim().slice(0, 40);
    calibrationJointsRef.current = [...selectedJoints].sort((a, b) => a - b);
    calibrationActionsRef.current = [...gestureActions];
    calibrationSamplesRef.current = [];
    calibrationLastCapture.current = 0;
    calibrationActiveRef.current = true;
    setCalibrationCount(0);
    setCalibrationActive(true);
    setDesktopMessage('Calibration started. Hold one comfortable hand pose steady in the camera for 15 samples.');
  }

  function beginTraining(definition: GestureDefinition) {
    if (!cameraOn) { setDesktopMessage('Start the camera before training a gesture.'); return; }
    if (desktopArmedRef.current) { setDesktopMessage('Disarm desktop control before training so poses cannot trigger actions.'); return; }
    trainingTargetRef.current = definition.id;
    calibrationNameRef.current = definition.name;
    calibrationJointsRef.current = definition.joints ? [...definition.joints] : Array.from({ length: 21 }, (_, i) => i);
    calibrationSamplesRef.current = [];
    calibrationLastCapture.current = 0;
    calibrationActiveRef.current = true;
    setCalibrationCount(0);
    setCalibrationActive(true);
    setDesktopMessage(`Progressive training for "${definition.name}": hold the pose steady for 15 more samples. They fold into its existing ${definition.sampleCount ?? 15} samples.`);
  }


  function captureStillTemplate() {
    const video = videoRef.current;
    const handNow = lastHandRef.current;
    if (!video || !handNow) { setDesktopMessage('No hand in frame — hold the pose, then capture the still.'); return; }
    if (desktopArmedRef.current) { setDesktopMessage('Disarm desktop control before capturing a template still.'); return; }
    // Still photo becomes the template's origination: the frame is kept
    // as the visual origin and its hand structure becomes the template.
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 640; canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext('2d'); if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const photo = canvas.toDataURL('image/jpeg', 0.85);
    setStillPhoto(photo);
    try { localStorage.setItem('mediagesturemate.stillTemplate.v1', photo); } catch { /* photo too large to persist; template still saves */ }
    const template = describeHand(handNow, selectedJoints);
    if (!template) { setDesktopMessage('Still captured, but hand structure was not valid enough to originate a template.'); return; }
    const definition: GestureDefinition = {
      id: `still-${Date.now()}`, name: gestureName.trim() || 'Still-photo form',
      template, joints: [...selectedJoints], sampleCount: 1,
      actions: gestureActions.length ? gestureActions : [{ type: 'click', button: 'left' }],
      holdMs: 300, cooldownMs: 1200, enabled: true, createdAt: Date.now(),
    };
    const next = [...gestureDefinitions, definition];
    setGestureDefinitions(next);
    localStorage.setItem('mediagesturemate.gestures.v1', JSON.stringify(next));
    setDesktopMessage(`Still photo captured — template "${definition.name}" originated from it. Train +15 to deepen recognition.`);
  }

  function cancelCalibration() {
    trainingTargetRef.current = null;
    calibrationActiveRef.current = false;
    calibrationSamplesRef.current = [];
    setCalibrationActive(false);
    setCalibrationCount(0);
    setDesktopMessage('Gesture calibration cancelled.');
  }

  async function executeGestureSequence(definition: GestureDefinition) {
    if (gestureExecutionBusyRef.current || !desktopArmedRef.current || trackingLostRef.current || mouseOverrideActiveRef.current) return;
    gestureExecutionBusyRef.current = true;
    executingGestureIdRef.current = definition.id;
    setDesktopMessage(`Gesture “${definition.name}” recognized. Running ${definition.actions.length} action(s).`);
    try {
      for (let index = 0; index < definition.actions.length; index += 1) {
        if (!desktopArmedRef.current || trackingLostRef.current || mouseOverrideActiveRef.current) {
          setDesktopMessage(`Gesture sequence “${definition.name}” interrupted by a safety break.`);
          break;
        }
        const action = definition.actions[index];
        let command = '';
        let args: Record<string, unknown> = {};
        if (action.type === 'click') { command = 'gesture_click'; args = { button: action.button, double: Boolean(action.double) }; }
        else if (action.type === 'scroll') { command = 'gesture_scroll'; args = { steps: action.steps }; }
        else if (action.type === 'shortcut') { command = 'gesture_shortcut'; args = { action: action.action }; }
        else if (action.type === 'type') { command = 'gesture_type_text'; args = { text: action.text }; }
        const ok = await runDesktopAction(command, args);
        if (!ok) break;
        if (index < definition.actions.length - 1) await new Promise(resolve => window.setTimeout(resolve, 130));
      }
    } finally {
      gestureExecutionBusyRef.current = false;
      executingGestureIdRef.current = null;
    }
  }

  function toggleGestureEnabled(id: string, enabled: boolean) {
    persistGestureDefinitions(gestureDefinitionsRef.current.map(item => item.id === id ? { ...item, enabled } : item));
  }

  function deleteGesture(id: string) {
    persistGestureDefinitions(gestureDefinitionsRef.current.filter(item => item.id !== id));
    if (activeGestureRef.current?.id === id) activeGestureRef.current = null;
  }

  async function loadModel() {
    if (landmarkerRef.current) return;
    setModelLoading(true);
    try {
      const vision = await FilesetResolver.forVisionTasks(WASM_URL);
      const options = (delegate: 'GPU' | 'CPU') => ({
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: 'VIDEO' as const, numHands: 2, minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55, minTrackingConfidence: 0.55
      });
      try {
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, options('GPU'));
        setDelegateUsed('GPU'); delegateUsedRef.current = 'GPU';
      } catch {
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, options('CPU'));
        setDelegateUsed('CPU'); delegateUsedRef.current = 'CPU';
      }
      setModelReady(true);
    } finally { setModelLoading(false); }
  }

  function draw(results: ReturnType<HandLandmarker['detectForVideo']>) {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const nextWidth = video.videoWidth || 640;
    const nextHeight = video.videoHeight || 480;
    if (canvas.width !== nextWidth) canvas.width = nextWidth;
    if (canvas.height !== nextHeight) canvas.height = nextHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const now = performance.now();
    // Multi-hand inclusion with idle resting recognition: every detected
    // hand is tracked simultaneously; a hand held still in a resting pose
    // (flat open palm or relaxed fist) for 800 ms is parked immediately —
    // excluded from control until it moves, which wakes it instantly.
    const detectedHands = results.landmarks ?? [];
    const handStates = detectedHands.map((h, index) => {
      const side = results.handedness?.[index]?.[0]?.categoryName ?? `Hand ${index + 1}`;
      const st = recognizeHandStructure(h as HandLandmark[]);
      // "Initiate idle REST" gesture: a horizontal swiping motion of the
      // hand at flat orientation (fingers extended) parks the hand
      // immediately. It stays resting until a non-horizontal movement or
      // a pose change wakes it.
      const flatPose = st !== null && st.fingers.slice(1).every(f => f.curl < 0.3);
      const prev = handRestRef.current[side] as {x:number;y:number;stillSince:number;resting:boolean;trail?:{x:number;y:number;t:number}[]}|undefined;
      const trail = [...(prev?.trail ?? []).filter(pt => now - pt.t < 450), { x: h[9].x, y: h[9].y, t: now }];
      const swipeDx = trail.length > 1 ? h[9].x - trail[0].x : 0;
      const swipeDy = trail.length > 1 ? Math.abs(h[9].y - trail[0].y) : 0;
      const swipeRest = flatPose && Math.abs(swipeDx) > 0.16 && swipeDy < Math.abs(swipeDx) * 0.4;
      const wakeMove = prev?.resting && (!flatPose || Math.abs(h[9].y - prev.y) > 0.05);
      const resting = swipeRest || (Boolean(prev?.resting) && !wakeMove);
      const stillSince = resting ? (prev?.stillSince ?? now) : now;
      handRestRef.current[side] = { x: resting && prev ? prev.x : h[9].x, y: resting && prev ? prev.y : h[9].y, stillSince, resting, trail } as never;
      return { side, resting, structure: st };
    });
    const activeIndex = handStates.findIndex(hs => !hs.resting);
    const allResting = detectedHands.length > 0 && activeIndex === -1;
    const hand = detectedHands[activeIndex >= 0 ? activeIndex : 0];
    if (!hand) {
      trackingLostRef.current = true;
      activeGestureRef.current = null; firedGestureRef.current = null;
      setGestureMatchName(calibrationActiveRef.current ? 'Waiting for a hand to calibrate' : 'No hand detected');
      setGestureMatchScore(0);
      pinchStartedAt.current = null; pinchFired.current = false;
      secondPinchRef.current = null;
      if ((dualPointersRef.current || keyboardOverlayRef.current) && now - lastOverlayEmit.current >= 150) {
        lastOverlayEmit.current = now;
        void emit('dual-pointers', { markers: [], keyboard: keyboardPayload() }).catch(() => undefined);
      }
      if (now - lastMetricsUpdate.current >= 150) {
        lastMetricsUpdate.current = now;
        setTracking(false); setConfidence(0); setLandmarkCount(0); setStructureReadout('—'); setConfirmedHands([]); handConfirmRef.current = {}; setProjectedCursor(null);
      }
      return;
    }
    const handScore = allResting ? 0 : (results.handedness?.[activeIndex >= 0 ? activeIndex : 0]?.[0]?.score ?? 0);
    if (now - lastCursorUpdate.current >= 50) {
      lastCursorUpdate.current = now;
      const tip = hand[8];
      const rangeX = clamp01(((1 - tip.x) - ENGAGEMENT_INSET) / (1 - 2 * ENGAGEMENT_INSET));
      const rangeY = clamp01((tip.y - ENGAGEMENT_INSET) / (1 - 2 * ENGAGEMENT_INSET));
      setProjectedCursor({ x: rangeX, y: rangeY });
    }
    // Build 28: latest palm (mirrored display coords) feeds corner
    // calibration capture; overlay markers + second-hand interaction run
    // off the same mapped engagement coordinates as the primary pointer.
    latestPalmRef.current = { x: 1 - hand[9].x, y: hand[9].y };
    const secondaryIndex = handStates.findIndex((hs, i) => i !== activeIndex && !hs.resting);
    const secondary = secondaryIndex >= 0 ? detectedHands[secondaryIndex] : null;
    const secondaryScore = secondary ? (results.handedness?.[secondaryIndex]?.[0]?.score ?? 0) : 0;
    const sideLabel = (index: number) => {
      const name = results.handedness?.[index]?.[0]?.categoryName ?? '';
      // MediaPipe handedness is reported for the mirrored selfie view;
      // label as reported (Left/Right of the person facing the camera).
      return name.startsWith('L') ? 'L' : name.startsWith('R') ? 'R' : `H${index + 1}`;
    };
    const pinchOf = (h: typeof hand) => Math.hypot(h[4].x - h[8].x, h[4].y - h[8].y) < 0.045;
    if ((dualPointersRef.current || keyboardOverlayRef.current) && now - lastOverlayEmit.current >= 16) {
      lastOverlayEmit.current = now;
      const markers = detectedHands.map((h, i) => {
        const mapped = mapEngagement(1 - h[9].x, h[9].y, engagementQuadRef.current);
        return { side: sideLabel(i), x: mapped.x, y: mapped.y, pinch: pinchOf(h),
                 primary: i === activeIndex, resting: handStates[i]?.resting ?? false };
      });
      void emit('dual-pointers', { markers, keyboard: keyboardPayload() }).catch(() => undefined);
    }
    // Second hand point-of-interaction. Pinch = touch down/move/up via
    // Rust touch injection; if that is unavailable on this machine the
    // mode readout says so and a pinch tap clicks at the marker point
    // through the existing pointer path. Guards mirror the primary hand.
    const secondaryOverKeyboard = keyboardOverlayRef.current && secondary
      ? overKeyboardPanel(mapEngagement(1 - secondary[9].x, secondary[9].y, engagementQuadRef.current)) : false;
    if (dualPointersRef.current && secondary && !secondaryOverKeyboard && desktopArmedRef.current
        && !mouseOverrideActiveRef.current && !aslGuardRef.current && secondaryScore >= 0.78) {
      const secondStructure = recognizeHandStructure(secondary as HandLandmark[]);
      const secondMiddleOnly = secondStructure !== null && secondStructure.fingers[2].curl < 0.3
        && [1, 3, 4].every(i => secondStructure.fingers[i].curl > 0.55);
      const rawSecond = mapEngagement(1 - secondary[9].x, secondary[9].y, engagementQuadRef.current);
      const prevSecond = secondSmoothRef.current;
      const secondSpeed = prevSecond ? Math.hypot(rawSecond.x - prevSecond.x, rawSecond.y - prevSecond.y) : 1;
      const secondAlpha = Math.max(0.55, Math.min(0.95, secondSpeed * 14));
      const secondPos = prevSecond
        ? { x: prevSecond.x + (rawSecond.x - prevSecond.x) * secondAlpha,
            y: prevSecond.y + (rawSecond.y - prevSecond.y) * secondAlpha }
        : rawSecond;
      secondSmoothRef.current = secondPos;
      const pinching = pinchOf(secondary) && !secondMiddleOnly;
      const sendSecond = (phase: 'hover' | 'down' | 'move' | 'up') => {
        invoke<string>('gesture_second_pointer', { x: secondPos.x, y: secondPos.y, phase })
          .then(mode => setSecondModeBoth(mode === 'touch' ? 'touch' : 'fallback'))
          .catch(error => {
            setSecondModeBoth('fallback');
            if (now - lastPointerError.current >= 2000) {
              lastPointerError.current = now;
              setDesktopMessage(`Second pointer touch injection failed (${String(error)}); overlay + click fallback active.`);
            }
          });
      };
      if (pinching && !secondPinchRef.current) {
        secondPinchRef.current = { downAt: now, x: secondPos.x, y: secondPos.y };
        lastSecondUpdate.current = now;
        if (secondModeRef.current !== 'fallback') sendSecond('down');
      } else if (pinching && secondPinchRef.current) {
        secondPinchRef.current.x = secondPos.x; secondPinchRef.current.y = secondPos.y;
        if (secondModeRef.current === 'touch' && now - lastSecondUpdate.current >= 16) {
          lastSecondUpdate.current = now; sendSecond('move');
        }
      } else if (!pinching && secondPinchRef.current) {
        const held = now - secondPinchRef.current.downAt;
        const at = { x: secondPinchRef.current.x, y: secondPinchRef.current.y };
        secondPinchRef.current = null;
        if (secondModeRef.current === 'touch') sendSecond('up');
        else if (held >= 120) {
          // Fallback tap: move the real pointer to the marker and click.
          void invoke('gesture_move_pointer', at)
            .then(() => invoke('gesture_click', { button: 'left', double: false }))
            .catch(error => setDesktopMessage(String(error)));
        }
      } else if (!pinching && secondModeRef.current !== 'fallback'
          && now - lastSecondUpdate.current >= 50) {
        lastSecondUpdate.current = now; sendSecond('hover');
      }
    } else if (secondPinchRef.current && secondModeRef.current === 'touch') {
      // Hand lost / disarmed mid-contact: end the touch contact cleanly.
      const at = secondPinchRef.current; secondPinchRef.current = null;
      void invoke('gesture_second_pointer', { x: at.x, y: at.y, phase: 'up' }).catch(() => undefined);
    } else {
      secondPinchRef.current = null;
    }
    const structure = recognizeHandStructure(hand as HandLandmark[]);
    lastHandRef.current = hand as HandLandmark[];
    const descriptor = structure && structure.validity >= 0.5 ? describeHand(hand as HandLandmark[]) : null;
    const calibrationDescriptor = describeHand(hand as HandLandmark[], calibrationJointsRef.current);

    // Collect calibration samples independently of the execution arm state.
    if (calibrationActiveRef.current && calibrationDescriptor && handScore >= 0.78 && now - calibrationLastCapture.current >= 45) {
      calibrationLastCapture.current = now;
      calibrationSamplesRef.current.push(calibrationDescriptor);
      const count = calibrationSamplesRef.current.length;
      setCalibrationCount(count);
      if (count >= 15) {
        const template = averageDescriptors(calibrationSamplesRef.current);
        calibrationActiveRef.current = false;
        setCalibrationActive(false);
        if (template) {
          const targetId = trainingTargetRef.current;
          trainingTargetRef.current = null;
          const existing = targetId ? gestureDefinitionsRef.current.find(d => d.id === targetId) : undefined;
          if (existing && existing.template.length === template.length) {
            // Progressive training: weighted running average, so every
            // sample ever given counts equally in the identifier.
            const prior = existing.sampleCount ?? 15;
            const added = calibrationSamplesRef.current.length;
            const merged = existing.template.map((value, i) => (value * prior + template[i] * added) / (prior + added));
            persistGestureDefinitions(gestureDefinitionsRef.current.map(d =>
              d.id === existing.id ? { ...d, template: merged, sampleCount: prior + added } : d));
            setDesktopMessage(`Trained "${existing.name}" with ${added} more samples (${prior + added} total). Recognition should be steadier now.`);
          } else {
            const created: GestureDefinition = {
              id: `gesture-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              name: calibrationNameRef.current, template, joints: [...calibrationJointsRef.current], sampleCount: 15,
              actions: [...calibrationActionsRef.current], holdMs: 850, cooldownMs: 1400,
              enabled: true, createdAt: Date.now(),
            };
            persistGestureDefinitions([...gestureDefinitionsRef.current, created]);
            setDesktopMessage(`Calibrated "${created.name}" from 15 hand samples. It is saved locally and ready to test.`);
          }
        } else { trainingTargetRef.current = null; setDesktopMessage('Calibration failed: the hand shape was not stable enough. Try again.'); }
        calibrationSamplesRef.current = [];
      }
    }

    // A weak detector score is an immediate safety break. Pose mismatch below also
    // interrupts a running action sequence, even if a hand is still in the frame.
    trackingLostRef.current = handScore < 0.78 || !descriptor;

    // Match calibrated static hand poses. Actions fire once per hold and only while armed.
    let bestGesture: GestureDefinition | null = null;
    let bestScore = 0;
    if (descriptor && handScore >= 0.78 && !calibrationActiveRef.current) {
      for (const definition of gestureDefinitionsRef.current) {
        if (!definition.enabled) continue;
        const subset = definition.joints ? describeHand(hand as HandLandmark[], definition.joints) : descriptor;
        const score = subset ? scoreTemplate(definition.template, subset) : 0;
        if (score > bestScore) { bestScore = score; bestGesture = definition; }
      }
    }
    if (bestGesture && bestScore >= effectiveThreshold(bestGesture, sensitivityRef.current)) {
      if (gestureExecutionBusyRef.current && executingGestureIdRef.current !== bestGesture.id) { trackingLostRef.current = true; }
      else if (handScore >= 0.78 && descriptor) { trackingLostRef.current = false; }
      setGestureMatchName(bestGesture.name);
      setGestureMatchScore(Math.round(bestScore * 100));
      if (activeGestureRef.current?.id !== bestGesture.id) {
        activeGestureRef.current = { id: bestGesture.id, startedAt: now };
        firedGestureRef.current = null;
      }
      const heldFor = now - (activeGestureRef.current?.startedAt ?? now);
      const lastExecutionAt = lastGestureExecution.current[bestGesture.id] ?? Number.NEGATIVE_INFINITY;
      if (desktopArmedRef.current && !mouseOverrideActiveRef.current && heldFor >= effectiveHoldMs(bestGesture, sensitivityRef.current)
          && firedGestureRef.current !== bestGesture.id && now - lastExecutionAt >= bestGesture.cooldownMs) {
        firedGestureRef.current = bestGesture.id;
        lastGestureExecution.current[bestGesture.id] = now;
        void executeGestureSequence(bestGesture);
        // Build 28: enabled shortcut bindings for this gesture fire once
        // per recognition, under the same hold/cooldown/armed/guards gate.
        const firedBindings = shortcutBindingsRef.current.filter(b => b.enabled && b.gestureId === bestGesture.id);
        if (firedBindings.length === 0) adaptSensitivity(bestGesture.id, 'success');
        for (const binding of firedBindings) void executeBinding(binding, bestGesture.name);
      }
    } else {
      if (gestureExecutionBusyRef.current) trackingLostRef.current = true;
      setGestureMatchName('No calibrated gesture matched');
      setGestureMatchScore(Math.round(bestScore * 100));
      activeGestureRef.current = null;
      firedGestureRef.current = null;
    }

    // Non-aggressive integration guard: a lone extended middle finger is
    // never treated as an interface gesture.
    const middleOnly = structure !== null && structure.fingers[2].curl < 0.3
      && [1,3,4].every(i => structure.fingers[i].curl > 0.55);
    if (middleOnly) { trackingLostRef.current = true; }
    // Device/context clarity guard: when the user flags video/ASL context,
    // gestures in frame are not interface input.
    if (aslGuardRef.current) { trackingLostRef.current = true; }
    // Accessibility slider gesture: index+middle extended, ring+pinky
    // curled; vertical palm travel steps the main-terminal slider (volume)
    // with vertical-interface adaptability.
    const sliderPose = structure !== null && structure.fingers[1].curl < 0.35
      && structure.fingers[2].curl < 0.35 && structure.fingers[3].curl > 0.55
      && structure.fingers[4].curl > 0.55 && !middleOnly && !aslGuardRef.current;
    if (sliderPose && desktopArmedRef.current && handScore >= 0.78) {
      if (sliderAnchorRef.current === null) sliderAnchorRef.current = hand[9].y;
      const delta = sliderAnchorRef.current - hand[9].y;
      if (Math.abs(delta) > 0.06 && now - lastSliderStepRef.current >= 350) {
        lastSliderStepRef.current = now;
        sliderAnchorRef.current = hand[9].y;
        const action = delta > 0 ? 'volume_up' : 'volume_down';
        invoke('gesture_shortcut', { action }).catch(error => setDesktopMessage(String(error)));
        setSliderReadout(`Slider gesture: ${delta > 0 ? 'volume up' : 'volume down'} (vertical travel ${Math.abs(delta).toFixed(2)}).`);
      }
    } else { sliderAnchorRef.current = null; }
    if (pointerFollowRef.current && now - lastPointerUpdate.current >= 300) {
      setPointerStatus(!desktopArmedRef.current
        ? 'Hand cursor enabled but desktop control is not armed — arm it to move the Windows pointer.'
        : mouseOverrideActiveRef.current
          ? 'Hand cursor paused by physical-mouse takeover. Resume hand control to continue.'
          : handScore < 0.78
            ? `Hand cursor waiting: confidence ${Math.round(handScore * 100)}% (needs 78%). Hold your palm toward the camera.`
            : 'Hand cursor active — moving the Windows pointer with your palm.');
    }
    if (desktopArmedRef.current && !mouseOverrideActiveRef.current && handScore >= 0.78) {
      if (pointerFollowRef.current && now - lastPointerUpdate.current >= 16) {
        // Build 28 latency cuts: 16 ms throttle (~60 updates/s), smoothing
        // floor 0.55, one-frame velocity prediction, fire-and-forget send
        // (no busy gate; errors surfaced throttled). Mapping is the
        // full-screen engagement area (default central-56% gain or the
        // calibrated quad), edge-clamped.
        const mapped = mapEngagement(1 - hand[9].x, hand[9].y, engagementQuadRef.current);
        const prev = smoothPointerRef.current;
        const speed = prev ? Math.hypot(mapped.x - prev.x, mapped.y - prev.y) : 1;
        const alpha = Math.max(0.55, Math.min(0.95, speed * 14));
        const sx = prev ? prev.x + (mapped.x - prev.x) * alpha : mapped.x;
        const sy = prev ? prev.y + (mapped.y - prev.y) * alpha : mapped.y;
        const vel = pointerVelocityRef.current;
        const dt = vel ? Math.max(1, now - vel.t) / 1000 : 0.016;
        const vx = prev ? (sx - prev.x) / dt : 0;
        const vy = prev ? (sy - prev.y) / dt : 0;
        pointerVelocityRef.current = { vx, vy, t: now };
        smoothPointerRef.current = { x: sx, y: sy };
        const x = clamp01(sx + vx * 0.016);
        const y = clamp01(sy + vy * 0.016);
        lastPointerUpdate.current = now;
        invoke('gesture_move_pointer', { x, y }).catch(error => {
          if (now - lastPointerError.current >= 2000) {
            lastPointerError.current = now;
            setPointerStatus(`Hand cursor blocked: ${String(error)}`); setDesktopMessage(String(error));
          }
        });
      }
      const primaryOverKeyboard = keyboardOverlayRef.current
        && overKeyboardPanel(mapEngagement(1 - hand[9].x, hand[9].y, engagementQuadRef.current));
      if (pinchClickEnabledRef.current && !mouseOverrideActiveRef.current && !primaryOverKeyboard) {
        const pinchDistance = Math.hypot(hand[4].x - hand[8].x, hand[4].y - hand[8].y);
        if (pinchDistance < 0.045 && !middleOnly && !aslGuardRef.current) {
          if (pinchStartedAt.current === null) pinchStartedAt.current = now;
          // Hold past 550 ms becomes a drag: button stays down while the
          // pinch is held, release drops. Transition-smooth via the
          // velocity-adaptive pointer smoothing above.
          if (!dragActiveRef.current && now - pinchStartedAt.current >= 550) {
            dragActiveRef.current = true;
            invoke('gesture_drag', { down: true }).catch(error => setDesktopMessage(String(error)));
            setTourPinchSeen(true); setDesktopMessage('Pinch drag: holding — move to drag, release pinch to drop.');
          }
        } else {
          if (dragActiveRef.current) {
            dragActiveRef.current = false;
            invoke('gesture_drag', { down: false }).catch(error => setDesktopMessage(String(error)));
            setDesktopMessage('Pinch drag: dropped.');
          } else if (pinchStartedAt.current !== null && now - pinchStartedAt.current >= 120
              && now - lastPinchClick.current >= 850 && !middleOnly && !aslGuardRef.current) {
            lastPinchClick.current = now;
            invoke('gesture_click', { button: 'left', double: false }).catch(error => setDesktopMessage(String(error)));
            setTourPinchSeen(true); setDesktopMessage('Pinch registered: left click.');
          }
          pinchStartedAt.current = null;
          pinchFired.current = false;
        }
      }
    } else {
      pinchStartedAt.current = null; pinchFired.current = false;
    }
    if (now - lastMetricsUpdate.current >= 150) {
      lastMetricsUpdate.current = now;
      setTracking(true); setLandmarkCount(hand.length);
      const thumbPinkyCrossing = hand[4] && hand[20] ? Math.hypot(hand[4].x - hand[20].x, hand[4].y - hand[20].y) < 0.09 : false;
      latestStructureRef.current = structure;
      setStructureReadout(structure ? `${thumbPinkyCrossing ? 'pinky-thumb crossing guard: number reading suppressed · ' : ''}${structure.extendedCount} fingers extended · structure ${Math.round(structure.validity*100)}% · curl ${structure.fingers.map(f=>f.curl.toFixed(1)).join('/')}` : 'structure unrecognized');
      setConfidence(Math.round(handScore * 100));
    }
    const links = customBonesRef.current.filter(([a,b]) => !removedJointsRef.current.includes(a) && !removedJointsRef.current.includes(b));
    // Draw every detected hand in the operating window; primary hand drives
    // control logic above, both hands render with handedness labels.
    const allHands = results.landmarks ?? [];
    const seenSides = new Set<string>();
    allHands.forEach((h, index) => {
      const side = results.handedness?.[index]?.[0]?.categoryName ?? `Hand ${index + 1}`;
      const score = results.handedness?.[index]?.[0]?.score ?? 0;
      seenSides.add(side);
      if (score >= 0.78) {
        if (!handConfirmRef.current[side]) handConfirmRef.current[side] = now;
      } else {
        handConfirmRef.current[side] = 0;
      }
      const confirmed = handConfirmRef.current[side] > 0 && now - handConfirmRef.current[side] >= 120;
      // Calibration step: graphical bones/joints superimposed on the
      // camera-media retrieval — assigned combination bright with joint
      // numbers, unassigned structure faint.
      const calibrating = calibrationActiveRef.current;
      const assigned = new Set(calibrationJointsRef.current);
      for (const [a,b] of links) {
        const boneAssigned = assigned.has(a) && assigned.has(b);
        ctx.lineWidth = calibrating && boneAssigned ? 7 : 5; ctx.shadowColor = 'rgba(0,0,0,0.85)'; ctx.shadowBlur = 4;
        ctx.strokeStyle = '#ffd21f'; // template spec: yellow bones
        ctx.beginPath(); ctx.moveTo(h[a].x * canvas.width, h[a].y * canvas.height);
        ctx.lineTo(h[b].x * canvas.width, h[b].y * canvas.height); ctx.stroke();
      }
      h.forEach((p, joint) => {
        if (removedJointsRef.current.includes(joint)) return;
        const jointAssigned = assigned.has(joint);
        // Node assignation, always defined: every joint node is ringed
        // and numbered on the display, assigned nodes bright, the rest
        // muted — where each bone/joint sits is never ambiguous.
        ctx.fillStyle = (joint <= 4 || joint >= 17) ? '#15803d' : '#22c55e'; // template spec green; thumb/pinky difficulty areas darker shade
        ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, calibrating && jointAssigned ? 6 : 4.5, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = '#0a0f14'; // template spec: dark node outline
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, calibrating && jointAssigned ? 9 : 7, 0, Math.PI * 2); ctx.stroke();
        if (true) {
          ctx.save();
          ctx.translate(canvas.width, 0); ctx.scale(-1, 1);
          ctx.font = "600 11px 'Segoe UI'";
          ctx.fillStyle = jointAssigned ? '#4bd6b0' : 'rgba(154,169,181,0.95)';
          ctx.fillText(String(joint), canvas.width - p.x * canvas.width + 8, p.y * canvas.height - 6);
          ctx.restore();
        }
      });
      // Template spec: green direction arrows at fingertips (4,8,12,16,20),
      // pointing along extension direction (DIP -> tip), canvas coordinates.
      for (const [dip, tip] of [[3,4],[7,8],[11,12],[15,16],[19,20]] as const) {
        const a = h[dip], b = h[tip];
        if (!a || !b) continue;
        const bx = b.x * canvas.width, by = b.y * canvas.height;
        const ax = a.x * canvas.width, ay = a.y * canvas.height;
        const dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy) || 1;
        const ux = dx / len, uy = dy / len, ex = bx + ux * 26, ey = by + uy * 26;
        ctx.save();
        ctx.strokeStyle = '#22c55e'; ctx.fillStyle = '#22c55e'; ctx.lineWidth = 4; ctx.shadowBlur = 0;
        ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(ex, ey); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(ex + ux * 10, ey + uy * 10);
        ctx.lineTo(ex - uy * 7, ey + ux * 7);
        ctx.lineTo(ex + uy * 7, ey - ux * 7);
        ctx.closePath(); ctx.fill();
        ctx.restore();
      }
      // Label (canvas is mirrored for display; flip text back so it reads correctly)
      ctx.save();
      ctx.translate(canvas.width, 0); ctx.scale(-1, 1);
      ctx.font = "600 15px 'Segoe UI'";
      ctx.fillStyle = confirmed ? '#4bd6b0' : '#e6b56d';
      const label = `${side} ${Math.round(score * 100)}%${handStates[index]?.resting ? ' RESTING' : confirmed ? ' CONFIRMED' : ''}`;
      ctx.fillText(label, canvas.width - h[0].x * canvas.width - ctx.measureText(label).width / 2, h[0].y * canvas.height + 26);
      ctx.restore();
    });
    for (const side of Object.keys(handConfirmRef.current)) {
      if (!seenSides.has(side)) handConfirmRef.current[side] = 0;
    }
    if (now - lastMetricsUpdate.current < 1) {
      // metrics already updated above this frame
    }
    setConfirmedHands(prev => {
      const next = allHands
        .map((_, index) => ({
          side: results.handedness?.[index]?.[0]?.categoryName ?? `Hand ${index + 1}`,
          score: Math.round((results.handedness?.[index]?.[0]?.score ?? 0) * 100),
        }))
        .filter(h => handConfirmRef.current[h.side] > 0 && now - handConfirmRef.current[h.side] >= 120);
      return JSON.stringify(prev) === JSON.stringify(next) ? prev : next;
    });
  }

  function loop() {
    const video = videoRef.current;
    const model = landmarkerRef.current;
    if (!video || !model) {
      if (frameCountRef.current % 30 === 0) setLoopDiagnostics(`Loop: waiting · video ${video ? `readyState ${video.readyState}` : 'missing'} · model ${model ? 'ready' : 'not loaded yet'} · frames ${frameCountRef.current}`);
      frameCountRef.current += 1;
      rafRef.current = requestAnimationFrame(loop); return;
    }
    try {
    if (video.currentTime !== lastVideoTime.current && video.readyState >= 2) {
      lastVideoTime.current = video.currentTime;
      const started = performance.now();
      // Monotonic timestamps: detectForVideo requires strictly increasing ms.
      const ts = Math.max(started, lastTimestampRef.current + 1);
      lastTimestampRef.current = ts;
      const results = model.detectForVideo(video, ts);
      frameCountRef.current += 1;
      if (frameCountRef.current % 15 === 0) {
        setLoopDiagnostics(`Loop: running · frames ${frameCountRef.current} · last detect: ${results.landmarks?.length ?? 0} hand(s) · delegate ${delegateUsedRef.current} · errors ${detectErrorCountRef.current}`);
      }
      draw(results);
      const inferenceMs = performance.now() - started;
      const times = frameTimesRef.current;
      times.push(started);
      while (times.length > 0 && started - times[0] > 1000) times.shift();
      if (times.length % 15 === 0) {
        setPerfReadout(`${times.length} fps · ${inferenceMs.toFixed(1)} ms inference · ${delegateUsedRef.current} delegate`);
      }
    }
    } catch (error) {
      // Never let one frame kill the loop silently: surface the error.
      detectErrorCountRef.current += 1;
      setLoopDiagnostics(`Loop error #${detectErrorCountRef.current} at frame ${frameCountRef.current}: ${String(error)}`);
      setCameraError(`Tracking loop error: ${String(error)}`); failurePing();
    }
    rafRef.current = requestAnimationFrame(loop);
  }

  // Singleton permission probe: one shared in-flight instance, so re-renders
  // or double effects can never stack two Windows prompts. Only ever called
  // after explicit consent. Releases its stream immediately; tracking still
  // waits for the Start camera button.
  function probeCameraPermission(): Promise<boolean> {
    if (!cameraProbeRef.current) {
      cameraProbeRef.current = (async () => {
        try {
          const probe = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
          probe.getTracks().forEach(track => track.stop());
          return true;
        } catch {
          return false;
        }
      })();
    }
    return cameraProbeRef.current;
  }

  async function acceptCameraConsent() {
    localStorage.setItem('mediagesturemate.cameraConsent.v1', 'accepted');
    setConsentStage('probing');
    const authorized = await probeCameraPermission();
    setConsentStage(authorized ? 'ready' : 'failed');
  }

  function declineCameraConsent() {
    setConsentStage('exit');
  }

  async function openCameraSettings() {
    try {
      await invoke('open_windows_camera_settings');
    } catch (error) {
      setCameraError(String(error));
    }
  }

  async function retryCameraAuthorization() {
    cameraProbeRef.current = null;
    setConsentStage('probing');
    const authorized = await probeCameraPermission();
    setConsentStage(authorized ? 'ready' : 'failed');
  }

  // Genuinely retrieve the camera-media input source(s): enumerate devices,
  // then acquire a real stream with constraint fallbacks so a camera that
  // rejects facingMode/resolution still opens. Camera first, model second —
  // a model-download failure must never masquerade as a camera failure.
  async function acquireCameraStream(): Promise<MediaStream> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera API unavailable in this WebView (navigator.mediaDevices missing).');
    }
    const sources = (await navigator.mediaDevices.enumerateDevices().catch(() => [] as MediaDeviceInfo[]))
      .filter(device => device.kind === 'videoinput');
    const attempts: MediaStreamConstraints[] = [
      ...sources.filter(d => d.deviceId).map(d => ({ video: { deviceId: { exact: d.deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false })),
      { video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
      { video: true, audio: false },
    ];
    let lastError: unknown = null;
    for (const constraints of attempts) {
      try {
        return await navigator.mediaDevices.getUserMedia(constraints);
      } catch (error) {
        lastError = error;
        // Permission denial will not change across attempts; stop early.
        if (error instanceof DOMException && (error.name === 'NotAllowedError' || error.name === 'SecurityError')) break;
      }
    }
    const detail = lastError instanceof DOMException ? `${lastError.name}: ${lastError.message}` : String(lastError);
    const hint = lastError instanceof DOMException && lastError.name === 'NotAllowedError'
      ? ' Windows/WebView2 denied access — enable "Allow desktop apps to access your camera" in Windows Camera privacy settings.'
      : lastError instanceof DOMException && lastError.name === 'NotFoundError'
        ? ' No camera-media input source was found on this device.'
        : lastError instanceof DOMException && lastError.name === 'NotReadableError'
          ? ' The camera is held by another application; close it and retry.'
          : '';
    throw new Error(`Unable to start camera (${detail}).${hint}`);
  }

  async function startCamera() {
    setCameraError('');
    let stream: MediaStream;
    try {
      stream = await acquireCameraStream();
    } catch (error) {
      setCameraError(error instanceof Error ? error.message : 'Unable to start camera.');
      return;
    }
    streamRef.current = stream;
    const video = videoRef.current!;
    video.srcObject = stream;
    try {
      await video.play();
    } catch (error) {
      setCameraError(`Camera stream acquired but preview failed: ${error instanceof Error ? error.message : String(error)}`);
      stopCamera();
      return;
    }
    setCameraOn(true);
    rafRef.current = requestAnimationFrame(loop);
    const track = stream.getVideoTracks()[0];
    if (track?.label) setDesktopMessage(`Camera source: ${track.label}`);
    try {
      await loadModel();
    } catch (error) {
      setCameraError(`Camera is running, but hand tracking failed to load: ${describeError(error)}`); failurePing();
      return;
    }
  }

  function stopCamera() {
    calibrationActiveRef.current = false;
    setCalibrationActive(false);
    if (desktopArmedRef.current) { void stopDesktopControl(); }
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const ctx = canvasRef.current?.getContext('2d');
    if (ctx && canvasRef.current) ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    setCameraOn(false); setTracking(false); setConfidence(0); setLandmarkCount(0); setStructureReadout('—');
  }

  useEffect(() => () => {
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach(track => track.stop());
    landmarkerRef.current?.close();
    void invoke('emergency_stop').catch(() => undefined);
  }, []);

  return <div className="app-shell">
    {consentStage !== 'done' && <div className="message-box-backdrop" role="dialog" aria-modal="true">
      <div className="message-box">
        {consentStage === 'consent' && <>
          <h3>MediaGestureMate — Camera Authorization</h3>
          <p>MediaGestureMate requires camera access to enable hand-gesture recognition.</p>
          <p>Your camera will not begin gesture tracking until you explicitly select <b>Start camera</b>.</p>
          <p>Would you like to grant permission to use your camera?</p>
          <div className="message-box-actions">
            <button className="primary-button" onClick={acceptCameraConsent}>Yes — Continue</button>
            <button className="secondary-button" onClick={declineCameraConsent}>No — Decline</button>
          </div>
        </>}
        {consentStage === 'probing' && <>
          <h3>MediaGestureMate — Camera Authorization</h3>
          <p>Requesting Windows camera authorization…</p>
        </>}
        {consentStage === 'ready' && <>
          <h3>MediaGestureMate — Camera Ready</h3>
          <p><b>Authorized.</b> Camera access has been successfully authorized and verified.</p>
          <p>Your camera is available and ready for hand-gesture recognition. Tracking will remain inactive until you select <b>Start camera</b>.</p>
          <div className="message-box-actions">
            <button className="primary-button" onClick={() => setConsentStage('done')}>OK — Continue</button>
          </div>
        </>}
        {consentStage === 'failed' && <>
          <h3>MediaGestureMate — Camera Authorization</h3>
          <p>Windows did not authorize camera access. In Windows Camera privacy settings, enable <b>Camera access for this device</b> and <b>Allow desktop apps to access your camera</b>, then retry.</p>
          <div className="message-box-actions">
            <button className="primary-button" onClick={openCameraSettings}>Open Windows Camera Settings</button>
            <button className="secondary-button" onClick={retryCameraAuthorization}>Retry authorization</button>
            <button className="secondary-button" onClick={() => setConsentStage('done')}>Continue without camera</button>
          </div>
        </>}
        {consentStage === 'exit' && <>
          <h3>MediaGestureMate — Camera Authorization</h3>
          <p>Camera authorization is required for MediaGestureMate's gesture functionality. Would you like to exit the software?</p>
          <div className="message-box-actions">
            <button className="primary-button" onClick={() => { void invoke('exit_app').catch(() => window.close()); }}>Yes — Exit</button>
            <button className="secondary-button" onClick={() => setConsentStage('done')}>No — Stay</button>
          </div>
        </>}
      </div>
    </div>}
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Hand size={23}/></div><div><b>MediaGestureMate</b><small>HANDS-FREE CONTROL</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      <div className="nav-item active"><Activity size={17}/> Gesture Studio</div>
      <div className="nav-item disabled"><Hand size={17}/> Gesture Library <span>SOON</span></div>
      <div className="nav-item disabled"><Settings size={17}/> Preferences <span>SOON</span></div>
      <div className="sidebar-bottom"><ShieldCheck size={16}/><span>Local-first processing</span></div>
    </aside>
    <main className="main-content">
      <header className="topbar"><div><span className="eyebrow">WORKSPACE / CAMERA</span><h1>Gesture Studio</h1></div><div className="build-pill">DESKTOP CONTROLS PREVIEW <i/></div></header>
      <section className="intro" data-tour="welcome"><div><h2>Your hands are the controller.</h2><p>Track a hand, map its position to the Windows pointer, and trigger controlled desktop actions after explicit activation.</p></div>
        <div className="tour-launch">
          <button className={`secondary-button${tourPulse ? ' tour-pulse' : ''}`} data-tour="start-tour" onClick={startTour}>Start tour</button><span className="tour-caption">Tutorial: Start tour — replay anytime</span>
          {tourOffer && !tourOpen && consentStage === 'done' && <span className="tour-offer" role="status">New here? Take the guided tour to learn each part by doing it.
            <button className="primary-button" onClick={startTour}>Start tour</button>
            <button className="secondary-button" onClick={() => endTour('skipped')}>Dismiss</button></span>}
        </div></section>
      <nav className="mini-status">Interface regions: <a href="#region-input">1 · Input (camera + joint/bone)</a> · <a href="#region-recognition">2 · Recognition (define + train)</a> · <a href="#region-accessibility">3 · Accessibility (desktop control)</a></nav>
      <section className="workspace-grid" id="region-input">
        <div className="panel camera-panel" data-tour="camera">
          <div className="panel-head"><div><span className="panel-kicker">LIVE INPUT</span><h3>Camera preview</h3></div><div className={`status ${cameraOn ? 'on' : ''}`}><i/>{cameraOn ? 'CAMERA ON' : 'CAMERA OFF'}</div></div>
          <div className="preview-wrap" data-tour="skeleton" style={{ height: displayHeight, resize: 'vertical', overflow: 'hidden', minHeight: 220, maxHeight: 900 }}>
            <video ref={videoRef} className="camera-video" muted playsInline />
            <canvas ref={canvasRef} className="landmark-canvas" />
            {!cameraOn && <div className="preview-empty"><div className="camera-icon"><CameraOff size={27}/></div><b>Camera is paused</b><span>Start the camera to begin local hand tracking.</span></div>}
            {cameraOn && <div className="tracking-tag"><i/>{confirmedHands.length > 0 ? `HANDS CONFIRMED: ${confirmedHands.map(h => `${h.side} ${h.score}%`).join(' · ')}` : tracking ? 'HAND DETECTED — CONFIRMING…' : 'SEARCHING FOR HAND'}</div>}
            {cameraOn && <div className="projection-layer" aria-hidden="true">
              <div className="operable-range" />
              {perfReadout && <div className="projected-perf">{perfReadout}</div>}
              {projectedCursor && <>
                <div className="projected-cursor" style={{ left: `${22 + projectedCursor.x * 56}%`, top: `${22 + projectedCursor.y * 56}%` }} />
                <div className="projected-label" style={{ left: `${22 + projectedCursor.x * 56}%`, top: `${22 + projectedCursor.y * 56}%` }}>{gestureMatchName} · {gestureMatchScore}%</div>
              </>}
            </div>}
          </div>
      <section className="panel joint-bone-interface">
        <div className="control-card">
          <div className="control-card-title"><Hand size={17}/><b>Bone / joint node definitions</b></div>
          <p>Each of the 21 nodes is defined by name and bone chain. Select a node, assign its role; definitions persist and the display rings/numbers match this table.</p>
          <div className="joint-grid">
            {NODE_NAMES.map((name, joint) => <button key={joint} type="button" title={name} className={selectedNode === joint ? 'joint-cell on' : 'joint-cell'} onClick={() => setSelectedNode(joint)}>{joint}</button>)}
          </div>
          <div className="mini-status">Node {selectedNode}: <b>{NODE_NAMES[selectedNode]}</b> · chain {selectedNode === 0 ? 'Wrist (palm frame origin)' : ['Thumb','Index','Middle','Ring','Pinky'][Math.floor((selectedNode - 1) / 4)]} · role: {nodeDefinitions[selectedNode] ?? 'unassigned'}</div>
          <div className="shortcut-buttons">
            {['control','anchor','trigger','slider','rest','ignore'].map(role => <button key={role} className="secondary-button" onClick={() => { const next = { ...nodeDefinitions, [selectedNode]: role }; setNodeDefinitions(next); localStorage.setItem('mediagesturemate.nodes.v1', JSON.stringify(next)); }}>Assign: {role}</button>)}
          </div>
          <div className="mini-status">{Object.keys(nodeDefinitions).length}/21 nodes defined.</div>
          <div className="mini-status"><b>Skeleton structure editor</b> — {customBones.length} bones · {21 - removedJoints.length} joints active · {insertedJoints.length} inserted</div>
          <div className="shortcut-buttons">
            <select className="type-test" aria-label="Bone from node" value={boneFrom} onChange={e => setBoneFrom(Number(e.target.value))}>{NODE_NAMES.map((n,i) => <option key={i} value={i}>{i} {n}</option>)}</select>
            <select className="type-test" aria-label="Bone to node" value={boneTo} onChange={e => setBoneTo(Number(e.target.value))}>{NODE_NAMES.map((n,i) => <option key={i} value={i}>{i} {n}</option>)}</select>
          </div>
          <div className="shortcut-buttons">
            <button className="secondary-button" disabled={boneFrom === boneTo || customBones.some(([a,b]) => (a===boneFrom&&b===boneTo)||(a===boneTo&&b===boneFrom))} onClick={() => { const next=[...customBones,[boneFrom,boneTo] as [number,number]]; setCustomBones(next); localStorage.setItem('mediagesturemate.bones.v1', JSON.stringify(next)); }}>Insert bone {boneFrom}–{boneTo}</button>
            <button className="secondary-button" disabled={!customBones.some(([a,b]) => (a===boneFrom&&b===boneTo)||(a===boneTo&&b===boneFrom))} onClick={() => { const next=customBones.filter(([a,b]) => !((a===boneFrom&&b===boneTo)||(a===boneTo&&b===boneFrom))); setCustomBones(next); localStorage.setItem('mediagesturemate.bones.v1', JSON.stringify(next)); }}>Remove bone {boneFrom}–{boneTo}</button>
            <button className="secondary-button" onClick={() => { const next=[...insertedJoints,{id:21+insertedJoints.length,parent:selectedNode,name:`Custom joint on ${NODE_NAMES[selectedNode]}`}]; setInsertedJoints(next); localStorage.setItem('mediagesturemate.insertedJoints.v1', JSON.stringify(next)); }}>Insert joint on node {selectedNode}</button>
            <button className="secondary-button" disabled={removedJoints.includes(selectedNode)} onClick={() => { const next=[...removedJoints,selectedNode]; setRemovedJoints(next); localStorage.setItem('mediagesturemate.removedJoints.v1', JSON.stringify(next)); }}>Remove joint {selectedNode}</button>
            <button className="secondary-button" disabled={!removedJoints.includes(selectedNode)} onClick={() => { const next=removedJoints.filter(j=>j!==selectedNode); setRemovedJoints(next); localStorage.setItem('mediagesturemate.removedJoints.v1', JSON.stringify(next)); }}>Restore joint {selectedNode}</button>
            <button className="secondary-button" onClick={() => { setCustomBones(BONES); setRemovedJoints([]); setInsertedJoints([]); localStorage.removeItem('mediagesturemate.bones.v1'); localStorage.removeItem('mediagesturemate.removedJoints.v1'); localStorage.removeItem('mediagesturemate.insertedJoints.v1'); }}>Reset skeleton</button>
          </div>
          {insertedJoints.map(j => <div className="mini-status" key={j.id}>Inserted joint {j.id}: {j.name} <button className="remove-action" aria-label={`Remove inserted joint ${j.id}`} onClick={() => { const next=insertedJoints.filter(x=>x.id!==j.id); setInsertedJoints(next); localStorage.setItem('mediagesturemate.insertedJoints.v1', JSON.stringify(next)); }}>×</button></div>)}
          {removedJoints.length > 0 && <div className="mini-status">Removed joints: {removedJoints.join(', ')} (hidden on display, excluded from bones)</div>}

        </div>
        <div className="control-card">
          <div className="control-card-title"><Activity size={17}/><b>Recognition forms training</b></div>
          <p>Train the application to recognize named hand forms. Pick a form, hold it steady, capture 15 samples; recognition then matches it live at 82%+. Training is observational while disarmed.</p>
          <div className="shortcut-buttons">
            {['Open palm','Fist','Pinch','Point','Slider pose','Flat swipe-rest'].map(form => <button key={form} className="secondary-button" disabled={!cameraOn || desktopArmed || calibrationActive} onClick={() => { setGestureName(form); setGestureActions([{ type: 'click', button: 'left' }]); }}>{form}</button>)}
          </div>
          <div className="mini-status">Selected form: <b>{gestureName}</b> — then use Start 15-sample calibration above. Saved forms appear in Recognition status with Train +15 to deepen recognition.</div>
          <div className="mini-status">Gesture registry: Open Splay = arm/calibrate · Fore-Thumb Closed O = pinch click/drag · Slider (index+middle) = vertical value · Point (index) = hand-cursor · Fist = rest candidate · Flat swipe = idle REST</div>
          <div className="mini-status">Live structure: {structureReadout}</div>
          <div className="mini-status">{proportionReadout}</div>
          <button onClick={() => { const st = latestStructureRef.current; if (!st) { setProportionReadout('Proportion correction: no hand structure yet — start camera, open palm'); return; } const profile = st.fingers.map(f => ({ name: f.name, boneLengths: f.boneLengths })); localStorage.setItem('mediagesturemate.proportionProfile.v1', JSON.stringify(profile)); setProportionReadout(`Proportion correction: profile saved (${profile.map(f => f.name + ' ' + f.boneLengths.map(n => n.toFixed(2)).join('/')).join(' · ')})`); }}>Save proportion correction profile</button>
          <button className="secondary-button" disabled={!cameraOn || desktopArmed} onClick={captureStillTemplate}>Capture still photo as template origination</button>
          {stillPhoto && <img src={stillPhoto} alt="Captured still-photo template origin" style={{maxWidth:'100%',borderRadius:8,marginTop:8}} />}
          <div className="mini-status">The still is the template's origin: its hand structure seeds recognition for the selected form; Train +15 folds live samples into it.</div>
        </div>
      </section>

          <div className="mini-status">Interface display size: {displayHeight}px — drag the preview's bottom edge or use the slider.</div>
          <input type="range" min={220} max={900} step={10} value={displayHeight} aria-label="Interface display height" onChange={e => setDisplayHeight(Number(e.target.value))} style={{width:'100%'}} />
          <div className="camera-actions"><button className="primary-button" onClick={cameraOn ? stopCamera : startCamera} disabled={modelLoading}>{cameraOn ? <><CameraOff size={16}/> Stop camera</> : <><Camera size={16}/> {modelLoading ? 'Loading tracker…' : 'Start camera'}</>}</button><button className="stop-button" onClick={stopCamera}><CircleStop size={16}/> Privacy pause</button></div>
          {cameraError && <p className="error-message">{cameraError}</p>}
          {!modelReady && <p className="fine-print">First launch downloads the hand-tracking model and runtime. Camera video is processed in this app and is not uploaded or recorded.</p>}
        </div>
        <div className="right-column">
          <div className="panel metrics-panel"><div className="panel-head"><div><span className="panel-kicker">TRACKING STATUS</span><h3>Live diagnostics</h3></div><button className="secondary-button" onClick={startTour}>Start tour</button></div><div className="metric-row"><div><span>Hand detected</span><b>{tracking ? 'Yes' : 'No'}</b></div><div><span>Landmarks</span><b>{landmarkCount} <small>/ 21</small></b></div></div><div className="mini-status">Hand structure: {structureReadout}</div><div className="mini-status">{loopDiagnostics}</div><div className="mini-status">Model: {modelReady ? `ready (${delegateUsed} delegate)` : modelLoading ? 'loading bundled model…' : 'not loaded — start camera'}</div><div className="confidence"><div><span>Handedness confidence</span><b>{confidence}%</b></div><div className="meter"><i style={{width: `${confidence}%`}}/></div></div><div className="model-status"><span className={`dot ${modelReady ? 'good' : ''}`}/>{modelReady ? 'Hand tracking model ready' : modelLoading ? 'Loading model…' : 'Model not loaded'}</div></div>
          <div className="panel safety-panel"><div className="safety-icon"><ShieldCheck size={19}/></div><div><h3>Execution safeguard</h3><p>Desktop actions are unavailable until you explicitly arm them. Recognition and execution are separate. Emergency Stop disarms all MediaGestureMate actions.</p><span className="safe-label">DEFAULT STATE: DISARMED</span></div></div>
          <div className="panel next-panel"><span className="panel-kicker">SUPPORTED IN THIS BUILD</span><h3>Windows input bridge</h3><p>Pointer positioning, left/right/middle click, bounded scrolling, approved keyboard shortcuts, text entry, window switching, and media keys.</p><div className="progress-line"><i style={{width:'55%'}}/></div><small>UI Automation and drag-and-drop remain future work.</small></div>
        </div>
      </section>
      <SectionBoundary name="Gesture builder"><section className="panel gesture-builder-panel" id="region-recognition">
        <div className="panel-head"><div><span className="panel-kicker">CALIBRATE · MAP · EXECUTE</span><h3>Gesture definitions and action sequences</h3></div><div className="status"><i/>{gestureDefinitions.length} SAVED</div></div>
        <div className="mini-status">Integrated accessibility modules retrieved: dynamic control · pinch drag-and-drop · vertical slider gesture · hovering keyboard · non-aggressive guard · ASL/video guard · swipe idle-REST. Sections are isolated — a fault in one reports in place and cannot block the others.</div>
        <p className="control-intro">Create a named hand pose, collect 15 calibration samples, and attach up to five actions. When desktop control is armed, holding a recognized pose above the match threshold for 850 ms runs its sequence automatically.</p>
        <div className="gesture-builder-grid">
          <div className="control-card">
            <div className="control-card-title"><Hand size={17}/><b>1 · Define the pose</b></div>
            <input className="type-test" aria-label="Gesture name" maxLength={40} value={gestureName} onChange={event => setGestureName(event.target.value)} placeholder="Name this gesture" />
            <div className="action-sequence">
              <b>Action sequence ({gestureActions.length}/5)</b>
              {gestureActions.length === 0 && <span className="mini-status">Add at least one action.</span>}
              {gestureActions.map((action, index) => <div className="sequence-item" key={`${index}-${action.type}`}><span>{index + 1}. {describeAction(action)}</span><button className="remove-action" onClick={() => removeGestureAction(index)} aria-label={`Remove action ${index + 1}`}>×</button></div>)}
            </div>
            <div className="action-adder"><select className="type-test" value={actionPreset} onChange={event => setActionPreset(event.target.value)} aria-label="Action to add">
              <option value="left_click">Left click</option><option value="right_click">Right click</option><option value="double_click">Double click</option><option value="scroll_down">Scroll down</option><option value="scroll_up">Scroll up</option><option value="alt_tab">Alt + Tab</option><option value="show_desktop">Show desktop</option><option value="play_pause">Play / Pause</option><option value="type_text">Type the text above</option>
            </select><button className="secondary-button" disabled={gestureActions.length >= 5} onClick={addGestureAction}>Add action</button></div>
            <div className="action-sequence">
              <b>Bone/joint combination for this calibration ({selectedJoints.length}/21 joints)</b>
              <div className="joint-groups">
                {JOINT_GROUPS.map(group => {
                  const allOn = group.joints.every(j => selectedJoints.includes(j));
                  return <button key={group.name} type="button" className={allOn ? 'joint-chip on' : 'joint-chip'} onClick={() => setSelectedJoints(prev => allOn ? prev.filter(j => !group.joints.includes(j)) : [...new Set([...prev, ...group.joints])].sort((a, b) => a - b))}>{group.name}</button>;
                })}
                <button type="button" className="joint-chip" onClick={() => setSelectedJoints(Array.from({ length: 21 }, (_, i) => i))}>All</button>
              </div>
              <div className="joint-grid">
                {Array.from({ length: 21 }, (_, joint) => <button key={joint} type="button" title={`Joint ${joint}`} className={selectedJoints.includes(joint) ? 'joint-cell on' : 'joint-cell'} onClick={() => setSelectedJoints(prev => prev.includes(joint) ? prev.filter(j => j !== joint) : [...prev, joint].sort((a, b) => a - b))}>{joint}</button>)}
              </div>
              <span className="mini-status">Only the assigned joints define this pose — fewer joints, faster and more specific recognition. Minimum 2.</span>
            </div>
            <button className="primary-button" disabled={!cameraOn || desktopArmed || calibrationActive || gestureActions.length === 0 || !gestureName.trim() || selectedJoints.length < 2} onClick={beginCalibration}>{calibrationActive ? `Calibrating ${calibrationCount}/15…` : 'Start 15-sample calibration'}</button>
            {calibrationActive && <button className="stop-button" onClick={cancelCalibration}>Cancel calibration</button>}
            <div className="mini-status">{calibrationActive ? `Captured ${calibrationCount} of 15 samples. Hold the same pose steady.` : 'Calibration is observational; it cannot execute actions.'}</div>
          </div>
          <div className="control-card">
            <div className="control-card-title"><Activity size={17}/><b>2 · Recognition status</b></div><div className="mini-status">Region 2 population: pose definition, bone/joint combination, 15-sample calibration, still-photo origination (Region 1), saved forms library, Train +15 progressive training, live match readout.</div>
            <p>Matching uses the calibrated 21-point hand structure. The match threshold is 82%; the hand detector must also report at least 78% confidence.</p>
            <div className="recognition-readout"><b>{gestureMatchName}</b><span>{gestureMatchScore}% match</span></div>
            <div className="meter"><i style={{ width: `${gestureMatchScore}%` }}/></div>
            <div className="mini-status">Automatic execution: {desktopArmed ? 'armed for recognized gestures' : 'disarmed — recognition only'}</div>
            <div className="mini-status">Tracking-loss break: active. Losing the hand or confidence cancels a pending sequence.</div>
            <div className="gesture-library-list">
              {gestureDefinitions.length === 0 && <span className="empty-library">No calibrated gestures saved yet.</span>}
              {gestureDefinitions.map(definition => <div className="saved-gesture" key={definition.id}><label><input type="checkbox" checked={definition.enabled} onChange={event => toggleGestureEnabled(definition.id, event.target.checked)} /><span><b>{definition.name}</b><small>{definition.actions.map(describeAction).join(' → ')} · {definition.joints ? `${definition.joints.length} joints assigned` : 'full 21-joint structure'} · {definition.sampleCount ?? 15} samples</small></span></label><button className="secondary-button" disabled={!cameraOn || desktopArmed || calibrationActive} onClick={() => beginTraining(definition)}>Train +15</button><button className="remove-action" onClick={() => deleteGesture(definition.id)} aria-label={`Delete ${definition.name}`}>×</button></div>)}
            </div>
          </div>
        </div>
      </section></SectionBoundary>


      <SectionBoundary name="Gesture shortcuts"><section className="panel gesture-builder-panel" id="region-shortcuts" data-tour="bindings">
        <div className="panel-head"><div><span className="panel-kicker">DEFINE · BIND · FIRE</span><h3>Gesture shortcut bindings</h3></div><div className="status"><i/>{shortcutBindings.length} BOUND</div></div>
        <p className="control-intro">Define a gesture above (recognition form preset, 15-sample calibration, or still-photo template), then bind it here to one desktop action. Bindings ship empty — nothing is pre-bound. A matched gesture fires its bound action once per recognition, only while desktop control is armed; middle-finger, ASL/video, resting, and physical-mouse guards still apply.</p>
        <div className="gesture-builder-grid">
          <div className="control-card">
            <div className="control-card-title"><Hand size={17}/><b>1 · Gesture</b></div>
            <div className="shortcut-buttons">
              {['Open palm','Fist','Pinch','Point','Slider pose','Flat swipe-rest'].map(form => <button key={form} className="secondary-button" disabled={!cameraOn || desktopArmed || calibrationActive} onClick={() => { setGestureName(form); setGestureActions([{ type: 'click', button: 'left' }]); setDesktopMessage(`Form "${form}" selected — capture it with Start 15-sample calibration or Capture still photo in Region 1/2, then bind it here.`); }}>{form}</button>)}
            </div>
            <select className="type-test" aria-label="Defined gesture to bind" value={bindingGestureId} onChange={event => setBindingGestureId(event.target.value)}>
              <option value="">Select a defined gesture…</option>
              {gestureDefinitions.map(definition => <option key={definition.id} value={definition.id}>{definition.name} ({definition.sampleCount ?? 15} samples)</option>)}
            </select>
            {gestureDefinitions.length === 0 && <span className="mini-status">No defined gestures yet — calibrate one first; it will appear here.</span>}
            <div className="control-card-title"><Keyboard size={17}/><b>2 · Action / shortcut</b></div>
            <select className="type-test" aria-label="Action to bind" value={bindingActionId} onChange={event => setBindingActionId(event.target.value)}>
              {BINDING_ACTIONS.map(entry => <option key={entry.id} value={entry.id}>{entry.label}</option>)}
            </select>
            <button className="primary-button" disabled={!bindingGestureId} onClick={() => {
              persistBindings([...shortcutBindings, { id: `binding-${Date.now()}`, gestureId: bindingGestureId, actionId: bindingActionId, enabled: true, createdAt: Date.now() }]);
              setDesktopMessage('Shortcut binding added. Arm desktop control and hold the gesture to fire it.');
            }}>Add binding</button>
            <div className="mini-status">Last fired: {lastFiredBinding?.text ?? 'none yet'}</div>
            {lastFiredBinding && <button className="secondary-button" onClick={() => { adaptSensitivity(lastFiredBinding.gestureId, 'correction'); setDesktopMessage('Correction recorded: that gesture now needs a closer match (threshold raised).'); }}>That firing was wrong — raise its threshold</button>}
          </div>
          <div className="control-card" data-tour="sensitivity">
            <div className="control-card-title"><Activity size={17}/><b>Bindings + adaptive sensitivity</b></div>
            <div className="gesture-library-list">
              {shortcutBindings.length === 0 && <span className="empty-library">No bindings yet. Example of the kind of interactivity: define a flat-palm form, bind it to Home Page — only if you choose to.</span>}
              {shortcutBindings.map(binding => {
                const gesture = gestureDefinitions.find(d => d.id === binding.gestureId);
                return <div className="saved-gesture" key={binding.id}>
                  <label><input type="checkbox" checked={binding.enabled} onChange={event => persistBindings(shortcutBindings.map(b => b.id === binding.id ? { ...b, enabled: event.target.checked } : b))} />
                  <span><b>{gesture?.name ?? '(gesture deleted)'}</b><small>fires once per recognition while armed</small></span></label>
                  <select className="type-test" aria-label="Bound action" value={binding.actionId} onChange={event => persistBindings(shortcutBindings.map(b => b.id === binding.id ? { ...b, actionId: event.target.value } : b))}>
                    {BINDING_ACTIONS.map(entry => <option key={entry.id} value={entry.id}>{entry.label}</option>)}
                  </select>
                  <button className="remove-action" aria-label="Delete binding" onClick={() => persistBindings(shortcutBindings.filter(b => b.id !== binding.id))}>×</button>
                </div>;
              })}
            </div>
            {gestureDefinitions.length > 0 && <div>
              <div className="mini-status">Gesture-hold duration for all gestures: {globalHoldMs === 0 ? '0 ms — immediate trigger' : `${globalHoldMs} ms hold before trigger`}</div>
              <input type="range" min={HOLD_MIN_MS} max={HOLD_MAX_MS} step={50} value={globalHoldMs} aria-label="Gesture-hold duration for all gestures" style={{ width: '100%' }}
                onChange={event => setGlobalHoldMs(Number(event.target.value))} />
              <button className="secondary-button" onClick={() => {
                const next = { ...sensitivity };
                for (const definition of gestureDefinitions) {
                  const current = next[definition.id] ?? { threshold: SENSITIVITY_DEFAULT, successes: 0, corrections: 0 };
                  next[definition.id] = { ...current, holdMs: globalHoldMs };
                }
                persistSensitivity(next);
                setDesktopMessage(globalHoldMs === 0 ? 'Hold duration set to immediate (0 ms) for all gestures.' : `Hold duration set to ${globalHoldMs} ms for all gestures.`);
              }}>Apply hold duration to all gestures</button>
            </div>}
            {gestureDefinitions.map(definition => {
              const sens = sensitivity[definition.id] ?? { threshold: SENSITIVITY_DEFAULT, successes: 0, corrections: 0 };
              const effective = effectiveThreshold(definition, sensitivity);
              const hold = effectiveHoldMs(definition, sensitivity);
              return <div key={definition.id}>
                <div className="mini-status">{definition.name}: threshold {Math.round(sens.threshold * 100)}% · effective {Math.round(effective * 100)}% · {definition.sampleCount ?? 15} samples · {sens.successes} confirmed · {sens.corrections} corrections · hold {hold === 0 ? '0 ms (immediate)' : `${hold} ms`}</div>
                <input type="range" min={65} max={95} step={1} value={Math.round(sens.threshold * 100)} aria-label={`Sensitivity threshold for ${definition.name}`} style={{ width: '100%' }}
                  onChange={event => persistSensitivity({ ...sensitivity, [definition.id]: { ...sens, threshold: Number(event.target.value) / 100 } })} />
                <div className="mini-status">Hold duration — {definition.name}: {hold === 0 ? 'immediate trigger on first match' : `match continuously for ${hold} ms, then trigger`}</div>
                <input type="range" min={HOLD_MIN_MS} max={HOLD_MAX_MS} step={50} value={hold} aria-label={`Gesture-hold duration for ${definition.name}`} style={{ width: '100%' }}
                  onChange={event => persistSensitivity({ ...sensitivity, [definition.id]: { ...sens, holdMs: Number(event.target.value) } })} />
                <button className="secondary-button" onClick={() => { const next = { ...sensitivity }; delete next[definition.id]; persistSensitivity(next); }}>Reset sensitivity + hold: {definition.name}</button>
              </div>;
            })}
            <div className="mini-status">Sensitivity learns from use, bounded 65–95%: confirmed firing lowers the threshold slightly, a correction raises it, and each extra 15 training samples lowers the effective threshold (max −5%). Slider overrides the stored value. Hold duration: 0 ms triggers immediately on the first match frame; higher values require the pose to match continuously for that long before firing (default is each gesture's built-in hold; reset restores it). Cooldown and guards are unchanged.</div>
          </div>
        </div>
      </section></SectionBoundary>

      <SectionBoundary name="Desktop control + accessibility"><section className="panel desktop-panel" id="region-accessibility">
        <div className="panel-head"><div><span className="panel-kicker">NATIVE WINDOWS ACCESSIBILITY</span><h3>Desktop control</h3></div><div className={`status ${desktopArmed ? 'on' : ''}`}><i/>{desktopArmed ? 'ARMED' : 'DISARMED'}</div></div>
        <p className="control-intro">Arm only when you are ready for MediaGestureMate to affect other Windows applications. Start with manual tests; enable hand-driven pointer and pinch-click separately.</p>
        <div className="control-toolbar" data-tour="arm">
          <button className={desktopArmed ? 'stop-button' : 'primary-button'} onClick={toggleDesktopArm} disabled={appInfo !== null && !appInfo.desktop_control_available}><Power size={15}/>{desktopArmed ? 'Disarm desktop control' : 'Arm desktop control'}</button>
          <button className="emergency-button" onClick={stopDesktopControl}><ShieldAlert size={15}/> Emergency Stop</button>
          <span className={`armed-indicator ${desktopArmed ? 'active' : ''}`}>{desktopArmed ? 'Native input enabled' : 'No desktop input will be sent'}</span>
        </div>
        <div className={`mouse-break-panel ${physicalMouseBreakActive ? 'triggered' : ''}`} data-tour="guards">
          <div><b>Physical mouse takeover</b><p>When enabled, moving or clicking your real mouse immediately pauses gesture-generated pointer and action sequences. Your physical mouse remains usable. This gives you manual control when a calibrated gesture is missed or behaves unexpectedly. It does not guess or execute the missed command for you.</p><label className="toggle-row"><input type="checkbox" checked={physicalMouseBreakEnabled} onChange={event => togglePhysicalMouseBreak(event.target.checked)} /> Enable physical-mouse break</label></div>
          <div className="mouse-break-actions"><span className="mini-status">{physicalMouseBreakActive ? 'MANUAL OVERRIDE ACTIVE · HAND CONTROL PAUSED' : physicalMouseBreakEnabled ? 'MONITORING PHYSICAL MOUSE' : 'PHYSICAL OVERRIDE OFF'}</span><button className="secondary-button" disabled={!physicalMouseBreakActive} onClick={resumeGestureControl}>Resume hand control</button></div>
        </div>
        <div className="control-grid">
          <div className="control-card" data-tour="cursor">
            <div className="mini-status">Region 3 population: hand cursor (dynamic control), pinch click/drag-and-drop, vertical slider gesture, hovering keyboard, media controls, non-aggressive + ASL/video guards, swipe idle-REST.</div><div className="control-card-title"><MousePointer2 size={17}/><b>Hand cursor</b></div>
            <p>Move your palm through the camera preview to move the Windows pointer. Requires a detected hand and 78% handedness confidence.</p>
            <button className="secondary-button" disabled={!cameraOn} onClick={() => { setPointerFollow(v => !v); setPointerStatus(pointerFollow ? 'Hand cursor off.' : desktopArmed ? 'Hand cursor enabled — hold your palm toward the camera.' : 'Hand cursor enabled but desktop control is not armed — arm it to move the Windows pointer.'); }}>{pointerFollow ? 'Pause hand cursor' : 'Enable hand cursor'}</button>
            <div className="mini-status">{pointerStatus}</div>
            <button className="secondary-button" data-tour="dual" disabled={!cameraOn} onClick={toggleDualPointers}>{dualPointers ? 'Disable dual pointers (overlay)' : 'Enable dual pointers (overlay)'}</button>
            <div className="mini-status">Second-hand mode: {secondMode === 'touch' ? 'touch injection' : secondMode === 'fallback' ? 'overlay + click fallback' : 'not yet determined — enable dual pointers, arm, show second hand'}</div>
            <div className="mini-status">{calibStatus}</div>
            {calibCorner === null
              ? <button className="secondary-button" disabled={!cameraOn} onClick={() => { calibPartialRef.current = {}; calibCornerRef.current = 0; setCalibCorner(0); setCalibStatus('Move your palm to the top-left corner of the screen and capture.'); }}>Calibrate engagement area</button>
              : <><button className="secondary-button" onClick={captureEngagementCorner}>Capture {ENGAGEMENT_CORNERS[calibCorner]} corner</button>
                 <button className="secondary-button" onClick={resetEngagementArea}>Cancel calibration</button></>}
            {engagementQuad && calibCorner === null && <button className="secondary-button" onClick={resetEngagementArea}>Reset engagement area to default</button>}
            <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_click', {button:'left', double:false})}>Test left click</button>
            <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_click', {button:'right', double:false})}>Test right click</button>
            <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_scroll', {steps:-2})}>Scroll up</button>
            <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_scroll', {steps:2})}>Scroll down</button>
          </div>
          <div className="control-card" data-tour="pinch">
            <div className="control-card-title"><Hand size={17}/><b>Pinch gesture</b></div>
            <p>Hold thumb and index fingertip together for 550 ms to issue one left click. Release before another click can register.</p>
            <button className="secondary-button" disabled={!desktopArmed || !cameraOn} onClick={() => { setPinchClickEnabled(v => !v); pinchStartedAt.current = null; pinchFired.current = false; }}>{pinchClickEnabled ? 'Disable pinch-click' : 'Enable pinch-click'}</button>
            <div className="mini-status">{pinchClickEnabled ? 'Pinch enabled: tap = click, hold = drag, release = drop' : 'Pinch disabled'}</div>
            <div className="mini-status">{sliderReadout}</div>
            <div className="mini-status">Input device: this PC's camera only. Phone/video hands are not interface input.</div>
            <button className="secondary-button" onClick={() => setAslGuard(v => !v)}>{aslGuard ? 'ASL/video guard ON — gestures paused' : 'Enable ASL/video guard'}</button>
            <button className="secondary-button" data-tour="keyboard" onClick={toggleKeyboardOverlay}>{keyboardOverlay ? 'Hide hovering keyboard' : 'Show hovering keyboard'}</button>
            <button className="secondary-button" onClick={toggleKeyboardDwell}>{keyboardDwell ? 'Keyboard dwell select ON (600 ms hover)' : 'Enable keyboard dwell select (600 ms hover)'}</button>
            <button className="secondary-button" onClick={toggleKeyboardGlide}>{keyboardGlide ? 'Glide-typing ON (pinch-drag letters, release to type)' : 'Enable glide-typing (pinch-drag letters, release to type)'}</button>
            <div className="mini-status">Glide-typing {keyboardGlide ? 'on' : 'off'}: pinch down on a letter key, drag across the word's letters (trail shows on the overlay), release pinch to type the traced letters as one word into the active text field. Literal traced letters only — no dictionary, no autocorrect, no automatic space. While glide is on, pinch does not select single keys and dwell select is disabled; either hand can glide, one glide at a time.</div>
            <label className="toggle-row">Keyboard opacity {keyboardOpacity}% (translucent — see through it while typing)
              <input type="range" min={20} max={90} step={5} value={keyboardOpacity} onChange={e => changeKeyboardOpacity(Number(e.target.value))} />
            </label>
            <div className="mini-status">Hovering keyboard: {keyboardOverlay ? 'visible on overlay (bottom of screen)' : 'hidden'} · last key: {lastKeyboardKey} · desktop control {desktopArmed ? 'armed' : 'NOT armed — keys will not type'}. Hover a key with either hand marker and pinch to select; the overlay never takes focus, so pressed keys feed whichever text field is actively selected in the foreground app. If no field is focused, keystrokes go to the foreground app generally.</div>
          </div>
          <div className="control-card">
            <div className="control-card-title"><Keyboard size={17}/><b>Keyboard and windows</b></div>
            <p>Use an explicit, restricted shortcut list. Text entry is limited to 280 characters per action.</p>
            <div className="shortcut-buttons">
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'alt_tab'})}>Alt + Tab</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'task_view'})}>Task View</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'show_desktop'})}>Show desktop</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'maximize_window'})}>Maximize</button>
            </div>
            <input className="type-test" aria-label="Text to type" maxLength={280} value={textToType} onChange={e => setTextToType(e.target.value)} placeholder="Test text to type into the focused app" />
            <button className="secondary-button" disabled={!desktopArmed || !textToType.trim()} onClick={() => runDesktopAction('desktop_type_text', {text:textToType})}>Type into active app</button>
          </div>
          <div className="control-card">
            <div className="control-card-title"><Volume2 size={17}/><b>Media controls</b></div>
            <p>Send standard Windows media key events to the current media session.</p>
            <div className="shortcut-buttons">
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'volume_down'})}>Volume −</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'volume_up'})}>Volume +</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'mute'})}>Mute</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'play_pause'})}>Play / Pause</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'previous_track'})}>Previous</button>
              <button className="secondary-button" disabled={!desktopArmed} onClick={() => runDesktopAction('desktop_shortcut', {action:'next_track'})}>Next</button>
            </div>
          </div>
        </div>
        <div className="desktop-message" role="status" data-tour="readouts">{desktopMessage}</div>
        <p className="control-warning">Safety note: this uses documented Windows input simulation. Windows may block input to elevated applications or secure screens. Test first in an unsaved document or a harmless window. This preview does not yet provide full UI Automation, drag-and-drop, system tray, or a global emergency hotkey.</p>
      </section></SectionBoundary>
      {tourOpen && tourPaused && <div className="tour-chip" role="status"><span>Tour paused at step {tourStep + 1} of {TOUR_STEPS.length}</span><button className="primary-button" onClick={resumeTour}>Resume tour</button><button className="secondary-button" aria-label="Exit tour" onClick={() => endTour('skipped')}>✕ Exit</button></div>}
      {tourOpen && !tourPaused && (() => {
        const step = TOUR_STEPS[tourStep];
        const checks: (boolean | null)[] = [null, cameraOn, confirmedHands.length > 0 || tracking, desktopArmed, pointerFollow, tourPinchSeen, dualPointers, shortcutBindings.length > 0, null, keyboardOverlay, null, null];
        const done = checks[tourStep];
        return <div className="tour-card" role="dialog" aria-modal="false" aria-label={`Guided tour step ${tourStep + 1} of ${TOUR_STEPS.length}: ${step.title}`}>
          <button className="tour-close" aria-label="Exit tour" title="Exit tour" onClick={() => endTour('skipped')}>✕</button>
          <div className="panel-kicker">GUIDED TOUR · STEP {tourStep + 1} OF {TOUR_STEPS.length}</div>
          <h3>{step.title}</h3>
          <p>{step.body}</p>
          <p className="tour-free">You can skip this step, pause, or exit anytime — nothing here is required, and the app keeps working while the tour is open.</p>
          {step.check && <div className={`tour-check ${done ? 'done' : ''}`} role="status">{done ? `✓ Done — ${step.check}` : `Try it: ${step.check} (optional — Next always works)`}</div>}
          <div className="tour-progress" aria-hidden="true"><i style={{ width: `${((tourStep + 1) / TOUR_STEPS.length) * 100}%` }}/></div>
          <div className="tour-actions">
            <button className="secondary-button" disabled={tourStep === 0} onClick={() => goTourStep(tourStep - 1)}>Back</button>
            <button className="secondary-button" onClick={pauseTour}>Pause tour</button>
            <button className="secondary-button" onClick={() => endTour('skipped')}>Skip tour</button>
            {tourStep < TOUR_STEPS.length - 1
              ? <button className="primary-button" onClick={() => goTourStep(tourStep + 1)}>Next</button>
              : <button className="primary-button" onClick={() => endTour('completed')}>Finish tour</button>}
          </div>
        </div>;
      })()}
      <footer><span>{appInfo?.name ?? 'MediaGestureMate'} v{appInfo?.version ?? '0.2.0'}</span><span>Target: {appInfo?.platform_target ?? 'Windows 10 64-bit'} · {appInfo?.status ?? 'foundation'}</span></footer>
    </main>
  </div>;
}
