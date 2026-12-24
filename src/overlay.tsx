import { useEffect, useRef, useState } from 'react';
import { emit, listen } from '@tauri-apps/api/event';

// Build 28 dual-pointer overlay: transparent, always-on-top, click-through,
// non-activating fullscreen window (see tauri.conf.json "overlay" window +
// Rust WS_EX_NOACTIVATE). The main window emits 'dual-pointers' at
// pointer-update rate with one marker per tracked hand in full-display 0-1
// coordinates, plus hovering-keyboard state. This page never receives OS
// input (ignore-cursor-events + WS_EX_TRANSPARENT); keyboard interaction is
// hit-tested here from hand-marker positions: hover highlights the key
// under either hand, pinch selects it, optional 600 ms dwell selects too.
// Selections emit 'overlay-key' to the main window, which types them into
// the focused app (this window never takes focus, so focus stays there).
type Marker = {
  side: string;        // 'L' | 'R' from MediaPipe handedness
  x: number; y: number; // 0-1 across the full display
  pinch: boolean;
  primary: boolean;    // drives the real Windows pointer
  resting: boolean;
};
type KeyboardState = { visible: boolean; dwell: boolean; opacity?: number; glide?: boolean }; // opacity 0.2-0.9, keyboard panel only; glide = glide-typing

const SIDE_COLORS: Record<string, string> = { L: '#4bd6b0', R: '#ffd21f' };
const DWELL_MS = 600;

// Panel rect in full-display 0-1 coords. MUST match KEYBOARD_PANEL in
// App.tsx (main suppresses pointer/touch clicks over this rect).
const KEYBOARD_PANEL = { left: 0.14, top: 0.60, right: 0.86, bottom: 0.97 };

type KeyDef = {
  id: string; label: string;
  text?: string;   // typed via desktop_type_text (case applied for letters)
  action?: string; // desktop_shortcut action name
  // Panel-relative rect, 0-1 within KEYBOARD_PANEL.
  x: number; y: number; w: number; h: number;
};
const ROW_H = 0.25;
function letterRow(letters: string, row: number, x0: number, keyW: number): KeyDef[] {
  return letters.split('').map((letter, i) => ({
    id: letter, label: letter, text: letter.toLowerCase(),
    x: x0 + i * keyW, y: row * ROW_H, w: keyW, h: ROW_H,
  }));
}
const KEYS: KeyDef[] = [
  ...letterRow('QWERTYUIOP', 0, 0, 0.1),
  ...letterRow('ASDFGHJKL', 1, 0.02, 0.095),
  { id: 'enter', label: 'Enter', action: 'enter', x: 0.875, y: ROW_H, w: 0.125, h: ROW_H },
  { id: 'shift', label: 'Shift', x: 0, y: 2 * ROW_H, w: 0.14, h: ROW_H },
  ...letterRow('ZXCVBNM', 2, 0.14, 0.095),
  { id: 'backspace', label: '⌫', action: 'backspace', x: 0.805, y: 2 * ROW_H, w: 0.195, h: ROW_H },
  { id: 'space', label: 'Space', action: 'space', x: 0.22, y: 3 * ROW_H, w: 0.56, h: ROW_H },
];

// Glide-typing (Christian, Dec 23): pinch down on a letter starts a glide,
// the marker path is traced, letters passed over are recorded in sequence
// (consecutive duplicates removed; entry requires the marker inside the
// key's inner 70% so brushing a key edge does not record it), pinch release
// types the traced letters as one word. Literal letters only — no
// dictionary, no autocorrect, no trailing space.
type GlideState = {
  side: string;
  points: { x: number; y: number }[];
  letters: string[];
  lastKeyId: string | null;
};
function glideKeyAt(marker: Marker): KeyDef | null {
  const px = (marker.x - KEYBOARD_PANEL.left) / (KEYBOARD_PANEL.right - KEYBOARD_PANEL.left);
  const py = (marker.y - KEYBOARD_PANEL.top) / (KEYBOARD_PANEL.bottom - KEYBOARD_PANEL.top);
  if (px < 0 || px > 1 || py < 0 || py > 1) return null;
  const key = KEYS.find(k => k.text
    && px >= k.x + k.w * 0.15 && px < k.x + k.w * 0.85
    && py >= k.y + k.h * 0.15 && py < k.y + k.h * 0.85);
  return key ?? null;
}

function keyAt(marker: Marker): KeyDef | null {
  const px = (marker.x - KEYBOARD_PANEL.left) / (KEYBOARD_PANEL.right - KEYBOARD_PANEL.left);
  const py = (marker.y - KEYBOARD_PANEL.top) / (KEYBOARD_PANEL.bottom - KEYBOARD_PANEL.top);
  if (px < 0 || px > 1 || py < 0 || py > 1) return null;
  return KEYS.find(k => px >= k.x && px < k.x + k.w && py >= k.y && py < k.y + k.h) ?? null;
}

export default function Overlay() {
  const [markers, setMarkers] = useState<Marker[]>([]);
  const [keyboard, setKeyboard] = useState<KeyboardState>({ visible: false, dwell: false, opacity: 0.5, glide: false });
  const [glideView, setGlideView] = useState<GlideState | null>(null);
  const glideRef = useRef<GlideState | null>(null);
  const [shift, setShift] = useState(false);
  const shiftRef = useRef(false);
  const keyboardRef = useRef(keyboard);
  keyboardRef.current = keyboard;
  // Per-side interaction state: previous pinch (edge detect) and dwell timer.
  const prevPinchRef = useRef<Record<string, boolean>>({});
  const dwellRef = useRef<Record<string, { keyId: string; since: number; fired: boolean }>>({});

  useEffect(() => {
    // style.css paints an opaque app background; the overlay must not.
    document.documentElement.style.background = 'transparent';
    document.body.style.background = 'transparent';
    document.body.style.minWidth = '0';
    document.body.style.overflow = 'hidden';
    const unlisteners: (() => void)[] = [];
    const selectKey = (key: KeyDef, via: string) => {
      if (key.id === 'shift') {
        shiftRef.current = !shiftRef.current;
        setShift(shiftRef.current);
        void emit('overlay-key', { key: 'Shift', action: '', via }).catch(() => undefined);
        return;
      }
      const text = key.text
        ? (shiftRef.current ? key.text.toUpperCase() : key.text)
        : key.label;
      void emit('overlay-key', { key: text, action: key.action ?? '', via }).catch(() => undefined);
    };
    listen<{ markers: Marker[]; keyboard?: KeyboardState }>('dual-pointers', event => {
      const next = Array.isArray(event.payload?.markers) ? event.payload.markers : [];
      setMarkers(next);
      if (event.payload?.keyboard) setKeyboard(event.payload.keyboard);
      const kb = event.payload?.keyboard ?? keyboardRef.current;
      if (!kb.visible) {
        prevPinchRef.current = {}; dwellRef.current = {};
        glideRef.current = null; setGlideView(null);
        return;
      }
      const now = performance.now();
      if (kb.glide) {
        // Glide mode: pinch on the keyboard never fires single-key select
        // and dwell is disabled. One glide at a time, either hand.
        const glide = glideRef.current;
        if (glide) {
          const marker = next.find(m => m.side === glide.side && !m.resting);
          if (!marker) {
            // Hand lost mid-glide: cancel, type nothing, clear trail.
            glideRef.current = null; setGlideView(null);
          } else if (!marker.pinch) {
            // Release ends the glide: type the traced letters as a word.
            const word = glide.letters.join('');
            glideRef.current = null; setGlideView(null);
            if (word) void emit('overlay-key', { key: word, action: '', via: 'glide' }).catch(() => undefined);
          } else {
            const last = glide.points[glide.points.length - 1];
            if (!last || Math.hypot(marker.x - last.x, marker.y - last.y) > 0.004) {
              glide.points = [...glide.points.slice(-119), { x: marker.x, y: marker.y }];
            }
            const key = glideKeyAt(marker);
            if (key && key.id !== glide.lastKeyId) {
              glide.lastKeyId = key.id;
              const letter = shiftRef.current ? (key.text ?? '').toUpperCase() : (key.text ?? '');
              // Consecutive duplicates deduped via lastKeyId (same key held
              // records once); leaving and re-entering records again, so
              // double letters work by dipping off the key and back.
              if (letter) glide.letters = [...glide.letters, letter];
            } else if (!key) {
              glide.lastKeyId = null;
            }
            setGlideView({ ...glide });
          }
        } else {
          for (const marker of next) {
            if (marker.resting) continue;
            const wasPinch = prevPinchRef.current[marker.side] ?? false;
            const key = glideKeyAt(marker);
            if (key && marker.pinch && !wasPinch) {
              const letter = shiftRef.current ? (key.text ?? '').toUpperCase() : (key.text ?? '');
              glideRef.current = {
                side: marker.side,
                points: [{ x: marker.x, y: marker.y }],
                letters: letter ? [letter] : [],
                lastKeyId: key.id,
              };
              setGlideView({ ...glideRef.current });
              break;
            }
          }
        }
        for (const marker of next) prevPinchRef.current[marker.side] = marker.pinch;
        return;
      }
      if (glideRef.current) { glideRef.current = null; setGlideView(null); }
      for (const marker of next) {
        if (marker.resting) continue;
        const key = keyAt(marker);
        const wasPinch = prevPinchRef.current[marker.side] ?? false;
        if (key && marker.pinch && !wasPinch) selectKey(key, 'pinch');
        prevPinchRef.current[marker.side] = marker.pinch;
        if (kb.dwell) {
          const dwell = dwellRef.current[marker.side];
          if (!key) { delete dwellRef.current[marker.side]; }
          else if (!dwell || dwell.keyId !== key.id) {
            dwellRef.current[marker.side] = { keyId: key.id, since: now, fired: false };
          } else if (!dwell.fired && now - dwell.since >= DWELL_MS) {
            dwell.fired = true;
            selectKey(key, 'dwell');
          }
        }
      }
    }).then(fn => unlisteners.push(fn)).catch(() => undefined);
    listen<KeyboardState>('overlay-keyboard', event => {
      if (event.payload) {
        setKeyboard(event.payload);
        if (!event.payload.visible || !event.payload.glide) {
          glideRef.current = null; setGlideView(null);
        }
      }
    }).then(fn => unlisteners.push(fn)).catch(() => undefined);
    return () => { unlisteners.forEach(fn => fn()); };
  }, []);

  const hovered = new Map<string, { color: string; pinch: boolean }>(); // keyId -> hand
  if (keyboard.visible) {
    for (const marker of markers) {
      if (marker.resting) continue;
      const key = keyAt(marker);
      if (key) hovered.set(key.id, { color: SIDE_COLORS[marker.side] ?? '#9aa9b5', pinch: marker.pinch });
    }
  }
  // Translucent keyboard ONLY (markers unchanged): panel ~45% and keys
  // ~55% at the 50% default; hover near-opaque, pinch flash full.
  const kbOpacity = Math.max(0.2, Math.min(0.9, keyboard.opacity ?? 0.5));
  const panelAlpha = kbOpacity * 0.9;
  const keyAlpha = Math.min(0.95, kbOpacity * 1.1);

  return (
    <div style={{ position: 'fixed', inset: 0, pointerEvents: 'none', background: 'transparent' }}>
      {keyboard.visible && (
        <div style={{
          position: 'absolute',
          left: `${KEYBOARD_PANEL.left * 100}%`, top: `${KEYBOARD_PANEL.top * 100}%`,
          width: `${(KEYBOARD_PANEL.right - KEYBOARD_PANEL.left) * 100}%`,
          height: `${(KEYBOARD_PANEL.bottom - KEYBOARD_PANEL.top) * 100}%`,
          background: `rgba(18,25,34,${panelAlpha})`, border: '1px solid rgba(41,51,61,0.85)',
          borderRadius: 10, boxShadow: '0 4px 24px rgba(0,0,0,0.35)',
        }}>
          {KEYS.map(key => {
            const hover = hovered.get(key.id);
            const hoverColor = hover?.color;
            const active = key.id === 'shift' && shift;
            const label = key.text && shift ? key.label.toUpperCase() : key.label;
            return (
              <div key={key.id} style={{
                position: 'absolute',
                left: `${key.x * 100}%`, top: `${key.y * 100}%`,
                width: `${key.w * 100}%`, height: `${key.h * 100}%`,
                padding: 3, boxSizing: 'border-box',
              }}>
                <div style={{
                  width: '100%', height: '100%', borderRadius: 6,
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                  font: "600 20px 'Segoe UI'",
                  color: hoverColor || active ? '#0c1017' : '#e8eef2',
                  textShadow: hoverColor || active ? 'none' : '0 1px 3px rgba(0,0,0,0.95)',
                  background: hoverColor
                    ? (hover?.pinch ? hoverColor : `${hoverColor}F2`)
                    : active ? 'rgba(84,210,173,0.9)' : `rgba(21,30,40,${keyAlpha})`,
                  border: `1px solid ${hoverColor ?? 'rgba(41,51,61,0.9)'}`,
                }}>{label}</div>
              </div>
            );
          })}
        </div>
      )}
      {glideView && glideView.points.length > 1 && (
        <svg style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
          viewBox="0 0 100 100" preserveAspectRatio="none">
          {glideView.points.slice(1).map((point, i) => {
            const prev = glideView.points[i];
            const fade = (i + 1) / (glideView.points.length - 1);
            return <line key={i} x1={prev.x * 100} y1={prev.y * 100} x2={point.x * 100} y2={point.y * 100}
              stroke={SIDE_COLORS[glideView.side] ?? '#9aa9b5'} strokeWidth={5}
              strokeLinecap="round" opacity={0.15 + fade * 0.75} vectorEffect="non-scaling-stroke" />;
          })}
        </svg>
      )}
      {glideView && glideView.letters.length > 0 && (
        <div style={{
          position: 'absolute', left: '50%', top: `${(KEYBOARD_PANEL.top - 0.055) * 100}%`,
          transform: 'translateX(-50%)', padding: '4px 14px', borderRadius: 8,
          background: 'rgba(18,25,34,0.85)', border: `1px solid ${SIDE_COLORS[glideView.side] ?? '#9aa9b5'}`,
          font: "700 22px 'Segoe UI'", color: '#e8eef2', letterSpacing: 2,
          textShadow: '0 1px 3px rgba(0,0,0,0.95)',
        }}>{glideView.letters.join('')}</div>
      )}
      {markers.map((marker, index) => {
        const color = SIDE_COLORS[marker.side] ?? '#9aa9b5';
        const size = marker.pinch ? 22 : 30;
        return (
          <div key={`${marker.side}-${index}`} style={{
            position: 'absolute',
            left: `${marker.x * 100}%`, top: `${marker.y * 100}%`,
            transform: 'translate(-50%, -50%)',
            opacity: marker.resting ? 0.35 : 1,
            textAlign: 'center',
          }}>
            <div style={{
              width: size, height: size, margin: '0 auto', borderRadius: '50%',
              border: `3px solid ${color}`,
              background: marker.pinch ? color : 'transparent',
              boxShadow: '0 0 6px rgba(0,0,0,0.85)',
            }} />
            <div style={{
              marginTop: 2, font: "700 13px 'Segoe UI'", color,
              textShadow: '0 1px 3px rgba(0,0,0,0.9)',
            }}>
              {marker.side}{marker.primary ? ' · pointer' : ' · touch'}{marker.resting ? ' RESTING' : ''}
            </div>
          </div>
        );
      })}
    </div>
  );
}
