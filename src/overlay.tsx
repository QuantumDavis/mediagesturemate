import { useEffect, useState } from 'react';
import { listen } from '@tauri-apps/api/event';

// Build 28 dual-pointer overlay: transparent, always-on-top, click-through
// fullscreen window (see tauri.conf.json "overlay" window). The main window
// emits 'dual-pointers' at pointer-update rate with one marker per tracked
// hand in full-display 0-1 coordinates. This page only draws; it never
// receives input (ignore-cursor-events is set natively).
type Marker = {
  side: string;        // 'L' | 'R' from MediaPipe handedness
  x: number; y: number; // 0-1 across the full display
  pinch: boolean;
  primary: boolean;    // drives the real Windows pointer
  resting: boolean;
};

const SIDE_COLORS: Record<string, string> = { L: '#4bd6b0', R: '#ffd21f' };

export default function Overlay() {
  const [markers, setMarkers] = useState<Marker[]>([]);

  useEffect(() => {
    // style.css paints an opaque app background; the overlay must not.
    document.documentElement.style.background = 'transparent';
    document.body.style.background = 'transparent';
    document.body.style.minWidth = '0';
    document.body.style.overflow = 'hidden';
    let unlisten: (() => void) | undefined;
    listen<{ markers: Marker[] }>('dual-pointers', event => {
      setMarkers(Array.isArray(event.payload?.markers) ? event.payload.markers : []);
    }).then(fn => { unlisten = fn; }).catch(() => undefined);
    return () => { unlisten?.(); };
  }, []);

  return (
    <div style={{ position: 'fixed', inset: 0, pointerEvents: 'none', background: 'transparent' }}>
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
