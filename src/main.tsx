import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import Overlay from './overlay';
import './style.css';

// Build 28: one bundle, two windows. The overlay window loads
// index.html?overlay=1 (tauri.conf.json) and renders only the dual-pointer
// markers; the main window renders the full studio. Chosen over a separate
// overlay.html Vite entry to keep vite.config.ts untouched.
const isOverlay = new URLSearchParams(window.location.search).has('overlay');

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>{isOverlay ? <Overlay /> : <App />}</React.StrictMode>
);
