use std::sync::Mutex;
use tauri::{Manager, State};
use serde::Serialize;

#[derive(Default)]
struct GuardState {
    armed: bool,
}

#[derive(Default)]
struct ControlState {
    guard: Mutex<GuardState>,
}

fn require_armed(state: &State<'_, ControlState>) -> Result<(), String> {
    let guard = state.guard.lock().map_err(|_| "Desktop-control safety lock is unavailable.".to_string())?;
    if !guard.armed {
        return Err("Desktop control is disarmed. Arm it in MediaGestureMate first.".to_string());
    }
    Ok(())
}

#[derive(Serialize)]
struct MouseOverrideStatus {
    enabled: bool,
    active: bool,
    supported: bool,
}

#[tauri::command]
fn app_info() -> serde_json::Value {
    serde_json::json!({
        "name": "MediaGestureMate",
        "version": env!("CARGO_PKG_VERSION"),
        "platform_target": "Windows 10 64-bit",
        "desktop_control_available": cfg!(target_os = "windows"),
        "status": "native-input-preview-with-gesture-sequences"
    })
}

#[tauri::command]
fn set_physical_mouse_override(enabled: bool) -> Result<MouseOverrideStatus, String> {
    #[cfg(target_os = "windows")]
    {
        windows_input::set_physical_mouse_override_enabled(enabled)?;
        return Ok(MouseOverrideStatus {
            enabled: windows_input::physical_mouse_override_enabled(),
            active: windows_input::physical_mouse_override_active(),
            supported: true,
        });
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = enabled;
        Err("Physical mouse override monitoring is supported only on Windows.".to_string())
    }
}

#[tauri::command]
fn physical_mouse_override_status() -> MouseOverrideStatus {
    #[cfg(target_os = "windows")]
    {
        return MouseOverrideStatus {
            enabled: windows_input::physical_mouse_override_enabled(),
            active: windows_input::physical_mouse_override_active(),
            supported: true,
        };
    }
    #[cfg(not(target_os = "windows"))]
    { MouseOverrideStatus { enabled: false, active: false, supported: false } }
}

#[tauri::command]
fn resume_gesture_control() -> Result<MouseOverrideStatus, String> {
    #[cfg(target_os = "windows")]
    {
        windows_input::clear_physical_mouse_override();
        return Ok(MouseOverrideStatus {
            enabled: windows_input::physical_mouse_override_enabled(),
            active: windows_input::physical_mouse_override_active(),
            supported: true,
        });
    }
    #[cfg(not(target_os = "windows"))]
    { Err("Gesture control can be resumed only on Windows.".to_string()) }
}

fn require_gesture_allowed(state: &State<'_, ControlState>) -> Result<(), String> {
    require_armed(state)?;
    #[cfg(target_os = "windows")]
    if windows_input::physical_mouse_override_enabled() && windows_input::physical_mouse_override_active() {
        return Err("Physical mouse override is active. Gesture actions are paused; resume hand control in MediaGestureMate.".to_string());
    }
    Ok(())
}

#[tauri::command]
fn arm_desktop_control(state: State<'_, ControlState>) -> Result<String, String> {
    if !cfg!(target_os = "windows") {
        return Err("Native desktop control is currently supported only on Windows.".to_string());
    }
    let mut guard = state.guard.lock().map_err(|_| "Desktop-control safety lock is unavailable.".to_string())?;
    guard.armed = true;
    Ok("Desktop control armed. Emergency Stop disarms it immediately.".to_string())
}

#[tauri::command]
fn disarm_desktop_control(state: State<'_, ControlState>) -> Result<String, String> {
    let mut guard = state.guard.lock().map_err(|_| "Desktop-control safety lock is unavailable.".to_string())?;
    guard.armed = false;
    Ok("Desktop control disarmed.".to_string())
}

#[tauri::command]
fn emergency_stop(state: State<'_, ControlState>) -> Result<String, String> {
    let mut guard = state.guard.lock().map_err(|_| "Desktop-control safety lock is unavailable.".to_string())?;
    guard.armed = false;
    Ok("Emergency stop engaged. All MediaGestureMate desktop actions are disarmed.".to_string())
}

#[tauri::command]
fn move_pointer(x: f64, y: f64, state: State<'_, ControlState>) -> Result<(), String> {
    require_armed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::move_pointer(x, y); }
    #[cfg(not(target_os = "windows"))]
    { let _ = (x, y); Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn desktop_click(button: String, double: bool, state: State<'_, ControlState>) -> Result<(), String> {
    require_armed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::click(&button, double); }
    #[cfg(not(target_os = "windows"))]
    { let _ = (button, double); Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn desktop_scroll(steps: i32, state: State<'_, ControlState>) -> Result<(), String> {
    require_armed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::scroll(steps); }
    #[cfg(not(target_os = "windows"))]
    { let _ = steps; Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn desktop_shortcut(action: String, state: State<'_, ControlState>) -> Result<(), String> {
    require_armed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::shortcut(&action); }
    #[cfg(not(target_os = "windows"))]
    { let _ = action; Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn desktop_type_text(text: String, state: State<'_, ControlState>) -> Result<(), String> {
    require_armed(&state)?;
    if text.chars().count() > 280 {
        return Err("Text entry is limited to 280 characters per action.".to_string());
    }
    if text.chars().any(|c| c.is_control() && c != '\t') {
        return Err("Text entry does not accept line breaks or control characters.".to_string());
    }
    #[cfg(target_os = "windows")]
    { return windows_input::type_text(&text); }
    #[cfg(not(target_os = "windows"))]
    { let _ = text; Err("Native desktop control is available only on Windows.".to_string()) }
}

// Gesture-originated commands have an additional physical-mouse and tracking-loss
// gate in the frontend. The native layer independently enforces the mouse gate.
#[tauri::command]
fn gesture_move_pointer(x: f64, y: f64, state: State<'_, ControlState>) -> Result<(), String> {
    require_gesture_allowed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::move_pointer(x, y); }
    #[cfg(not(target_os = "windows"))]
    { let _ = (x, y); Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn gesture_click(button: String, double: bool, state: State<'_, ControlState>) -> Result<(), String> {
    require_gesture_allowed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::click(&button, double); }
    #[cfg(not(target_os = "windows"))]
    { let _ = (button, double); Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn gesture_drag(down: bool, state: State<'_, ControlState>) -> Result<(), String> {
    require_gesture_allowed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::drag_phase(down); }
    #[cfg(not(target_os = "windows"))]
    { let _ = down; Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn gesture_scroll(steps: i32, state: State<'_, ControlState>) -> Result<(), String> {
    require_gesture_allowed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::scroll(steps); }
    #[cfg(not(target_os = "windows"))]
    { let _ = steps; Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn gesture_shortcut(action: String, state: State<'_, ControlState>) -> Result<(), String> {
    require_gesture_allowed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::shortcut(&action); }
    #[cfg(not(target_os = "windows"))]
    { let _ = action; Err("Native desktop control is available only on Windows.".to_string()) }
}

#[tauri::command]
fn gesture_type_text(text: String, state: State<'_, ControlState>) -> Result<(), String> {
    require_gesture_allowed(&state)?;
    if text.chars().count() > 280 || text.chars().any(|c| c.is_control() && c != '\t') {
        return Err("Gesture text entry is limited to 280 printable characters.".to_string());
    }
    #[cfg(target_os = "windows")]
    { return windows_input::type_text(&text); }
    #[cfg(not(target_os = "windows"))]
    { let _ = text; Err("Native desktop control is available only on Windows.".to_string()) }
}

// Build 28 dual pointers: overlay window visibility + second-hand point of
// interaction. The overlay window is declared in tauri.conf.json
// (transparent, fullscreen, always-on-top, skip-taskbar, starts hidden);
// click-through is enforced natively here and in setup().
#[tauri::command]
fn set_overlay_visible(app: tauri::AppHandle, visible: bool) -> Result<(), String> {
    let window = app.get_webview_window("overlay")
        .ok_or_else(|| "Overlay window is not available in this build.".to_string())?;
    window.set_ignore_cursor_events(true).map_err(|e| e.to_string())?;
    window.set_always_on_top(true).map_err(|e| e.to_string())?;
    #[cfg(target_os = "windows")]
    windows_input::make_overlay_non_activating();
    if visible { window.show().map_err(|e| e.to_string())?; }
    else { window.hide().map_err(|e| e.to_string())?; }
    Ok(())
}

/// Second-hand interaction. Returns "touch" when Windows touch injection
/// accepted the contact, "fallback" when touch injection is unavailable on
/// this machine (frontend then clicks at the overlay marker point and the
/// UI readout says so — no silent simulation).
#[tauri::command]
fn gesture_second_pointer(x: f64, y: f64, phase: String, state: State<'_, ControlState>) -> Result<String, String> {
    require_gesture_allowed(&state)?;
    #[cfg(target_os = "windows")]
    { return windows_input::second_pointer(x, y, &phase); }
    #[cfg(not(target_os = "windows"))]
    { let _ = (x, y, phase); Ok("fallback".to_string()) }
}

#[cfg(target_os = "windows")]
mod windows_input {
    use std::mem::size_of;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, MOUSEINPUT,
        KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
        MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN,
        MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
        MOUSEEVENTF_WHEEL, MOUSEEVENTF_MOVE, MOUSEEVENTF_ABSOLUTE,
        VK_MENU, VK_BACK, VK_CONTROL, VK_ESCAPE, VK_LWIN, VK_RETURN,
        VK_SPACE, VK_TAB, VK_UP, VK_DOWN, VK_A, VK_C, VK_V,
        VK_VOLUME_DOWN, VK_VOLUME_MUTE, VK_VOLUME_UP,
        VK_MEDIA_NEXT_TRACK, VK_MEDIA_PLAY_PAUSE, VK_MEDIA_PREV_TRACK,
        VK_BROWSER_BACK, VK_BROWSER_FORWARD, VK_BROWSER_HOME, VK_BROWSER_REFRESH, VK_HOME,
    };
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
    use std::sync::mpsc::sync_channel;
    use std::thread;
    use std::time::Duration;

    static PHYSICAL_OVERRIDE_ENABLED: AtomicBool = AtomicBool::new(true);
    static PHYSICAL_OVERRIDE_ACTIVE: AtomicBool = AtomicBool::new(false);
    // 0 = not started, 1 = starting, 2 = ready, 3 = failed.
    static MOUSE_HOOK_STATUS: AtomicU8 = AtomicU8::new(0);
    static MOUSE_HOOK_THREAD_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NativePoint { x: i32, y: i32 }
    #[repr(C)]
    struct NativeMsg {
        hwnd: *mut c_void, message: u32, w_param: usize, l_param: isize,
        time: u32, point: NativePoint, l_private: u32,
    }
    #[repr(C)]
    struct NativeMouseHookStruct {
        point: NativePoint, mouse_data: u32, flags: u32, time: u32, extra_info: usize,
    }

    type LowLevelMouseProc = unsafe extern "system" fn(i32, usize, isize) -> isize;

    #[link(name = "user32")]
    extern "system" {
        fn SetWindowsHookExW(id_hook: i32, proc: Option<LowLevelMouseProc>, module: *mut c_void, thread_id: u32) -> *mut c_void;
        fn CallNextHookEx(hook: *mut c_void, code: i32, w_param: usize, l_param: isize) -> isize;
        fn GetMessageW(message: *mut NativeMsg, window: *mut c_void, min: u32, max: u32) -> i32;
        fn PeekMessageW(message: *mut NativeMsg, window: *mut c_void, min: u32, max: u32, remove: u32) -> i32;
        fn TranslateMessage(message: *const NativeMsg) -> i32;
        fn DispatchMessageW(message: *const NativeMsg) -> isize;
        fn UnhookWindowsHookEx(hook: *mut c_void) -> i32;
        fn PostThreadMessageW(thread_id: u32, message: u32, w_param: usize, l_param: isize) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(module_name: *const u16) -> *mut c_void;
        fn GetCurrentThreadId() -> u32;
    }

    unsafe extern "system" fn low_level_mouse_proc(code: i32, w_param: usize, l_param: isize) -> isize {
        // HC_ACTION = 0. LLMHF_INJECTED = 0x1; ignore MediaGestureMate's own SendInput events.
        if code >= 0 && PHYSICAL_OVERRIDE_ENABLED.load(Ordering::Relaxed) {
            let details = &*(l_param as *const NativeMouseHookStruct);
            if details.flags & 0x0000_0001 == 0 {
                PHYSICAL_OVERRIDE_ACTIVE.store(true, Ordering::Release);
            }
        }
        CallNextHookEx(null_mut(), code, w_param, l_param)
    }

    fn ensure_mouse_hook() -> Result<(), String> {
        match MOUSE_HOOK_STATUS.load(Ordering::Acquire) {
            2 => return Ok(()),
            3 => return Err("Windows did not allow MediaGestureMate to monitor physical mouse activity. Check desktop security policy.".to_string()),
            _ => {}
        }
        for _ in 0..30 {
            if MOUSE_HOOK_STATUS.load(Ordering::Acquire) == 0 { break; }
            thread::sleep(Duration::from_millis(50));
        }
        if MOUSE_HOOK_STATUS.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let (ready_tx, ready_rx) = sync_channel::<Result<(), String>>(1);
            thread::Builder::new().name("MediaGestureMateMouseOverride".to_string()).spawn(move || unsafe {
                let mut message: NativeMsg = std::mem::zeroed();
                // Force creation of this worker thread's message queue before installing the hook.
                PeekMessageW(&mut message, null_mut(), 0, 0, 0); // PM_NOREMOVE
                MOUSE_HOOK_THREAD_ID.store(GetCurrentThreadId(), Ordering::Release);
                let module = GetModuleHandleW(null());
                let hook = SetWindowsHookExW(14, Some(low_level_mouse_proc), module, 0); // WH_MOUSE_LL
                if hook.is_null() {
                    MOUSE_HOOK_STATUS.store(3, Ordering::Release);
                    let _ = ready_tx.send(Err("Could not install the Windows low-level mouse monitor.".to_string()));
                    return;
                }
                MOUSE_HOOK_STATUS.store(2, Ordering::Release);
                let _ = ready_tx.send(Ok(()));
                while GetMessageW(&mut message, null_mut(), 0, 0) > 0 {
                    TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
                UnhookWindowsHookEx(hook);
                MOUSE_HOOK_THREAD_ID.store(0, Ordering::Release);
                MOUSE_HOOK_STATUS.store(0, Ordering::Release);
            }).map_err(|error| {
                MOUSE_HOOK_STATUS.store(3, Ordering::Release);
                format!("Could not start the mouse override monitor: {error}")
            })?;
            return ready_rx.recv_timeout(Duration::from_secs(3))
                .map_err(|_| "Timed out while starting the physical mouse monitor.".to_string())?;
        }
        for _ in 0..30 {
            match MOUSE_HOOK_STATUS.load(Ordering::Acquire) {
                2 => return Ok(()),
                3 => return Err("Windows did not allow MediaGestureMate to monitor physical mouse activity.".to_string()),
                _ => thread::sleep(Duration::from_millis(50)),
            }
        }
        Err("Timed out while waiting for the physical mouse monitor.".to_string())
    }

    pub fn set_physical_mouse_override_enabled(enabled: bool) -> Result<(), String> {
        if enabled {
            ensure_mouse_hook()?;
            PHYSICAL_OVERRIDE_ENABLED.store(true, Ordering::Release);
        } else {
            PHYSICAL_OVERRIDE_ENABLED.store(false, Ordering::Release);
            PHYSICAL_OVERRIDE_ACTIVE.store(false, Ordering::Release);
            let status = MOUSE_HOOK_STATUS.load(Ordering::Acquire);
            let thread_id = MOUSE_HOOK_THREAD_ID.load(Ordering::Acquire);
            if status == 2 && thread_id != 0 {
                MOUSE_HOOK_STATUS.store(4, Ordering::Release); // stopping
                unsafe { PostThreadMessageW(thread_id, 0x0012, 0, 0); } // WM_QUIT
            }
        }
        Ok(())
    }
    pub fn physical_mouse_override_enabled() -> bool { PHYSICAL_OVERRIDE_ENABLED.load(Ordering::Acquire) }
    pub fn physical_mouse_override_active() -> bool { PHYSICAL_OVERRIDE_ACTIVE.load(Ordering::Acquire) }
    pub fn clear_physical_mouse_override() { PHYSICAL_OVERRIDE_ACTIVE.store(false, Ordering::Release); }

    fn send(inputs: &[INPUT]) -> Result<(), String> {
        if inputs.is_empty() { return Ok(()); }
        let sent = unsafe { SendInput(inputs.len() as u32, inputs.as_ptr(), size_of::<INPUT>() as i32) };
        if sent as usize == inputs.len() {
            Ok(())
        } else {
            Err(format!("Windows accepted {sent} of {} input events. The target application may block injected input (UIPI).", inputs.len()))
        }
    }

    fn mouse(flags: u32, data: u32) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT { dx: 0, dy: 0, mouseData: data, dwFlags: flags, time: 0, dwExtraInfo: 0 },
            },
        }
    }

    fn key(vk: u16, key_up: bool) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT { wVk: vk, wScan: 0, dwFlags: if key_up { KEYEVENTF_KEYUP } else { 0 }, time: 0, dwExtraInfo: 0 },
            },
        }
    }

    fn chord(modifier: u16, key_code: u16) -> Vec<INPUT> {
        vec![key(modifier, false), key(key_code, false), key(key_code, true), key(modifier, true)]
    }

    pub fn move_pointer(x: f64, y: f64) -> Result<(), String> {
        if !x.is_finite() || !y.is_finite() {
            return Err("Pointer coordinates must be finite numbers.".to_string());
        }
        let px = (x.clamp(0.0, 1.0) * 65535.0).round() as i32;
        let py = (y.clamp(0.0, 1.0) * 65535.0).round() as i32;
        // SendInput marks this as injected; the physical-mouse override hook ignores it.
        let event = INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT { dx: px, dy: py, mouseData: 0, dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, time: 0, dwExtraInfo: 0 },
            },
        };
        send(&[event])
    }

    pub fn drag_phase(down: bool) -> Result<(), String> {
        send(&[mouse(if down { MOUSEEVENTF_LEFTDOWN } else { MOUSEEVENTF_LEFTUP }, 0)])
    }

    pub fn click(button: &str, double: bool) -> Result<(), String> {
        let (down, up) = match button {
            "left" => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            "right" => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            "middle" => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
            _ => return Err("Unsupported mouse button. Use left, right, or middle.".to_string()),
        };
        let mut events = vec![mouse(down, 0), mouse(up, 0)];
        if double { events.extend([mouse(down, 0), mouse(up, 0)]); }
        send(&events)
    }

    pub fn scroll(steps: i32) -> Result<(), String> {
        if steps == 0 { return Ok(()); }
        let bounded = steps.clamp(-5, 5);
        send(&[mouse(MOUSEEVENTF_WHEEL, (bounded * 120) as u32)])
    }

    pub fn shortcut(action: &str) -> Result<(), String> {
        let events = match action {
            "alt_tab" => chord(VK_MENU, VK_TAB),
            "copy" => chord(VK_CONTROL, VK_C),
            "paste" => chord(VK_CONTROL, VK_V),
            "select_all" => chord(VK_CONTROL, VK_A),
            "task_view" => chord(VK_LWIN, VK_TAB),
            "show_desktop" => chord(VK_LWIN, b'D' as u16),
            "maximize_window" => chord(VK_LWIN, VK_UP),
            "minimize_window" => chord(VK_LWIN, VK_DOWN),
            "escape" => vec![key(VK_ESCAPE, false), key(VK_ESCAPE, true)],
            "enter" => vec![key(VK_RETURN, false), key(VK_RETURN, true)],
            "tab" => vec![key(VK_TAB, false), key(VK_TAB, true)],
            "space" => vec![key(VK_SPACE, false), key(VK_SPACE, true)],
            "backspace" => vec![key(VK_BACK, false), key(VK_BACK, true)],
            "volume_up" => vec![key(VK_VOLUME_UP, false), key(VK_VOLUME_UP, true)],
            "volume_down" => vec![key(VK_VOLUME_DOWN, false), key(VK_VOLUME_DOWN, true)],
            "mute" => vec![key(VK_VOLUME_MUTE, false), key(VK_VOLUME_MUTE, true)],
            "play_pause" => vec![key(VK_MEDIA_PLAY_PAUSE, false), key(VK_MEDIA_PLAY_PAUSE, true)],
            "next_track" => vec![key(VK_MEDIA_NEXT_TRACK, false), key(VK_MEDIA_NEXT_TRACK, true)],
            "previous_track" => vec![key(VK_MEDIA_PREV_TRACK, false), key(VK_MEDIA_PREV_TRACK, true)],
            // Build 28 gesture-shortcut bindings: browser/home keys.
            "home_page" => vec![key(VK_BROWSER_HOME, false), key(VK_BROWSER_HOME, true)],
            "browser_back" => vec![key(VK_BROWSER_BACK, false), key(VK_BROWSER_BACK, true)],
            "browser_forward" => vec![key(VK_BROWSER_FORWARD, false), key(VK_BROWSER_FORWARD, true)],
            "browser_refresh" => vec![key(VK_BROWSER_REFRESH, false), key(VK_BROWSER_REFRESH, true)],
            "home_key" => vec![key(VK_HOME, false), key(VK_HOME, true)],
            _ => return Err("Shortcut not in MediaGestureMate's permitted action list.".to_string()),
        };
        send(&events)
    }

    pub fn type_text(text: &str) -> Result<(), String> {
        let mut events = Vec::with_capacity(text.encode_utf16().count() * 2);
        for unit in text.encode_utf16() {
            events.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: 0, wScan: unit, dwFlags: KEYEVENTF_UNICODE, time: 0, dwExtraInfo: 0 } },
            });
            events.push(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: 0, wScan: unit, dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time: 0, dwExtraInfo: 0 } },
            });
        }
        send(&events)
    }

    // ---- Build 28: second-hand touch injection ----
    // Raw user32 declarations, same style as the mouse hook above, so no
    // new crate/feature is needed (windows-sys stays as-is). Coordinates
    // map onto the primary display via GetSystemMetrics, matching
    // move_pointer's absolute 0..65535 primary-display mapping.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NativeRect { left: i32, top: i32, right: i32, bottom: i32 }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NativePointerInfo {
        pointer_type: u32,          // PT_TOUCH = 2
        pointer_id: u32,
        frame_id: u32,
        pointer_flags: u32,         // POINTER_FLAG_*
        source_device: *mut c_void,
        hwnd_target: *mut c_void,
        pt_pixel_location: NativePoint,
        pt_himetric_location: NativePoint,
        pt_pixel_location_raw: NativePoint,
        pt_himetric_location_raw: NativePoint,
        dw_time: u32,
        history_count: u32,
        input_data: i32,
        dw_key_states: u32,
        performance_count: u64,
        button_change_type: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct NativePointerTouchInfo {
        pointer_info: NativePointerInfo,
        touch_flags: u32,           // TOUCH_FLAG_NONE = 0
        touch_mask: u32,            // TOUCH_MASK_CONTACTAREA = 0x1
        rc_contact: NativeRect,
        rc_contact_raw: NativeRect,
        orientation: u32,
        pressure: u32,
    }
    #[link(name = "user32")]
    extern "system" {
        fn InitializeTouchInjection(max_count: u32, mode: u32) -> i32;
        fn InjectTouchInput(count: u32, contacts: *const NativePointerTouchInfo) -> i32;
        fn GetSystemMetrics(index: i32) -> i32;
    }
    // 0 = uninitialized, 1 = ready, 2 = unavailable (fallback).
    static TOUCH_INJECTION_STATUS: AtomicU8 = AtomicU8::new(0);
    const SECOND_POINTER_ID: u32 = 2;

    fn ensure_touch_injection() -> bool {
        match TOUCH_INJECTION_STATUS.load(Ordering::Acquire) {
            1 => true,
            2 => false,
            _ => {
                // TOUCH_FEEDBACK_DEFAULT = 1. Fails on machines without a
                // touch digitizer / injection support -> fallback mode.
                let ok = unsafe { InitializeTouchInjection(2, 1) } != 0;
                TOUCH_INJECTION_STATUS.store(if ok { 1 } else { 2 }, Ordering::Release);
                ok
            }
        }
    }

    /// Hovering keyboard + dual-pointer overlay must never take focus:
    /// WS_EX_NOACTIVATE keeps the target app focused while keys are
    /// selected by hand markers; WS_EX_TOOLWINDOW keeps it out of
    /// Alt-Tab; WS_EX_TRANSPARENT reinforces click-through. Found by its
    /// unique window title (tauri.conf.json overlay window).
    pub fn make_overlay_non_activating() {
        #[link(name = "user32")]
        extern "system" {
            fn FindWindowW(class_name: *const u16, window_name: *const u16) -> *mut c_void;
            fn GetWindowLongPtrW(window: *mut c_void, index: i32) -> isize;
            fn SetWindowLongPtrW(window: *mut c_void, index: i32, value: isize) -> isize;
        }
        const GWL_EXSTYLE: i32 = -20;
        const WS_EX_TRANSPARENT: isize = 0x0000_0020;
        const WS_EX_TOOLWINDOW: isize = 0x0000_0080;
        const WS_EX_NOACTIVATE: isize = 0x0800_0000;
        unsafe {
            let title: Vec<u16> = "MediaGestureMate Overlay\0".encode_utf16().collect();
            let window = FindWindowW(null(), title.as_ptr());
            if window.is_null() { return; }
            let style = GetWindowLongPtrW(window, GWL_EXSTYLE);
            SetWindowLongPtrW(window, GWL_EXSTYLE,
                style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT);
        }
    }

    pub fn second_pointer(x: f64, y: f64, phase: &str) -> Result<String, String> {
        if !x.is_finite() || !y.is_finite() {
            return Err("Second-pointer coordinates must be finite numbers.".to_string());
        }
        if !ensure_touch_injection() {
            return Ok("fallback".to_string());
        }
        // POINTER_FLAG_INRANGE 0x2, INCONTACT 0x4, DOWN 0x10000,
        // UPDATE 0x20000, UP 0x40000.
        let flags: u32 = match phase {
            "hover" => 0x0002 | 0x0002_0000,
            "down" => 0x0002 | 0x0004 | 0x0001_0000,
            "move" => 0x0002 | 0x0004 | 0x0002_0000,
            "up" => 0x0002 | 0x0004_0000,
            _ => return Err("Unknown second-pointer phase. Use hover, down, move, or up.".to_string()),
        };
        let (screen_w, screen_h) = unsafe { (GetSystemMetrics(0), GetSystemMetrics(1)) }; // SM_CXSCREEN, SM_CYSCREEN
        if screen_w <= 0 || screen_h <= 0 {
            TOUCH_INJECTION_STATUS.store(2, Ordering::Release);
            return Ok("fallback".to_string());
        }
        let px = (x.clamp(0.0, 1.0) * (screen_w - 1) as f64).round() as i32;
        let py = (y.clamp(0.0, 1.0) * (screen_h - 1) as f64).round() as i32;
        let contact = NativePointerTouchInfo {
            pointer_info: NativePointerInfo {
                pointer_type: 2, // PT_TOUCH
                pointer_id: SECOND_POINTER_ID,
                frame_id: 0,
                pointer_flags: flags,
                source_device: null_mut(),
                hwnd_target: null_mut(),
                pt_pixel_location: NativePoint { x: px, y: py },
                pt_himetric_location: NativePoint { x: 0, y: 0 },
                pt_pixel_location_raw: NativePoint { x: px, y: py },
                pt_himetric_location_raw: NativePoint { x: 0, y: 0 },
                dw_time: 0,
                history_count: 0,
                input_data: 0,
                dw_key_states: 0,
                performance_count: 0,
                button_change_type: 0,
            },
            touch_flags: 0,
            touch_mask: 0x0000_0001, // TOUCH_MASK_CONTACTAREA
            rc_contact: NativeRect { left: px - 2, top: py - 2, right: px + 2, bottom: py + 2 },
            rc_contact_raw: NativeRect { left: px - 2, top: py - 2, right: px + 2, bottom: py + 2 },
            orientation: 90,
            pressure: 512,
        };
        let ok = unsafe { InjectTouchInput(1, &contact) } != 0;
        if ok {
            Ok("touch".to_string())
        } else {
            // Injection broke mid-stream: latch fallback and tell the UI.
            TOUCH_INJECTION_STATUS.store(2, Ordering::Release);
            Err("Windows rejected the injected touch contact.".to_string())
        }
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]

#[tauri::command]
fn open_windows_camera_settings() -> Result<(), String> {
    // Windows-level authorization lives in Windows privacy settings; a desktop
    // app cannot grant itself camera access. Open the documented Settings URI
    // so the user can enable "Allow desktop apps to access your camera".
    #[cfg(target_os = "windows")]
    unsafe {
        use windows_sys::Win32::UI::Shell::ShellExecuteW;
        use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
        let verb: Vec<u16> = "open\0".encode_utf16().collect();
        let target: Vec<u16> = "ms-settings:privacy-webcam\0".encode_utf16().collect();
        let result = ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            target.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        );
        if (result as isize) <= 32 {
            return Err("Windows could not open Camera privacy settings.".to_string());
        }
        Ok(())
    }
    #[cfg(not(target_os = "windows"))]
    Err("Windows Camera privacy settings are only available on Windows.".to_string())
}

#[tauri::command]
fn exit_app(app: tauri::AppHandle) {
    app.exit(0);
}

pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            if let Some(overlay) = app.get_webview_window("overlay") {
                let _ = overlay.set_ignore_cursor_events(true);
                #[cfg(target_os = "windows")]
                windows_input::make_overlay_non_activating();
            }
            Ok(())
        })
        .manage(ControlState::default())
        .invoke_handler(tauri::generate_handler![
            app_info,
            open_windows_camera_settings,
            exit_app,
            set_physical_mouse_override,
            physical_mouse_override_status,
            resume_gesture_control,
            arm_desktop_control,
            disarm_desktop_control,
            emergency_stop,
            move_pointer,
            desktop_click,
            desktop_scroll,
            desktop_shortcut,
            desktop_type_text,
            gesture_move_pointer,
            gesture_click,
            gesture_drag,
            gesture_scroll,
            gesture_shortcut,
            gesture_type_text,
            set_overlay_visible,
            gesture_second_pointer
        ])
        .run(tauri::generate_context!())
        .expect("error while running MediaGestureMate");
}
