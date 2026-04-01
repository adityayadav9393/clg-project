"""
╔══════════════════════════════════════════════════════════╗
║              PRIVACY SHIELD  —  privacy_shield.py        ║
║      Computer Vision Screen Privacy System               ║
║                                                          ║
║  HOW TO RUN:                                             ║
║    pip install opencv-contrib-python numpy               ║
║    python privacy_shield.py                              ║
║                                                          ║
║  FIRST RUN: Enrollment screen opens automatically.       ║
║  AFTER THAT: Detection starts immediately every time.    ║
╚══════════════════════════════════════════════════════════╝

WHAT IT DOES:
  ✓ Owner alone          → everything normal
  ✓ Stranger detected    → full screen blur + popup (C or L)
  ✓ Shoulder watcher     → popup (C or L)
  ✓ No face / covered    → auto locks screen after 6 seconds
  ✓ Press C              → dismiss overlay, continue working
  ✓ Press L              → lock OS screen immediately
"""

import cv2
import numpy as np
import json
import os
import sys
import time
import threading
import subprocess
import platform
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List

# ── Tkinter (for overlay popup) ───────────────────────────────────────────────
try:
    import tkinter as tk
    TK_OK = True
except ImportError:
    TK_OK = False
    print("[WARN] tkinter not found — overlay popup disabled. Install python3-tk")

OS = platform.system()   # "Windows" | "Darwin" | "Linux"

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG & PATHS
# ══════════════════════════════════════════════════════════════════════════════

DATA_DIR    = Path.home() / ".privacy_shield"
OWNER_FILE  = DATA_DIR / "owner_embedding.npy"
CONFIG_FILE = DATA_DIR / "config.json"

DEFAULT_CONFIG = {
    "similarity_threshold": 0.82,   # 0.0-1.0  higher = stricter owner match
    "stranger_delay_sec":   2.5,    # seconds of stranger before alert fires
    "shoulder_delay_sec":   1.5,    # seconds of shoulder before alert fires
    "no_face_delay_sec":    6.0,    # seconds of no-face before auto-lock
    "no_face_min_ratio":    0.80,   # 80% of window frames must be no-face
    "no_face_window":       15,     # rolling window size in frames
    "camera_index":         0,      # 0 = default webcam
    "frame_skip":           2,      # process every Nth frame
    "detection_scale":      0.6,    # resize factor for detection speed
    "enroll_samples":       10,     # captures needed during enrollment
    "continue_cooldown":    30,     # seconds before re-alerting after C
}


def ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    ensure_data_dir()
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE) as f:
            return {**DEFAULT_CONFIG, **json.load(f)}
    return DEFAULT_CONFIG.copy()


def owner_enrolled() -> bool:
    return OWNER_FILE.exists()


def load_owner_fp() -> Optional[np.ndarray]:
    return np.load(OWNER_FILE) if OWNER_FILE.exists() else None


# ══════════════════════════════════════════════════════════════════════════════
#  FACE STATE
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FaceState:
    owner_present:    bool = False
    stranger_present: bool = False
    shoulder_watcher: bool = False
    no_face_alert:    bool = False
    face_count:       int  = 0
    frame:            Optional[np.ndarray] = None


# ══════════════════════════════════════════════════════════════════════════════
#  FACE FINGERPRINT  (pure OpenCV — no dlib needed)
# ══════════════════════════════════════════════════════════════════════════════

FACE_SIZE = (64, 64)


def _preprocess(crop: np.ndarray) -> np.ndarray:
    """Resize + histogram equalize for lighting robustness."""
    return cv2.equalizeHist(cv2.resize(crop, FACE_SIZE))


def _fingerprint(face: np.ndarray) -> np.ndarray:
    """
    Build a 640-dim L2-normalized fingerprint:
      global histogram (256) + grad-X (64) + grad-Y (64) + 4-quadrant hists (256)
    Cosine similarity = dot product of two such vectors.
    """
    h_global = cv2.calcHist([face], [0], None, [256], [0, 256]).flatten()

    gx = cv2.Sobel(face, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(face, cv2.CV_32F, 0, 1, ksize=3)
    hgx = np.histogram(gx, 64, (-256, 256))[0].astype(np.float32)
    hgy = np.histogram(gy, 64, (-256, 256))[0].astype(np.float32)

    h2, w2 = face.shape[0] // 2, face.shape[1] // 2
    quads = [face[:h2, :w2], face[:h2, w2:], face[h2:, :w2], face[h2:, w2:]]
    hq = np.concatenate([cv2.calcHist([q], [0], None, [64], [0, 256]).flatten()
                         for q in quads])

    vec = np.concatenate([h_global, hgx, hgy, hq]).astype(np.float32)
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _detect_faces(gray: np.ndarray, cascade_front, cascade_profile) -> List[np.ndarray]:
    """Detect faces using both frontal and profile cascades to reduce misses."""
    found = {}

    def _run(cas, img, flip=False):
        faces = cas.detectMultiScale(img, 1.1, 6, minSize=(50, 50),
                                     flags=cv2.CASCADE_SCALE_IMAGE)
        if len(faces) == 0:
            return
        for (x, y, w, h) in faces:
            if flip:
                x = img.shape[1] - x - w
            key = (round(x / 20) * 20, round(y / 20) * 20)   # snap to grid to dedupe
            found[key] = (x, y, w, h)

    _run(cascade_front, gray)
    if not cascade_profile.empty():
        _run(cascade_profile, gray)
        _run(cascade_profile, cv2.flip(gray, 1), flip=True)

    crops = []
    for (x, y, w, h) in found.values():
        x, y = max(0, x), max(0, y)
        c = gray[y:y + h, x:x + w]
        if c.size > 0:
            crops.append(c)
    return crops


# ══════════════════════════════════════════════════════════════════════════════
#  ENROLLMENT  (runs once on first launch)
# ══════════════════════════════════════════════════════════════════════════════

def run_enrollment(cfg: dict) -> bool:
    """
    Open camera, capture owner face samples, save fingerprint.
    Press SPACE to capture, Q to cancel.
    Returns True on success.
    """
    ensure_data_dir()
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cap = cv2.VideoCapture(cfg["camera_index"])
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {cfg['camera_index']}")
        return False

    needed = cfg["enroll_samples"]
    prints = []
    print(f"\n[Enrollment] Camera open. Press SPACE to capture ({needed} needed). Q = quit.\n")

    while len(prints) < needed:
        ret, frame = cap.read()
        if not ret:
            continue

        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small_g = cv2.resize(gray, (0, 0), fx=cfg["detection_scale"],
                             fy=cfg["detection_scale"])
        faces   = cascade.detectMultiScale(small_g, 1.1, 6, minSize=(50, 50))

        display = frame.copy()
        scale_r = 1.0 / cfg["detection_scale"]
        detected = len(faces) > 0

        if detected:
            for (x, y, w, h) in faces:
                x2, y2, w2, h2 = (int(v * scale_r) for v in (x, y, w, h))
                cv2.rectangle(display, (x2, y2), (x2 + w2, y2 + h2), (0, 220, 120), 2)

        bar_col = (0, 180, 80) if detected else (20, 80, 220)
        cv2.rectangle(display, (0, 0), (display.shape[1], 44), (15, 15, 30), -1)
        msg = (f"Face found!  Press SPACE to capture  [{len(prints)}/{needed}]"
               if detected else
               "No face — move closer or improve lighting")
        cv2.putText(display, msg, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, bar_col, 2)
        cv2.imshow("Privacy Shield — Enrollment  (SPACE=capture  Q=quit)", display)

        # key = cv2.waitKey(1) & 0xFF
        # if key == ord('q'):
        key = cv2.waitKey(1)
        if key == ord('q') or key == 27:   # ESC also
            print("[Enrollment] Cancelled.")
            break
        elif key == ord(' '):
            if detected:
                small_gray = cv2.resize(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                    (0, 0), fx=cfg["detection_scale"], fy=cfg["detection_scale"])
                crops = [small_gray[y:y + h, x:x + w] for (x, y, w, h) in faces]
                fp = _fingerprint(_preprocess(crops[0]))
                prints.append(fp)
                print(f"  ✓ Sample {len(prints)}/{needed}")
            else:
                print("  ✗ No face in frame")

    cap.release()
    cv2.destroyAllWindows()

    if len(prints) >= 5:
        avg = np.mean(prints, axis=0).astype(np.float32)
        n = np.linalg.norm(avg)
        if n > 0:
            avg /= n
        np.save(OWNER_FILE, avg)
        print(f"\n[Enrollment] ✓ Owner face saved ({len(prints)} samples)\n")
        return True
    else:
        print(f"[Enrollment] Only {len(prints)} samples — need at least 5. Try again.\n")
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  OS SCREEN LOCK
# ══════════════════════════════════════════════════════════════════════════════

def lock_screen():
    print("[Action] Locking screen...")
    try:
        if OS == "Windows":
            import ctypes
            ctypes.windll.user32.LockWorkStation()
        elif OS == "Darwin":
            subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to keystroke "q" '
                 'using {command down, control down, option down}'],
                check=False, stderr=subprocess.DEVNULL)
        else:   # Linux
            for cmd in [["gnome-screensaver-command", "--lock"],
                        ["xdg-screensaver", "lock"],
                        ["loginctl", "lock-session"],
                        ["xlock", "-mode", "blank"]]:
                try:
                    subprocess.run(cmd, check=True,
                                   stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
                    return
                except (FileNotFoundError, subprocess.CalledProcessError):
                    continue
            print("[WARN] No screen locker found. Install gnome-screensaver or xdg-screensaver.")
    except Exception as e:
        print(f"[ERROR] Lock failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  OVERLAY POPUP  (Tkinter full-screen)
# ══════════════════════════════════════════════════════════════════════════════

class Overlay:
    """
    Full-screen dark overlay with C / L prompt.
    Must live on the MAIN thread. Use _queue to talk to it from other threads.
    """

    def __init__(self):
        if not TK_OK:
            return
        self.root      = tk.Tk()
        self._visible  = False
        self._callback = None
        self._queue    = []
        self._build()

    def _build(self):
        r = self.root
        r.title("Privacy Shield")
        r.attributes("-fullscreen", True)
        r.attributes("-topmost", True)
        r.configure(bg="#0a0a14")
        r.withdraw()
        r.bind("<KeyPress>", self._key)
        r.bind("<FocusOut>", lambda e: r.focus_force())

        # Full-canvas background
        self._canvas = tk.Canvas(r, bg="#0a0a14", highlightthickness=0)
        self._canvas.place(relwidth=1, relheight=1)

        # Card frame
        card = tk.Frame(r, bg="#14142b", padx=50, pady=44)
        card.place(relx=0.5, rely=0.5, anchor="center")

        tk.Label(card, text="🔒", font=("Helvetica", 56),
                 bg="#14142b").pack(pady=(0, 10))

        self._hdr = tk.Label(card, text="", font=("Helvetica", 24, "bold"),
                             fg="#ffffff", bg="#14142b")
        self._hdr.pack()

        self._sub = tk.Label(card, text="", font=("Helvetica", 14),
                             fg="#9999bb", bg="#14142b",
                             wraplength=440, justify="center")
        self._sub.pack(pady=(8, 26))

        # Buttons
        bf = tk.Frame(card, bg="#14142b")
        bf.pack()

        self._bc = tk.Label(bf, text="  C  —  Continue  ",
                            font=("Helvetica", 15, "bold"),
                            fg="#0a0a14", bg="#4DC9A0",
                            padx=18, pady=10, cursor="hand2")
        self._bc.pack(side="left", padx=12)
        self._bc.bind("<Button-1>", lambda e: self._pick("continue"))

        self._bl = tk.Label(bf, text="  L  —  Lock System  ",
                            font=("Helvetica", 15, "bold"),
                            fg="#ffffff", bg="#E24B4A",
                            padx=18, pady=10, cursor="hand2")
        self._bl.pack(side="left", padx=12)
        self._bl.bind("<Button-1>", lambda e: self._pick("lock"))

        tk.Label(card, text="Privacy Shield  •  press C or L",
                 font=("Helvetica", 10), fg="#444466", bg="#14142b").pack(pady=(18, 0))

    # ── thread-safe public API ────────────────────────────────────────────────

    def show(self, mode: str, callback=None):
        self._queue.append(("show", mode, callback))

    def hide(self):
        self._queue.append(("hide", None, None))

    def run(self):
        """Blocks — call on main thread only."""
        self._poll()
        self.root.mainloop()

    # ── internal ─────────────────────────────────────────────────────────────

    def _poll(self):
        while self._queue:
            cmd, mode, cb = self._queue.pop(0)
            if cmd == "show":
                self._do_show(mode, cb)
            elif cmd == "hide":
                self._do_hide()
        self.root.after(80, self._poll)

    def _do_show(self, mode, cb):
        self._visible  = True
        self._callback = cb

        msgs = {
            "stranger": (
                "Unknown Face Detected",
                "Someone else is at your laptop.\n\n"
                "C  →  Continue (overlay dismissed)\n"
                "L  →  Lock system immediately"
            ),
            "shoulder": (
                "Someone Is Watching Your Screen",
                "A second person is detected near your screen.\n\n"
                "C  →  Continue working\n"
                "L  →  Lock system immediately"
            ),
            "no_face": (
                "No Face Detected",
                "Camera may be covered or you stepped away.\n\n"
                "C  →  I'm back, continue\n"
                "L  →  Lock system immediately"
            ),
        }
        hdr, sub = msgs.get(mode, msgs["stranger"])
        self._hdr.config(text=hdr)
        self._sub.config(text=sub)
        self.root.deiconify()
        self.root.focus_force()
        self.root.lift()

    def _do_hide(self):
        self._visible = False
        self.root.withdraw()

    def _key(self, event):
        if not self._visible:
            return
        k = event.keysym.lower()
        if k == "c":
            self._pick("continue")
        elif k == "l":
            self._pick("lock")

    def _pick(self, choice):
        if not self._visible:
            return
        print(f"[Overlay] User chose: {choice.upper()}")
        self._do_hide()
        if self._callback:
            self._callback(choice)
        if choice == "lock":
            lock_screen()


# ══════════════════════════════════════════════════════════════════════════════
#  FACE ENGINE  (background thread)
# ══════════════════════════════════════════════════════════════════════════════

class FaceEngine:
    def __init__(self, cfg: dict):
        self.cfg              = cfg
        self.owner_fp         = load_owner_fp()
        self._state           = FaceState()
        self._running         = False
        self._cap             = None
        self._frame_count     = 0
        self._stranger_since  = None
        self._shoulder_since  = None
        self._no_face_since   = None
        self._owner_ever_seen = False
        self._face_window     = []
        self._cascade_f = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self._cascade_p = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml")

    def start(self):
        self._cap = cv2.VideoCapture(self.cfg["camera_index"])
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.cfg['camera_index']}")
        self._running = True
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()
        print("[FaceEngine] Started.")

    def stop(self):
        self._running = False
        if self._cap:
            self._cap.release()

    def get_state(self) -> FaceState:
        return self._state

    def _loop(self):
        skip   = self.cfg["frame_skip"]
        scale  = self.cfg["detection_scale"]
        thresh = self.cfg["similarity_threshold"]
        win    = self.cfg["no_face_window"]
        ratio  = self.cfg["no_face_min_ratio"]

        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            self._frame_count += 1
            self._state.frame = frame

            if self._frame_count % skip != 0:
                continue

            small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
            gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            crops = _detect_faces(gray, self._cascade_f, self._cascade_p)

            face_count     = len(crops)
            owner_found    = False
            stranger_found = False

            for crop in crops:
                fp  = _fingerprint(_preprocess(crop))
                if self.owner_fp is not None:
                    sim = _cosine(fp, self.owner_fp)
                    if sim >= thresh:
                        owner_found = True
                    else:
                        stranger_found = True
                else:
                    stranger_found = True

            now = time.time()
            if owner_found:
                self._owner_ever_seen = True

            # ── Rolling window for no-face (avoids glitch popups) ─────────────
            self._face_window.append(face_count > 0)
            if len(self._face_window) > win:
                self._face_window.pop(0)

            no_face_ratio = (self._face_window.count(False) / len(self._face_window)
                             if len(self._face_window) >= win else 0.0)
            sustained_no_face = no_face_ratio >= ratio and self._owner_ever_seen

            # ── Timers ────────────────────────────────────────────────────────
            if stranger_found and not owner_found and face_count > 0:
                self._stranger_since = self._stranger_since or now
            else:
                self._stranger_since = None

            if owner_found and face_count >= 2:
                self._shoulder_since = self._shoulder_since or now
            else:
                self._shoulder_since = None

            if sustained_no_face:
                self._no_face_since = self._no_face_since or now
            else:
                self._no_face_since = None

            def elapsed(t): return t is not None and now - t

            self._state = FaceState(
                owner_present    = owner_found,
                stranger_present = bool(elapsed(self._stranger_since) and
                                        elapsed(self._stranger_since) >= self.cfg["stranger_delay_sec"]),
                shoulder_watcher = bool(elapsed(self._shoulder_since) and
                                        elapsed(self._shoulder_since) >= self.cfg["shoulder_delay_sec"]),
                no_face_alert    = bool(elapsed(self._no_face_since) and
                                        elapsed(self._no_face_since)  >= self.cfg["no_face_delay_sec"]),
                face_count       = face_count,
                frame            = frame,
            )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTROLLER
# ══════════════════════════════════════════════════════════════════════════════

class PrivacyShield:
    """
    Ties FaceEngine + Overlay together.
    Camera loop runs in background thread.
    Overlay runs on main thread (Tkinter requirement).
    """

    MODES = ("normal", "stranger", "shoulder", "no_face")

    def __init__(self):
        self.cfg      = load_config()
        self.engine   = FaceEngine(self.cfg)
        self.overlay  = Overlay() if TK_OK else None
        self._mode    = "normal"
        self._lock    = threading.Lock()
        self._cool_until = 0.0

    def start(self):
        print("""
╔══════════════════════════════════════════════════╗
║            Privacy Shield  —  Active             ║
╠══════════════════════════════════════════════════╣
║  Owner alone    →  Normal, all clear             ║
║  Stranger       →  Full screen blur + C / L      ║
║  Shoulder watch →  Popup + C / L                 ║
║  No face 6 sec  →  Auto lock screen              ║
║                                                  ║
║  Camera window: press q to quit                  ║
╚══════════════════════════════════════════════════╝
""")
        self.engine.start()

        # Camera display + detection logic in background thread
        t = threading.Thread(target=self._camera_loop, daemon=True)
        t.start()

        if self.overlay:
            self.overlay.run()   # blocks main thread — required by Tkinter
        else:
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                self._shutdown()

    def _shutdown(self):
        print("\n[Privacy Shield] Stopping...")
        self.engine.stop()
        cv2.destroyAllWindows()

    # ── Camera display + state-machine loop ──────────────────────────────────

    def _camera_loop(self):
        last_action  = "normal"
        cool_until   = 0.0
        COOLDOWN     = self.cfg["continue_cooldown"]

        while True:
            state = self.engine.get_state()
            if state.frame is None:
                time.sleep(0.05)
                continue

            now       = time.time()
            in_cool   = now < cool_until
            display   = state.frame.copy()

            # ── Decide current situation ──────────────────────────────────────
            if state.owner_present and not state.shoulder_watcher:
                situation = "normal"
            elif state.shoulder_watcher and not in_cool:
                situation = "shoulder"
            elif state.stranger_present and not in_cool:
                situation = "stranger"
            elif state.no_face_alert and not in_cool:
                situation = "no_face"
            else:
                situation = last_action   # hold current

            # ── Status bar on camera window ───────────────────────────────────
            colours = {
                "normal":   (0, 200, 80),
                "stranger": (30, 30, 220),
                "shoulder": (20, 140, 255),
                "no_face":  (40, 40, 200),
            }
            labels = {
                "normal":   f"OWNER DETECTED — All Clear   (faces: {state.face_count})",
                "stranger": "!! STRANGER DETECTED !!",
                "shoulder": "!! SHOULDER WATCHER DETECTED !!",
                "no_face":  "!! NO FACE / CAMERA COVERED !!",
            }
            col = colours.get(situation, (180, 180, 180))
            cv2.rectangle(display, (0, 0), (display.shape[1], 48), (12, 12, 20), -1)
            cv2.putText(display, labels.get(situation, ""),
                        (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2)

            cv2.imshow("Privacy Shield  (q = quit)", display)

            # ── State transitions ─────────────────────────────────────────────
            if situation != last_action:

                if situation == "normal":
                    # Owner is back — clear everything
                    last_action = "normal"
                    if self.overlay:
                        self.overlay.hide()
                    print("[Shield] Owner detected — all clear.")

                elif situation in ("stranger", "shoulder"):
                    last_action = situation
                    print(f"[Shield] {situation.upper()} detected — showing overlay.")
                    if self.overlay:
                        def make_cb(s):
                            def cb(choice):
                                nonlocal cool_until, last_action
                                if choice == "continue":
                                    cool_until  = time.time() + COOLDOWN
                                    last_action = "normal"
                                    print(f"[Shield] Continue — cooldown {COOLDOWN}s started.")
                                # lock is handled inside Overlay._pick already
                            return cb
                        self.overlay.show(situation, callback=make_cb(situation))
                    else:
                        # No Tkinter — print to terminal
                        print(f"[!!] {situation.upper()} — press C (continue) or L (lock): ", end="", flush=True)
                        key = ""
                        while key not in ("c", "l"):
                            try:
                                key = sys.stdin.read(1).lower()
                            except Exception:
                                break
                        if key == "l":
                            lock_screen()
                        else:
                            cool_until  = time.time() + COOLDOWN
                            last_action = "normal"

                elif situation == "no_face":
                    last_action = "no_face"
                    print("[Shield] No face detected — locking screen.")
                    if self.overlay:
                        self.overlay.hide()
                    lock_screen()

            if cv2.waitKey(1) & 0xFF == ord('q'):
                self._shutdown()
                if self.overlay:
                    self.overlay.root.after(0, self.overlay.root.destroy)
                os._exit(0)

            time.sleep(0.04)   # ~25 fps display refresh


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("""
╔══════════════════════════════════════════════════╗
║           Privacy Shield  v3.0                   ║
║   Computer Vision Screen Privacy System          ║
╚══════════════════════════════════════════════════╝
""")
    cfg = load_config()

    # ── Step 1: Enroll if not done ────────────────────────────────────────────
    if True:
        print("No owner face registered yet. Starting enrollment...\n")
        print("INSTRUCTIONS:")
        print("  1. Sit in front of your camera in normal position")
        print("  2. Camera window will open")
        print("  3. Press SPACE 20 times to capture your face")
        print("  4. Move head slightly between captures for better coverage")
        print("  5. Press Q to cancel\n")
        input("Press Enter to open camera...")

        ok = run_enrollment(cfg)
        if not ok:
            print("\nEnrollment failed. Try again:\n  python privacy_shield.py\n")
            sys.exit(1)

        print("Enrollment complete! Starting Privacy Shield now...\n")
        time.sleep(1)
    else:
        print(f"[OK] Owner face loaded from {OWNER_FILE}")

    # ── Step 2: Start the shield ──────────────────────────────────────────────
    shield = PrivacyShield()
    try:
        shield.start()
    except KeyboardInterrupt:
        shield._shutdown()
        print("Goodbye.")
    except RuntimeError as e:
        print(f"\n[ERROR] {e}")
        print("Fix: change 'camera_index' in ~/.privacy_shield/config.json")
        sys.exit(1)


if __name__ == "__main__":
    main()