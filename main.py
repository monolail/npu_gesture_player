#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from collections import OrderedDict, deque

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

# (1. 설정)
HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.expanduser("~/Workspace")
POSE_MODELS = [
    f"{WS}/dx-app-examples/assets/models/yolov8s_pose.dxnn",
    f"{WS}/air_opi_scenarios/models/yolov8-x-pose_640x640.dxnn",
]
HAND_MODELS = [
    f"{WS}/air_opi_scenarios/models/mediapipe-hands-lite_224x224.dxnn",
    f"{WS}/dx-app-examples/assets/models/HandLandmarkLite_1.dxnn",
]
GESTURE_MODEL = f"{HERE}/gesture.npz"

PERSON_CONF = 0.30
JOINT_CONF = 0.45
HAND_CONF = 0.40
GESTURE_CONF = 0.78
RAISE_SEC = 0.40
LOST_SEC = 0.25
HOLD_SEC = 0.35
EXIT_HOLD_SEC = 4.00
AWAY_SEC = 2.50
REPEAT = {"one": 0.15, "ok": 0.15, "rock": 0.75}

ROLE_COMMANDS = {
    "palm":  {"primary": ("재생 / 정지", "PLAY/PAUSE", "SPACE", "toggle_play"),
              "secondary": ("완전 종료(4초)", "EXIT (4s)", "q", "exit_app")},
    "one":   {"primary": ("볼륨 +", "VOL +", "0", "vol_up"),
              "secondary": ("볼륨 -", "VOL -", "9", "vol_down")},
    "peace": {"primary": ("5초 앞으로", "FWD +5s", "RIGHT", "seek_fwd"),
              "secondary": ("5초 뒤로", "BACK -5s", "LEFT", "seek_back")},
    "ok":    {"primary": ("밝기 +", "BRIGHT +", "4", "brt_up"),
              "secondary": ("밝기 -", "BRIGHT -", "3", "brt_down")},
    "rock":  {"primary": ("속도 +", "SPEED +", "]", "spd_up"),
              "secondary": ("속도 -", "SPEED -", "[", "spd_down")},
}
TABLE_ORDER = ["palm", "one", "peace", "ok", "rock"]
GESTURE_KO = {
    "palm": "손바닥",
    "one": "검지",
    "peace": "브이",
    "ok": "오케이",
    "rock": "록",
    "fist": "주먹(쉬기)",
    "no_gesture": "동작 아님",
}
GESTURE_EN = {
    "palm": "PALM",
    "one": "ONE",
    "peace": "PEACE",
    "ok": "OK",
    "rock": "ROCK",
    "fist": "FIST(REST)",
    "no_gesture": "NONE",
}
SIDE_KO = {"right": "오른손", "left": "왼손"}
ARM = {"left": (5, 7, 9), "right": (6, 8, 10)}
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

# (클릭 영역 좌표)
BADGE_RECT = (368, 9, 566, 37)
PLAYER_RECT = (744, 80, 1172, 228)
TABLE_RX, TABLE_RW, TABLE_C2Y = 732, 452, 304


# (실습 샘플 영상 자동 탐색)
def discover_sample_videos(user_video=None):
    if user_video:
        return [user_video] if os.path.isfile(user_video) else []
    found = []
    seen = set()
    skip = {"in.mp4", "out.mp4"}
    roots = [
        HERE,
        os.path.join(WS, "dx-all-suite"),
        os.path.join(WS, "air_opi_scenarios"),
        os.path.join(WS, "dx-app-examples"),
        WS,
    ]
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                low = fn.lower()
                if not low.endswith((".mp4", ".avi", ".mov", ".mkv")):
                    continue
                if low in skip:
                    continue
                full = os.path.abspath(os.path.join(dirpath, fn))
                if full not in seen:
                    seen.add(full)
                    found.append(full)
                    if len(found) >= 12:
                        return found
    return found


def resolve_role(side, left_handed):
    if left_handed:
        return "primary" if side == "left" else "secondary"
    return "primary" if side == "right" else "secondary"


def get_command(gesture, side, left_handed):
    role = resolve_role(side, left_handed)
    return ROLE_COMMANDS[gesture][role]


# (2. NPU 모델 및 하이브리드 분류기)
def pick(user, candidates, what):
    for p in ([user] if user else candidates):
        if os.path.isfile(p):
            return p
    sys.exit(f"[오류] {what} 모델이 없습니다: {user or candidates}")


def _parse_input_spec(engine, default_size=640):
    info = engine.get_input_tensors_info()[0]
    shape = list(info.get("shape", [1, default_size, default_size, 3]))
    dtype = info.get("dtype", np.uint8)
    is_nchw = False
    h = w = default_size
    if len(shape) == 4:
        if shape[1] in (1, 3, 4) and shape[2] > 4:
            is_nchw = True
            h, w = int(shape[2]), int(shape[3])
        else:
            h, w = int(shape[1]), int(shape[2])
    expects_float = (dtype == np.float32) or ("float" in str(dtype).lower())
    return h, w, is_nchw, expects_float


class Pose:
    def __init__(self, path):
        from dx_engine import InferenceEngine
        self.engine = InferenceEngine(path)
        self.h, self.w, self.is_nchw, self.expects_float = _parse_input_spec(self.engine, 640)

    def preprocess(self, frame):
        h, w = frame.shape[:2]
        gain = min(self.h / h, self.w / w)
        nw, nh = int(round(w * gain)), int(round(h * gain))
        left, top = (self.w - nw) // 2, (self.h - nh) // 2
        img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (nw, nh))
        img = cv2.copyMakeBorder(
            img, top, self.h - nh - top, left, self.w - nw - left,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        x = (img.astype(np.float32) / 255.0) if self.expects_float else img.astype(np.uint8)
        if self.is_nchw:
            x = np.transpose(x, (2, 0, 1))
        return np.ascontiguousarray(x), (gain, left, top)

    @staticmethod
    def postprocess(outputs, ctx):
        out = np.squeeze(np.asarray(outputs[0]))
        if out.ndim != 2:
            return None, None
        if out.shape[0] < out.shape[1]:
            out = out.T
        out = out[out[:, 4] >= PERSON_CONF]
        if len(out) == 0:
            return None, None
        best = out[np.argmax(out[:, 4] * out[:, 2] * out[:, 3])]
        gain, left, top = ctx
        kp = best[5:].reshape(17, 3).copy()
        kp[:, 0] = (kp[:, 0] - left) / gain
        kp[:, 1] = (kp[:, 1] - top) / gain
        return kp, best


class Hand:
    def __init__(self, path):
        from dx_engine import InferenceEngine
        self.engine = InferenceEngine(path)
        h, _, self.is_nchw, self.expects_float = _parse_input_spec(self.engine, 224)
        self.size = h
        self.prev = None
        self.raw = None

    def reset(self):
        self.prev = None

    def region(self, kp, side):
        _, e, w = ARM[side]
        wrist = kp[w, :2]
        shoulder_w = float(np.linalg.norm(kp[5, :2] - kp[6, :2]))
        fore = wrist - kp[e, :2]
        length = float(np.linalg.norm(fore))
        base = max(length, 0.65 * shoulder_w, 20.0)
        if self.prev and self.prev[0] == side:
            lm = self.prev[1]
            if float(np.linalg.norm(lm[0] - wrist)) < 0.6 * base:
                up = lm[9] - lm[0]
                palm = float(np.linalg.norm(up))
                if palm > 5.0:
                    box = lm.max(0) - lm.min(0)
                    center = (lm.max(0) + lm.min(0)) / 2.0
                    return center, up / palm, max(1.5 * float(box.max()), 2.6 * palm)
        reliable = kp[e, 2] >= JOINT_CONF and length > 0.35 * shoulder_w
        up = (fore / length) if reliable else np.array([0.0, -1.0], np.float32)
        return wrist + up * 0.38 * base, up, 1.15 * base

    def run(self, frame, kp, side):
        center, up, size = self.region(kp, side)
        right = np.array([-up[1], up[0]], dtype=np.float32)
        half, n = size / 2.0, self.size
        src = np.float32([
            center - right * half + up * half,
            center + right * half + up * half,
            center - right * half - up * half,
        ])
        m = cv2.getAffineTransform(src, np.float32([[0, 0], [n, 0], [0, n]]))
        crop = cv2.cvtColor(cv2.warpAffine(frame, m, (n, n)), cv2.COLOR_BGR2RGB)
        x = (crop.astype(np.float32) / 255.0) if self.expects_float else crop.astype(np.uint8)
        if self.is_nchw:
            x = np.transpose(x, (2, 0, 1))
        outs = [np.asarray(o, dtype=np.float32).ravel() for o in self.engine.run([np.ascontiguousarray(x)])]
        self.raw = outs
        points = [o for o in outs if o.size == 63]
        flags = [float(o[0]) for o in outs if o.size == 1]
        if not points:
            self.prev = None
            return None, None
        lm = max(points, key=lambda o: float(np.abs(o).max())).reshape(21, 3)
        if flags:
            score = flags[0]
            if score < 0.0 or score > 1.0:
                score = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, score))))
            if score < HAND_CONF:
                self.prev = None
                return None, None
        local = lm[:, :2].astype(np.float32)
        if local.max() <= 1.5:
            local = local * n
        inv = cv2.invertAffineTransform(m)
        world = local @ inv[:, :2].T + inv[:, 2]
        self.prev = (side, world)
        return world, local


# (오케이 수신호 기하 판정: 엄지4-검지8 맞닿음 + 중지/약지/새끼 펼침)
def detect_ok_sign(pts):
    wrist = pts[0]
    palm_size = float(np.linalg.norm(pts[9] - wrist))
    if palm_size < 1e-4:
        return False
    d_pinch = float(np.linalg.norm(pts[4] - pts[8]))
    if d_pinch > palm_size * 0.48:
        return False

    ext_three = []
    for mcp, pip, tip in ((9, 10, 12), (13, 14, 16), (17, 18, 20)):
        d_tip = float(np.linalg.norm(pts[tip] - wrist))
        d_pip = float(np.linalg.norm(pts[pip] - wrist))
        d_mcp = float(np.linalg.norm(pts[mcp] - wrist))
        ext_three.append(d_tip > d_pip * 1.05 and d_tip > d_mcp * 1.15)

    if sum(ext_three) < 2 or (not ext_three[0]):
        return False

    d_idx = float(np.linalg.norm(pts[8] - wrist))
    d_mid = float(np.linalg.norm(pts[12] - wrist))
    if d_idx > d_mid * 0.96:
        return False
    return True


class HybridGesture:
    def __init__(self, path):
        g = np.load(path)
        self.layers = [(g[f"w{i}"], g[f"b{i}"]) for i in range(3)]
        self.names = [str(c) for c in g["classes"]]

    def __call__(self, pts):
        if detect_ok_sign(pts):
            return "ok", 0.96
        lo, hi = pts.min(0), pts.max(0)
        x = ((pts - lo) / np.maximum(hi - lo, 1e-6)).ravel()
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < 2:
                x = np.maximum(x, 0.0)
        p = np.exp(x - x.max())
        p /= p.sum()
        k = int(p.argmax())
        name = self.names[k]
        if name == "three":
            return "no_gesture", float(p[k])
        return name, float(p[k])


def rule_gesture(pts):
    if detect_ok_sign(pts):
        return "ok", 1.0
    d = np.linalg.norm(pts - pts[0], axis=1)
    ext = tuple(int(d[t] > d[t - 2]) for t in (8, 12, 16, 20))
    return {
        (1, 1, 1, 1): "palm",
        (1, 0, 0, 0): "one",
        (1, 1, 0, 0): "peace",
        (1, 0, 0, 1): "rock",
        (0, 0, 0, 0): "fist",
    }.get(ext, "no_gesture"), 1.0


# (3. 손 들기 스위치, 커스텀 기능 ON/OFF, 가속 명령 확정, 미디어 상태)
class Controller:
    def __init__(self, gate=True, left_handed=False, disabled=None):
        self.gate = gate
        self.left_handed = left_handed
        self.enabled = {g: True for g in TABLE_ORDER}
        if disabled:
            for g in disabled:
                if g in self.enabled:
                    self.enabled[g] = False
        self.up = {"left": None, "right": None}
        self.seen = {"left": -9.0, "right": -9.0}
        self.side = None
        self.both_up = False
        self.cur = None
        self.since = 0.0
        self.last = -9.0
        self.fired = False
        self.raise_progress = 0.0
        self.hold_progress = 0.0
        self.holding_exit = False
        self.exit_remaining = EXIT_HOLD_SEC
        self.disabled_gesture = None
        self.repeat_count = 0

    def toggle_handedness(self):
        self.left_handed = not self.left_handed
        self.cur = None
        self.fired = False
        self.hold_progress = 0.0
        self.holding_exit = False
        self.exit_remaining = EXIT_HOLD_SEC
        self.repeat_count = 0

    def toggle_feature(self, gkey):
        if gkey not in self.enabled:
            return
        self.enabled[gkey] = not self.enabled[gkey]
        if self.cur == gkey:
            self.cur = None
            self.fired = False
            self.hold_progress = 0.0
            self.holding_exit = False
            self.repeat_count = 0

    def raised(self, t, kp):
        for side, (s, _, w) in ARM.items():
            ok = kp is not None and kp[s, 2] >= JOINT_CONF and kp[w, 2] >= JOINT_CONF
            if ok and (kp[w, 1] < kp[s, 1] or not self.gate):
                self.up[side] = t if self.up[side] is None else self.up[side]
                self.seen[side] = t
            elif t - self.seen[side] > LOST_SEC:
                self.up[side] = None

        up = [s for s in ARM if self.up[s] is not None]
        self.both_up = (len(up) == 2 and self.gate)
        if not self.gate and len(up) == 2:
            up = [min(up, key=lambda s: kp[ARM[s][2], 1])] if kp is not None else []

        if len(up) == 1:
            elapsed = t - self.up[up[0]]
            self.raise_progress = 1.0 if not self.gate else min(1.0, max(0.0, elapsed / RAISE_SEC))
            side = up[0] if (not self.gate or elapsed >= RAISE_SEC) else None
        else:
            self.raise_progress = 0.0
            side = None

        if side != self.side:
            self.side, self.cur, self.fired = side, None, False
            self.hold_progress, self.holding_exit = 0.0, False
            self.exit_remaining = EXIT_HOLD_SEC
            self.disabled_gesture = None
            self.repeat_count = 0
        return side

    @staticmethod
    def _accel_step(cnt):
        if cnt <= 4:
            return 1
        if cnt <= 8:
            return 2
        if cnt <= 12:
            return 4
        return 6

    def decide(self, t, name, conf):
        self.holding_exit = False
        self.exit_remaining = EXIT_HOLD_SEC
        self.disabled_gesture = None
        if self.side is None or name is None or conf < GESTURE_CONF:
            self.hold_progress = 0.0
            return None
        if name in ROLE_COMMANDS and not self.enabled.get(name, True):
            self.disabled_gesture = name
            self.cur = None
            self.fired = False
            self.hold_progress = 0.0
            self.repeat_count = 0
            return None
        if name != self.cur:
            self.cur, self.since, self.fired = name, t, False
            self.hold_progress = 0.0
            self.repeat_count = 0
            return None
        if name not in ROLE_COMMANDS:
            self.hold_progress = 0.0
            return None

        _, _, _, action_id = get_command(name, self.side, self.left_handed)
        req_hold = EXIT_HOLD_SEC if action_id == "exit_app" else HOLD_SEC
        elapsed = t - self.since
        if action_id == "exit_app":
            self.holding_exit = True
            self.exit_remaining = max(0.0, EXIT_HOLD_SEC - elapsed)
        self.hold_progress = min(1.0, max(0.0, elapsed / req_hold))
        if elapsed < req_hold:
            return None
        if not self.fired or (name in REPEAT and t - self.last >= REPEAT[name]):
            self.fired, self.last = True, t
            self.repeat_count += 1
            step = self._accel_step(self.repeat_count) if name in ("one", "ok") else 1
            return name, self.side, action_id, step
        return None


class MediaState:
    def __init__(self, video_paths=None, use_mpv=False, away_pause=True):
        self.playing = True
        self.auto_paused = False
        self.volume = 60
        self.brightness = 65
        self.speed = 1.0
        self.pos_sec = 0.0
        self.should_exit = False
        self.away_pause = away_pause
        self._last_person_t = None
        self._anim_t = 0.0
        self._eq_phase = 0.0
        self._frame_acc = 0.0
        self.video_paths = list(video_paths or [])
        self.video_idx = 0
        self.video_name = "내장 데모"
        self.cap = None
        self.vid_fps = 30.0
        self.vid_frames = 0
        self.last_vid_frame = None
        first_vid = self.video_paths[0] if self.video_paths else None
        self.mpv = MpvBridge(first_vid) if (first_vid and use_mpv) else None
        if first_vid and not use_mpv:
            self._open_video(0)

    def _open_video(self, idx):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if not self.video_paths or cv2 is None:
            self.video_name = "내장 데모"
            return
        self.video_idx = idx % len(self.video_paths)
        path = self.video_paths[self.video_idx]
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            self.cap = cap
            f = cap.get(cv2.CAP_PROP_FPS)
            self.vid_fps = f if 1.0 < f < 120.0 else 30.0
            self.vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.pos_sec = 0.0
            self._frame_acc = 1.0
            self.last_vid_frame = None
            self.video_name = os.path.basename(path)
        else:
            self.video_name = "내장 데모"

    def next_video(self):
        if len(self.video_paths) > 1 and self.mpv is None:
            self._open_video(self.video_idx + 1)
            print(f"[영상 변경] {self.video_name}", flush=True)

    def apply(self, action_id, mpv_key, step=1):
        if self.mpv is not None:
            self.mpv.press(mpv_key)

        if action_id == "toggle_play":
            self.playing = not self.playing
            self.auto_paused = False
        elif action_id == "exit_app":
            self.should_exit = True
        elif action_id == "seek_fwd":
            self.pos_sec += 5.0
            if self.cap is not None and self.vid_frames > 0:
                target_f = int(self.pos_sec * self.vid_fps) % self.vid_frames
                self.pos_sec = target_f / self.vid_fps
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                self._frame_acc = 1.0
        elif action_id == "seek_back":
            self.pos_sec = max(0.0, self.pos_sec - 5.0)
            if self.cap is not None and self.vid_frames > 0:
                target_f = int(self.pos_sec * self.vid_fps) % self.vid_frames
                self.pos_sec = target_f / self.vid_fps
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
                self._frame_acc = 1.0
        elif action_id == "vol_up":
            self.volume = min(100, self.volume + step)
        elif action_id == "vol_down":
            self.volume = max(0, self.volume - step)
        elif action_id == "brt_up":
            self.brightness = min(100, self.brightness + step)
        elif action_id == "brt_down":
            self.brightness = max(10, self.brightness - step)
        elif action_id == "spd_up":
            self.speed = round(min(2.0, self.speed + 0.25), 2)
        elif action_id == "spd_down":
            self.speed = round(max(0.5, self.speed - 0.25), 2)

    def tick(self, dt, person_present, now):
        if self.away_pause:
            if person_present:
                self._last_person_t = now
                if self.auto_paused:
                    self.playing = True
                    self.auto_paused = False
            else:
                if self._last_person_t is None:
                    self._last_person_t = now
                elif self.playing and (now - self._last_person_t) >= AWAY_SEC:
                    self.playing = False
                    self.auto_paused = True

        if self.playing:
            self.pos_sec += dt * self.speed
            self._anim_t += dt * self.speed
            self._eq_phase += dt * 7.0 * self.speed
            if self.cap is not None:
                self._frame_acc += dt * self.vid_fps * self.speed

    def next_preview(self, w, h):
        if self.cap is not None and cv2 is not None:
            steps = int(self._frame_acc) if self.playing else (1 if self.last_vid_frame is None else 0)
            if steps > 0:
                self._frame_acc = max(0.0, self._frame_acc - steps)
                steps = min(steps, 4)
                frame = None
                for _ in range(steps):
                    ok, f = self.cap.read()
                    if not ok:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.pos_sec = 0.0
                        ok, f = self.cap.read()
                    if ok:
                        frame = f
                if frame is not None:
                    self.last_vid_frame = cv2.resize(frame, (w, h))
            base = self.last_vid_frame.copy() if self.last_vid_frame is not None else np.zeros((h, w, 3), dtype=np.uint8)
        else:
            base = np.zeros((h, w, 3), dtype=np.uint8)
            y_grad = np.linspace(28, 125, h, dtype=np.uint8)[:, None]
            base[:, :, 0] = np.clip(y_grad + 55, 0, 255)
            base[:, :, 1] = np.clip(y_grad + 20, 0, 255)
            base[:, :, 2] = 25
            if cv2 is not None:
                pts = [
                    [x, int(h * 0.50 + 28 * math.sin(x * 0.025 + self._anim_t * 2.4))]
                    for x in range(0, w + 12, 12)
                ]
                cv2.polylines(base, [np.array(pts, dtype=np.int32)], False, (240, 225, 130), 3)
                cx = int(w * 0.5 + (w * 0.28) * math.sin(self._anim_t * 0.9))
                cv2.circle(base, (cx, int(h * 0.36)), 18, (110, 210, 255), -1)

        scale = 0.15 + 1.05 * (self.brightness / 100.0)
        img = np.clip(base.astype(np.float32) * scale, 0, 255).astype(np.uint8)

        if cv2 is not None:
            n_bars = 16
            bar_w = 10
            gap = 4
            start_x = (w - (n_bars * (bar_w + gap))) // 2
            base_y = h - 10
            max_h = 34
            vr = 0.0 if (not self.playing) else (self.volume / 100.0)
            for i in range(n_bars):
                if vr < 0.01:
                    bh = 3
                else:
                    wave = 0.45 + 0.55 * math.sin(self._eq_phase + i * 0.6)
                    env = 1.0 - abs(i - (n_bars - 1) / 2.0) / (n_bars * 0.72)
                    bh = max(4, int(max_h * vr * wave * env))
                x1 = start_x + i * (bar_w + gap)
                cv2.rectangle(img, (x1, base_y - bh), (x1 + bar_w, base_y), (145, 230, 120), -1)

            if not self.playing:
                cv2.rectangle(img, (w // 2 - 18, h // 2 - 20), (w // 2 - 6, h // 2 + 20), (245, 245, 245), -1)
                cv2.rectangle(img, (w // 2 + 6, h // 2 - 20), (w // 2 + 18, h // 2 + 20), (245, 245, 245), -1)
        return img

    def close(self):
        if self.cap is not None:
            self.cap.release()
        if self.mpv is not None:
            self.mpv.close()


class MpvBridge:
    def __init__(self, video):
        self.proc = self.sock = None
        if not video or not os.path.isfile(video) or not shutil.which("mpv"):
            return
        path = f"/tmp/gesture_mpv_{os.getpid()}.sock"
        self.proc = subprocess.Popen(
            ["mpv", "--pause", "--loop=inf", "--force-window=yes", "--geometry=50%+0+0", f"--input-ipc-server={path}", video],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(40):
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(path)
                s.setblocking(False)
                self.sock = s
                return
            except OSError:
                s.close()
                time.sleep(0.1)

    def press(self, key):
        if not self.sock:
            return
        try:
            self.sock.sendall((json.dumps({"command": ["keypress", key]}) + "\n").encode())
            while self.sock.recv(65536):
                pass
        except BlockingIOError:
            pass
        except OSError:
            self.sock = None

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


# (4. 한글 폰트 로더 및 2단 대시보드 UI)
class KoreanTextRenderer:
    def __init__(self):
        self.enabled = False
        self.fonts = {}
        if ImageFont is None:
            return
        candidates_bold = [
            f"{HERE}/fonts/NanumGothicBold.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/unfonts-core/UnDotumBold.ttf",
            "C:/Windows/Fonts/NanumGothicBold.ttf",
            "C:/Windows/Fonts/malgunbd.ttf",
        ]
        candidates_reg = [
            f"{HERE}/fonts/NanumGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf",
            "C:/Windows/Fonts/NanumGothic.ttf",
            "C:/Windows/Fonts/malgun.ttf",
        ]
        bold_p = next((p for p in candidates_bold if os.path.isfile(p)), None)
        reg_p = next((p for p in candidates_reg if os.path.isfile(p)), bold_p)
        if not bold_p and reg_p:
            bold_p = reg_p
        if not bold_p:
            return
        try:
            self.fonts = {
                "title": ImageFont.truetype(bold_p, 21),
                "badge": ImageFont.truetype(bold_p, 15),
                "h2": ImageFont.truetype(bold_p, 15),
                "status": ImageFont.truetype(bold_p, 20),
                "toast": ImageFont.truetype(bold_p, 24),
                "stat_k": ImageFont.truetype(reg_p, 13),
                "stat_v": ImageFont.truetype(bold_p, 17),
                "th": ImageFont.truetype(reg_p, 12),
                "td": ImageFont.truetype(reg_p, 14),
                "td_b": ImageFont.truetype(bold_p, 14),
                "pill": ImageFont.truetype(bold_p, 11),
                "sub": ImageFont.truetype(reg_p, 13),
                "log": ImageFont.truetype(reg_p, 13),
                "log_b": ImageFont.truetype(bold_p, 13),
            }
            self.enabled = True
        except Exception:
            self.enabled = False

    def render_texts(self, canvas_bgr, items):
        if not self.enabled:
            if cv2 is not None:
                for x, y, _, en_txt, key, rgb in items:
                    scale = 0.65 if key in ("title", "status", "toast") else 0.44
                    thick = 2 if key in ("title", "status", "toast", "h2", "stat_v", "td_b") else 1
                    bgr = (rgb[2], rgb[1], rgb[0])
                    cv2.putText(canvas_bgr, en_txt, (x, y + 14), cv2.FONT_HERSHEY_SIMPLEX, scale, bgr, thick)
            return canvas_bgr

        img_rgb = Image.fromarray(canvas_bgr[:, :, ::-1])
        draw = ImageDraw.Draw(img_rgb)
        for x, y, ko_txt, _, key, rgb in items:
            draw.text((x, y), ko_txt, font=self.fonts[key], fill=rgb)
        return np.asarray(img_rgb)[:, :, ::-1].copy()


def _card(canvas, x, y, w, h):
    if cv2 is not None:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 255), -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (214, 218, 213), 1)
    else:
        canvas[y : y + h, x : x + w] = (255, 255, 255)


def draw_dashboard(
    frame, kp, hand, ctl, name, conf, media, events, last_hit, last_hit_t, now, fps, pose_ms, hand_ms, mode_tag, kr
):
    W, H = 1200, 680
    canvas = np.full((H, W, 3), (243, 245, 244), dtype=np.uint8)
    texts = []

    # (상단 헤더 및 오른손/왼손잡이 모드 배지)
    texts.append((18, 12, "DEEPX NPU 손동작 미디어 제어기", "DEEPX NPU Gesture Controller", "title", (29, 36, 33)))
    hand_ko = "왼손잡이 모드 (H/클릭)" if ctl.left_handed else "오른손잡이 모드 (H/클릭)"
    hand_en = "LEFT-HANDED (H)" if ctl.left_handed else "RIGHT-HANDED (H)"
    bx0, by0, bx1, by1 = BADGE_RECT
    badge_bg = (212, 232, 250) if ctl.left_handed else (218, 240, 228)
    badge_fg = (168, 84, 16) if ctl.left_handed else (11, 122, 85)
    if cv2 is not None:
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), badge_bg, -1)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (185, 200, 192), 1)
    else:
        canvas[by0:by1, bx0:bx1] = badge_bg
    texts.append((bx0 + 12, by0 + 5, hand_ko, hand_en, "badge", badge_fg))
    texts.append((
        585, 15,
        f"{mode_tag}  |  앱 {fps:4.1f} FPS  |  자세 {pose_ms:4.1f}ms · 손 {hand_ms:4.1f}ms",
        f"{mode_tag} | {fps:4.1f} FPS | P:{pose_ms:4.1f}ms H:{hand_ms:4.1f}ms",
        "sub", (93, 105, 99),
    ))

    # (좌측 카드: 카메라 + 스켈레톤 + 상태)
    lx, ly, lw, lh = 16, 46, 700, 618
    _card(canvas, lx, ly, lw, lh)

    cam = frame.copy()
    if cv2 is not None:
        if kp is not None:
            for s, (a, b, c) in ARM.items():
                col = (85, 210, 60) if s == ctl.side else (102, 209, 255)
                for p, q in ((a, b), (b, c)):
                    if min(kp[p, 2], kp[q, 2]) >= 0.30:
                        cv2.line(cam, tuple(map(int, kp[p, :2])), tuple(map(int, kp[q, :2])), col, 4)
            if min(kp[5, 2], kp[6, 2]) >= 0.30:
                cv2.line(cam, tuple(map(int, kp[5, :2])), tuple(map(int, kp[6, :2])), (102, 209, 255), 3)
        if hand is not None:
            for a, b in BONES:
                cv2.line(cam, tuple(map(int, hand[a])), tuple(map(int, hand[b])), (151, 220, 61), 3)
            for pt in hand:
                cv2.circle(cam, tuple(map(int, pt)), 3, (85, 122, 11), -1)
        cam = cv2.flip(cam, 1)
        stage_w, stage_h = lw - 24, 500
        cam_rs = cv2.resize(cam, (stage_w, stage_h))
    else:
        stage_w, stage_h = lw - 24, 500
        cam_rs = np.full((stage_h, stage_w, 3), 24, dtype=np.uint8)

    sx, sy = lx + 12, ly + 12
    canvas[sy : sy + stage_h, sx : sx + stage_w] = cam_rs
    if cv2 is not None:
        cv2.rectangle(canvas, (sx, sy), (sx + stage_w, sy + stage_h), (40, 44, 42), 1)

    # (중앙 토스트 알림)
    if last_hit is not None and (now - last_hit_t) < 0.9:
        g_k, s_k, step_k = last_hit
        ko_lbl, en_lbl, _, act_id = get_command(g_k, s_k, ctl.left_handed)
        if g_k in ("one", "ok"):
            ko_lbl = f"{ko_lbl}{step_k}"
            en_lbl = f"{en_lbl}{step_k}"
        bx, by, bw, bh = sx + stage_w // 2 - 155, sy + stage_h // 2 - 28, 310, 56
        roi = canvas[by : by + bh, bx : bx + bw]
        box_col = (30, 30, 120) if act_id == "exit_app" else (25, 35, 30)
        box = np.full_like(roi, box_col)
        if cv2 is not None:
            canvas[by : by + bh, bx : bx + bw] = cv2.addWeighted(box, 0.80, roi, 0.20, 0)
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (151, 220, 61), 2)
        else:
            canvas[by : by + bh, bx : bx + bw] = box
        texts.append((bx + 26, by + 15, f"{SIDE_KO[s_k]} · {ko_lbl}", f"{s_k.upper()} {en_lbl}", "toast", (240, 255, 245)))

    # (진행 바: 손 들기 / 명령 확정 / 4초 종료 카운트다운)
    bar_y = sy + stage_h + 10
    if cv2 is not None:
        cv2.rectangle(canvas, (sx, bar_y), (sx + stage_w, bar_y + 10), (225, 230, 226), -1)
    else:
        canvas[bar_y : bar_y + 10, sx : sx + stage_w] = (225, 230, 226)
    prog = ctl.hold_progress if ctl.side else ctl.raise_progress
    if ctl.holding_exit:
        pcol = (60, 60, 235)
    elif ctl.side:
        pcol = (85, 122, 11)
    else:
        pcol = (16, 140, 210)
    if prog > 0.01:
        pw_fill = int(stage_w * prog)
        if cv2 is not None:
            cv2.rectangle(canvas, (sx, bar_y), (sx + pw_fill, bar_y + 10), pcol, -1)
        else:
            canvas[bar_y : bar_y + 10, sx : sx + pw_fill] = pcol

    # (하단 상태 텍스트)
    if media.auto_paused:
        s_ko, s_en, s_rgb = "자리 비움 - 자동 일시정지", "AUTO PAUSED (AWAY)", (168, 84, 16)
    elif ctl.both_up:
        s_ko, s_en, s_rgb = "두 손을 모두 들어 일시 정지", "BOTH HANDS UP - PAUSED", (168, 84, 16)
    elif ctl.holding_exit:
        s_ko = f"완전 종료 유지 중... ({ctl.exit_remaining:.1f}초 남음)"
        s_en = f"HOLDING EXIT... ({ctl.exit_remaining:.1f}s left)"
        s_rgb = (210, 45, 45)
    elif ctl.disabled_gesture is not None:
        dg = ctl.disabled_gesture
        s_ko = f"{GESTURE_KO[dg]} 기능이 꺼져 있습니다 (1~5키/클릭으로 켜기)"
        s_en = f"{GESTURE_EN[dg]} IS DISABLED (Press 1-5)"
        s_rgb = (130, 136, 133)
    elif ctl.side:
        g_ko = GESTURE_KO.get(name, "손을 찾는 중...") if name else "손을 찾는 중..."
        g_en = GESTURE_EN.get(name, "TRACKING...") if name else "TRACKING..."
        s_ko, s_en, s_rgb = f"{SIDE_KO[ctl.side]}: {g_ko}", f"{ctl.side.upper()}: {g_en}", (11, 122, 85)
    elif kp is not None:
        s_ko, s_en, s_rgb = "조작 꺼짐 (한 손을 어깨 위로 드세요)", "OFF - RAISE ONE HAND", (29, 36, 33)
    else:
        s_ko, s_en, s_rgb = "사람을 찾는 중 (어깨까지 보이게 앉으세요)", "SEARCHING PERSON...", (93, 105, 99)

    texts.append((sx, bar_y + 20, s_ko, s_en, "status", s_rgb))
    c_ko = f"확신도 {int(conf * 100)}%" if name else "확신도 -"
    c_en = f"Conf {int(conf * 100)}%" if name else "Conf -"
    texts.append((
        sx, bar_y + 54,
        f"{c_ko}  |  1~5: ON·OFF  |  H: 좌우반전  |  F: 전체화면  |  Q: 종료",
        f"{c_en} | 1-5:Toggle | H:Hand | Q:Quit",
        "sub", (93, 105, 99),
    ))

    # (우측 카드 1: 플레이어 + 5대 상태)
    rx, rw = TABLE_RX, TABLE_RW
    c1y, c1h = 46, 246
    _card(canvas, rx, c1y, rw, c1h)
    vname = media.video_name[:22]
    v_hint = " (V/클릭 변경)" if len(media.video_paths) > 1 else ""
    texts.append((rx + 14, c1y + 9, f"플레이어 · {vname}{v_hint}", f"PLAYER: {vname}", "h2", (29, 36, 33)))
    pw, ph = rw - 24, 148
    prev_img = media.next_preview(pw, ph)
    canvas[c1y + 34 : c1y + 34 + ph, rx + 12 : rx + 12 + pw] = prev_img
    if cv2 is not None:
        cv2.rectangle(canvas, (rx + 12, c1y + 34), (rx + 12 + pw, c1y + 34 + ph), (200, 206, 202), 1)

    mm, ss = divmod(int(media.pos_sec), 60)
    st_ko = "재생 중" if media.playing else ("자리비움" if media.auto_paused else "일시정지")
    st_en = "PLAY" if media.playing else ("AWAY" if media.auto_paused else "PAUSE")
    stats = [
        ("상태", "STATE", st_ko, st_en),
        ("위치", "TIME", f"{mm:02d}:{ss:02d}", f"{mm:02d}:{ss:02d}"),
        ("볼륨", "VOL", f"{media.volume}%", f"{media.volume}%"),
        ("밝기", "BRT", f"{media.brightness}%", f"{media.brightness}%"),
        ("속도", "SPD", f"{media.speed:.2f}x", f"{media.speed:.2f}x"),
    ]
    col_w = (rw - 24) // 5
    for idx, (kk, ke, vk, ve) in enumerate(stats):
        cx = rx + 16 + idx * col_w
        texts.append((cx, c1y + 190, kk, ke, "stat_k", (93, 105, 99)))
        vrgb = (11, 122, 85) if (idx == 0 and media.playing) else (29, 36, 33)
        texts.append((cx, c1y + 210, vk, ve, "stat_v", vrgb))

    # (우측 카드 2: 커스텀 기능 ON/OFF 표 + 하이라이트)
    c2y, c2h = TABLE_C2Y, 212
    _card(canvas, rx, c2y, rw, c2h)
    texts.append((rx + 14, c2y + 9, "커스텀 명령 10가지  (클릭 / 1~5 ON·OFF)", "CUSTOM COMMANDS (1-5 ON/OFF)", "h2", (29, 36, 33)))
    hx = [rx + 14, rx + 104, rx + 156, rx + 306]
    texts.append((hx[0], c2y + 35, "손 모양", "KEY", "th", (93, 105, 99)))
    texts.append((hx[1], c2y + 35, "상태", "SW", "th", (93, 105, 99)))
    r_head = "오른손 (보조)" if ctl.left_handed else "오른손 (주)"
    l_head = "왼손 (주)" if ctl.left_handed else "왼손 (보조)"
    texts.append((hx[2], c2y + 35, r_head, "RIGHT", "th", (93, 105, 99)))
    texts.append((hx[3], c2y + 35, l_head, "LEFT", "th", (93, 105, 99)))
    if cv2 is not None:
        cv2.line(canvas, (rx + 12, c2y + 54), (rx + rw - 12, c2y + 54), (214, 218, 213), 1)

    active_recent = (last_hit[0], last_hit[1]) if (last_hit is not None and (now - last_hit_t) < 1.2) else None
    for row_i, gkey in enumerate(TABLE_ORDER):
        ry = c2y + 58 + row_i * 29
        is_on = ctl.enabled.get(gkey, True)
        r_ko, r_en, _, r_act = get_command(gkey, "right", ctl.left_handed)
        l_ko, l_en, _, l_act = get_command(gkey, "left", ctl.left_handed)
        is_r = is_on and ((active_recent == (gkey, "right")) or (ctl.side == "right" and name == gkey))
        is_l = is_on and ((active_recent == (gkey, "left")) or (ctl.side == "left" and name == gkey))

        if not is_on:
            canvas[ry : ry + 26, rx + 12 : rx + rw - 12] = (245, 246, 245)
        else:
            if is_r:
                hl = (220, 225, 252) if r_act == "exit_app" else (228, 239, 213)
                canvas[ry : ry + 26, hx[2] - 6 : hx[3] - 8] = hl
            if is_l:
                hl = (220, 225, 252) if l_act == "exit_app" else (228, 239, 213)
                canvas[ry : ry + 26, hx[3] - 6 : rx + rw - 12] = hl

        # (ON/OFF 토글 배지)
        px0, py0, px1, py1 = hx[1] - 2, ry + 4, hx[1] + 36, ry + 22
        pill_bg = (212, 238, 222) if is_on else (225, 227, 226)
        pill_fg = (11, 122, 85) if is_on else (120, 126, 123)
        canvas[py0:py1, px0:px1] = pill_bg
        texts.append((px0 + (8 if is_on else 6), py0 + 3, "ON" if is_on else "OFF", "ON" if is_on else "OFF", "pill", pill_fg))

        dim = (165, 170, 168)
        g_rgb = (29, 36, 33) if is_on else dim
        r_rgb = dim if not is_on else ((195, 45, 45) if r_act == "exit_app" else (29, 36, 33))
        l_rgb = dim if not is_on else ((195, 45, 45) if l_act == "exit_app" else (29, 36, 33))

        texts.append((hx[0], ry + 5, f"{row_i + 1} {GESTURE_KO[gkey]}", f"{row_i + 1} {GESTURE_EN[gkey]}", "td", g_rgb))
        texts.append((hx[2], ry + 5, r_ko, r_en, "td_b" if is_r else "td", r_rgb))
        texts.append((hx[3], ry + 5, l_ko, l_en, "td_b" if is_l else "td", l_rgb))
        if cv2 is not None:
            cv2.line(canvas, (rx + 12, ry + 28), (rx + rw - 12, ry + 28), (235, 238, 236), 1)

    # (우측 카드 3: 실행 기록)
    c3y, c3h = 528, 136
    _card(canvas, rx, c3y, rw, c3h)
    texts.append((rx + 14, c3y + 9, f"실행 기록 ({len(events)}건)", f"LOG ({len(events)})", "h2", (29, 36, 33)))
    recent = events[-4:][::-1]
    for idx, (stmp, sd, gn, cf, lbl_ko, lbl_en) in enumerate(recent):
        ly_row = c3y + 38 + idx * 23
        ko_line = f"[{stmp}] {SIDE_KO[sd]} {GESTURE_KO.get(gn, gn)} -> {lbl_ko} ({float(cf) * 100:.0f}%)"
        en_line = f"[{stmp}] {sd.upper()} {gn} -> {lbl_en} ({float(cf) * 100:.0f}%)"
        rgb = (11, 122, 85) if idx == 0 else (80, 90, 85)
        texts.append((rx + 14, ly_row, ko_line, en_line, "log_b" if idx == 0 else "log", rgb))

    return kr.render_texts(canvas, texts)


def print_raw(pose_best, hand_outs, gesture):
    print("\n===== Raw output 실제 값 =====")
    b = pose_best
    print(f"[자세] 선택된 후보의 56개 값\n  0~3 cx,cy,w,h = {np.round(b[:4], 1)}\n  4   사람 점수 = {b[4]:.4f}")
    for i, n in ((5, "왼쪽 어깨"), (6, "오른쪽 어깨"), (9, "왼쪽 손목"), (10, "오른쪽 손목")):
        o = 5 + 3 * i
        print(f"  {o}~{o + 2} {n} x,y,신뢰도 = {b[o]:.1f}, {b[o + 1]:.1f}, {b[o + 2]:.4f}")
    for i, o in enumerate(hand_outs):
        print(
            f"[손] 출력 {i}: {o.size}개, 최소 {o.min():.4f}, 최대 {o.max():.4f}"
            + (f", 0번 점(손목) x,y,z = {np.round(o[:3], 2)}" if o.size == 63 else "")
        )
    print(f"[분류] {gesture[0]} 확률 {gesture[1]:.4f}\n==============================\n", flush=True)


# (5. 마우스 클릭 콜백)
def handle_click(x, y, ctl, media=None):
    bx0, by0, bx1, by1 = BADGE_RECT
    if bx0 <= x <= bx1 and by0 <= y <= by1:
        ctl.toggle_handedness()
        print(f"[모드 전환] {'왼손잡이' if ctl.left_handed else '오른손잡이'} 모드", flush=True)
        return
    px0, py0, px1, py1 = PLAYER_RECT
    if media is not None and px0 <= x <= px1 and py0 <= y <= py1:
        media.next_video()
        return
    if TABLE_RX + 12 <= x <= TABLE_RX + TABLE_RW - 12:
        for row_i, gkey in enumerate(TABLE_ORDER):
            ry = TABLE_C2Y + 58 + row_i * 29
            if ry <= y <= ry + 27:
                ctl.toggle_feature(gkey)
                st = "ON" if ctl.enabled[gkey] else "OFF"
                print(f"[커스텀] {GESTURE_KO[gkey]} 기능 -> {st}", flush=True)
                return


# (6. 메인 루프)
def main():
    ap = argparse.ArgumentParser(description="DEEPX NPU 손동작 미디어 제어기")
    ap.add_argument("-m", "--pose", help="자세 모델 .dxnn")
    ap.add_argument("--hand", help="손 관절 모델 .dxnn")
    ap.add_argument("-i", "--input", default="0", help="카메라 번호, /dev/videoN, 또는 동영상 파일")
    ap.add_argument("-p", "--play", help="조작할 동영상 (.mp4)")
    ap.add_argument("--mpv", action="store_true", help="외부 mpv 창도 함께 연동")
    ap.add_argument("--left-handed", action="store_true", help="왼손잡이 모드로 시작 (좌우 반전)")
    ap.add_argument("--disable", default="", help="초기 비활성화할 기능 (예: rock,peace)")
    ap.add_argument("--async", dest="use_async", action="store_true", help="자세 모델 비동기 실행")
    ap.add_argument("--no-gate", action="store_true", help="손 들기 조건 끄기")
    ap.add_argument("--rule", action="store_true", help="학습 모델 대신 규칙 사용")
    ap.add_argument("--no-away-pause", action="store_true", help="자리 비움 자동정지 끄기")
    ap.add_argument("--fullscreen", action="store_true", help="전체화면으로 시작")
    ap.add_argument("--no-show", action="store_true", help="화면 창 없이 실행")
    ap.add_argument("--save", help="결과 영상 저장 (.mp4)")
    ap.add_argument("--record", help="입력 영상 저장 (.mp4)")
    ap.add_argument("--log", help="명령 기록 저장 (.csv)")
    ap.add_argument("--frames", type=int, default=0, help="처리할 프레임 수")
    args = ap.parse_args()

    if cv2 is None:
        sys.exit("[오류] opencv-python(cv2)이 필요합니다.")

    pose_path = pick(args.pose, POSE_MODELS, "자세")
    hand_path = pick(args.hand, HAND_MODELS, "손 관절")
    print(f"자세 모델: {pose_path}\n손 모델  : {hand_path}")
    pose, hand = Pose(pose_path), Hand(hand_path)
    classify = rule_gesture if args.rule else HybridGesture(GESTURE_MODEL)

    kr = KoreanTextRenderer()
    if not kr.enabled:
        print("[알림] Pillow 또는 한글 폰트를 찾지 못해 영문 UI로 표시합니다. (pip install pillow)")

    is_file = os.path.isfile(args.input)
    cap = cv2.VideoCapture(int(args.input) if args.input.isdigit() else args.input)
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f"[오류] 입력을 열 수 없습니다: {args.input}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if 1.0 < src_fps < 240.0 else 30.0

    show = not args.no_show and bool(os.environ.get("DISPLAY"))
    if not show and not args.no_show:
        print("[알림] DISPLAY가 없어 창 없이 실행합니다.")

    disabled = [s.strip() for s in args.disable.split(",") if s.strip()]
    ctl = Controller(gate=not args.no_gate, left_handed=args.left_handed, disabled=disabled)
    sample_vids = discover_sample_videos(args.play)
    if sample_vids:
        print(f"재생 영상: {sample_vids[0]} (총 {len(sample_vids)}개 자동 탐지)")
    media = MediaState(video_paths=sample_vids, use_mpv=args.mpv, away_pause=(not args.no_away_pause and not args.no_show))
    writers, events, sums = {}, [], OrderedDict()
    pending, depth = deque(), 3 if args.use_async else 1
    n_in = n_out = hand_runs = 0
    fps = 0.0
    last_hit, last_hit_t = None, -9.0
    pose_ms = hand_ms = 0.0
    raw_done, stop = False, False
    prev = began = time.perf_counter()
    mode_tag = f"{'Async' if args.use_async else 'Sync'} / {'규칙' if args.rule else 'MLP+OK'}"
    win_name = "DEEPX Gesture Media Controller"

    is_full = bool(args.fullscreen)
    if show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        if is_full:
            cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(win_name, 1200, 680)
        cv2.setMouseCallback(win_name, lambda ev, x, y, fl, pr: handle_click(x, y, ctl, media) if ev == cv2.EVENT_LBUTTONDOWN else None)

    def add(stage, t0):
        now = time.perf_counter()
        sums[stage] = sums.get(stage, 0.0) + (now - t0)
        return now

    def write(key, path, img):
        if key not in writers:
            writers[key] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, img.shape[1::-1])
        writers[key].write(img)

    print("시작합니다. [1~5/클릭]: 기능 ON/OFF | [H]: 오른손/왼손잡이 | [Q/ESC]: 종료", flush=True)
    try:
        while True:
            while not stop and len(pending) < depth:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or (args.frames and n_in >= args.frames):
                    stop = True
                    break
                t = n_in / src_fps if is_file else time.monotonic()
                n_in += 1
                t0 = add("read", t0)
                x, ctx = pose.preprocess(frame)
                t0 = add("preprocess", t0)
                t_inf = time.perf_counter()
                job = pose.engine.run_async([x]) if args.use_async else pose.engine.run([x])
                t_end = add("pose(NPU)", t0)
                if not args.use_async:
                    pose_ms = (t_end - t_inf) * 1000.0
                pending.append((job, x, frame, ctx, t, t_inf))
            if not pending:
                break

            job, x, frame, ctx, t, t_inf = pending.popleft()
            t0 = time.perf_counter()
            outs = pose.engine.wait(job) if args.use_async else job
            t_w = add("pose(NPU)", t0)
            if args.use_async:
                pose_ms = (t_w - t_inf) * 1000.0
            kp, best = pose.postprocess(outs, ctx)
            side = ctl.raised(t, kp)
            t0 = add("postprocess", t_w)

            world, name, conf = None, None, 0.0
            if side and kp is not None:
                t_h = time.perf_counter()
                world, local = hand.run(frame, kp, side)
                hand_runs += 1
                t_h2 = add("hand(NPU)", t0)
                hand_ms = (t_h2 - t_h) * 1000.0
                if world is not None:
                    name, conf = classify(local)
                    if not raw_done:
                        raw_done = True
                        print_raw(best, hand.raw, (name, conf))
                t0 = add("gesture", t_h2)
            else:
                hand.reset()

            now = time.perf_counter()
            dt = max(1e-4, now - prev)
            media.tick(dt, kp is not None, now)

            hit = ctl.decide(t, name, conf)
            if hit:
                g_k, s_k, act_id, step = hit
                ko_lbl, en_lbl, mpv_key, _ = get_command(g_k, s_k, ctl.left_handed)
                media.apply(act_id, mpv_key, step=step)
                last_hit, last_hit_t = (g_k, s_k, step), now
                if g_k in ("one", "ok"):
                    ko_log = f"{ko_lbl}{step}"
                    en_log = f"{en_lbl}{step}"
                else:
                    ko_log, en_log = ko_lbl, en_lbl
                stamp = f"{t:.2f}" if is_file else time.strftime("%H:%M:%S")
                events.append((stamp, s_k, g_k, f"{conf:.3f}", ko_log, en_log))
                print(f"[{stamp}] {SIDE_KO[s_k]} {GESTURE_KO.get(g_k, g_k)} -> {ko_log}  ({conf:.2f})", flush=True)

            fps = (0.9 * fps + 0.1 / dt) if n_out else (1.0 / dt)
            prev = now
            n_out += 1
            if args.record:
                write("record", args.record, frame)
            if show or args.save:
                dash = draw_dashboard(
                    frame, kp, world, ctl, name, conf, media, events,
                    last_hit, last_hit_t, now, fps, pose_ms, hand_ms, mode_tag, kr,
                )
                if args.save:
                    write("save", args.save, dash)
                if show:
                    cv2.imshow(win_name, dash)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key in (ord("h"), ord("H")):
                        ctl.toggle_handedness()
                        print(f"[모드 전환] {'왼손잡이' if ctl.left_handed else '오른손잡이'} 모드", flush=True)
                    elif key in (ord("v"), ord("V")):
                        media.next_video()
                    elif key in (ord("f"), ord("F")):
                        is_full = not is_full
                        cv2.setWindowProperty(
                            win_name,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN if is_full else cv2.WINDOW_NORMAL,
                        )
                    elif ord("1") <= key <= ord("5"):
                        gkey = TABLE_ORDER[key - ord("1")]
                        ctl.toggle_feature(gkey)
                        st = "ON" if ctl.enabled[gkey] else "OFF"
                        print(f"[커스텀] {GESTURE_KO[gkey]} 기능 -> {st}", flush=True)
            add("display", t0)

            if media.should_exit:
                print("[종료] 4초 완전 종료 손동작으로 프로그램을 종료합니다.", flush=True)
                break
    except KeyboardInterrupt:
        print()
    finally:
        total = time.perf_counter() - began
        while pending and args.use_async:
            pose.engine.wait(pending.popleft()[0])
        cap.release()
        for w in writers.values():
            w.release()
        if show:
            cv2.destroyAllWindows()
        media.close()
        if args.log:
            with open(args.log, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows([("시간", "손", "손동작", "확신도", "명령"), *[(e[0], e[1], e[2], e[3], e[4]) for e in events]])
        if n_out:
            print(f"\n===== 성능 요약 ({'Async' if args.use_async else 'Sync'}, 손 들기 조건 {'끔' if args.no_gate else '켬'}) =====")
            for k, v in sums.items():
                cnt = hand_runs if k in ("hand(NPU)", "gesture") else n_out
                print(f"  {k:12s} {1000.0 * v / max(cnt, 1):7.2f} ms/회")
            print(f"  처리 {n_out}장 / {total:.1f}초 = 앱 전체 {n_out / total:.1f} FPS")
            print(f"  손 추론 {hand_runs}회, 실행된 명령 {len(events)}건")


if __name__ == "__main__":
    main()
