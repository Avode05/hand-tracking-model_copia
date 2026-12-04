import argparse
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile

import cv2
import numpy as np

from gestures import GestureLatch, classify_gesture

ROOT = Path(__file__).resolve().parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
DEFAULT_MODEL = ROOT / "models" / "hand_landmarker.task"
MINT, VIOLET, WHITE, DARK = (185, 255, 65), (255, 160, 210), (245, 247, 250), (25, 20, 18)
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


class AppError(RuntimeError):
    pass


def ensure_model(path=DEFAULT_MODEL):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        if not zipfile.is_zipfile(path):
            raise AppError(f"Invalid model bundle: {path}. Remove it and run again.")
        return path
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Google's pretrained Hand Landmarker to {path} ...", flush=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as output:
            temporary = Path(output.name)
            with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        if not zipfile.is_zipfile(temporary):
            raise AppError("The downloaded model is not a valid MediaPipe task bundle.")
        temporary.replace(path)
        return path
    except (OSError, urllib.error.URLError) as exc:
        raise AppError(f"Could not download model: {exc}\nDownload {MODEL_URL}\n"
                       f"Save it as {path}, or pass --model /path/to/hand_landmarker.task.") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def create_landmarker(model):
    import mediapipe as mp
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model),
                                          delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def camera_help(index):
    if isinstance(index, str):
        return (f"Cannot read the phone stream {index}.\n"
                "Check that the phone app is streaming, that phone and computer are on the "
                "same Wi-Fi network, and that the address works in a browser on this computer.")
    return (f"Cannot read camera {index}. Close other camera apps and try --camera 1.\n"
            "On macOS: System Settings > Privacy & Security > Camera; enable the app "
            "launching Python (Terminal, your IDE, or Codex), then restart that app.")


STREAM_SCHEMES = ("http://", "https://", "rtsp://")


def parse_source(value):
    """'0', '1'... select a local camera; an http/https/rtsp address selects a phone stream."""
    value = str(value).strip()
    if value.isdigit():
        return int(value)
    if value.lower().startswith(STREAM_SCHEMES):
        return value
    raise AppError(f"Invalid --camera value: {value!r}. Use a camera number such as 0 or 1, "
                   "or a stream address such as http://192.168.1.20:8080/video")


def open_stream(url, timeout_ms=5000):
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG,
                            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
                             cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms])


class NetworkCamera:
    """Reads a phone or IP camera stream in a background thread and keeps only the newest
    frame, so Wi-Fi buffering never makes the hands lag behind. Reconnects after short
    dropouts. Exposes the small part of cv2.VideoCapture that run() uses."""

    def __init__(self, url, timeout=5.0, opener=open_stream, retry_delay=0.5):
        self.url, self.timeout, self.retry_delay = url, timeout, retry_delay
        self._open = opener
        self._capture = opener(url)
        self._opened = self._capture.isOpened()
        self._ready = threading.Condition()
        self._frame, self._count, self._delivered = None, 0, 0
        self._running = True
        self._thread = threading.Thread(target=self._receive, daemon=True)
        self._thread.start()

    def isOpened(self):
        return self._opened

    def _receive(self):
        capture = self._capture
        try:
            while self._running:
                ok, frame = capture.read()
                if ok and frame is not None:
                    with self._ready:
                        self._frame, self._count = frame, self._count + 1
                        self._ready.notify_all()
                    continue
                capture.release()
                if not self._running:
                    return
                time.sleep(self.retry_delay)
                capture = self._open(self.url)
        finally:
            capture.release()

    def read(self):
        with self._ready:
            if not self._ready.wait_for(lambda: self._count > self._delivered, self.timeout):
                return False, None
            self._delivered = self._count
            return True, self._frame

    def set(self, prop, value):
        return False  # The phone app decides resolution and frame rate.

    def release(self):
        self._running = False
        self._thread.join(timeout=2)


@dataclass
class HandState:
    points: np.ndarray
    seen: float
    gesture: GestureLatch = field(default_factory=GestureLatch)


class HandTracks:
    def __init__(self):
        self.tracks = {}
        self.next_id = 0

    def update(self, points, now):
        self.tracks = {k: v for k, v in self.tracks.items() if now - v.seen < 0.3}
        keys = list(self.tracks)
        choices = keys + [None] * len(points)
        best, best_cost = [None] * len(points), float("inf")
        for assignment in permutations(range(len(choices)), len(points)):
            candidates = [choices[i] for i in assignment]
            cost = 0.0
            for p, key in zip(points, candidates):
                distance = 0.18 if key is None else np.linalg.norm(
                    p[[0, 5, 9, 17], :2].mean(axis=0) -
                    self.tracks[key].points[[0, 5, 9, 17], :2].mean(axis=0))
                cost += distance
            if cost < best_cost:
                best, best_cost = candidates, cost
        output = []
        for p, key in zip(points, best):
            if key is None:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = HandState(p.copy(), now)
            state = self.tracks[key]
            dt = max(now - state.seen, 1e-3)
            motion = float(np.linalg.norm(p[:, :2] - state.points[:, :2], axis=1).mean())
            tau = 0.025 if motion < 0.025 else 0.004
            alpha = 1 - np.exp(-dt / tau)
            state.points = state.points + alpha * (p - state.points)
            state.seen = now
            output.append(state)
        return output


def chip(frame, text, x, y, color=MINT, scale=0.52):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x = max(0, min(int(x), frame.shape[1] - w))
    y = max(0, min(int(y), frame.shape[0] - h))
    roi = frame[y:y + h, x:x + w]
    if not roi.size:
        return
    cv2.addWeighted(roi, 0.18, np.full_like(roi, DARK), 0.82, 0, dst=roi)
    cv2.rectangle(frame, (x, y), (x + 2, y + h - 1), color, -1)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, 1, cv2.LINE_AA)


def draw_hand(frame, points, handedness, gesture=None):
    height, width = frame.shape[:2]
    xy = np.column_stack(((1 - points[:, 0]) * (width - 1), points[:, 1] * (height - 1)))
    xy = np.rint(xy).astype(np.int32)
    xy[:, 0] = np.clip(xy[:, 0], 0, width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, height - 1)
    color = MINT if handedness == "Left" else VIOLET
    lo = np.maximum(xy.min(axis=0) - 22, (0, 0))
    hi = np.minimum(xy.max(axis=0) + 22, (width - 1, height - 1))
    cv2.rectangle(frame, tuple(lo), tuple(hi), color, 1, cv2.LINE_AA)
    for x, y, dx, dy in ((lo[0], lo[1], 1, 1), (hi[0], lo[1], -1, 1),
                         (lo[0], hi[1], 1, -1), (hi[0], hi[1], -1, -1)):
        cv2.line(frame, (x, y), (x + dx * 16, y), color, 3, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + dy * 16), color, 3, cv2.LINE_AA)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(xy[a]), tuple(xy[b]), DARK, 7, cv2.LINE_AA)
        cv2.line(frame, tuple(xy[a]), tuple(xy[b]), color, 3, cv2.LINE_AA)
    for point in xy:
        cv2.circle(frame, tuple(point), 5, DARK, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(point), 3, color, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(point), 1, WHITE, -1, cv2.LINE_AA)
    label = handedness
    label += "  /  " + (gesture or "...")
    label_y = lo[1] - 42 if lo[1] >= 100 else hi[1] + 8
    chip(frame, label, lo[0], label_y, color)


def run(argv=None):
    parser = argparse.ArgumentParser(description="Hand tracking and gesture recognition")
    parser.add_argument("--camera", default="0",
                        help="camera number (0, 1, ...) or phone stream address, "
                             "e.g. http://192.168.1.20:8080/video")
    parser.add_argument("--source-mirrored", action="store_true",
                        help="the phone app already mirrors its image (front camera preview)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--self-test", action="store_true", help="test the model without a camera")
    args = parser.parse_args(argv)
    camera = None
    try:
        source = parse_source(args.camera)
        import mediapipe as mp

        with create_landmarker(ensure_model(args.model)) as landmarker:
            if args.self_test:
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.zeros((360, 640, 3), dtype=np.uint8))
                result = landmarker.detect_for_video(image, 1)
                if result.hand_landmarks:
                    raise AppError("Unexpected hands on a blank image.")
                print("PASS: model loaded and processed a blank frame.")
                return 0

            if isinstance(source, str):
                camera = NetworkCamera(source)
            else:
                backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
                camera = cv2.VideoCapture(source, backend)
            if not camera.isOpened():
                raise AppError(camera_help(source))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cv2.namedWindow("Hand Tracking", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Hand Tracking", 1280, 720)
            tracks = HandTracks()
            last_timestamp, fps = -1, 0.0
            previous = time.perf_counter()
            print("Press Q or Escape to quit.")

            while True:
                ok, original = camera.read()
                if not ok or original is None:
                    raise AppError(camera_help(source))
                if args.source_mirrored:
                    # The model needs the unmirrored view, or Left and Right swap.
                    original = cv2.flip(original, 1)
                captured = time.perf_counter()
                height, width = original.shape[:2]
                ratio = min(1.0, 640 / width)
                small = cv2.resize(original, (round(width * ratio), max(1, round(height * ratio))))
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp = max(last_timestamp + 1, int(captured * 1000))
                last_timestamp = timestamp
                result = landmarker.detect_for_video(image, timestamp)

                points = [np.array([(p.x, p.y, p.z) for p in hand])
                          for hand in result.hand_landmarks]
                states = tracks.update(points, captured)
                frame = cv2.flip(original, 1)
                for i, state in enumerate(states):
                    world = [(p.x, p.y, p.z) for p in result.hand_world_landmarks[i]]
                    image_points = points[i][:, :2] * [width, height]
                    gesture = state.gesture.update(classify_gesture(world, image_points), captured)
                    label = result.handedness[i][0].category_name
                    draw_hand(frame, state.points, label, gesture)

                now = time.perf_counter()
                current_fps = 1 / max(now - previous, 1e-6)
                fps = current_fps if fps == 0 else 0.9 * fps + 0.1 * current_fps
                previous = now
                chip(frame, "HAND TRACKING", 20, 20)
                chip(frame, f"{fps:04.1f} FPS", width - 146, 20, scale=0.48)
                chip(frame, f"{len(states):02d} HANDS  /  Q TO EXIT", 20, height - 52, scale=0.44)
                cv2.imshow("Hand Tracking", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty("Hand Tracking", cv2.WND_PROP_VISIBLE) < 1:
                    break
        return 0
    except KeyboardInterrupt:
        return 0
    except (AppError, OSError, RuntimeError, ValueError, ImportError, cv2.error) as exc:
        print(f"Hand tracking: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())
