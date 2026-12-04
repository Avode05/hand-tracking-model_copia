"""Camera-free checks for phone streams over Wi-Fi (--camera http://...)."""
from contextlib import ExitStack
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import hand_tracking as app
import test_app


class FakeStream:
    """Stands in for cv2.VideoCapture on a network address."""

    def __init__(self, frames, opened=True, delay=0.0):
        self.frames, self.opened, self.delay = list(frames), opened, delay
        self.released = threading.Event()

    def isOpened(self):
        return self.opened

    def read(self):
        time.sleep(self.delay)
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released.set()


def frame(value):
    return np.full((4, 4, 3), value, dtype=np.uint8)


class SourceTests(unittest.TestCase):
    def test_numbers_select_local_cameras_and_addresses_select_streams(self):
        self.assertEqual(app.parse_source("0"), 0)
        self.assertEqual(app.parse_source(" 1 "), 1)
        url = "http://192.168.1.20:8080/video"
        self.assertEqual(app.parse_source(url), url)
        self.assertEqual(app.parse_source("rtsp://10.0.0.5:8554/live"), "rtsp://10.0.0.5:8554/live")
        for bad in ("", "camera", "192.168.1.20:8080/video", "-1", "file:///etc/passwd"):
            with self.subTest(bad=bad), self.assertRaisesRegex(app.AppError, "Invalid --camera"):
                app.parse_source(bad)

    def test_stream_help_mentions_wifi_not_macos_privacy(self):
        text = app.camera_help("http://192.168.1.20:8080/video")
        self.assertIn("Wi-Fi", text)
        self.assertNotIn("Privacy", text)


class NetworkCameraTests(unittest.TestCase):
    def test_read_returns_newest_frame_and_skips_stale_ones(self):
        stream = FakeStream([frame(i) for i in range(5)])
        camera = app.NetworkCamera("http://phone/video", opener=lambda url: stream)
        try:
            time.sleep(0.2)  # The phone sent five frames while the model was busy.
            ok, image = camera.read()
            self.assertTrue(ok)
            self.assertEqual(image[0, 0, 0], 4)
        finally:
            camera.release()

    def test_same_frame_is_never_delivered_twice(self):
        stream = FakeStream([frame(7)])
        camera = app.NetworkCamera("http://phone/video", timeout=0.2,
                                   opener=lambda url: stream, retry_delay=0.05)
        try:
            self.assertTrue(camera.read()[0])
            self.assertEqual(camera.read(), (False, None))  # Timeout instead of a stale image.
        finally:
            camera.release()

    def test_reconnects_after_a_wifi_dropout(self):
        streams = [FakeStream([frame(1)]), FakeStream([frame(2)], delay=0.01)]
        opened = []

        def opener(url):
            opened.append(url)
            return streams.pop(0) if streams else FakeStream([])

        camera = app.NetworkCamera("http://phone/video", timeout=1.0, opener=opener,
                                   retry_delay=0.01)
        try:
            values = []
            for _ in range(2):
                ok, image = camera.read()
                self.assertTrue(ok)
                values.append(int(image[0, 0, 0]))
            self.assertEqual(values[-1], 2)
            self.assertGreaterEqual(len(opened), 2)
        finally:
            camera.release()

    def test_unreachable_phone_reports_not_opened_and_release_stops_thread(self):
        stream = FakeStream([], opened=False)
        camera = app.NetworkCamera("http://phone/video", opener=lambda url: stream,
                                   retry_delay=0.01)
        self.assertFalse(camera.isOpened())
        camera.release()
        self.assertFalse(camera._thread.is_alive())
        self.assertTrue(stream.released.is_set())

    def test_open_stream_uses_ffmpeg_with_timeouts(self):
        with patch.object(cv2, "VideoCapture") as capture:
            app.open_stream("http://phone/video", timeout_ms=1234)
        args = capture.call_args.args
        self.assertEqual(args[:2], ("http://phone/video", cv2.CAP_FFMPEG))
        self.assertIn(1234, args[2])


class PhoneRunTests(test_app.AppTests):
    def test_stream_address_runs_through_network_camera(self):
        with ExitStack() as stack:
            camera, model, detector, destroy, show, key = self.setup_app(stack)
            url = "http://192.168.1.20:8080/video"
            self.assertEqual(app.run(["--camera", url]), 0)
            self.assertEqual(cv2.VideoCapture.call_args.args[:2], (url, cv2.CAP_FFMPEG))
            detector.detect_for_video.assert_called()
            show.assert_called()

    def test_mirrored_source_is_unflipped_before_inference(self):
        with ExitStack() as stack:
            camera, model, detector, destroy, show, key = self.setup_app(stack)
            self.assertEqual(app.run(["--source-mirrored"]), 0)
            sent = detector.detect_for_video.call_args.args[0]["data"]
            expected = cv2.cvtColor(cv2.flip(self.frame, 1), cv2.COLOR_BGR2RGB)
            np.testing.assert_array_equal(sent, expected)

    def test_invalid_camera_value_fails_cleanly(self):
        with ExitStack() as stack:
            camera, model, detector, destroy, show, key = self.setup_app(stack)
            self.assertEqual(app.run(["--camera", "telefono"]), 1)
            cv2.VideoCapture.assert_not_called()


# Avoid running the inherited AppTests a second time under this module.
for name in [n for n in dir(test_app.AppTests) if n.startswith("test_")]:
    setattr(PhoneRunTests, name, None)


if __name__ == "__main__":
    unittest.main()
