# Hand tracking

Live hand landmarks, skeletons, and Open palm, Closed fist, Peace sign, and OK sign labels. Uses MediaPipe's pretrained Hand Landmarker and geometric gesture rules.

## Run

Use Python 3.12. From this folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hand_tracking.py
```

Or double-click `Start.command` on macOS after installing the dependencies.

Press Q or Escape to quit. Use `--camera 1` to select another camera. Allow camera access for your terminal app if prompted.

## Use a phone camera over Wi-Fi

A phone camera is usually much better than a laptop webcam. Bluetooth is too slow for live video, so the phone sends its picture over Wi-Fi.

- **iPhone + Mac (no extra app):** Continuity Camera turns the iPhone into a normal camera. Requires iOS 16+, iPhone XR or later, macOS Ventura 13+, same Apple Account. Mount the iPhone, then try `python hand_tracking.py --camera 1` (or 2) until the phone picture appears.
- **Any phone (Android or iPhone) + any computer:** install a camera-streaming app such as IP Webcam (Android) or DroidCam, start the stream, and pass the address the app shows:

```bash
python hand_tracking.py --camera http://192.168.1.20:8080/video
```

IP Webcam usually shows `http://<phone-ip>:8080/video`; DroidCam `http://<phone-ip>:4747/video`. Phone and computer must be on the same Wi-Fi network; open the address in a browser first to check it. If the app streams an already mirrored front-camera image, add `--source-mirrored` so Left and Right are not swapped.

Stream addresses are read in a background thread that keeps only the newest frame, so network buffering does not add delay, and short Wi-Fi dropouts reconnect automatically. If no frame arrives for 5 seconds, the app stops with an explanation.

## Live test: delay and gesture accuracy

`prova_dal_vivo.py` measures, with a real camera, how late the picture arrives and how often each gesture is recognized:

```bash
python prova_dal_vivo.py --camera http://192.168.1.20:8080/video
python prova_dal_vivo.py --camera 0
```

Part 1 (delay): point the phone at the laptop screen; the window flashes black and white and the script times how long the phone takes to see each flash. Part 2 (gestures): point the phone at yourself and hold each requested gesture when the window says TIENI. At the end the results are saved in one text file on the Desktop, named `Risultati prova mano <date time>.txt`, which opens automatically on Windows: copy its content and paste it where you need it. A technical copy (JSON and CSV) also goes in `exports/`. Run it once with the phone and once with `--camera 0` to compare. Use `--solo ritardo` or `--solo gesti` to run one part only.

## Files

- `hand_tracking.py`: model loading, camera loop, tracking, and drawing.
- `gestures.py`: gesture rules and label stabilization.
- `models/hand_landmarker.task`: pretrained model, downloaded automatically if missing.
- `prova_dal_vivo.py`: live test of delay and gesture accuracy.
- `requirements.txt`: dependencies.
- `Start.command`: macOS launcher.
- `tests/`: camera-free regression checks, including phone-stream checks in `tests/test_phone_camera.py`.

## Check

```bash
python hand_tracking.py --self-test
python -m unittest discover -s tests -v
```

The self-test runs the real model on a blank frame without opening the camera. Live responsiveness and gesture accuracy still need a webcam check. The app requests 1280×720 at 30 FPS and limits inference images to 640 pixels wide; actual FPS depends on your hardware. Occlusion and unusual poses can cause recognition errors.
