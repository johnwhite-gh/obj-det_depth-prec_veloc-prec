# digital-image-processing
for artificiat intellgent lesson digital image processing projects


# test enviroment
Operation System: Ubuntu 24.04.5 LTS

## YOLO-World + SAM2 segmentation

`SAM2_test.py` uses YOLO-World detections as bounding-box prompts for SAM2 and
overlays the resulting masks on each original image or video frame.

```bash
python SAM2_test.py --source test/animal_test.jpg --classes person --show --save
```

SAM2 uses `sam2.1_b.pt` by default; pass `--sam-model` to choose another
Ultralytics-supported SAM2 checkpoint. The first run may download the model
weights. For terminal interaction, omit `--source`; use `/classes`, `/params`,
`/show on|off`, and `/save on|off` to control the session.

## YOLO-World + SAM2 + Metric3D depth

`Metric_test.py` runs YOLO-World detection, uses the detected boxes as SAM2
prompts, and estimates Metric3D depth only inside each segmented object mask.
It prints each object's median and mean depth in meters, and saves the
segmentation image, colored full-scene depth map, and metric-depth `.npy` array
by default. It does not open GUI windows, so it works with
`opencv-python-headless`.

```bash
source /media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/env_dip/bin/activate
python Metric_test.py --source test/animal_test.jpg --classes person
```

The Metric3D repository defaults to
`/media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/Metric3D`. Metric3D ViT-Small
is used by default. Its official pretrained checkpoint is downloaded on first
run unless `--metric-checkpoint` points to a local checkpoint. Install the
Metric3D ViT dependencies in the active environment. Use
`opencv-python-headless` instead of `opencv-python`; the Metric3D requirements
file includes the GUI OpenCV package, which should not be installed alongside
the headless package. The workspace VS Code settings select the provided
`env_dip` virtual environment.
The estimated metric scale uses `fx=1000` pixels by default; provide the camera's
intrinsics for better metric accuracy. Use the same physical camera, lens,
resolution, and crop/zoom mode for calibration and inference.
All model inference is fixed to CPU; there is no GPU option. Depth results are saved under
`metric_results/` by default; pass `--no-save` to disable saving. Omit
`--source` to use the interactive terminal commands, including `/camera`,
`/classes`, `/params`, and `/save on|off`.
The program also adapts Metric3D's depth-bin and mesh-grid creation to the
loaded model's CPU device.

### Logs

The command-line program and browser UI write separate UTF-8 logs under the
project's `log/` folder: `metric_test.log` and `web_app.log`. Log files rotate
at 5 MB, retaining up to five backups per application. Logs record startup,
model loading, processing summaries, camera calibration, request timing, and
unexpected errors; uploaded image/video contents are not logged.

### Camera intrinsics

The program first uses parameters supplied on the command line, then an
existing `metric_results/camera_intrinsics.json` (or `--camera-params`), and
otherwise falls back to Metric3D's canonical `fx=1000px`.

To calibrate from checkerboard images, use the number of **inner corners**
(not the number of black/white squares) and the physical side length of one
square in millimeters. Take at least 10 images with the board at varied
positions and angles, all at the camera's inference resolution:

```bash
python Metric_test.py \
  --calibrate-dir calibration_images \
  --chessboard-cols 9 --chessboard-rows 6 --square-size-mm 25 \
  --source test/animal_test.jpg --classes person
```

OpenCV estimates `fx`, `fy`, `cx`, `cy`, lens distortion, and reprojection
error. Parameters are saved to `metric_results/camera_intrinsics.json` and
reused on later runs. To load another saved parameter file, use
`--camera-params /path/to/camera_intrinsics.json`.

If calibration images are unavailable, estimate intrinsics from the **actual**
lens focal length and active sensor dimensions (not 35mm-equivalent focal
length). For example, a 4mm lens, 6.4mm x 4.8mm active sensor, and 1920x1440
output gives `fx = 4/6.4*1920 = 1200px` and `fy = 4/4.8*1440 = 1200px`:

```bash
python Metric_test.py \
  --lens-focal-mm 4 --sensor-width-mm 6.4 --sensor-height-mm 4.8 \
  --image-width 1920 --image-height 1440 \
  --source test/animal_test.jpg --classes person
```

Alternatively, `/camera` in interactive mode guides you through calibration,
manual lens/sensor calculations, direct pixel `fx`, or resetting to the
Metric3D default. Camera parameters are persisted in the configured output
directory. At inference, intrinsics are scaled to the current frame resolution;
Metric3D uses `fx` for metric-depth scale conversion. Other intrinsic and
distortion values are retained in the JSON file but are not consumed by
Metric3D's canonical-camera depth API.

## Browser UI

Install the web dependency in the same environment used for `Metric_test.py`,
then start the local interface:

```bash
python -m pip install -r requirements-web.txt
python web_app.py
```

Open `http://127.0.0.1:7860`, upload an image or video, or select a browser
camera. Enter one or more YOLO-World prompts, choose a detected box when there
are multiple matches, and the page displays the SAM2 mask, Metric3D depth map,
and the selected object's median depth estimate. Video input is analyzed at
the current frame; camera input analyzes a snapshot from the live feed.
Browser camera access requires localhost or HTTPS.
If no file is selected or an image/video cannot be recognized or read, the
page warns the user, clears the invalid preview, and allows another file to be
selected.

If the Metric3D checkout is in a different location, pass it when starting the
server:

```bash
python web_app.py --metric3d-repo /path/to/Metric3D
```

The interface uses the same YOLO-World and SAM2 weights as `Metric_test.py`.
The first request loads the models; the first Metric3D request may also
download the official pretrained weights unless a local checkpoint is
configured. The reported distance is an estimate; providing the camera's
calibrated horizontal focal length in the page improves metric scaling.

In the page's **相机参数** section, leave the settings untouched to use the
Metric3D canonical default (`fx=1000 px`). You can instead enter manual `fx`,
`fy`, optional `cx`/`cy`, and the corresponding calibration image resolution,
or upload at least three same-resolution checkerboard photos. For checkerboard
calibration, enter the inner-corner columns and rows plus the physical square
size in millimeters. The resulting intrinsics are applied to that browser's
subsequent depth requests; the page scales them to each input frame's
resolution. Use **恢复默认参数** to switch back to Metric3D's default.

