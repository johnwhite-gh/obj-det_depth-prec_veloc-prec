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
horizontal focal length with `--focal-length` for better metric accuracy.
All model inference is fixed to CPU; there is no GPU option. Depth results are saved under
`metric_results/` by default; pass `--no-save` to disable saving. Omit
`--source` to use the interactive terminal commands, including `/focal`,
`/classes`, `/params`, and `/save on|off`.
The program also adapts Metric3D's depth-bin and mesh-grid creation to the
loaded model's CPU device.

