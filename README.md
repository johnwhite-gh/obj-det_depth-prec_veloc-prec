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
It prints each object's median and mean depth in meters, shows the segmentation
and masked depth visualization in separate windows, and optionally saves the
segmentation image, colored depth image, and masked metric-depth `.npy` array.

```bash
source /media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/env_dip/bin/activate
pip install -r /media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/Metric3D/requirements_v2.txt
python Metric_test.py --source test/animal_test.jpg --classes person --show --save
```

The Metric3D repository defaults to
`/media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/Metric3D`. Metric3D ViT-Small
is used by default. Its official pretrained checkpoint is downloaded on first
run unless `--metric-checkpoint` points to a local checkpoint. Install the
Metric3D ViT dependencies from that repository's `requirements_v2.txt` first.
The estimated metric scale uses `fx=1000` pixels by default; provide the camera's
horizontal focal length with `--focal-length` for better metric accuracy.
Omit `--source` to use the interactive terminal commands, including `/focal`,
`/classes`, `/params`, `/show on|off`, and `/save on|off`.

