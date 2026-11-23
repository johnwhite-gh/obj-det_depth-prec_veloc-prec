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

