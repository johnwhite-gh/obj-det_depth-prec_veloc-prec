# Unified Vision Workbench

This app combines the original image/camera interface with the video tracking
workflow. It reuses the parent project's YOLO-World, SAM2, Metric3D, and camera
calibration code and model weights.

YOLO-World, SAM2, and Metric3D v2 weights are stored under `weight/`. Each
weight is downloaded from its official model host the first time that model is
needed if its file is missing; existing YOLO-World and SAM2 weights in the
project root are copied there instead of downloaded again. A failed or
interrupted download is reported and does not leave a partial checkpoint in
place. Custom paths can still be passed with `--model`, `--sam-model`, and
`--metric-checkpoint`.

Inference automatically uses the first CUDA GPU when PyTorch and the required
TorchVision CUDA operators are usable; otherwise YOLO-World, SAM2, and Metric3D
run on the CPU. If a GPU is detected but CUDA inference fails its startup
operator check, install TorchVision built for the installed PyTorch/CUDA
version to enable GPU inference.

Run it from the project root using the existing `env_dip` environment:

```bash
source /media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/env_dip/bin/activate
python -m vision_workbench.web_app
```

Open <http://127.0.0.1:7862>. Images and live camera frames retain the original
detect → select → segment/depth/distance workflow, including manual camera
intrinsics and checkerboard calibration. For videos, the server extracts
frames for preview so seeking does not depend on browser codec support. Select
a start frame with the slider (arrow keys step one frame), run detection, then
choose an object if multiple boxes are found. SAM2 initializes its mask on
that frame; optical flow propagates the box and mask through later frames,
without running YOLO-World again. Four result cards show the selected frame
first and play their generated videos only after the user clicks them.
Video jobs also estimate object position in camera XYZ coordinates from the
tracked box center and Metric3D depth, then calculate per-axis and total
velocity from the video frame rate. The results include an interactive
velocity plot and a downloadable `velocity.csv`. XY positions use the supplied
camera intrinsics `fx`, `fy`, `cx`, and `cy`; missing values default to square
pixels and the image center as the principal point. Velocity
accuracy depends on tracking, depth, and camera calibration. Samples without
valid depth on both consecutive frames have blank velocity values.
In camera mode, selecting a detected object starts per-frame optical-flow
tracking and updates the four result cards, XYZ velocity, and processing FPS.
The camera starts near 15 FPS and lowers its capture rate when processing
remains below 10 FPS; frames are sampled serially so slow inference does not
build a stale-frame queue.

Generated image results and four-stage video jobs are saved in `output/`.
Request, model, and processing logs are written to `log/web_app.log`. Video
processing requires `ffmpeg` with the `libvpx` VP8 encoder. Video uploads are
limited to 512 MB; image and camera-calibration requests are limited to 25 MB.

The app is modular: image, video, and camera endpoints are defined in
`image_routes.py`, `video_routes.py`, and `camera_routes.py`; `web_app.py` is
the application entry point.
