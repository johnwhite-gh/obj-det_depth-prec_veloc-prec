# Video tracking workbench

This is a separate video-oriented web app. It reuses the YOLO-World, SAM2,
Metric3D, and camera calibration modules in the parent project; model weights
and the Metric3D checkout are not copied.

Start it in the parent project's `env_dip` environment:

```bash
cd "/media/xubit/fd8c5a96-91e5-4722-ae56-7ab42975623c/Documents/AI lesson/obj-det_depth-prec_veloc-prec"
source /media/xubit/e2c4041c-1834-4b48-abc5-777ef313d40b/env_dip/bin/activate
python video_workbench/web_app.py
```

Open <http://127.0.0.1:7861>. Select a video and a prompt, then seek to the
desired start frame. The first frame is selected by default. The server
decodes and previews each selected frame, so this works even when the browser
cannot directly play the uploaded video's codec. Drag the slider for coarse
seeking; focus it and use the left/right arrow keys to step one frame at a
time. The frame rate and frame count are read from the video.

Detection runs on the selected frame only. If several objects are found,
choose one; if there is only one, processing starts automatically. SAM2
segments the selected object on that frame. For later frames, sparse
Lucas-Kanade optical flow estimates a small affine movement and propagates the
box and mask; YOLO-World is not run again. Metric3D estimates depth on each
processed frame.

Frames before the selected start frame are ignored. Each of the four result
cards first displays the selected frame's processed still. After processing is
complete, click a still to play its generated detection, segmentation, depth,
or distance video. Output files are stored under `video_workbench/output/`;
rotating logs are stored under `video_workbench/log/`.

The app accepts videos up to 512 MB and needs `ffmpeg` with the `libvpx` VP8
encoder to produce browser-playable WebM outputs.
