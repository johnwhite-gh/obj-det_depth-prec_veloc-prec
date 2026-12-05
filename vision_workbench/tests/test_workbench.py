import io
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from vision_workbench import shared, video_routes
from vision_workbench.web_app import app


class TensorValue:
    def __init__(self, value):
        self.value = np.asarray(value)

    def __getitem__(self, index):
        return TensorValue(self.value[index])

    def cpu(self):
        return self

    def item(self):
        return self.value.item()

    def numpy(self):
        return self.value


class FakeBox:
    cls = TensorValue([0])
    conf = TensorValue([0.9])
    xyxy = TensorValue([[8, 8, 52, 52]])


class FakeYOLO:
    names = {0: "object"}

    def __init__(self):
        self.predict_calls = 0

    def set_classes(self, _classes):
        pass

    def predict(self, **_kwargs):
        self.predict_calls += 1
        return [SimpleNamespace(boxes=[FakeBox()])]


class FakeSAM:
    def __init__(self, mask):
        self.mask = mask

    def predict(self, **_kwargs):
        return [
            SimpleNamespace(
                masks=SimpleNamespace(data=[TensorValue(self.mask)])
            )
        ]


class UnifiedWorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_default_model_weights_are_stored_in_weight_directory(self):
        self.assertEqual(shared.YOLO_WEIGHT_PATH.parent, shared.WEIGHT_DIR)
        self.assertEqual(shared.SAM_WEIGHT_PATH.parent, shared.WEIGHT_DIR)
        self.assertEqual(shared.settings["model"], shared.YOLO_WEIGHT_PATH)
        self.assertEqual(shared.settings["sam_model"], shared.SAM_WEIGHT_PATH)
        metric_path, _ = shared.metric_weight_path("metric3d_vit_small")
        self.assertEqual(metric_path.parent, shared.WEIGHT_DIR)

    def test_weight_download_is_cached_and_does_not_leave_partial_file(self):
        with tempfile.TemporaryDirectory(prefix="model-weight-test-") as temp_dir:
            path = Path(temp_dir) / "model.pt"
            with patch(
                "vision_workbench.shared.urllib.request.urlopen",
                return_value=io.BytesIO(b"test model weight"),
            ) as urlopen:
                downloaded = shared.ensure_weight_file(
                    path, "https://models.example/model.pt"
                )
                cached = shared.ensure_weight_file(
                    path, "https://models.example/model.pt"
                )
            self.assertEqual(downloaded.read_bytes(), b"test model weight")

        self.assertEqual(downloaded, path)
        self.assertEqual(cached, path)
        urlopen.assert_called_once()

    def test_failed_weight_download_removes_temporary_file(self):
        with tempfile.TemporaryDirectory(prefix="model-weight-test-") as temp_dir:
            path = Path(temp_dir) / "model.pt"
            with (
                patch(
                    "vision_workbench.shared.urllib.request.urlopen",
                    side_effect=OSError("network unavailable"),
                ),
                self.assertRaises(OSError),
            ):
                shared.ensure_weight_file(
                    path, "https://models.example/model.pt"
                )

            self.assertFalse(path.exists())
            self.assertEqual(list(Path(temp_dir).glob(".*.part")), [])

    def test_existing_weight_is_copied_before_downloading(self):
        with tempfile.TemporaryDirectory(prefix="model-weight-test-") as temp_dir:
            source = Path(temp_dir) / "legacy.pt"
            destination = Path(temp_dir) / "weight" / "model.pt"
            source.write_bytes(b"existing model weight")
            with patch(
                "vision_workbench.shared.urllib.request.urlopen",
                side_effect=AssertionError("should reuse existing weight"),
            ) as urlopen:
                result = shared.ensure_weight_file(
                    destination,
                    "https://models.example/model.pt",
                    source,
                )
            self.assertEqual(result.read_bytes(), b"existing model weight")

        urlopen.assert_not_called()

    def test_existing_image_and_camera_routes_are_registered(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        manual = self.client.post(
            "/api/camera/manual",
            data={"fx": "900", "image_width": "1280", "image_height": "720"},
        )
        self.assertEqual(manual.status_code, 200)
        self.assertEqual(manual.json["camera_params"]["fx"], 900)
        self.assertEqual(self.client.post("/api/camera/calibrate", data={}).status_code, 400)
        self.assertEqual(self.client.post("/api/detect", data={}).status_code, 400)

    def test_image_analysis_writes_downloadable_outputs(self):
        image = np.full((64, 64, 3), 90, dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(success)
        yolo = FakeYOLO()
        sam = FakeSAM(np.ones((64, 64), dtype=bool))
        fake_depth = np.full((64, 64), 2.5, dtype=np.float32)
        visualization = np.full((64, 64, 3), 120, dtype=np.uint8)
        with (
            patch("vision_workbench.shared.load_yolo_and_sam", return_value=(yolo, sam)),
            patch("vision_workbench.shared.load_metric_model", return_value=object()),
            patch("vision_workbench.shared.pipeline.predict_metric_depth", return_value=fake_depth),
            patch(
                "vision_workbench.shared.pipeline.make_depth_visualization",
                return_value=(visualization, 30.0),
            ),
        ):
            detected = self.client.post(
                "/api/detect",
                data={
                    "image": (io.BytesIO(encoded.tobytes()), "frame.jpg"),
                    "prompt": "object",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(detected.status_code, 200)
            analyzed = self.client.post(
                "/api/analyze",
                data={
                    "image": (io.BytesIO(encoded.tobytes()), "frame.jpg"),
                    "box": json.dumps(
                        {"box": [8, 8, 52, 52], "class_name": "object"}
                    ),
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(analyzed.status_code, 200, analyzed.get_data(as_text=True))
        result_id = analyzed.json["result_id"]
        result_dir = shared.OUTPUT_DIR / f"image_{result_id}"
        try:
            self.assertTrue((result_dir / "segmentation.jpg").is_file())
            downloaded = self.client.get(analyzed.json["result_files"]["depth_map"])
            self.assertEqual(downloaded.status_code, 200)
            self.assertEqual(downloaded.mimetype, "image/png")
            downloaded.close()
        finally:
            shutil.rmtree(result_dir, ignore_errors=True)

    def test_video_start_frame_creates_four_outputs_without_repeated_yolo(self):
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg is required for WebM output")
        with tempfile.TemporaryDirectory(prefix="unified-video-test-") as temp_dir:
            video_path = Path(temp_dir) / "sample.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10,
                (64, 64),
            )
            if not writer.isOpened():
                writer.release()
                self.skipTest("OpenCV mp4v writer is unavailable")
            rng = np.random.default_rng(42)
            for index in range(4):
                frame = rng.integers(0, 100, (64, 64, 3), dtype=np.uint8)
                cv2.rectangle(
                    frame,
                    (8 + index, 8),
                    (52 + index, 52),
                    (240, 240, 240),
                    2,
                )
                writer.write(frame)
            writer.release()
            video_bytes = video_path.read_bytes()

        yolo = FakeYOLO()
        mask = np.ones((64, 64), dtype=bool)
        stage_colors = {
            stage: np.full((64, 64, 3), index * 50, dtype=np.uint8)
            for index, stage in enumerate(shared.STAGES)
        }

        def fake_stages(image, *_args):
            return {key: value.copy() for key, value in stage_colors.items()}, 2.5

        def upload():
            return {"video": (io.BytesIO(video_bytes), "sample.mp4")}

        job_id = None
        session_id = None
        with (
            patch("vision_workbench.shared.load_yolo_and_sam", return_value=(yolo, object())),
            patch("vision_workbench.shared.load_processing_models", return_value=(FakeSAM(mask), object())),
            patch("vision_workbench.video_routes.segmentation_for_box", return_value=mask),
            patch("vision_workbench.video_routes.make_stage_frames", side_effect=fake_stages),
        ):
            info = self.client.post(
                "/api/video/info",
                data=upload(),
                content_type="multipart/form-data",
            )
            self.assertEqual(info.status_code, 200, info.get_data(as_text=True))
            session_id = info.json["video_id"]
            self.assertEqual(info.json["total_frames"], 4)
            self.assertEqual(
                self.client.get(f"/api/video/{session_id}/frame/1").mimetype,
                "image/jpeg",
            )
            selected_frame = self.client.get(f"/api/video/{session_id}/frame/1").data
            detection = self.client.post(
                "/api/detect",
                data={
                    "image": (io.BytesIO(selected_frame), "frame.jpg"),
                    "prompt": "object",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(detection.status_code, 200)
            job = self.client.post(
                "/api/video/jobs",
                data={
                    **upload(),
                    "frame_index": "1",
                    "box": json.dumps(detection.json["boxes"][0]),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(job.status_code, 202, job.get_data(as_text=True))
            job_id = job.json["job_id"]

            for _ in range(160):
                status = self.client.get(f"/api/video/jobs/{job_id}").json
                if status["status"] in {"complete", "failed"}:
                    break
                time.sleep(0.1)
            self.assertEqual(status["status"], "complete", status)
            self.assertEqual(yolo.predict_calls, 1)
            for stage in shared.STAGES:
                response = self.client.get(
                    f"/api/video/jobs/{job_id}/video/{stage}"
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, "video/webm")
                response.close()
                output = shared.OUTPUT_DIR / f"video_{job_id}" / f"{stage}.webm"
                capture = cv2.VideoCapture(str(output))
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                capture.release()
                self.assertEqual(frame_count, 3)
        try:
            if session_id:
                self.client.delete(f"/api/video/{session_id}")
        finally:
            if job_id:
                with video_routes.jobs_lock:
                    video_routes.jobs.pop(job_id, None)
                shutil.rmtree(shared.OUTPUT_DIR / f"video_{job_id}", ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
