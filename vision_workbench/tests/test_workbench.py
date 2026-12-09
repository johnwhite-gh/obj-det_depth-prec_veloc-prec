import csv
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

from vision_workbench import camera_routes, shared, video_routes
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
        self.last_predict_kwargs = None

    def set_classes(self, _classes):
        pass

    def predict(self, **kwargs):
        self.predict_calls += 1
        self.last_predict_kwargs = kwargs
        return [SimpleNamespace(boxes=[FakeBox()])]


class FakeSAM:
    def __init__(self, mask):
        self.mask = mask
        self.last_predict_kwargs = None

    def predict(self, **kwargs):
        self.last_predict_kwargs = kwargs
        return [
            SimpleNamespace(
                masks=SimpleNamespace(data=[TensorValue(self.mask)])
            )
        ]


class UnifiedWorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_inference_device_uses_cuda_when_available_and_cpu_otherwise(self):
        with patch(
            "vision_workbench.shared.pipeline.torch.cuda.is_available",
            return_value=True,
        ), patch(
            "vision_workbench.shared.pipeline.torch.tensor",
            return_value=object(),
        ), patch(
            "vision_workbench.shared.pipeline.torch.cuda.synchronize",
        ), patch(
            "vision_workbench.shared.torchvision.ops.nms",
            return_value=object(),
        ):
            self.assertEqual(shared.detect_inference_device(), "cuda:0")
        with patch(
            "vision_workbench.shared.pipeline.torch.cuda.is_available",
            return_value=False,
        ):
            self.assertEqual(shared.detect_inference_device(), "cpu")

    def test_inference_device_falls_back_when_cuda_nms_is_unavailable(self):
        with (
            patch(
                "vision_workbench.shared.pipeline.torch.cuda.is_available",
                return_value=True,
            ),
            patch(
                "vision_workbench.shared.pipeline.torch.tensor",
                return_value=object(),
            ),
            patch(
                "vision_workbench.shared.torchvision.ops.nms",
                side_effect=NotImplementedError("CUDA NMS is unavailable"),
            ),
        ):
            self.assertEqual(shared.detect_inference_device(), "cpu")

    def test_default_model_weights_are_stored_in_weight_directory(self):
        self.assertEqual(shared.YOLO_WEIGHT_PATH.parent, shared.WEIGHT_DIR)
        self.assertEqual(shared.SAM_WEIGHT_PATH.parent, shared.WEIGHT_DIR)
        self.assertEqual(shared.settings["model"], shared.YOLO_WEIGHT_PATH)
        self.assertEqual(shared.settings["sam_model"], shared.SAM_WEIGHT_PATH)
        metric_path, _ = shared.metric_weight_path("metric3d_vit_small")
        self.assertEqual(metric_path.parent, shared.WEIGHT_DIR)

    def test_video_velocity_uses_metric_camera_coordinates(self):
        position = video_routes.object_position_xyz(
            [40, 20, 60, 40],
            2.0,
            intrinsics=(100, 200, 50, 50),
        )
        self.assertEqual(position, (0.0, 0.2, 2.0))
        velocity = video_routes.velocity_components(
            position,
            (0.2, 0.0, 2.4),
            elapsed_seconds=0.5,
        )
        self.assertAlmostEqual(velocity[0], 0.4)
        self.assertAlmostEqual(velocity[1], -0.4)
        self.assertAlmostEqual(velocity[2], 0.8)
        self.assertAlmostEqual(velocity[3], np.sqrt(0.96))
        self.assertIsNone(
            video_routes.object_position_xyz(
                [40, 20, 60, 40],
                None,
                intrinsics=(100, 100, 50, 50),
            )
        )

    def test_video_intrinsics_scale_with_source_resolution(self):
        fx, fy, cx, cy, _ = shared.parse_video_intrinsics(
            json.dumps(
                {
                    "fx": 800,
                    "fy": 600,
                    "cx": 320,
                    "cy": 240,
                    "image_width": 640,
                    "image_height": 480,
                }
            ),
            width=1280,
            height=960,
        )
        self.assertEqual((fx, fy, cx, cy), (1600, 1200, 640, 480))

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

    def test_camera_live_session_returns_stage_frames_and_xyz_velocity(self):
        image = np.full((64, 64, 3), 90, dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(success)
        mask = np.ones((64, 64), dtype=bool)
        stage_images = {
            stage: np.full((64, 64, 3), index * 50, dtype=np.uint8)
            for index, stage in enumerate(shared.STAGES)
        }

        def fake_stages(_image, *_args):
            return stage_images, next(depth_values)

        depth_values = iter((2.0, 2.1))
        target = {
            "box": [8, 8, 52, 52],
            "class_name": "object",
            "confidence": 0.9,
        }

        def upload(timestamp):
            return {
                "image": (io.BytesIO(encoded.tobytes()), "frame.jpg"),
                "box": json.dumps(target),
                "timestamp_s": str(timestamp),
            }

        session_id = None
        with (
            patch("vision_workbench.shared.load_processing_models", return_value=(object(), object())),
            patch("vision_workbench.video_routes.segmentation_for_box", return_value=mask),
            patch("vision_workbench.video_routes.make_stage_frames", side_effect=fake_stages),
            patch(
                "vision_workbench.video_routes.track_selected_object",
                return_value=([10, 8, 54, 52], mask, None),
            ),
        ):
            started = self.client.post(
                "/api/camera/stream",
                data=upload(1.0),
                content_type="multipart/form-data",
            )
            self.assertEqual(started.status_code, 201, started.get_data(as_text=True))
            session_id = started.json["session_id"]
            self.assertEqual(set(started.json["frames"]), set(shared.STAGES))
            self.assertIsNone(started.json["speed_m_s"])
            updated = self.client.post(
                f"/api/camera/stream/{session_id}/frame",
                data={
                    "image": (io.BytesIO(encoded.tobytes()), "frame.jpg"),
                    "timestamp_s": "1.1",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(updated.status_code, 200, updated.get_data(as_text=True))
            self.assertAlmostEqual(updated.json["velocity_xyz_m_s"][0], 0.04, places=3)
            self.assertAlmostEqual(updated.json["velocity_xyz_m_s"][2], 1.0, places=3)
            self.assertGreater(updated.json["speed_m_s"], 1.0)
            self.assertEqual(
                self.client.delete(f"/api/camera/stream/{session_id}").status_code,
                204,
            )
            self.assertEqual(
                self.client.post(
                    f"/api/camera/stream/{session_id}/frame",
                    data={
                        "image": (io.BytesIO(encoded.tobytes()), "frame.jpg"),
                        "timestamp_s": "1.2",
                    },
                    content_type="multipart/form-data",
                ).status_code,
                404,
            )

    def test_image_analysis_writes_downloadable_outputs(self):
        image = np.full((64, 64, 3), 90, dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(success)
        yolo = FakeYOLO()
        sam = FakeSAM(np.ones((64, 64), dtype=bool))
        fake_depth = np.full((64, 64), 2.5, dtype=np.float32)
        visualization = np.full((64, 64, 3), 120, dtype=np.uint8)
        with (
            patch("vision_workbench.shared.INFERENCE_DEVICE", "cuda:0"),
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
            self.assertEqual(yolo.last_predict_kwargs["device"], "cuda:0")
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
        self.assertEqual(sam.last_predict_kwargs["device"], "cuda:0")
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
            csv_response = self.client.get(status["velocity_csv"])
            self.assertEqual(csv_response.status_code, 200)
            self.assertEqual(csv_response.mimetype, "text/csv")
            velocity_rows = list(
                csv.reader(io.StringIO(csv_response.get_data(as_text=True).lstrip("\ufeff")))
            )
            csv_response.close()
            self.assertEqual(
                velocity_rows[0],
                [
                    "frame",
                    "time_s",
                    "x_m",
                    "y_m",
                    "z_m",
                    "vx_m_s",
                    "vy_m_s",
                    "vz_m_s",
                    "speed_m_s",
                ],
            )
            self.assertEqual(len(velocity_rows), 4)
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
