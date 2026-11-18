"""Video input/output helpers and tracked-detection visualization."""

from collections import deque
import subprocess
from pathlib import Path
from typing import Deque

import cv2
import imageio_ffmpeg
import numpy as np

from tracking.tracker import TrackedDetection


def open_video(path: Path) -> tuple[cv2.VideoCapture, float, int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open input video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError(f"Input video has invalid FPS or dimensions: {path}")
    return capture, fps, width, height


def open_video_writer(
    output_path: Path, fps: float, size: tuple[int, int]
) -> tuple[cv2.VideoWriter, Path]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.stem}.temporary.mp4")
    temporary_path.unlink(missing_ok=True)
    writer = cv2.VideoWriter(
        str(temporary_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        size,
    )
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not create temporary video: {temporary_path}")
    return writer, temporary_path


def encode_h264(source: Path, destination: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    try:
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(destination),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        destination.unlink(missing_ok=True)
        details = (
            (error.stderr or "").strip()
            if isinstance(error, subprocess.CalledProcessError)
            else str(error)
        )
        raise OSError(f"Could not encode an H.264 MP4: {details}") from error


def draw_tracks(
    frame: np.ndarray,
    tracks: list[TrackedDetection],
    trajectory_history: dict[int, Deque[tuple[int, int]]] | None = None,
    trail_length: int = 20,
) -> np.ndarray:
    if trajectory_history is not None and (
        isinstance(trail_length, bool)
        or not isinstance(trail_length, int)
        or trail_length < 1
    ):
        raise ValueError("Trajectory trail length must be a positive integer.")

    annotated = frame.copy()
    if trajectory_history is not None:
        active_ids = {track.tracker_id for track in tracks}
        for tracker_id in trajectory_history.keys() - active_ids:
            del trajectory_history[tracker_id]

        for track in tracks:
            x1, y1, x2, y2 = track.xyxy
            center = (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2)))
            points = trajectory_history.get(track.tracker_id)
            if points is None or points.maxlen != trail_length + 1:
                points = deque(maxlen=trail_length + 1)
                trajectory_history[track.tracker_id] = points
            points.append(center)

        for track in tracks:
            points = trajectory_history[track.tracker_id]
            if len(points) > 1:
                cv2.polylines(
                    annotated,
                    [np.asarray(points, dtype=np.int32)],
                    isClosed=False,
                    color=_track_color(track.tracker_id),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

    for track in tracks:
        x1, y1, x2, y2 = (int(round(value)) for value in track.xyxy)
        color = _track_color(track.tracker_id)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{track.class_name} {track.confidence:.2f} ID {track.tracker_id}"
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_top = max(0, y1 - text_height - 8)
        cv2.rectangle(
            annotated,
            (x1, label_top),
            (x1 + text_width, y1),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1, max(text_height, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            2,
        )
    return annotated


def _track_color(tracker_id: int) -> tuple[int, int, int]:
    hue = (tracker_id * 37) % 180
    pixel = np.uint8([[[hue, 210, 255]]])
    return tuple(
        int(channel) for channel in cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    )
