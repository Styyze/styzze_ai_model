from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from scripts.calibration import add_tailor_measurement_sets
from scripts.calibration import apply_calibration as apply_measurement_calibration
from scripts.live_measurements_tool import MeasurementError


@dataclass(frozen=True)
class ImageAnalysis:
    image_width: int
    image_height: int
    landmarks: Any
    pose_landmark: Any
    mask: Any
    bbox: tuple[int, int, int, int]


def _imports() -> tuple[Any, Any, Any]:
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except ImportError as exc:
        raise MeasurementError(
            "Geometric measurements require opencv-python, mediapipe, and numpy. "
            "Install them with `pip install -r requirements.txt`."
        ) from exc
    return cv2, mp, np


@lru_cache(maxsize=1)
def _pose_model() -> Any:
    _, mp, _ = _imports()
    return mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=2,
        enable_segmentation=True,
        min_detection_confidence=0.5,
    )


def _read_image(path: str) -> Any:
    cv2, _, _ = _imports()
    image = cv2.imread(path)
    if image is None:
        raise MeasurementError("Could not decode the uploaded image.")
    return image


def _fallback_mask(image: Any) -> Any:
    cv2, _, np = _imports()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask.astype(np.uint8)


def _largest_component(mask: Any) -> tuple[Any, tuple[int, int, int, int]]:
    cv2, _, np = _imports()
    mask = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise MeasurementError("Body segmentation failed; no silhouette was found.")

    contour = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [contour], -1, 255, thickness=cv2.FILLED)
    x, y, w, h = cv2.boundingRect(contour)
    if h < mask.shape[0] * 0.35 or w < mask.shape[1] * 0.05:
        raise MeasurementError(
            "The detected body silhouette is too small for reliable measurements."
        )
    return clean, (x, y, w, h)


def _analyze(image_path: str, label: str) -> ImageAnalysis:
    cv2, mp, np = _imports()
    image = _read_image(image_path)
    image_height, image_width = image.shape[:2]
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = _pose_model().process(rgb_image)

    if not result.pose_landmarks:
        raise MeasurementError(
            f"No pose was detected in the {label} photo. Use a clear full-body photo."
        )

    if result.segmentation_mask is not None:
        raw_mask = (result.segmentation_mask > 0.25).astype(np.uint8) * 255
    else:
        raw_mask = _fallback_mask(image)

    mask, bbox = _largest_component(raw_mask)
    return ImageAnalysis(
        image_width=image_width,
        image_height=image_height,
        landmarks=result.pose_landmarks.landmark,
        pose_landmark=mp.solutions.pose.PoseLandmark,
        mask=mask,
        bbox=bbox,
    )


def _landmark(analysis: ImageAnalysis, landmark_name: str) -> Any:
    return analysis.landmarks[getattr(analysis.pose_landmark, landmark_name).value]


def _avg_y(analysis: ImageAnalysis, *names: str) -> float:
    return sum(_landmark(analysis, name).y for name in names) / len(names)


def _distance_px(analysis: ImageAnalysis, left_name: str, right_name: str) -> float:
    left = _landmark(analysis, left_name)
    right = _landmark(analysis, right_name)
    return math.hypot(
        (left.x - right.x) * analysis.image_width,
        (left.y - right.y) * analysis.image_height,
    )


def _width_at_y(
    mask: Any,
    y_px: int,
    center_x_px: int | None = None,
    window_px: int | None = None,
) -> float | None:
    _, _, np = _imports()
    if y_px < 0 or y_px >= mask.shape[0]:
        return None

    xs = np.where(mask[y_px, :] > 0)[0]
    if xs.size < 2:
        return None

    if center_x_px is None:
        return float(xs.max() - xs.min())

    if window_px is not None:
        left_limit = max(0, center_x_px - window_px)
        right_limit = min(mask.shape[1] - 1, center_x_px + window_px)
        xs = xs[(xs >= left_limit) & (xs <= right_limit)]
        if xs.size < 2:
            return None

    gaps = np.where(np.diff(xs) > 1)[0]
    starts = np.r_[xs[0], xs[gaps + 1]]
    ends = np.r_[xs[gaps], xs[-1]]
    containing = [
        (start, end) for start, end in zip(starts, ends) if start <= center_x_px <= end
    ]
    if containing:
        start, end = containing[0]
    else:
        start, end = max(zip(starts, ends), key=lambda pair: pair[1] - pair[0])
    return float(end - start)


def _ellipse_circumference(width_cm: float, depth_cm: float) -> float:
    a = max(width_cm, 0.01) / 2
    b = max(depth_cm, 0.01) / 2
    return round(math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b))), 2)


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def measure(
    front_image_path: str,
    side_image_path: str | None = None,
    height_cm: float | None = None,
    apply_calibration: bool = True,
) -> dict[str, Any]:
    if height_cm is None:
        raise ValueError("height_cm is required for the geometric method.")
    if side_image_path is None:
        raise ValueError("side_image is required for the geometric method.")

    front = _analyze(front_image_path, "front")
    side = _analyze(side_image_path, "side")

    _, front_y, _, front_h = front.bbox
    side_x, side_y, side_w, side_h = side.bbox
    front_scale = height_cm / front_h
    side_scale = height_cm / side_h
    warnings: list[str] = [
        "Measurements are geometric estimates from pose landmarks and silhouettes; verify before cutting fabric."
    ]

    shoulder_y = _avg_y(front, "LEFT_SHOULDER", "RIGHT_SHOULDER")
    hip_y = _avg_y(front, "LEFT_HIP", "RIGHT_HIP")
    knee_y = _avg_y(front, "LEFT_KNEE", "RIGHT_KNEE")
    ankle_y = max(_landmark(front, "LEFT_ANKLE").y, _landmark(front, "RIGHT_ANKLE").y)

    center_x = int(
        (
            (_landmark(front, "LEFT_SHOULDER").x + _landmark(front, "RIGHT_SHOULDER").x)
            / 2
        )
        * front.image_width
    )

    def interpolated_x_px(first_name: str, second_name: str, amount: float) -> int:
        first = _landmark(front, first_name)
        second = _landmark(front, second_name)
        x_ratio = first.x + (second.x - first.x) * amount
        return int(x_ratio * front.image_width)

    levels = {
        "neck": max(0.0, shoulder_y - 0.08),
        "chest": shoulder_y + (hip_y - shoulder_y) * 0.22,
        "waist": shoulder_y + (hip_y - shoulder_y) * 0.48,
        "hips": hip_y + (knee_y - hip_y) * 0.10,
        "thigh": hip_y + (knee_y - hip_y) * 0.35,
        "calf": knee_y + (ankle_y - knee_y) * 0.45,
        "ankle": ankle_y,
    }
    center_by_level = {
        "neck": center_x,
        "chest": center_x,
        "waist": center_x,
        "hips": center_x,
        "thigh": interpolated_x_px("LEFT_HIP", "LEFT_KNEE", 0.35),
        "calf": interpolated_x_px("LEFT_KNEE", "LEFT_ANKLE", 0.45),
        "ankle": int(_landmark(front, "LEFT_ANKLE").x * front.image_width),
    }
    limb_windows = {
        "thigh": int(front.bbox[2] * 0.22),
        "calf": int(front.bbox[2] * 0.18),
        "ankle": int(front.bbox[2] * 0.14),
    }

    def front_width_cm(name: str) -> float | None:
        y_px = int(levels[name] * front.image_height)
        width_px = _width_at_y(
            front.mask,
            y_px,
            center_by_level[name],
            limb_windows.get(name),
        )
        return None if width_px is None else width_px * front_scale

    def side_depth_cm(name: str) -> float | None:
        body_ratio = (levels[name] * front.image_height - front_y) / front_h
        y_px = int(side_y + body_ratio * side_h)
        width_px = _width_at_y(side.mask, y_px, side_x + side_w // 2)
        return None if width_px is None else width_px * side_scale

    def circumference(name: str, default_depth_ratio: float = 0.7) -> float | None:
        width = front_width_cm(name)
        if width is None:
            return None
        depth = side_depth_cm(name) or width * default_depth_ratio
        return _ellipse_circumference(width, depth)

    waist_y_px = levels["waist"] * front.image_height
    crotch_y_px = (hip_y + (knee_y - hip_y) * 0.08) * front.image_height
    ankle_y_px = ankle_y * front.image_height
    shoulder_width = _distance_px(front, "LEFT_SHOULDER", "RIGHT_SHOULDER") * front_scale
    arm_length = _distance_px(front, "LEFT_SHOULDER", "LEFT_WRIST") * front_scale

    measurements = {
        "height": round(height_cm, 2),
        "shoulder_width": _round(shoulder_width),
        "chest_width": _round(front_width_cm("chest")),
        "chest_circumference": circumference("chest"),
        "waist_width": _round(front_width_cm("waist")),
        "waist": circumference("waist"),
        "hip_width": _round(front_width_cm("hips")),
        "hip": circumference("hips"),
        "neck": circumference("neck", default_depth_ratio=0.8),
        "arm_length": _round(arm_length),
        "sleeve_length": _round(arm_length),
        "inseam": _round(max(0.0, ankle_y_px - crotch_y_px) * front_scale),
        "outseam": _round(max(0.0, ankle_y_px - waist_y_px) * front_scale),
        "thigh": circumference("thigh", default_depth_ratio=0.75),
        "calf": circumference("calf", default_depth_ratio=0.72),
        "ankle": circumference("ankle", default_depth_ratio=0.7),
    }

    missing = [key for key, value in measurements.items() if value is None]
    if missing:
        warnings.append(
            "Some measurements could not be estimated from the silhouette: "
            + ", ".join(missing)
        )

    metadata = {
        "pipeline": [
            "front_photo",
            "side_photo",
            "user_height",
            "mediapipe_pose",
            "body_segmentation",
            "silhouette_extraction",
            "geometric_measurement_engine",
            "tailor_measurements",
        ],
        "front_image_size": {
            "width": front.image_width,
            "height": front.image_height,
        },
        "side_image_size": {"width": side.image_width, "height": side.image_height},
        "front_body_bbox": {
            "x": front.bbox[0],
            "y": front.bbox[1],
            "width": front.bbox[2],
            "height": front.bbox[3],
        },
        "side_body_bbox": {
            "x": side.bbox[0],
            "y": side.bbox[1],
            "width": side.bbox[2],
            "height": side.bbox[3],
        },
    }
    if apply_calibration:
        measurements, metadata, warnings = apply_measurement_calibration(
            "geometric", measurements, metadata, warnings
        )
    metadata = add_tailor_measurement_sets(measurements, metadata)

    return {
        "tool": "geometric",
        "status": "ok",
        "unit": "cm",
        "measurements": measurements,
        "metadata": metadata,
        "warnings": warnings,
    }
