from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from scripts.calibration import add_tailor_measurement_sets
from scripts.calibration import apply_calibration as apply_measurement_calibration


class MeasurementError(RuntimeError):
    """Raised when a photo cannot produce usable measurements."""


def _imports() -> tuple[Any, Any, Any]:
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
    except ImportError as exc:
        raise MeasurementError(
            "Live measurements require opencv-python, mediapipe, and numpy. "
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


def _pose_landmarks(image: Any) -> tuple[Any, Any]:
    cv2, mp, _ = _imports()
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = _pose_model().process(rgb_image)
    if not result.pose_landmarks:
        raise MeasurementError(
            "No full-body pose was detected. Use a clear, full-body front photo."
        )
    return result.pose_landmarks.landmark, mp.solutions.pose.PoseLandmark


def _distance_px(a: Any, b: Any, width: int, height: int) -> float:
    ax, ay = a.x * width, a.y * height
    bx, by = b.x * width, b.y * height
    return math.hypot(ax - bx, ay - by)


def _body_width_at_y(image: Any, y_px: int, center_x_ratio: float) -> float | None:
    cv2, _, np = _imports()
    image_height, image_width = image.shape[:2]
    if y_px < 0 or y_px >= image_height:
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, threshold = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    center_x = int(max(0, min(image_width - 1, center_x_ratio * image_width)))
    line = threshold[y_px, :]
    non_zero = np.where(line > 0)[0]
    if non_zero.size == 0:
        return None

    left_candidates = non_zero[non_zero <= center_x]
    right_candidates = non_zero[non_zero >= center_x]
    if left_candidates.size == 0 or right_candidates.size == 0:
        return None

    width_px = float(right_candidates.max() - left_candidates.min())
    if width_px < image_width * 0.05:
        return None
    return width_px


def _ellipse_circumference(width_cm: float, depth_cm: float) -> float:
    a = max(width_cm, 0.01) / 2
    b = max(depth_cm, 0.01) / 2
    circumference = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
    return round(circumference, 2)


def _depth_ratio_from_side(
    side_image: Any | None,
    y_ratio: float,
    front_width_px: float,
) -> float:
    if side_image is None or front_width_px <= 0:
        return 0.7
    image_height, image_width = side_image.shape[:2]
    side_width = _body_width_at_y(side_image, int(y_ratio * image_height), 0.5)
    if not side_width:
        return 0.7
    return max(0.45, min(1.1, side_width / front_width_px))


def _height_scale(
    landmarks: Any,
    pose_landmark: Any,
    image_height: int,
    height_cm: float | None,
) -> tuple[float, list[str]]:
    warnings: list[str] = []
    if height_cm:
        nose = landmarks[pose_landmark.NOSE.value]
        left_ankle = landmarks[pose_landmark.LEFT_ANKLE.value]
        right_ankle = landmarks[pose_landmark.RIGHT_ANKLE.value]
        bottom_foot_y = max(left_ankle.y, right_ankle.y) * image_height
        person_height_px = abs(bottom_foot_y - nose.y * image_height)
        if person_height_px < image_height * 0.35:
            raise MeasurementError(
                "The detected person is too small in the frame for reliable scaling."
            )
        warnings.append(
            "height_cm was used for scale; head-top is approximated from face landmarks."
        )
        return height_cm / person_height_px, warnings

    warnings.append(
        "height_cm was not provided; measurements use a rough pixel-to-cm fallback."
    )
    return 0.05, warnings


def measure(
    front_image_path: str,
    side_image_path: str | None = None,
    height_cm: float | None = None,
    apply_calibration: bool = True,
) -> dict[str, Any]:
    """Estimate tailor-oriented measurements from a front photo.

    This adapter is inspired by JavTahir/Live-Measurements-Api. It keeps the
    endpoint self-contained by using MediaPipe pose landmarks and optional side
    image depth ratios instead of downloading MiDaS weights at request time.
    """

    front_image = _read_image(front_image_path)
    side_image = _read_image(side_image_path) if side_image_path else None
    landmarks, pose_landmark = _pose_landmarks(front_image)
    image_height, image_width = front_image.shape[:2]
    scale_factor, warnings = _height_scale(
        landmarks, pose_landmark, image_height, height_cm
    )

    def px_to_cm(value: float) -> float:
        return round(value * scale_factor, 2)

    left_shoulder = landmarks[pose_landmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[pose_landmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[pose_landmark.LEFT_HIP.value]
    right_hip = landmarks[pose_landmark.RIGHT_HIP.value]
    left_wrist = landmarks[pose_landmark.LEFT_WRIST.value]
    left_ankle = landmarks[pose_landmark.LEFT_ANKLE.value]
    left_knee = landmarks[pose_landmark.LEFT_KNEE.value]
    right_knee = landmarks[pose_landmark.RIGHT_KNEE.value]
    nose = landmarks[pose_landmark.NOSE.value]
    left_ear = landmarks[pose_landmark.LEFT_EAR.value]

    shoulder_width_px = _distance_px(
        left_shoulder, right_shoulder, image_width, image_height
    )
    hip_width_px = _distance_px(left_hip, right_hip, image_width, image_height)

    center_x = (left_shoulder.x + right_shoulder.x) / 2
    chest_y_ratio = left_shoulder.y + (left_hip.y - left_shoulder.y) * 0.15
    waist_y_ratio = left_shoulder.y + (left_hip.y - left_shoulder.y) * 0.35
    hip_y_ratio = left_hip.y + (left_knee.y - left_hip.y) * 0.1

    chest_width_px = (
        _body_width_at_y(front_image, int(chest_y_ratio * image_height), center_x)
        or shoulder_width_px * 1.15
    )
    waist_width_px = (
        _body_width_at_y(front_image, int(waist_y_ratio * image_height), center_x)
        or hip_width_px * 0.9
    )
    hips_width_px = (
        _body_width_at_y(front_image, int(hip_y_ratio * image_height), center_x)
        or hip_width_px * 1.35
    )

    chest_width_cm = px_to_cm(chest_width_px)
    waist_width_cm = px_to_cm(waist_width_px)
    hips_width_cm = px_to_cm(hips_width_px)

    chest_depth = chest_width_cm * _depth_ratio_from_side(
        side_image, chest_y_ratio, chest_width_px
    )
    waist_depth = waist_width_cm * _depth_ratio_from_side(
        side_image, waist_y_ratio, waist_width_px
    )
    hips_depth = hips_width_cm * _depth_ratio_from_side(
        side_image, hip_y_ratio, hips_width_px
    )

    neck_width_px = abs(nose.x * image_width - left_ear.x * image_width) * 2.0
    upper_leg_width_px = abs(
        (left_knee.x - right_knee.x) * image_width
    ) * 0.55
    arm_length = px_to_cm(
        _distance_px(left_shoulder, left_wrist, image_width, image_height)
    )
    hip_to_ankle_px = _distance_px(left_hip, left_ankle, image_width, image_height)
    crotch_y_px = (left_hip.y + (left_knee.y - left_hip.y) * 0.08) * image_height
    ankle_y_px = left_ankle.y * image_height
    waist_y_px = waist_y_ratio * image_height

    measurements = {
        "height": round(height_cm, 2) if height_cm else None,
        "shoulder_width": px_to_cm(shoulder_width_px * 1.1),
        "chest_width": chest_width_cm,
        "chest_circumference": _ellipse_circumference(chest_width_cm, chest_depth),
        "waist_width": waist_width_cm,
        "waist": _ellipse_circumference(waist_width_cm, waist_depth),
        "hip_width": hips_width_cm,
        "hip": _ellipse_circumference(hips_width_cm, hips_depth),
        "neck_width": px_to_cm(neck_width_px),
        "neck": _ellipse_circumference(px_to_cm(neck_width_px), px_to_cm(neck_width_px) * 0.8),
        "arm_length": arm_length,
        "sleeve_length": arm_length,
        "inseam": px_to_cm(max(0.0, ankle_y_px - crotch_y_px)),
        "outseam": px_to_cm(max(hip_to_ankle_px, ankle_y_px - waist_y_px)),
        "thigh": _ellipse_circumference(
            px_to_cm(upper_leg_width_px), px_to_cm(upper_leg_width_px) * 0.75
        ),
    }

    if side_image is None:
        warnings.append(
            "No side_image was provided; torso circumferences use a default depth ratio."
        )

    metadata = {
        "front_image_size": {"width": image_width, "height": image_height},
        "used_side_image": side_image is not None,
        "scale_source": "height_cm" if height_cm else "fallback",
    }
    if apply_calibration:
        measurements, metadata, warnings = apply_measurement_calibration(
            "live", measurements, metadata, warnings
        )
    metadata = add_tailor_measurement_sets(measurements, metadata)

    return {
        "tool": "live",
        "status": "ok",
        "unit": "cm",
        "measurements": measurements,
        "metadata": metadata,
        "warnings": warnings,
    }
