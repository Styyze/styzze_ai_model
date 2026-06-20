from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable
from uuid import uuid4
import shutil

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

load_dotenv()

app = FastAPI(
    title="Styyze AI Measurement Service",
    description="Photo-based body measurement endpoints for tailor workflows.",
    version="0.1.0",
)

ALLOWED_IMAGE_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


def _validate_height(height_cm: float | None) -> float | None:
    if height_cm is None:
        return None
    if height_cm < 50 or height_cm > 260:
        raise HTTPException(
            status_code=400,
            detail="height_cm must be between 50 and 260 centimeters.",
        )
    return height_cm


async def _save_upload(upload: UploadFile, target_dir: Path, field_name: str) -> Path:
    if upload.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a JPEG, PNG, or WEBP image.",
        )

    suffix = ALLOWED_IMAGE_TYPES[upload.content_type]
    path = target_dir / f"{field_name}_{uuid4().hex}{suffix}"
    with path.open("wb") as file_obj:
        shutil.copyfileobj(upload.file, file_obj)

    if path.stat().st_size == 0:
        raise HTTPException(status_code=400, detail=f"{field_name} is empty.")
    return path


async def _run_measurement(
    tool_name: str,
    adapter: Callable[..., dict[str, Any]],
    front_image: UploadFile,
    side_image: UploadFile | None,
    height_cm: float | None,
) -> JSONResponse:
    height_cm = _validate_height(height_cm)

    with TemporaryDirectory(prefix="styyze_measure_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        front_path = await _save_upload(front_image, tmp_dir, "front_image")
        side_path = None
        if side_image is not None:
            side_path = await _save_upload(side_image, tmp_dir, "side_image")

        try:
            result = adapter(
                front_image_path=str(front_path),
                side_image_path=str(side_path) if side_path else None,
                height_cm=height_cm,
            )
        except Exception as exc:
            from scripts.live_measurements_tool import MeasurementError

            if isinstance(exc, MeasurementError):
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if isinstance(exc, ValueError):
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            raise

    return JSONResponse(content=result)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/tools")
def tools() -> dict[str, list[dict[str, Any]]]:
    return {
        "tools": [
            {
                "name": "live",
                "endpoint": "/measure/live",
                "status": "available",
                "inputs": ["front_image", "side_image optional", "height_cm optional"],
            },
            {
                "name": "geometric",
                "endpoint": "/measure/geometric",
                "status": "available",
                "inputs": ["front_image", "side_image", "height_cm"],
            },
        ]
    }


@app.post("/measure/live")
async def measure_live(
    front_image: UploadFile = File(...),
    side_image: UploadFile | None = File(default=None),
    height_cm: float | None = Form(default=None),
) -> JSONResponse:
    from scripts.live_measurements_tool import measure

    return await _run_measurement("live", measure, front_image, side_image, height_cm)


@app.post("/measure/geometric")
async def measure_geometric(
    front_image: UploadFile = File(...),
    side_image: UploadFile | None = File(default=None),
    height_cm: float | None = Form(default=None),
) -> JSONResponse:
    from scripts.geometric_measurements_tool import measure

    return await _run_measurement("geometric", measure, front_image, side_image, height_cm)
