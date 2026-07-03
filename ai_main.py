from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable
from uuid import uuid4
import shutil

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl, ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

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

DOWNLOAD_TIMEOUT = httpx.Timeout(connect=10.0, read=20.0, write=10.0, pool=10.0)
MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024


class MeasurementUrlPayload(BaseModel):
    front_image_url: HttpUrl
    side_image_url: HttpUrl | None = None
    height_cm: float | None = None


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


async def _download_image(url: str, target_dir: Path, field_name: str) -> Path:
    try:
        async with httpx.AsyncClient(timeout=DOWNLOAD_TIMEOUT, follow_redirects=True) as http_client:
            async with http_client.stream("GET", url) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";")[0].strip()
                if content_type not in ALLOWED_IMAGE_TYPES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"{field_name}_url must point to a JPEG, PNG, or WEBP image.",
                    )

                path = target_dir / f"{field_name}_{uuid4().hex}{ALLOWED_IMAGE_TYPES[content_type]}"
                size = 0
                with path.open("wb") as file_obj:
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_DOWNLOAD_BYTES:
                            raise HTTPException(
                                status_code=400,
                                detail=f"{field_name}_url image exceeds the 15MB size limit.",
                            )
                        file_obj.write(chunk)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not download {field_name}_url: {exc}"
        ) from exc

    if path.stat().st_size == 0:
        raise HTTPException(status_code=400, detail=f"{field_name}_url image is empty.")
    return path


async def _resolve_image(source: UploadFile | str, target_dir: Path, field_name: str) -> Path:
    if isinstance(source, str):
        return await _download_image(source, target_dir, field_name)
    return await _save_upload(source, target_dir, field_name)


async def _parse_measurement_request(
    request: Request,
) -> tuple[UploadFile | str, UploadFile | str | None, float | None]:
    content_type = request.headers.get("content-type", "")

    if content_type.startswith("application/json"):
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from exc

        try:
            parsed = MeasurementUrlPayload.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=exc.errors()) from exc

        front = str(parsed.front_image_url)
        side = str(parsed.side_image_url) if parsed.side_image_url else None
        return front, side, parsed.height_cm

    form = await request.form()
    front_image = form.get("front_image")
    if not isinstance(front_image, StarletteUploadFile):
        raise HTTPException(status_code=400, detail="front_image is required.")

    side_image = form.get("side_image")
    if not isinstance(side_image, StarletteUploadFile):
        side_image = None

    height_raw = form.get("height_cm")
    height_cm = None
    if height_raw not in (None, ""):
        try:
            height_cm = float(height_raw)  # type: ignore[arg-type]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="height_cm must be a number.") from exc

    return front_image, side_image, height_cm


async def _run_measurement(
    tool_name: str,
    adapter: Callable[..., dict[str, Any]],
    front_image: UploadFile | str,
    side_image: UploadFile | str | None,
    height_cm: float | None,
) -> JSONResponse:
    height_cm = _validate_height(height_cm)

    with TemporaryDirectory(prefix="styyze_measure_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        front_path = await _resolve_image(front_image, tmp_dir, "front_image")
        side_path = None
        if side_image is not None:
            side_path = await _resolve_image(side_image, tmp_dir, "side_image")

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
                "inputs": [
                    "multipart/form-data: front_image, side_image optional, height_cm optional",
                    "application/json: front_image_url, side_image_url optional, height_cm optional",
                ],
            },
            {
                "name": "geometric",
                "endpoint": "/measure/geometric",
                "status": "available",
                "inputs": [
                    "multipart/form-data: front_image, side_image, height_cm",
                    "application/json: front_image_url, side_image_url, height_cm",
                ],
            },
        ]
    }


@app.post("/measure/live")
async def measure_live(request: Request) -> JSONResponse:
    from scripts.live_measurements_tool import measure

    front_image, side_image, height_cm = await _parse_measurement_request(request)
    return await _run_measurement("live", measure, front_image, side_image, height_cm)


@app.post("/measure/geometric")
async def measure_geometric(request: Request) -> JSONResponse:
    from scripts.geometric_measurements_tool import measure

    front_image, side_image, height_cm = await _parse_measurement_request(request)
    return await _run_measurement("geometric", measure, front_image, side_image, height_cm)
