# styyze_ai_service

Standalone FastAPI service for testing photo-based body measurements for Styyze.

This repo is separate from `styyze_server`. It exposes:

- `POST /measure/live`: front-photo measurement adapter inspired by `JavTahir/Live-Measurements-Api`.
- `POST /measure/geometric`: manual front + side photo pipeline:
  `Front photo + Side photo + User height -> MediaPipe Pose -> Body Segmentation -> Silhouette Extraction -> Geometric Measurement Engine -> Tailor Measurements`.

## Setup

```powershell
cd d:\Documents\Python-Codes\kayode_tailor\styyze_ai_service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start the API:

```powershell
uvicorn ai_main:app --reload
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## Calibration

The API applies one runtime calibration artifact:

```text
data/calibration.json
```

This file contains the stored weights for both measurement tools. It is loaded by `scripts/calibration.py` and applied automatically inside `scripts/live_measurements_tool.py` and `scripts/geometric_measurements_tool.py`.

No calibration is performed in production. Production only reads `data/calibration.json`.

Math-wise, each calibrated field uses a simple affine correction:

```text
calibrated_measurement = slope * raw_measurement + intercept
```

For each tool and measurement field, `slope` and `intercept` were fitted offline from labeled examples by least squares. In other words, for raw predictions `x_i` and real tailor measurements `y_i`, the calibration finds `a` and `b` that minimize:

```text
sum((a * x_i + b - y_i)^2)
```

At runtime, the API returns calibrated measurements and stores the original raw values under:

```text
metadata.calibration.raw_measurements
```

The response also includes tailor groupings under:

```text
metadata.tailor_measurement_sets.shirt_required
metadata.tailor_measurement_sets.trouser_required
```

## Test the geometric method

Use this endpoint when you have both a front photo and a side photo.

1. Start the API.
2. Open `http://127.0.0.1:8000/docs`.
3. Expand `POST /measure/geometric`.
4. Click **Try it out**.
5. Upload `front_image`.
6. Upload `side_image`.
7. Enter `height_cm`, for example `178`.
8. Click **Execute**.

The response is JSON:

```json
{
  "tool": "geometric",
  "status": "ok",
  "unit": "cm",
  "measurements": {
    "height": 178,
    "shoulder_width": 43.2,
    "chest_circumference": 96.4,
    "waist": 82.1,
    "hip": 98.5
  },
  "metadata": {
    "tailor_measurement_sets": {
      "shirt_required": {
        "neck": 40.1,
        "shoulder_width": 43.2,
        "chest_circumference": 96.4,
        "waist": 82.1,
        "hip": 98.5,
        "sleeve_length": 61.0
      },
      "trouser_required": {
        "waist": 82.1,
        "hip": 98.5,
        "inseam": 78.0,
        "outseam": 104.0,
        "thigh": 56.0,
        "calf": 37.0,
        "ankle": 24.0
      }
    },
    "pipeline": [
      "front_photo",
      "side_photo",
      "user_height",
      "mediapipe_pose",
      "body_segmentation",
      "silhouette_extraction",
      "geometric_measurement_engine",
      "tailor_measurements"
    ]
  },
  "warnings": []
}
```

## Test by taking pictures

Use your phone or webcam, save the photos, then upload them in Swagger UI.

Recommended photo conditions:

- Full body visible from head to feet in both photos.
- Front photo: person faces the camera.
- Side photo: person turns 90 degrees sideways.
- Person stands straight with arms slightly away from the torso.
- Camera is level with the torso, not angled up or down.
- Good lighting and a plain background.
- Tight clothing gives better silhouette estimates than loose clothing.
- Always provide `height_cm` for `/measure/geometric`.

## Test with curl

PowerShell:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/measure/geometric" `
  -F "front_image=@C:\path\to\front.jpg" `
  -F "side_image=@C:\path\to\side.jpg" `
  -F "height_cm=178"
```

The live method can still be tested with a front image and optional side image:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/measure/live" `
  -F "front_image=@C:\path\to\front.jpg" `
  -F "height_cm=178"
```

## Run tests

```powershell
pytest
```

The tests mock the image-processing adapters, so they can run without sample body photos.

## Production Use

Package these files with the app:

- `ai_main.py`
- `scripts/`
- `data/calibration.json`
- `requirements.txt`

Set the calibration path:

```text
STYYZE_CALIBRATION_PATH=data/calibration.json
```

Run with a production ASGI server command such as:

```powershell
uvicorn ai_main:app --host 0.0.0.0 --port 8000
```

Recommended production behavior:

- Use `/measure/geometric` for the best tailor workflow because it requires front photo, side photo, and user height.
- Use `/measure/live` only as a lighter fallback when a side photo is unavailable.
- Store the calibrated `measurements` object for orders.
- Show `metadata.tailor_measurement_sets` to tailors or map those fields into your order form.
- Keep `metadata.calibration.raw_measurements` for debugging, but do not show raw values to users.
- Do not run calibration jobs in production; ship a reviewed `data/calibration.json` artifact with each release.
