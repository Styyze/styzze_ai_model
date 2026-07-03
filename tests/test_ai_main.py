from fastapi.testclient import TestClient

import ai_main


client = TestClient(ai_main.app)


def _fake_download_image_factory(image_path):
    async def fake_download_image(url, target_dir, field_name):
        return image_path

    return fake_download_image


def _image_file() -> tuple[str, bytes, str]:
    return ("person.jpg", b"fake image bytes", "image/jpeg")


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_tools() -> None:
    response = client.get("/tools")
    assert response.status_code == 200
    tools = response.json()["tools"]
    assert {tool["name"] for tool in tools} == {"live", "geometric"}


def test_live_rejects_invalid_height() -> None:
    response = client.post(
        "/measure/live",
        data={"height_cm": "10"},
        files={"front_image": _image_file()},
    )
    assert response.status_code == 400
    assert "height_cm" in response.json()["detail"]


def test_live_rejects_non_image_upload() -> None:
    response = client.post(
        "/measure/live",
        files={"front_image": ("person.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400
    assert "front_image" in response.json()["detail"]


def test_live_returns_422_when_adapter_cannot_measure(monkeypatch) -> None:
    from scripts.live_measurements_tool import MeasurementError

    def fake_measure(front_image_path, side_image_path=None, height_cm=None):
        raise MeasurementError("Could not decode the uploaded image.")

    monkeypatch.setattr("scripts.live_measurements_tool.measure", fake_measure)
    response = client.post(
        "/measure/live",
        files={"front_image": _image_file()},
    )
    assert response.status_code == 422
    assert "decode" in response.json()["detail"]


def test_live_endpoint_with_mocked_adapter(monkeypatch) -> None:
    def fake_measure(front_image_path, side_image_path=None, height_cm=None):
        return {
            "tool": "live",
            "status": "ok",
            "unit": "cm",
            "measurements": {"waist": 80.0},
            "metadata": {"height_cm": height_cm},
            "warnings": [],
        }

    monkeypatch.setattr("scripts.live_measurements_tool.measure", fake_measure)
    response = client.post(
        "/measure/live",
        data={"height_cm": "180"},
        files={"front_image": _image_file()},
    )
    assert response.status_code == 200
    assert response.json()["measurements"] == {"waist": 80.0}


def test_live_endpoint_with_json_url(monkeypatch, tmp_path) -> None:
    front_path = tmp_path / "front.jpg"
    front_path.write_bytes(b"fake image bytes")

    def fake_measure(front_image_path, side_image_path=None, height_cm=None):
        return {
            "tool": "live",
            "status": "ok",
            "unit": "cm",
            "measurements": {"waist": 80.0},
            "metadata": {"height_cm": height_cm},
            "warnings": [],
        }

    monkeypatch.setattr(ai_main, "_download_image", _fake_download_image_factory(front_path))
    monkeypatch.setattr("scripts.live_measurements_tool.measure", fake_measure)

    response = client.post(
        "/measure/live",
        json={"front_image_url": "https://example.com/front.jpg", "height_cm": 180},
    )
    assert response.status_code == 200
    assert response.json()["measurements"] == {"waist": 80.0}


def test_live_json_rejects_missing_front_image_url() -> None:
    response = client.post("/measure/live", json={"height_cm": 180})
    assert response.status_code == 400


def test_live_json_rejects_invalid_url() -> None:
    response = client.post("/measure/live", json={"front_image_url": "not-a-url"})
    assert response.status_code == 400


def test_download_image_rejects_non_image_content_type(monkeypatch, tmp_path) -> None:
    import httpx

    class FakeResponse:
        headers = {"content-type": "text/html"}

        def raise_for_status(self):
            return None

        async def aiter_bytes(self):
            if False:
                yield b""

    class FakeStream:
        async def __aenter__(self):
            return FakeResponse()

        async def __aexit__(self, *exc_info):
            return False

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return False

        def stream(self, method, url):
            return FakeStream()

    monkeypatch.setattr(httpx, "AsyncClient", lambda *args, **kwargs: FakeClient())

    import asyncio
    from fastapi import HTTPException

    async def run():
        await ai_main._download_image("https://example.com/page.html", tmp_path, "front_image")

    try:
        asyncio.run(run())
        assert False, "expected HTTPException"
    except HTTPException as exc:
        assert exc.status_code == 400
        assert "front_image_url" in exc.detail


def test_geometric_requires_height() -> None:
    response = client.post(
        "/measure/geometric",
        files={
            "front_image": _image_file(),
            "side_image": ("side.jpg", b"fake image bytes", "image/jpeg"),
        },
    )
    assert response.status_code == 400
    assert "height_cm" in response.json()["detail"]


def test_geometric_endpoint_with_mocked_adapter(monkeypatch) -> None:
    def fake_measure(front_image_path, side_image_path=None, height_cm=None):
        return {
            "tool": "geometric",
            "status": "ok",
            "unit": "cm",
            "measurements": {"chest_circumference": 96.0},
            "metadata": {"height_cm": height_cm, "side": side_image_path is not None},
            "warnings": [],
        }

    monkeypatch.setattr("scripts.geometric_measurements_tool.measure", fake_measure)
    response = client.post(
        "/measure/geometric",
        data={"height_cm": "180"},
        files={
            "front_image": _image_file(),
            "side_image": ("side.jpg", b"fake image bytes", "image/jpeg"),
        },
    )
    assert response.status_code == 200
    assert response.json()["tool"] == "geometric"
    assert response.json()["measurements"] == {"chest_circumference": 96.0}
