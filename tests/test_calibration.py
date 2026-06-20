import json

from scripts.calibration import add_tailor_measurement_sets, apply_calibration, load_calibration


def test_apply_calibration_from_json(tmp_path, monkeypatch) -> None:
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(
        json.dumps(
            {
                "version": 1,
                "dataset": "test",
                "tools": {
                    "live": {
                        "measurements": {
                            "waist": {"slope": 2.0, "intercept": 1.0}
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("STYYZE_CALIBRATION_PATH", str(calibration_path))
    load_calibration.cache_clear()

    measurements, metadata, warnings = apply_calibration(
        "live", {"waist": 40.0, "height": 180.0}, {}, []
    )

    assert measurements["waist"] == 81.0
    assert measurements["height"] == 180.0
    assert metadata["calibration"]["applied_fields"] == ["waist"]
    assert metadata["calibration"]["raw_measurements"] == {"waist": 40.0}
    assert warnings == []

    load_calibration.cache_clear()


def test_add_tailor_measurement_sets() -> None:
    metadata = add_tailor_measurement_sets(
        {
            "height": 180.0,
            "neck": 40.0,
            "chest_circumference": 100.0,
            "waist": 82.0,
            "hip": 96.0,
            "shoulder_width": 45.0,
            "sleeve_length": 62.0,
            "inseam": 78.0,
            "outseam": 104.0,
            "thigh": 58.0,
            "calf": 37.0,
            "ankle": 24.0,
        },
        {},
    )

    sets = metadata["tailor_measurement_sets"]
    assert sets["shirt_required"]["chest_circumference"] == 100.0
    assert sets["shirt_required"]["sleeve_length"] == 62.0
    assert sets["trouser_required"]["inseam"] == 78.0
    assert sets["trouser_required"]["ankle"] == 24.0
