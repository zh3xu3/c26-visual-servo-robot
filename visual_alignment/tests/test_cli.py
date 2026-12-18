"""Black-box tests for the default-no-action visual-alignment CLI."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest


WORKTREE = Path(__file__).resolve().parents[2]


def _invoke(*args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "visual_alignment", *map(str, args)],
        cwd=WORKTREE,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def _report(result, *, exit_code=0):
    assert result.returncode == exit_code, result.stderr
    return json.loads(result.stdout)


def _write_recording(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    image_dir = root / "frames"
    image_dir.mkdir()
    for row in rows:
        assert cv2.imwrite(
            str(root / row["image"]), np.zeros((240, 320, 3), dtype=np.uint8))
    manifest = root / "recording.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return manifest


def _annotation_row(session_id, frame_id, *, status="present", image=None):
    if image is None:
        image = f"frames/{session_id}-{frame_id}.png"
    present = status == "present"
    return {
        "session_id": session_id,
        "frame_id": frame_id,
        "captured_at": float(frame_id),
        "image": image,
        "status": status,
        "keypoints_xy": [[10.0 + i, 20.0] for i in range(8)] if present else [None] * 8,
        "visible": [True] * 8 if present else [False] * 8,
    }


def _prediction_row(session_id, frame_id, *, status="valid"):
    estimate = None
    reason = "no_target"
    if status == "valid":
        estimate = {
            "corners_xy": [[10.0 + i, 20.0] for i in range(8)],
            "visible": [True] * 8,
            "corner_confidence": [0.99] * 8,
            "presence_confidence": 0.99,
            "pose": {
                "valid": True,
                "reason": "ok",
                "translation_m": [0.0, 0.0, 0.5],
                "rotation_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "reprojection_rms_px": 0.1,
                "visible_count": 8,
            },
            "valid": True,
            "reason": "ok",
        }
        reason = "ok"
    return {
        "session_id": session_id,
        "frame_id": frame_id,
        "status": status,
        "reason": reason,
        "estimate": estimate,
    }


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def test_module_help_lists_only_offline_commands():
    result = _invoke("--help")

    assert result.returncode == 0, result.stderr
    assert "audit-recording" in result.stdout
    assert "score-replay" in result.stdout
    assert "preview" in result.stdout
    assert "fault-injection" in result.stdout


def test_fault_injection_cli_returns_frozen_offline_report():
    report = _report(_invoke("fault-injection"))

    assert report["status"] == "passed"
    assert report["case_count"] == 100
    assert report["normal_successes"] == report["normal_denominator"] == 15
    assert report["fail_closed_cases"] == report["fail_closed_denominator"] == 85
    assert report["false_aligned_count"] == 0
    assert report["gripper_writes"] == report["physical_sends"] == 0
    assert report["over_limit_previews"] == 0
    assert report["hardware_io"] is False
    assert report["scenario_distribution"]["backlash_deadband"] == 5


def test_fault_injection_cli_persists_report_exclusively(tmp_path):
    output = tmp_path / "run" / "report.json"
    output.parent.mkdir()

    report = _report(_invoke("fault-injection", "--output", output))

    assert json.loads(output.read_text(encoding="utf-8")) == report
    before = output.read_bytes()
    rejected = _report(_invoke("fault-injection", "--output", output), exit_code=2)
    assert rejected["status"] == "rejected"
    assert output.read_bytes() == before


def test_recording_audit_reports_frame_session_and_input_hash(tmp_path):
    rows = [
        {"session_id": "capture-a", "frame_id": index,
         "captured_at": index * 0.25, "image": f"frames/{index}.png"}
        for index in (1, 2)
    ]
    manifest = _write_recording(tmp_path / "recording", rows)

    report = _report(_invoke("audit-recording", "--manifest", manifest))

    assert report["status"] == "ok"
    assert report["frame_count"] == 2
    assert report["sessions"] == ["capture-a"]
    assert len(report["input_sha256"]) == 64
    assert report["hardware_io"] is False


def test_recording_audit_rejects_path_escape_as_json(tmp_path):
    outside = tmp_path / "outside.png"
    assert cv2.imwrite(str(outside), np.zeros((240, 320, 3), dtype=np.uint8))
    manifest = tmp_path / "escape.jsonl"
    _write_jsonl(manifest, [{
        "session_id": "capture-a", "frame_id": 1, "captured_at": 1.0,
        "image": "../outside.png",
    }])

    report = _report(_invoke("audit-recording", "--manifest", manifest), exit_code=2)

    assert report["status"] == "rejected"
    assert "recording root" in report["reason"]
    assert report["hardware_io"] is False


def test_recording_audit_rejects_empty_manifest_as_json(tmp_path):
    manifest = _write_jsonl(tmp_path / "empty.jsonl", [])

    report = _report(_invoke("audit-recording", "--manifest", manifest), exit_code=2)

    assert report["status"] == "rejected"
    assert "at least one recording frame" in report["reason"]


def test_replay_score_reads_bound_predictions_and_reports_denominators(tmp_path):
    rows = [
        _annotation_row("present-session", 1),
        _annotation_row("absent-session", 1, status="absent"),
    ]
    annotation_manifest = _write_recording(tmp_path / "annotations", rows)
    predictions = _write_jsonl(tmp_path / "predictions.jsonl", [
        _prediction_row("present-session", 1),
        _prediction_row("absent-session", 1, status="unknown"),
    ])

    report = _report(_invoke(
        "score-replay", "--annotations", annotation_manifest,
        "--predictions", predictions,
    ))

    assert report["status"] == "ok"
    assert report["metrics"]["sample_count"] == 2
    assert report["metrics"]["false_accept_count"] == 0
    assert report["metrics"]["keypoint_pixel_mae"] == 0.0
    assert report["hardware_io"] is False
    assert len(report["input_sha256"]) == 64


@pytest.mark.parametrize("scenario,expected", [
    ("unknown", "unknown_observation"),
    ("nan", "unknown_observation"),
    ("stale", "invalid_observation_time"),
    ("duplicate", "invalid_observation_time"),
    ("manual-stop", "manual_takeover"),
])
def test_synthetic_preview_fails_closed_without_any_gripper_write(scenario, expected):
    report = _report(_invoke("preview", "--scenario", scenario))

    assert report["status"] == expected
    assert report["previews"] == []
    assert report["gripper_writes"] == 0
    assert report["hardware_io"] is False


def test_synthetic_preview_formats_one_five_channel_step_only():
    report = _report(_invoke("preview", "--scenario", "ideal"))

    assert report["status"] == "adjusting"
    assert len(report["previews"]) == 1
    assert report["gripper_writes"] == 0
    assert report["hardware_io"] is False
    assert "#005P" not in report["previews"][0]
