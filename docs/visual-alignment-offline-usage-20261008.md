# Visual alignment offline CLI

This entry point is read-only with respect to hardware: it imports no transport
and has no serial/device argument. `preview` formats an in-memory preview using
a fixed synthetic configuration; it never sends the preview. PWM values in
reports are command previews, not measured joint angles.

Run from the isolated worktree with the project Python environment:

```powershell
python -B -m visual_alignment --help
python -B -m visual_alignment audit-recording --manifest <recording.jsonl>
python -B -m visual_alignment score-replay --annotations <annotations.jsonl> --predictions <predictions.jsonl>
python -B -m visual_alignment preview --scenario ideal
python -B -m visual_alignment fault-injection --output <new-report.json>
```

`audit-recording` uses the existing strict recording-root/path/frame loader and
reports frame/session identities plus SHA-256 over the manifest and decoded
RGB input. It rejects an empty manifest, path escape, missing/invalid frames,
and duplicate `(session_id, frame_id)` identities.

`score-replay` reads the strict human annotation manifest and a prediction
JSONL with one exact-frame row per annotation. Every row has exactly:

```json
{"session_id":"s1","frame_id":1,"status":"unknown","reason":"no_target","estimate":null}
```

For `status: "valid"`, `estimate` must contain `corners_xy`, `visible`,
`corner_confidence`, `presence_confidence`, `pose`, `valid`, and `reason`.
`pose` has exactly `valid`, `reason`, `translation_m`, `rotation_matrix`,
`reprojection_rms_px`, and `visible_count`. Estimate frame/session identity is
bound from the outer row; nonfinite values, duplicate rows, mismatched frame
sets, and malformed geometry are rejected. The JSON report includes sample
denominators, acceptance/false-accept counts, keypoint metrics, per-source
hashes, and a combined input SHA.

`preview` supports fixed cases `ideal`, `unknown`, `nan`, `stale`, `duplicate`,
and `manual-stop`. It reports the controller stop/status and any preview-only
payload, with `hardware_io: false` and `gripper_writes: 0`. These are synthetic
software cases, not a hardware response model or real-time controller.

`fault-injection` runs a frozen 100-case in-memory suite spanning nominal
convergence, a two-command deadband surrogate, wrong response direction,
unknown/low-confidence target, stale/duplicate frames, actuator/frame delay,
5 Hz pacing, rank loss, zero-quantized motion, PWM limits, manual takeover, and
the step budget. It reports normal and fail-closed denominators separately,
failure distribution, case-plan SHA, harness SHA, controller SHA, and an input
SHA. `--output` requires a new file and refuses to overwrite; no case can send
a physical command. A deadband surrogate or zero collision count in this
math-only suite is not evidence of real servo backlash behavior or collision
safety.

Successful commands emit one JSON object to stdout and exit 0. Rejected input
emits a JSON object with `status: "rejected"` to stdout and exits 2. Argparse
usage errors follow argparse's normal stderr/exit-2 behavior. This CLI does not
run a learned predictor, infer real target geometry, read hidden joint state,
open a serial port, command the gripper, or establish Stage A/B or real-robot
qualification.

## Dedicated corner model and audited trainer

The experimental model accepts only normalized `float32` RGB tensors shaped
`B×3×240×320` and predicts eight normalized image corners, eight visibility
logits, and one target-presence logit. `predict_rgb` adapts one exact-size RGB
frame; `decode_prediction` returns `unknown` below the presence threshold or
with fewer than six sufficiently visible corners. Unknown output never exposes
coordinates, and hidden corners in valid output remain `None`. `solve_pose`
passes only visible corners to the existing calibrated cuboid solver and
preserves its ambiguity/geometry rejection.

For graph export, `CuboidKeypointNet.forward_graph(rgb)` exposes the same
tensor-only computation used by validated `forward(rgb)`. The graph method
does not perform Python-side dtype, shape, finiteness, or `[0, 1]` checks;
callers must validate inputs before invoking it. Use this method from the
export wrapper instead of duplicating the model's feature/head calculations.
An ONNX graph smoke check against synthetic fixtures is not target accuracy,
camera-domain robustness, or deployment approval.

Training requires a strict audited annotation JSONL, a split JSON whose only
top-level key is `session_splits`, and a separate provenance JSON. Every
session must be assigned exactly once to `train`, `validation`, or `test`.
Provenance declares either `synthetic_engineering_fixture` or
`real_target_capture`; real-capture declarations must match the exact sessions
and row count and include capture date, operator ID, camera-config SHA,
target-profile SHA, and `manual_reviewed: true`. This is an operator
declaration, not independent verification. The trainer hashes the annotation,
split, provenance, and source image bytes. Only train sessions update weights;
validation is for loss reporting and the test sessions are not read by the
optimizer. Synthetic provenance always reports `real_capture_count: 0`. Every
run requires a new output directory and writes
`keypoints.pt` plus `report.json` with source/config/init/checkpoint hashes,
gradient checks, sample counts, and exact reload status.

To create the small, deliberately unrealistic color-marker fixture used to
exercise manifest handling, run:

```powershell
python -B -c "from visual_alignment.synthetic_data import write_marker_fixture; print(write_marker_fixture(r'D:/c26_isaac/arm_runs/visual_alignment/<unique-run>', seed=20261009))"
python -B -m visual_alignment audit-recording --manifest <unique-run>/recording.jsonl
```

It emits 10 present marker images plus one absent and one ambiguous image in
three disjoint sessions, with recording/annotation/split/provenance manifests.
It is not a photorealistic render, physical-cube texture, or valid real-data
training corpus. Preserve its synthetic provenance if used for plumbing tests.

For a code-path-only check, run the bounded synthetic fixture from Python:

```powershell
python -B -c "from visual_alignment.train_keypoints import run_synthetic_engineering_check; print(run_synthetic_engineering_check(r'D:/c26_isaac/arm_runs/visual_alignment/<unique-run>', seed=20261009, max_seconds=600, steps=80))"
```

This fixture contains color-coded synthetic corner markers, an absent frame,
and an ambiguous frame; it contains no camera capture, measured object size,
camera calibration, or robot data. A falling synthetic training loss only
validates the engineering path. It cannot satisfy Stage A/B, a real-image
accuracy target, or deployment gating. Do not map the fixed corner numbering
to the physical cube until its texture convention and calibration have been
verified.
