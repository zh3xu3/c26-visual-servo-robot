"""Regression tests for basis-invariant response conditioning and dead commands."""

import numpy as np
import pytest

from visual_alignment.safety import (
    AlignmentEstimate,
    BoundedAlignmentController,
    MotionConfig,
    PreviewGateway,
    _is_full_rank,
)


def _ill_conditioned_bases():
    rng = np.random.default_rng(20261009)
    spectrum = np.diag([1.0, 0.8, 0.5, 0.3, 1e-9])
    matrices = [spectrum]
    for _ in range(40):
        basis, _ = np.linalg.qr(rng.normal(size=(5, 5)))
        matrices.append(basis @ spectrum @ basis.T)
    return matrices


def test_condition_gate_rejects_same_spectrum_in_every_basis():
    assert all(not _is_full_rank(matrix.tolist())
               for matrix in _ill_conditioned_bases())


@pytest.mark.parametrize("scale", [1e-15, 1.0, 1e15])
def test_condition_gate_is_invariant_to_global_scale(scale):
    assert _is_full_rank((np.eye(5, dtype=float) * scale).tolist())


def test_controller_refuses_ill_conditioned_rotated_response():
    matrix = _ill_conditioned_bases()[1].tolist()
    with pytest.raises(ValueError, match="degenerate"):
        BoundedAlignmentController(None, matrix)


def test_zero_integer_command_with_large_error_fails_closed():
    config = MotionConfig(
        channels=(0, 1, 2, 3, 4),
        gripper=5,
        limits={channel: (1000, 2000) for channel in range(5)},
    )
    gateway = PreviewGateway(
        config, "synthetic-session", {channel: 1500 for channel in range(5)}
    )
    gateway.enable(0.0)
    controller = BoundedAlignmentController(
        gateway, np.eye(5, dtype=float) * 1e-5
    )

    result = controller.observe(
        AlignmentEstimate((2.0, 0.0, 0.0, 0.0, 0.0), True, 0.9),
        session="synthetic-session",
        frame_id=1,
        captured_at=0.0,
        now=0.0,
        stable=True,
        duration_ms=200,
    )

    assert result.status == "no_resolvable_motion"
    assert result.error_norm == pytest.approx(2.0)
    assert result.pwm_delta == {}
    assert result.preview is None
    assert not gateway.enabled
    assert gateway.commands == {channel: 1500 for channel in range(5)}
