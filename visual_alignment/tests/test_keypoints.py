"""Contract tests for the dedicated, no-control cuboid keypoint model."""
import importlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from visual_alignment.annotations import (
    KeypointAnnotation,
    evaluate_replay,
    load_annotations,
)
from visual_alignment.geometry import PoseEstimate
from visual_alignment.geometry import CuboidPoseSolver
from visual_alignment.observations import FrameObservation
from visual_alignment.replay import load_recording_frames, replay_frames


def require_api():
    assert importlib.util.find_spec('visual_alignment.keypoints') is not None, (
        'dedicated cuboid keypoint model has not been implemented')
    return importlib.import_module('visual_alignment.keypoints')


def require_trainer():
    assert importlib.util.find_spec('visual_alignment.train_keypoints') is not None, (
        'audited keypoint training interface has not been implemented')
    return importlib.import_module('visual_alignment.train_keypoints')


def annotation(*, status='present', hidden=()):
    hidden = set(hidden)
    visible = tuple(status == 'present' and index not in hidden for index in range(8))
    points = tuple((24.0 + 30.0 * index, 36.0 + index) if visible[index] else None
                   for index in range(8))
    return KeypointAnnotation('session-a', 1, 1.0, 'frames/one.png', status,
                              points, visible)


def test_model_contract_is_fixed_rgb_and_eight_bounded_corners():
    api = require_api()
    model = api.CuboidKeypointNet()
    output = model(torch.zeros((2, 3, 240, 320), dtype=torch.float32))

    assert set(output) == {'keypoints_xy_norm', 'visibility_logits', 'presence_logits'}
    assert output['keypoints_xy_norm'].shape == (2, 8, 2)
    assert output['visibility_logits'].shape == (2, 8)
    assert output['presence_logits'].shape == (2,)
    assert torch.isfinite(output['keypoints_xy_norm']).all()
    assert torch.all((output['keypoints_xy_norm'] >= 0)
                     & (output['keypoints_xy_norm'] < 1))


def test_export_graph_path_matches_validated_forward_exactly():
    api = require_api()
    torch.manual_seed(20261009)
    model = api.CuboidKeypointNet().eval()
    rgb = torch.rand((2, 3, 240, 320), dtype=torch.float32)

    validated = model(rgb)
    graph = model.forward_graph(rgb)

    assert tuple(graph) == tuple(validated)
    assert all(torch.equal(graph[name], validated[name]) for name in validated)


@pytest.mark.parametrize('bad', [
    torch.zeros((1, 3, 239, 320)),
    torch.full((1, 3, 240, 320), float('nan')),
    torch.full((1, 3, 240, 320), 1.01),
])
def test_model_rejects_wrong_shape_nonfinite_or_out_of_range_rgb(bad):
    api = require_api()
    with pytest.raises(ValueError, match='RGB'):
        api.CuboidKeypointNet()(bad)


def test_decoder_returns_unknown_without_exposing_coordinates_below_presence_threshold():
    api = require_api()
    output = {
        'keypoints_xy_norm': torch.full((1, 8, 2), 0.5),
        'visibility_logits': torch.full((1, 8), 5.0),
        'presence_logits': torch.tensor([-8.0]),
    }

    result = api.decode_prediction(output, session_id='s', frame_id=7,
                                   presence_threshold=0.75)

    assert result.status == 'unknown'
    assert result.reason == 'low_presence_confidence'
    assert result.corners_xy == (None,) * 8


def test_decoder_refuses_geometry_with_fewer_than_six_visible_points():
    api = require_api()
    output = {
        'keypoints_xy_norm': torch.full((1, 8, 2), 0.5),
        'visibility_logits': torch.tensor([[5.0] * 5 + [-5.0] * 3]),
        'presence_logits': torch.tensor([8.0]),
    }

    result = api.decode_prediction(output, session_id='s', frame_id=8,
                                   min_visible=6)

    assert result.status == 'unknown'
    assert result.reason == 'insufficient_visible_points'
    assert result.corners_xy == (None,) * 8


def test_predict_rgb_preserves_exact_frame_identity_without_leaking_training_mode():
    api = require_api()
    model = api.CuboidKeypointNet().train()

    result = api.predict_rgb(model, np.zeros((240, 320, 3), dtype=np.uint8),
                             session_id='camera-session', frame_id=42)

    assert result.session_id == 'camera-session'
    assert result.frame_id == 42
    assert result.status in {'valid', 'unknown'}
    assert model.training is True


def test_decoder_rejects_nonfinite_model_outputs_as_unknown():
    api = require_api()
    output = {
        'keypoints_xy_norm': torch.full((1, 8, 2), 0.5),
        'visibility_logits': torch.full((1, 8), 5.0),
        'presence_logits': torch.tensor([float('nan')]),
    }

    result = api.decode_prediction(output, session_id='s', frame_id=10)

    assert result.status == 'unknown'
    assert result.reason == 'nonfinite_model_output'
    assert result.corners_xy == (None,) * 8


def test_decoder_valid_result_exposes_only_confidently_visible_keypoints():
    api = require_api()
    output = {
        'keypoints_xy_norm': torch.full((1, 8, 2), 0.5),
        'visibility_logits': torch.tensor([[5.0] * 6 + [-5.0] * 2]),
        'presence_logits': torch.tensor([8.0]),
    }

    result = api.decode_prediction(output, session_id='s', frame_id=9,
                                   min_visible=6)

    assert result.status == 'valid'
    assert result.visible == (True,) * 6 + (False,) * 2
    assert result.corners_xy[:6] == ((160.0, 120.0),) * 6
    assert result.corners_xy[6:] == (None, None)


def test_pose_bridge_passes_only_visible_corners_and_preserves_geometry_rejection():
    api = require_api()
    visible = (True,) * 6 + (False, False)
    corners = ((10.0, 20.0), (30.0, 20.0), (30.0, 40.0), (10.0, 40.0),
               (14.0, 12.0), (34.0, 12.0), None, None)
    prediction = api.KeypointPrediction(
        's', 4, 'valid', 'ok', corners, visible, (0.9,) * 8, 0.99)

    class AmbiguousSolver:
        def __init__(self):
            self.calls = 0

        def solve(self, image_points, solver_visible):
            self.calls += 1
            assert image_points.shape == (8, 2)
            assert np.array_equal(solver_visible, np.asarray(visible, dtype=bool))
            assert np.array_equal(image_points[6:], np.zeros((2, 2)))
            return PoseEstimate(False, 'ambiguous_pose', visible_count=6)

    solver = AmbiguousSolver()
    pose = api.solve_pose(prediction, solver)

    assert pose.reason == 'ambiguous_pose'
    assert pose.valid is False
    assert solver.calls == 1


def test_target_builder_masks_hidden_point_coordinates_and_nonpresent_visibility():
    api = require_api()
    targets = api.build_targets((annotation(hidden=(6, 7)),
                                 annotation(status='absent')))

    assert targets['coordinate_mask'].shape == (2, 8)
    assert targets['coordinate_mask'][0].tolist() == [True] * 6 + [False] * 2
    assert not targets['coordinate_mask'][1].any()
    assert targets['visibility_mask'][0].all()
    assert not targets['visibility_mask'][1].any()
    assert targets['presence_target'].tolist() == [1.0, 0.0]


def test_loss_ignores_hidden_coordinates_and_unobserved_visibility_labels():
    api = require_api()
    targets = api.build_targets((annotation(hidden=(6, 7)),
                                 annotation(status='ambiguous')))
    outputs = {
        'keypoints_xy_norm': torch.zeros((2, 8, 2), requires_grad=True),
        'visibility_logits': torch.zeros((2, 8), requires_grad=True),
        'presence_logits': torch.zeros((2,), requires_grad=True),
    }
    base_loss = api.keypoint_loss(outputs, targets)
    altered = {key: value.detach().clone() for key, value in outputs.items()}
    altered['keypoints_xy_norm'][0, 6:] = 1.0
    altered['visibility_logits'][1, :] = 100.0
    altered_loss = api.keypoint_loss(altered, targets)

    assert torch.equal(base_loss.detach(), altered_loss)


def test_loss_has_finite_nonzero_gradients_on_a_present_fixture():
    api = require_api()
    targets = api.build_targets((annotation(hidden=(6, 7)),))
    outputs = {
        'keypoints_xy_norm': torch.zeros((1, 8, 2), requires_grad=True),
        'visibility_logits': torch.zeros((1, 8), requires_grad=True),
        'presence_logits': torch.zeros((1,), requires_grad=True),
    }

    loss = api.keypoint_loss(outputs, targets)
    loss.backward()

    assert torch.isfinite(loss)
    assert outputs['keypoints_xy_norm'].grad is not None
    assert torch.isfinite(outputs['keypoints_xy_norm'].grad).all()
    assert outputs['keypoints_xy_norm'].grad.abs().sum() > 0


def test_checkpoint_save_load_is_sha_checked_and_exact(tmp_path):
    api = require_api()
    torch.manual_seed(1)
    model = api.CuboidKeypointNet().eval()
    sample = torch.zeros((1, 3, 240, 320))
    expected = model(sample)
    checkpoint = tmp_path / 'candidate.pt'

    digest = api.save_checkpoint(model, checkpoint, metadata={'source': 'synthetic-test'})
    loaded, metadata = api.load_checkpoint(checkpoint, expected_sha256=digest)
    actual = loaded.eval()(sample)

    assert metadata['source'] == 'synthetic-test'
    assert len(digest) == 64
    assert all(torch.equal(expected[key], actual[key]) for key in expected)
    with pytest.raises(FileExistsError):
        api.save_checkpoint(model, checkpoint, metadata={'source': 'overwrite-attempt'})


def test_training_interface_requires_explicit_whole_session_split(tmp_path):
    trainer = require_trainer()
    manifest = tmp_path / 'annotations.jsonl'
    splits = tmp_path / 'session-splits.json'
    with pytest.raises(ValueError, match='split'):
        trainer.load_training_corpus(manifest, splits, tmp_path / 'provenance.json')


def test_training_loader_requires_data_provenance_before_source_classification(tmp_path):
    trainer = require_trainer()
    manifest, splits, provenance = write_three_session_corpus(tmp_path)

    with pytest.raises(ValueError, match='provenance'):
        trainer.load_training_corpus(manifest, splits, provenance.with_name('missing.json'))


def write_three_session_corpus(tmp_path):
    import cv2

    rows = []
    for session, frame in (('train-session', 1), ('validation-session', 2),
                           ('test-session', 3)):
        image = f'frames/{session}.png'
        path = tmp_path / image
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), np.zeros((240, 320, 3), dtype=np.uint8))
        points = [[24.0 + 20.0 * index, 36.0 + index] for index in range(8)]
        rows.append({
            'session_id': session,
            'frame_id': frame,
            'captured_at': float(frame),
            'image': image,
            'status': 'present',
            'keypoints_xy': points,
            'visible': [True] * 8,
        })
    manifest = tmp_path / 'annotations.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    splits = tmp_path / 'session-splits.json'
    splits.write_text(json.dumps({'session_splits': {
        'train-session': 'train',
        'validation-session': 'validation',
        'test-session': 'test',
    }}), encoding='utf-8')
    provenance = tmp_path / 'provenance.json'
    provenance.write_text(json.dumps({
        'data_kind': 'synthetic_engineering_fixture',
        'record_count': 3,
        'session_ids': ['test-session', 'train-session', 'validation-session'],
        'generator': 'test-only black RGB annotations',
        'seed': 17,
    }), encoding='utf-8')
    return manifest, splits, provenance


def test_training_loader_hashes_source_and_keeps_sessions_disjoint(tmp_path):
    trainer = require_trainer()
    manifest, splits_file, provenance = write_three_session_corpus(tmp_path)

    corpus = trainer.load_training_corpus(manifest, splits_file, provenance)

    assert corpus.annotation_count == 3
    assert len(corpus.source_sha256) == 64
    assert len(corpus.split_sha256) == 64
    assert {name: tuple(record.session_id for record in rows)
            for name, rows in corpus.splits.items()} == {
                'train': ('train-session',),
                'validation': ('validation-session',),
                'test': ('test-session',),
            }


def test_audited_trainer_writes_finite_checkpoint_and_explicit_split_report(tmp_path):
    trainer = require_trainer()
    manifest, splits_file, provenance = write_three_session_corpus(tmp_path)
    output = tmp_path / 'candidate'

    report = trainer.train_from_manifest(
        manifest, splits_file, output, provenance_path=provenance, seed=17,
        epochs=1, batch_size=1, max_seconds=60)

    assert report['data_kind'] == 'synthetic_engineering_fixture'
    assert report['real_capture_count'] == 0
    assert report['annotation_count'] == 3
    assert report['split_counts'] == {'train': 1, 'validation': 1, 'test': 1}
    assert report['test_split_used_for_optimization'] is False
    assert report['gradient_finite'] and report['gradient_nonzero']
    assert report['model_weights_finite'] and report['checkpoint_reload_exact']
    assert report['checkpoint_sha256']
    saved_report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
    assert saved_report['checkpoint_sha256'] == report['checkpoint_sha256']


def test_synthetic_rgb_prediction_geometry_and_replay_pipeline(tmp_path):
    api = require_api()
    assert callable(getattr(api, 'prediction_to_estimate', None)), (
        'keypoint predictions are not connected to pose and replay estimates')
    solver = CuboidPoseSolver(
        dimensions_mm=(60.0, 35.0, 25.0),
        camera_matrix=((260.0, 0.0, 160.0), (0.0, 260.0, 120.0),
                       (0.0, 0.0, 1.0)),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0), max_reprojection_px=3.0)
    rotation = np.asarray([[0.15], [-0.1], [0.05]])
    translation = np.asarray([[5.0], [2.0], [420.0]])
    projected, _ = cv2.projectPoints(
        solver.object_points, rotation, translation,
        solver.camera_matrix, solver.distortion)
    corners = tuple(tuple(float(value) for value in point)
                    for point in projected.reshape(8, 2))
    normalized = torch.tensor(
        [[x / 320.0, y / 240.0] for x, y in corners], dtype=torch.float32)

    class FrozenSyntheticDetector(torch.nn.Module):
        """Oracle stub for interface wiring only; it is not a trained detector."""

        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, rgb):
            batch = rgb.shape[0]
            points = normalized.to(device=rgb.device).unsqueeze(0).expand(batch, -1, -1)
            visibility = torch.full((batch, 8), 8.0, device=rgb.device)
            present = rgb.mean(dim=(1, 2, 3)) > 0
            presence = torch.where(present, 8.0, -8.0) + self.anchor * 0
            return {
                'keypoints_xy_norm': points,
                'visibility_logits': visibility,
                'presence_logits': presence,
            }

    image_present = np.zeros((240, 320, 3), dtype=np.uint8)
    image_present[120, 160] = (255, 255, 255)
    images = (image_present, np.zeros((240, 320, 3), dtype=np.uint8))
    frames = tuple(FrameObservation(image, index + 1, float(index + 1), 'synthetic-session')
                   for index, image in enumerate(images))
    annotations = (
        KeypointAnnotation('synthetic-session', 1, 1.0, 'frames/present.png',
                           'present', corners, (True,) * 8),
        KeypointAnnotation('synthetic-session', 2, 2.0, 'frames/absent.png',
                           'absent', (None,) * 8, (False,) * 8),
    )
    detector = FrozenSyntheticDetector()

    def predictor(frame, _history):
        prediction = api.predict_rgb(detector, frame.rgb,
                                     session_id=frame.session_id,
                                     frame_id=frame.frame_id)
        return api.prediction_to_estimate(prediction, solver)

    entries = replay_frames(frames, predictor)
    metrics = evaluate_replay(annotations, entries)

    assert [entry.status for entry in entries] == ['valid', 'unknown']
    assert entries[0].estimate.pose.visible_count == 8
    assert entries[0].estimate.pose.translation_m == pytest.approx((0.005, 0.002, 0.42))
    assert entries[1].estimate.valid is False
    assert metrics.sample_count == 2
    assert metrics.present_acceptance_rate == 1.0
    assert metrics.false_accept_count == 0
    assert metrics.keypoint_pixel_mae == pytest.approx(0.0, abs=1e-5)


def test_synthetic_fixture_generator_emits_auditable_nonreal_three_session_data(tmp_path):
    assert importlib.util.find_spec('visual_alignment.synthetic_data') is not None, (
        'explicit synthetic recording and annotation fixture generator is missing')
    generator = importlib.import_module('visual_alignment.synthetic_data')
    output = tmp_path / 'synthetic-fixture'

    report = generator.write_marker_fixture(output, seed=17)

    assert report['data_kind'] == 'synthetic_engineering_fixture'
    assert report['real_capture_count'] == 0
    assert report['annotation_count'] == 12
    assert report['recording_frame_count'] == 12
    assert report['split_counts'] == {'train': 5, 'validation': 3, 'test': 4}
    assert len(tuple(load_recording_frames(report['recording_manifest']))) == 12
    annotations = load_annotations(report['annotation_manifest'])
    corpus = require_trainer().load_training_corpus(
        report['annotation_manifest'], report['session_splits'], report['provenance'])
    assert len(annotations) == 12
    assert corpus.data_kind == 'synthetic_engineering_fixture'
    assert corpus.source_sha256 == report['source_sha256']
    assert set(corpus.session_splits.values()) == {'train', 'validation', 'test'}
    assert json.loads(Path(report['report_path']).read_text(encoding='utf-8')) == report


def test_synthetic_engineering_check_is_explicit_and_persists_complete_report(tmp_path):
    trainer = require_trainer()
    report = trainer.run_synthetic_engineering_check(tmp_path / 'run', seed=20261009)

    assert report['data_kind'] == 'synthetic_engineering_fixture'
    assert report['real_capture_count'] == 0
    assert report['gradient_finite'] is True
    assert report['gradient_nonzero'] is True
    assert report['checkpoint_reload_exact'] is True
    assert report['checkpoint_sha256']
    assert report['output_dir'].endswith('run')
    assert (tmp_path / 'run' / 'report.json').is_file()
