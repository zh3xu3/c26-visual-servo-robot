import importlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from visual_alignment.keypoints import CuboidKeypointNet, decode_prediction, save_checkpoint
from visual_alignment.profile import sha256_file


def api():
    assert importlib.util.find_spec('visual_alignment.offline_runtime'), 'offline learned inference missing'
    return importlib.import_module('visual_alignment.offline_runtime')


@pytest.fixture
def inputs(tmp_path):
    model = CuboidKeypointNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head.bias[-1] = -100
    checkpoint = tmp_path / 'keypoints.pt'
    digest = save_checkpoint(model, checkpoint, metadata={'data_kind': 'synthetic_engineering_fixture'})
    image = tmp_path / 'frame.png'
    assert cv2.imwrite(str(image), np.zeros((240, 320, 3), dtype=np.uint8))
    row = {'session_id': 's1', 'frame_id': 1, 'captured_at': 0.25, 'image': image.name}
    manifest = tmp_path / 'recording.jsonl'
    manifest.write_text(json.dumps(row) + '\n')
    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps({'camera': {'image_size': [320, 240],
        'matrix': [[260, 0, 160], [0, 260, 120], [0, 0, 1]], 'distortion': [0] * 5},
        'target': {'dimensions_mm': [40, 30, 20]}, 'data_kind': 'synthetic_engineering_fixture'}))
    return manifest, checkpoint, digest, profile


def test_real_checkpoint_inference_preserves_exact_frame_and_unknown(inputs, tmp_path):
    manifest, model, digest, profile = inputs
    output = tmp_path / 'run'
    report = api().infer_recording(manifest, model, digest, profile, output_dir=output)
    assert report['frame_count'] == 1 and report['valid_count'] == 0
    assert report['predictions'][0] == {'session_id': 's1', 'frame_id': 1, 'status': 'unknown',
                                      'reason': 'low_presence_confidence', 'estimate': None}
    assert report['hardware_io'] is False
    assert report['model_data_kind'] == 'synthetic_engineering_fixture'
    assert report['latency_ms']['p95'] >= 0
    assert (output / 'predictions.jsonl').is_file() and (output / 'report.json').is_file()
    with pytest.raises(FileExistsError):
        api().infer_recording(manifest, model, digest, profile, output_dir=output)


def test_bad_model_hash_rejected_before_loading(inputs):
    manifest, model, _, profile = inputs
    with pytest.raises(ValueError, match='SHA256'):
        api().infer_recording(manifest, model, '0' * 64, profile)


def test_duplicate_identity_and_invalid_frames_are_rejected(inputs):
    manifest, model, digest, profile = inputs
    manifest.write_text(manifest.read_text() * 2)
    with pytest.raises(ValueError):
        api().infer_recording(manifest, model, digest, profile)


@pytest.mark.parametrize('presence,visibility,reason', [(100, 100, 'ok'),
    (-100, 100, 'low_presence_confidence'), (100, -100, 'insufficient_visible_points')])
def test_numpy_decode_agrees_with_existing_torch_contract(presence, visibility, reason):
    outputs = {'keypoints_xy_norm': np.full((1, 8, 2), 0.5, np.float32),
               'visibility_logits': np.full((1, 8), visibility, np.float32),
               'presence_logits': np.array([presence], np.float32)}
    expected = decode_prediction({k: torch.from_numpy(v) for k, v in outputs.items()},
                                 session_id='s', frame_id=2)
    actual = api().decode_outputs(outputs)
    assert actual['reason'] == expected.reason == reason
    assert actual['status'] == expected.status
    assert actual['visible'] == list(expected.visible)


def test_nonfinite_or_out_of_range_outputs_never_expose_coordinates():
    for value in (float('nan'), 1.0, -0.1):
        result = api().decode_outputs({'keypoints_xy_norm': np.full((1, 8, 2), value),
            'visibility_logits': np.ones((1, 8)), 'presence_logits': np.ones((1,))})
        assert result['status'] == 'unknown' and result['corners_xy'] is None


def test_decode_decisions_match_torch_at_float32_confidence_boundaries():
    for visibility in (-1e-9, 0.0, 1e-9):
        for presence in (np.float32(np.log(3)), np.nextafter(np.float32(np.log(3)), np.float32(0))):
            outputs = {'keypoints_xy_norm': np.full((1, 8, 2), 0.5, np.float32),
                'visibility_logits': np.full((1, 8), visibility, np.float32),
                'presence_logits': np.array([presence], np.float32)}
            expected = decode_prediction({k: torch.from_numpy(v) for k, v in outputs.items()},
                                         session_id='s', frame_id=1)
            result = api().decode_outputs(outputs)
            assert (result['status'], result['reason'], result['visible']) == (
                expected.status, expected.reason, list(expected.visible))


def test_onnx_runner_uses_fixed_float_contract_without_torch_dependency(tmp_path, monkeypatch):
    import builtins
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    values = {'keypoints_xy_norm': np.full((1, 8, 2), 0.5, np.float32),
              'visibility_logits': np.full((1, 8), -100, np.float32),
              'presence_logits': np.array([-100], np.float32)}
    nodes = [helper.make_node('Constant', [], [name], value=numpy_helper.from_array(value))
             for name, value in values.items()]
    graph = helper.make_graph(nodes, 'constant-fixture',
        [helper.make_tensor_value_info('rgb', TensorProto.FLOAT, [1, 3, 240, 320])],
        [helper.make_tensor_value_info(k, TensorProto.FLOAT, list(v.shape)) for k, v in values.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 10
    path = tmp_path / 'keypoints.onnx'
    onnx.save_model(model, path)
    module = api()
    original_import = builtins.__import__

    def prohibit_torch(name, *args, **kwargs):
        assert not (name == 'torch' or name.startswith('torch.')), 'Pi ONNX inference imported torch'
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', prohibit_torch)
    runner, _ = module.load_runner(path, sha256_file(path), 'onnx')
    actual = runner(np.zeros((1, 3, 240, 320), np.float32))
    assert module.decode_outputs(actual)['reason'] == 'low_presence_confidence'
