import importlib
import json
from pathlib import Path

import numpy as np
import pytest


def api():
    assert importlib.util.find_spec('visual_alignment.onnx_detection'), 'ONNX detection runtime missing'
    return importlib.import_module('visual_alignment.onnx_detection')


def raw():
    return np.zeros((1,6,2100),dtype=np.float32)


def test_letterbox_has_exact_padding_and_rgb_order():
    rgb=np.zeros((240,320,3),dtype=np.uint8);rgb[:,:,0]=255
    x=api().preprocess(rgb)
    assert x.shape==(1,3,320,320) and x.dtype==np.float32
    assert np.allclose(x[0,:,0,0],114/255)
    assert np.allclose(x[0,:,40,0],[1,0,0])
    assert np.allclose(x[0,:,279,0],[1,0,0])
    assert np.allclose(x[0,:,280,0],114/255)


def test_decode_removes_vertical_padding_and_maps_classes():
    output=raw();output[0,:,0]=[160,160,80,60,.8,.2]
    detections=api().decode(output)
    assert len(detections)==1
    assert detections[0]['color']=='red'
    assert detections[0]['box_xywh']==[120.,90.,80.,60.]


def test_class_aware_nms_suppresses_duplicate_but_not_other_class():
    output=raw();output[0,:,0]=[160,160,80,60,.9,.1]
    output[0,:,1]=[160,160,80,60,.8,.1]
    output[0,:,2]=[160,160,80,60,.1,.7]
    assert [r['color'] for r in api().decode(output)]==['red','blue']


def test_padding_only_box_not_returned():
    output=raw();output[0,:,0]=[160,10,20,10,.9,.1]
    assert not api().decode(output)


@pytest.mark.parametrize('kind',['shape','nan','score'])
def test_bad_network_output_fails_closed(kind):
    output=raw()
    if kind=='shape':output=output[:,:,:100]
    if kind=='nan':output[0,0,0]=np.nan
    if kind=='score':output[0,4,0]=2
    with pytest.raises(ValueError):api().decode(output)


def test_real_model_replays_and_verifies_model_hash(tmp_path):
    model=Path('D:/c26_isaac/arm_runs/visual_alignment/20261011_detection_trial/runs/trial_40epochs/weights/best.onnx')
    if not model.exists():pytest.skip('recorded ONNX artifact unavailable')
    with pytest.raises(ValueError,match='SHA'):
        api().OnnxCubeDetector(model,'0'*64)
    detector=api().OnnxCubeDetector(model,'aa5793d39be2c5b68eaeee71ca02ea8c35627593f462491299ab18c7d252c36d')
    result=detector.infer(np.zeros((240,320,3),dtype=np.uint8))
    assert result['hardware_io'] is False and result['grasp_ready'] is None
    assert result['latency_ms']>=0
