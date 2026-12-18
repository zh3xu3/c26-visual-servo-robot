import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def api():
    assert importlib.util.find_spec('visual_alignment.detection_filter'), 'color support filter missing'
    return importlib.import_module('visual_alignment.detection_filter')


def detection(color='blue', box=None):
    return {'color':color, 'box_xywh':box or [80,30,100,150], 'confidence':.9}


@pytest.mark.parametrize('color,rgb_color', [('red',(255,0,0)),('blue',(0,0,255))])
def test_visible_color_top_supports_dark_cube_even_above_old_roi(color,rgb_color):
    rgb=np.full((240,320,3),80,dtype=np.uint8)
    rgb[40:65,90:170]=rgb_color
    result=api().filter_detections(rgb,[detection(color)])
    assert len(result['accepted'])==1 and not result['rejected']
    assert result['grasp_ready'] is None and result['hardware_io'] is False


def test_shadow_without_color_is_rejected():
    rgb=np.full((240,320,3),70,dtype=np.uint8)
    result=api().filter_detections(rgb,[detection()])
    assert not result['accepted']
    assert result['rejected'][0]['reason']=='insufficient_color_support'


def test_small_background_color_patch_does_not_support_large_box():
    rgb=np.full((240,320,3),70,dtype=np.uint8);rgb[40:48,90:102]=(0,0,255)
    assert not api().filter_detections(rgb,[detection()])['accepted']


def test_other_color_cannot_support_predicted_class():
    rgb=np.full((240,320,3),70,dtype=np.uint8);rgb[40:70,90:170]=(255,0,0)
    assert not api().filter_detections(rgb,[detection('blue')])['accepted']


@pytest.mark.parametrize('box', [[-1,30,100,100],[80,30,float('nan'),150],[300,30,100,150]])
def test_invalid_boxes_fail_closed(box):
    with pytest.raises(ValueError,match='box'):
        api().filter_detections(np.zeros((240,320,3),dtype=np.uint8),[detection(box=box)])


def test_recorded_errors_rejected_and_targets_retained():
    base=Path('D:/c26_isaac/arm_runs/visual_alignment')
    path=base/'20261011_detection_trial/frame-evaluation.json'
    if not path.exists():
        pytest.skip('real capture evaluation artifact unavailable')
    rows=json.loads(path.read_text(encoding='utf-8'))['records'];kept=0
    for row in rows:
        rgb=np.asarray(Image.open(base/'20261011_dataset_v1'/row['image']).convert('RGB'))
        result=api().filter_detections(rgb,row['detections'])
        if row['status_label']=='absent':
            assert not result['accepted'],row['id']
        else:
            assert len(result['accepted'])==1,row['id']
            kept+=1
    assert kept==27
