"""Cross-view coordinates and duplicate handling before any deployment."""
import importlib
import importlib.util
import numpy as np
import pytest


def api():
    assert importlib.util.find_spec('visual_alignment.multiview_detection'), 'multiview candidate missing'
    return importlib.import_module('visual_alignment.multiview_detection')


def box(x=100, y=40, w=50, h=50, color='blue', confidence=.8):
    return dict(color=color, confidence=confidence, box_xywh=[x, y, w, h])


def test_partial_duplicate_does_not_replace_full_view_box():
    full = box(); partial = box(110, 45, 35, 30, confidence=.99)
    assert api().merge_detections([full], [partial]) == [full]


def test_nested_supplemental_boxes_merge_even_when_iou_is_low():
    large = box(confidence=.95); small = box(110, 50, 20, 20)
    assert api().merge_detections([], [large, small]) == [large]


def test_adjacent_same_color_and_overlapping_different_colors_remain_separate():
    a, b, red = box(), box(145, 40), box(color='red')
    assert api().merge_detections([a], [b, red]) == [a, b, red]


def test_crop_mapping_has_offset_and_independent_axis_scales():
    result = api().map_crop_detection(box(80, 60, 160, 120), (80, 0, 240, 120))
    assert result['box_xywh'] == [120, 30, 80, 60]


def test_right_far_cube_is_not_cut_by_all_supplemental_views():
    class Detector:
        sha256 = 'f' * 64
    crops = api().MultiViewCubeDetector(Detector()).crops
    # Field failure: right-hand cube extends beyond the old x=240 crop.
    assert any(left <= 220 and right >= 300 and bottom >= 110 for left,top,right,bottom in crops)


@pytest.mark.parametrize('crop', [(-1, 0, 240, 120), (80, 0, 400, 120), (80, 0, 80, 120)])
def test_invalid_crop_rejected(crop):
    with pytest.raises(ValueError): api().map_crop_detection(box(), crop)


def test_wrapper_rechecks_color_on_original_pixels_and_keeps_unknown_grasp():
    class Detector:
        sha256 = 'f' * 64
        calls = 0
        def infer(self, rgb):
            self.calls += 1
            # A crop candidate must not survive without original-pixel color support.
            return {'accepted': [] if self.calls == 1 else [box()]}
    detector = Detector()
    rgb=np.zeros((240,320,3), np.uint8)
    rgb[180:210,250:280]=(0,0,255)  # Possible blue exists, but not under mapped proposals.
    result = api().MultiViewCubeDetector(detector).infer(rgb)
    assert detector.calls == 3 and result['accepted'] == []
    assert result['grasp_ready'] is None and result['hardware_io'] is False
    assert result['model_sha256'] == detector.sha256


def test_no_missing_supported_color_needs_only_original_inference():
    class Detector:
        sha256='f'*64
        calls=0
        def infer(self,rgb):
            self.calls+=1
            return {'accepted':[box(20,30,40,50,color='red')]}
    rgb=np.zeros((240,320,3),np.uint8);rgb[30:80,20:60]=(255,0,0)
    detector=Detector();result=api().MultiViewCubeDetector(detector).infer(rgb)
    assert detector.calls==1 and result['view_count']==1
    assert [item['color'] for item in result['accepted']]==['red']


def test_missing_blue_stops_after_first_successful_crop():
    class Detector:
        sha256='f'*64
        calls=0
        def infer(self,rgb):
            self.calls+=1
            return {'accepted':([box(20,30,40,50,color='red')] if self.calls==1
                                else [box(70,60,50,50)])}
    rgb=np.zeros((240,320,3),np.uint8)
    rgb[30:80,20:60]=(255,0,0);rgb[40:75,100:135]=(0,0,255)
    detector=Detector();result=api().MultiViewCubeDetector(detector).infer(rgb)
    assert detector.calls==2 and result['view_count']==2
    assert {item['color'] for item in result['accepted']}=={'red','blue'}


def test_no_color_evidence_does_not_spend_three_inferences():
    class Detector:
        sha256='f'*64
        calls=0
        def infer(self,rgb):
            self.calls+=1;return {'accepted':[]}
    detector=Detector();result=api().MultiViewCubeDetector(detector).infer(np.zeros((240,320,3),np.uint8))
    assert detector.calls==1 and result['accepted']==[] and result['grasp_ready'] is None
