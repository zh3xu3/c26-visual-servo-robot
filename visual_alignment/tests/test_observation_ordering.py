"""Latest observation must not move backwards or revive after clock rollback."""
import pytest

from visual_alignment.observation_service import ObservationStore
from visual_alignment.tests.test_observation_service import Detector,jpg


class CountingDetector(Detector):
    def __init__(self):self.calls=0
    def infer(self,rgb):self.calls+=1;return super().infer(rgb)


def test_older_capture_is_rejected_before_inference_and_clears_result():
    detector=CountingDetector();s=ObservationStore(detector,clock=lambda:100.)
    s.process(jpg(),'new',99.9,180)
    with pytest.raises(ValueError):s.process(jpg(),'older',99.8,180)
    assert detector.calls==1
    assert s.latest()['state']=='unavailable' and s.latest()['accepted']==[]


def test_invalid_frame_does_not_reset_capture_watermark():
    s=ObservationStore(Detector(),clock=lambda:100.)
    s.process(jpg(),'new',99.9,180)
    with pytest.raises(ValueError):s.process(b'bad jpeg','bad',100.,180)
    with pytest.raises(ValueError):s.process(jpg(),'older',99.8,180)
    assert s.latest()['state']=='unavailable'


def test_explicit_invalidate_does_not_allow_capture_rollback():
    s=ObservationStore(Detector(),clock=lambda:100.)
    s.process(jpg(),'new',99.9,180);s.invalidate()
    with pytest.raises(ValueError):s.process(jpg(),'older',99.8,180)


def test_equal_capture_retry_and_later_capture_remain_supported():
    s=ObservationStore(Detector(),clock=lambda:100.)
    s.process(jpg(),'first',99.9,180)
    assert s.process(jpg(),'retry',99.9,180)['state']=='fresh'
    assert s.process(jpg(),'next',100.,180)['frame_id']=='next'


def test_clock_rollback_cannot_revive_expired_accepted_boxes():
    clock=[100.];s=ObservationStore(Detector(),clock=lambda:clock[0])
    s.process(jpg(),'new',100.,180)
    clock[0]=102.;assert s.latest()['state']=='stale'
    clock[0]=100.5
    assert s.latest()['state']=='unavailable' and s.latest()['accepted']==[]
    clock[0]=102.1
    assert s.latest()['state']=='unavailable'
    assert s.process(jpg(),'fresh-after-clock-recovery',102.1,180)['state']=='fresh'


def test_clock_rollback_rejects_process_and_does_not_lower_watermark():
    clock=[100.];detector=CountingDetector();s=ObservationStore(detector,clock=lambda:clock[0])
    s.process(jpg(),'new',99.8,180)
    clock[0]=99.9
    with pytest.raises(ValueError):s.process(jpg(),'rolled-clock',99.9,180)
    assert detector.calls==1 and s.latest()['state']=='unavailable'
    clock[0]=100.1
    assert s.process(jpg(),'recovered',100.1,180)['state']=='fresh'


@pytest.mark.parametrize('clock_value',[float('nan'),float('inf'),None,10**400])
def test_invalid_reader_clock_clears_result_safely(clock_value):
    clock=[100.];s=ObservationStore(Detector(),clock=lambda:clock[0])
    s.process(jpg(),'new',100.,180)
    clock[0]=clock_value
    assert s.latest()['state']=='unavailable' and s.latest()['accepted']==[]
    clock[0]=100.1
    assert s.latest()['state']=='unavailable'


def test_new_store_is_explicit_clock_and_capture_session_reset():
    s=ObservationStore(Detector(),clock=lambda:100.);s.process(jpg(),'first-session',100.,180)
    restarted=ObservationStore(Detector(),clock=lambda:99.)
    assert restarted.process(jpg(),'new-session',99.,180)['state']=='fresh'
