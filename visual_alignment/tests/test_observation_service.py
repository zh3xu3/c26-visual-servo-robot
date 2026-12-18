import io
import numpy as np
from PIL import Image
import pytest
from visual_alignment.observation_service import ObservationStore, make_server


def jpg():
    b=io.BytesIO();Image.fromarray(np.zeros((240,320,3),dtype=np.uint8)).save(b,format='JPEG');return b.getvalue()


class Detector:
    sha256='verified-test-model'
    def infer(self,rgb):return dict(accepted=[{'color':'red','box_xywh':[1,2,3,4]}],rejected=[])


def test_same_frame_result_and_expiry():
    clock=[100.];store=ObservationStore(Detector(),clock=lambda:clock[0])
    result=store.process(jpg(),'camera:1',100.,180)
    assert result['frame_id']=='camera:1' and result['state']=='fresh' and result['accepted']
    assert result['image_base64'] and result['motion_enabled'] is False
    clock[0]=102.;result=store.latest()
    assert result['state']=='stale' and result['accepted']==[]


@pytest.mark.parametrize('stamp,rotation,data',[(98.,180,None),(101.,180,None),
    (float('nan'),180,None),(100.,0,None),(100.,180,b'bad jpeg')])
def test_bad_frame_invalidates_last(stamp,rotation,data):
    store=ObservationStore(Detector(),clock=lambda:100.)
    store.process(jpg(),'old',100.,180)
    with pytest.raises(ValueError):store.process(jpg() if data is None else data,'new',stamp,rotation)
    assert store.latest()['state']=='unavailable' and store.latest()['accepted']==[]


def test_inference_timeout_cannot_be_fresh():
    clock=[100.]
    class Slow(Detector):
        def infer(self,rgb):clock[0]=102.;return super().infer(rgb)
    store=ObservationStore(Slow(),clock=lambda:clock[0])
    assert store.process(jpg(),'one',100.,180)['state']=='stale'


def test_no_frame_and_server_loopback_only():
    store=ObservationStore(Detector(),clock=lambda:100.)
    assert store.latest()['state']=='unavailable'
    with pytest.raises(ValueError):make_server(store,host='0.0.0.0',port=0)
