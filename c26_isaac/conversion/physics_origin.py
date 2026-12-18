"""Translation boundary for local native physics; map planning stays global."""
import numpy as np


def _xy(value):
    result=np.asarray(value,dtype=np.float64)
    if result.shape!=(2,) or not np.isfinite(result).all():
        raise ValueError('finite XY coordinates required')
    return result


class PhysicsMapFrame:
    def __init__(self,origin_map_xy):
        self._origin=_xy(origin_map_xy).copy()

    def to_local(self,map_xy):
        return _xy(map_xy)-self._origin

    def to_map(self,local_xy):
        return _xy(local_xy)+self._origin
