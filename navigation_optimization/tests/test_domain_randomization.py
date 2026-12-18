import importlib
from types import SimpleNamespace
import numpy as np
import pytest


def api():return importlib.import_module('navigation_optimization.domain_randomization')


class Attribute:
    def __init__(self,value):self.value=value
    def HasValue(self):return self.value is not None
    def Get(self):return self.value
    def Set(self,value):self.value=value


def environment(values):
    attributes=[Attribute(v) for v in values]
    class Raw:
        def __init__(self):
            self.robots=[SimpleNamespace(prim=SimpleNamespace(GetAttribute=lambda _,a=a:a)) for a in attributes]
            self._rng=np.random.default_rng(23)
        def _reset_env(self,index):
            attribute=attributes[index]
            if attribute.value is not None:attribute.value*=self._rng.uniform(.9,1.1)
            return 'original reset result'
    return Raw(),attributes


def test_mass_stays_in_nominal_range_after_many_automatic_resets():
    raw,attributes=environment([5.,2.])
    api().install_stable_mass(raw)
    for _ in range(300):
        for i,nominal in enumerate([5.,2.]):
            assert raw._reset_env(i)=='original reset result'
            assert nominal*.9<=attributes[i].Get()<=nominal*1.1


def test_mass_restore_keeps_original_random_number_draw_count():
    raw,_=environment([5.]);control,_=environment([5.])
    api().install_stable_mass(raw)
    raw._reset_env(0);control._reset_env(0)
    assert raw._rng.random()==control._rng.random()


def test_missing_mass_attribute_preserves_underlying_reset():
    raw,_=environment([None])
    api().install_stable_mass(raw)
    assert raw._reset_env(0)=='original reset result'


def test_double_install_is_rejected_without_changing_nominal_mass():
    raw,_=environment([5.]);api().install_stable_mass(raw)
    raw._reset_env(0)
    with pytest.raises(ValueError,match='already installed'):api().install_stable_mass(raw)
