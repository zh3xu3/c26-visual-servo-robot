import importlib
import pytest
import numpy as np


def api():
    assert importlib.util.find_spec('navigation_optimization.paired_evaluation'), 'paired navigation evaluator missing'
    return importlib.import_module('navigation_optimization.paired_evaluation')


def test_episode_seed_does_not_depend_on_previous_policy_completion():
    a=api();assert a.episode_seed(26,2,3)==a.episode_seed(26,2,3)
    assert a.episode_seed(26,2,3)!=a.episode_seed(26,2,4)
    assert a.episode_seed(26,2,3)!=a.episode_seed(27,2,3)


def test_collision_arrival_overlap_is_not_counted_as_safe_success():
    assert api().terminal_reason({'arrived':1,'collision':1,'stuck':0,'timeout':0})=='collision'


def test_invalid_unclassified_terminal_is_not_counted_as_arrival():
    assert api().terminal_reason({'arrived':0,'collision':0,'stuck':0,'timeout':0})=='invalid'


def test_paired_comparison_rejects_changed_scenario():
    left=[{'case_id':'a','scenario_sha256':'one','result':'arrived'}]
    right=[{'case_id':'a','scenario_sha256':'two','result':'arrived'}]
    with pytest.raises(ValueError,match='scenario'):
        api().compare(left,right)


def test_lower_collision_without_success_is_rejected():
    left=[{'case_id':str(i),'scenario_sha256':str(i),'result':'arrived' if i<8 else 'collision'} for i in range(10)]
    right=[{'case_id':str(i),'scenario_sha256':str(i),'result':'arrived' if i<5 else 'timeout'} for i in range(10)]
    result=api().compare(left,right)
    assert result['candidate_accepted'] is False


def test_successful_paired_candidate_metrics():
    left=[{'case_id':str(i),'scenario_sha256':str(i),'result':'arrived' if i<8 else 'collision'} for i in range(10)]
    right=[{'case_id':str(i),'scenario_sha256':str(i),'result':'arrived' if i<9 else 'collision'} for i in range(10)]
    result=api().compare(left,right)
    assert result['candidate_accepted'] is True
    assert result['collision_relative_reduction']==.5


def test_trace_accepts_numpy_worker_actions():
    assert api().action_values(np.array([[.1,.2,.3]],dtype=np.float32)) == pytest.approx([.1,.2,.3])


def test_episode_mass_does_not_accumulate_previous_reset_randomization():
    class Attribute:
        value=5.
        def Set(self,value):self.value=value
    attribute=Attribute()
    class Raw:pass
    raw=Raw()
    class Environment:
        def reset(self):
            attribute.value*=raw._rng.uniform(.9,1.1)
            return attribute.value,{}
    env=Environment()
    attribute.value=2.
    first=api().reset_episode(raw,env,42,attribute,5.)[0]
    attribute.value=19.
    second=api().reset_episode(raw,env,42,attribute,5.)[0]
    assert first==second
    assert 4.5<=first<=5.5
