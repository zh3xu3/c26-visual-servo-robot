import importlib
import pytest
import torch


def api():return importlib.import_module('navigation_optimization.training')


def test_trial_budget_requires_real_updates():
    assert api().validate_budget(1024,128)==8
    with pytest.raises(ValueError):api().validate_budget(64,128)


def test_long_or_partial_rollout_budget_is_rejected():
    with pytest.raises(ValueError):api().validate_budget(100000,128)
    with pytest.raises(ValueError):api().validate_budget(1000,128)


def test_trial_refuses_existing_output_directory(tmp_path):
    with pytest.raises(FileExistsError):api().prepare_output(tmp_path)


def test_trial_creates_new_output_and_does_not_replace_parent(tmp_path):
    target=tmp_path/'new-trial';api().prepare_output(target)
    assert target.is_dir()


def test_vector_environment_scalars_have_ppo_column_shape():
    columns=api().transition_columns([torch.ones(4),torch.zeros(4),torch.zeros((4,1))],4)
    assert all(value.shape==(4,1) for value in columns)


def test_transition_rejects_accidental_broadcast_matrix():
    with pytest.raises(ValueError):api().transition_columns([torch.ones((4,4))],4)
