import importlib
import pytest


def test_console_operations_stay_offline_and_reject_path_escape(tmp_path):
    api = importlib.import_module('visual_alignment.web_console').Workbench(tmp_path)
    assert api.dispatch('/api/status', {})['hardware_io'] is False
    assert api.dispatch('/api/profile', api.dispatch('/api/template', {}))['status'] == 'blocked'
    assert api.dispatch('/api/preview', {'scenario': 'ideal'})['preview_only'] is True
    assert api.dispatch('/api/stop', {})['status'] == 'stopped'
    with pytest.raises(ValueError):
        api.path('../outside.json')
    with pytest.raises(ValueError):
        api.dispatch('/api/enable', {})


def test_console_serves_self_contained_page():
    module = importlib.import_module('visual_alignment.web_console')
    page = module.page().decode('utf-8')
    assert '停止预览' in page
    assert '/api/profile' in page
    assert 'https://' not in page
