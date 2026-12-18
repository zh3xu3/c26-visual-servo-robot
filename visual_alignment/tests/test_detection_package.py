import importlib
import json
from pathlib import Path
import zipfile

import pytest


def api():
    assert importlib.util.find_spec('visual_alignment.detection_package'), 'portable detection builder missing'
    return importlib.import_module('visual_alignment.detection_package')


def test_package_is_relative_and_integrity_verified(tmp_path):
    model=tmp_path/'model.onnx';model.write_bytes(b'model test fixture')
    out=tmp_path/'package'
    archive=api().build(model,out)
    config=json.loads((out/'runtime.json').read_text())
    assert config['model']=='model.onnx' and config['motion_enabled'] is False
    assert (out/'visual_alignment/onnx_detection.py').is_file()
    assert (out/'run_on_pi.sh').is_file()
    assert api().verify(out)['verified'] is True
    with zipfile.ZipFile(archive) as z:
        assert 'model.onnx' in z.namelist()
        assert not any(name.startswith('/') or '..' in Path(name).parts for name in z.namelist())


def test_tampered_model_is_rejected(tmp_path):
    model=tmp_path/'model.onnx';model.write_bytes(b'fixture')
    out=tmp_path/'package';api().build(model,out)
    (out/'model.onnx').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='SHA'):
        api().verify(out)


def test_preexisting_output_never_overwritten(tmp_path):
    model=tmp_path/'model.onnx';model.write_bytes(b'fixture');out=tmp_path/'package';out.mkdir()
    with pytest.raises(FileExistsError):api().build(model,out)


def test_manifest_path_escape_rejected(tmp_path):
    model=tmp_path/'model.onnx';model.write_bytes(b'fixture');out=tmp_path/'package';api().build(model,out)
    manifest=json.loads((out/'manifest.json').read_text());manifest['files'][0]['path']='../outside'
    (out/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='path'):api().verify(out)
