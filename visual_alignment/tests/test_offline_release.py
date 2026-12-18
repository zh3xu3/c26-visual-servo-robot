import importlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest


def api():
    assert importlib.util.find_spec('visual_alignment.offline_release'), 'offline release packaging missing'
    return importlib.import_module('visual_alignment.offline_release')


def test_build_is_portable_offline_only_and_hash_verified(tmp_path):
    destination = tmp_path / 'release'
    report = api().build_package(destination)
    assert report['hardware_enabled'] is False
    assert (destination / 'profile.blank.json').is_file()
    assert (destination / 'visual_alignment' / 'profile.py').is_file()
    checked = api().verify_package(destination)
    assert checked['integrity_passed'] is True and checked['hardware_enabled'] is False
    assert checked['profile_status'] == 'blocked'
    with pytest.raises(FileExistsError):
        api().build_package(destination)


def test_modified_or_missing_source_is_rejected(tmp_path):
    root = tmp_path / 'release'
    api().build_package(root)
    module = root / 'visual_alignment' / 'profile.py'
    module.write_text('altered source')
    assert api().verify_package(root)['integrity_passed'] is False
    module.unlink()
    assert api().verify_package(root)['integrity_passed'] is False


def test_escaping_release_manifest_and_unknown_source_are_rejected(tmp_path):
    root = tmp_path / 'release'
    api().build_package(root)
    manifest = root / 'manifest.json'
    original = json.loads(manifest.read_text())
    altered = dict(original, files={'../outside': '0' * 64})
    manifest.write_text(json.dumps(altered))
    report = api().verify_package(root)
    assert report['integrity_passed'] is False
    assert any('path' in error for error in report['errors'])
    manifest.write_text(json.dumps(original))
    (root / 'visual_alignment' / 'unknown.py').write_text('unlisted')
    assert api().verify_package(root)['integrity_passed'] is False


def test_firmware_zip_audit_identifies_target_and_requires_compiler(tmp_path):
    path = tmp_path / 'firmware.zip'
    project = '<Project><Targets><Target><TargetName>board</TargetName><TargetOption><TargetCommonOption>' \
        '<Device>STM32F103RC</Device></TargetCommonOption></TargetOption></Target></Targets></Project>'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('Project/board.uvprojx', project)
        archive.writestr('User/main.c', 'int main(void){}')
    report = api().inspect_firmware_archive(path)
    assert report['targets'][0]['device'] == 'STM32F103RC'
    assert report['target_build_passed'] is False
    assert report['archive_sha256'] and report['extracted'] is False


def test_firmware_archive_with_traversal_is_rejected_without_extracting(tmp_path):
    path = tmp_path / 'bad.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('../main.c', 'bad')
    with pytest.raises(ValueError, match='path'):
        api().inspect_firmware_archive(path)
