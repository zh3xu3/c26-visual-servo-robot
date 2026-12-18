"""Local, integrity-checked offline toolkit packaging and read-only firmware audit."""
import json
from pathlib import Path, PurePosixPath
import shutil
import xml.etree.ElementTree as ET
import zipfile

from .profile import blank_profile, is_sha256, load_profile, sha256_file, strict_json, validate_profile


SCHEMA = 'c26-offline-release-v1'


def _relative(name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise ValueError('unsafe manifest path')
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != name:
        raise ValueError('unsafe manifest path')
    return path


def build_package(output_dir, *, profile_path=None, model_path=None, model_sha256=None,
                  external_data_sha256=None):
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError('release directory must be new')
    module_root = Path(__file__).resolve().parent
    if destination.resolve().is_relative_to(module_root):
        raise ValueError('release output cannot be inside source module')
    model = None
    if model_path is not None:
        model = Path(model_path).resolve(strict=True)
        if not is_sha256(model_sha256) or sha256_file(model) != model_sha256:
            raise ValueError('model SHA256 mismatch')
        if model.suffix not in ('.pt', '.onnx'):
            raise ValueError('only explicit keypoint checkpoint or ONNX model can be packaged')
        if model.suffix == '.onnx':
            from .offline_runtime import load_runner
            load_runner(model, model_sha256, 'onnx', external_data_sha256=external_data_sha256)
    if profile_path is not None:
        supplied_profile = load_profile(profile_path)
        if validate_profile(supplied_profile)['errors']:
            raise ValueError('supplied profile has invalid or missing field declarations')
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'visual_alignment').mkdir()
    for path in sorted(module_root.glob('*.py')):
        shutil.copyfile(path, destination / 'visual_alignment' / path.name)
    design = module_root.parent / 'designs' / 'c26-offline-console' / 'index.html'
    if design.is_file():
        (destination / 'designs' / 'c26-offline-console').mkdir(parents=True)
        shutil.copyfile(design, destination / 'designs' / 'c26-offline-console' / 'index.html')
    (destination / 'profile.blank.json').write_text(
        json.dumps(blank_profile(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if profile_path is not None:
        shutil.copyfile(profile_path, destination / 'profile.json')
    if model is not None:
        (destination / 'models').mkdir()
        shutil.copyfile(model, destination / 'models' / model.name)
        for name in external_data_sha256 or {}:
            shutil.copyfile(model.parent / name, destination / 'models' / name)
    (destination / 'requirements-offline.txt').write_text(
        'numpy\nopencv-python-headless\nonnxruntime\nonnx\n', encoding='utf-8')
    (destination / 'start_console.sh').write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'cd -- "$(dirname -- "${BASH_SOURCE[0]}")"\n'
        'exec python3 -B -m visual_alignment console --data-root . "$@"\n', encoding='utf-8')
    (destination / 'start_console.ps1').write_text(
        'Set-Location -LiteralPath $PSScriptRoot\n'
        'python -B -m visual_alignment console --data-root . @args\n', encoding='utf-8')
    (destination / 'README.md').write_text(
        '# C26 offline toolkit\n\nNo serial transport or motion is enabled.\n'
        'Verify: `python -B -m visual_alignment verify-package --root .`\n'
        'Console: `python -B -m visual_alignment console --data-root .`\n'
        'Open http://127.0.0.1:18791 after startup.\n'
        'Fill profile.blank.json using actual field measurements; the blank profile remains blocked.\n'
        'ONNX CPU replay uses requirements-offline.txt; Torch checkpoints/training require a separately '
        'installed PyTorch environment. No dependency installation or service enable is automatic.\n'
        'Hashes check local file integrity, not source authenticity or physical acceptance.\n', encoding='utf-8')
    files = {path.relative_to(destination).as_posix(): sha256_file(path)
             for path in sorted(destination.rglob('*')) if path.is_file()}
    manifest = {'schema': SCHEMA, 'mode': 'offline_only', 'files': files,
                'model_external_data_sha256': external_data_sha256 or {},
                'hardware_enabled': False}
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return dict(verify_package(destination), output_dir=str(destination.resolve()),
                manifest_sha256=sha256_file(destination / 'manifest.json'))


def verify_package(root):
    root = Path(root).resolve(strict=True)
    errors, files = [], {}
    try:
        manifest = strict_json((root / 'manifest.json').read_text(encoding='utf-8'))
        if (not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA
                or manifest.get('mode') != 'offline_only' or manifest.get('hardware_enabled') is not False
                or not isinstance(manifest.get('files'), dict)):
            raise ValueError('invalid offline release manifest')
        files = manifest['files']
        required = {'visual_alignment/__main__.py', 'visual_alignment/profile.py',
                    'visual_alignment/offline_runtime.py', 'profile.blank.json', 'README.md'}
        if not required.issubset(files):
            errors.append('required release files missing from manifest')
        for name, expected in files.items():
            try:
                relative = _relative(name)
                path = root.joinpath(*relative.parts).resolve(strict=True)
                if not path.is_relative_to(root):
                    raise ValueError('manifest path escapes package')
                if not path.is_file() or not is_sha256(expected) or sha256_file(path) != expected:
                    raise ValueError('missing or modified file: ' + name)
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        for path in (root / 'visual_alignment').glob('*.py'):
            if path.relative_to(root).as_posix() not in files:
                errors.append('unlisted source module: ' + path.name)
    except (OSError, TypeError, ValueError) as exc:
        errors.append(str(exc))
    profile_status = 'unavailable'
    if not errors:
        profile_path = root / ('profile.json' if 'profile.json' in files else 'profile.blank.json')
        profile_status = validate_profile(load_profile(profile_path))['status']
    return {'integrity_passed': not errors, 'errors': errors, 'file_count': len(files),
            'profile_status': profile_status, 'hardware_enabled': False,
            'claim_scope': 'offline file integrity only; not device or field acceptance'}


def inspect_firmware_archive(path):
    projects, source_count = [], 0
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 5000 or sum(e.file_size for e in entries) > 128 * 1024 * 1024:
            raise ValueError('firmware archive exceeds bounded audit size')
        for entry in entries:
            name = entry.filename.replace('\\', '/').rstrip('/')
            if name:
                _relative(name)
            if name.endswith(('.c', '.h', '.s')):
                source_count += 1
            if name.endswith('.uvprojx'):
                project = ET.fromstring(archive.read(entry))
                for target in project.findall('./Targets/Target'):
                    projects.append({'project': name, 'name': target.findtext('TargetName'),
                                     'device': target.findtext('TargetOption/TargetCommonOption/Device'),
                                     'cpu': target.findtext('TargetOption/TargetCommonOption/Cpu')})
    return {'archive_sha256': sha256_file(path), 'entry_count': len(entries),
            'source_count': source_count, 'targets': projects, 'extracted': False,
            'compiler_on_path': shutil.which('arm-none-eabi-gcc') or shutil.which('UV4'),
            'target_build_passed': False, 'hardware_io': False,
            'claim_scope': 'archive inventory only; no target build or flashing'}
