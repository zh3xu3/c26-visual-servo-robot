"""Reproducible STM32F103RC build for the C26 fixed firmware.

Assembles a source tree from the archived R2 project plus this worktree's
``overrides/``, then runs the same GCC target generator R2 used, so the HEX is
directly comparable to the archived build.

Usage (from WSL, inside the worktree):
    python3 -B stm32_flash/gcc_target.py --source <tree> --toolchain /usr \
        --output <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

RC = ("STM32F103RC", 0x08000000, 0x40000, 0x20000000, 0xC000)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_build_id(tree: Path) -> str:
    header = tree / 'User/app_motor.h'
    match = re.search(r'#define\s+C26_FIRMWARE_BUILD_ID\s+"([^"]+)"',
                      header.read_text(encoding='utf-8', errors='replace'))
    if not match:
        raise SystemExit('missing C26_FIRMWARE_BUILD_ID in assembled tree')
    return match.group(1)


def write_fixed_artifacts(output: Path, *, base: Path, tree: Path,
                          build_id: str, overrides: list[str]) -> dict:
    """Copy the linked image to firmware-fixed.* and record SHA256 manifests."""
    for extension in ('bin', 'hex', 'elf', 'map'):
        source = output / f'firmware.{extension}'
        if not source.is_file():
            raise SystemExit(f'missing build artifact: {source}')
        shutil.copy2(source, output / f'firmware-fixed.{extension}')

    report_path = output / 'build-report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    results = report.get('results', [])
    ok = bool(results) and all(entry.get('exit_code') == 0 for entry in results)
    fixed_bin = output / 'firmware-fixed.bin'
    fixed_info = {
        'file': fixed_bin.name,
        'bytes': fixed_bin.stat().st_size,
        'sha256': sha256(fixed_bin),
    }
    report.update({
        'build_id': build_id,
        'fixed_artifact': fixed_info,
        'all_commands_exit_zero': ok,
        'base_source': str(base),
        'overrides_applied': overrides,
    })
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    entries = []
    for name in ('firmware-fixed.bin', 'firmware-fixed.hex',
                 'firmware-fixed.elf', 'firmware-fixed.map',
                 'build-report.json'):
        path = output / name
        entries.append({'file': name, 'bytes': path.stat().st_size,
                        'sha256': sha256(path)})
    manifest = {
        'build_id': build_id,
        'base_source': str(base),
        'assembled_tree': str(tree),
        'overrides_applied': overrides,
        'all_commands_exit_zero': ok,
        'artifacts': entries,
    }
    manifest_path = output / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    (output / 'firmware-fixed.bin.sha256').write_text(
        f"{fixed_info['sha256']}  {fixed_info['file']}\n", encoding='ascii')
    sums = [f"{entry['sha256']}  {entry['file']}" for entry in entries]
    sums.append(f"{sha256(manifest_path)}  manifest.json")
    (output / 'SHA256SUMS').write_text('\n'.join(sums) + '\n', encoding='ascii')
    return manifest


def assemble(*, base_source: Path, overrides: Path, destination: Path,
             extra_overrides: list[Path] | None = None) -> dict:
    """Copy the archived project and lay this worktree's overlays on top."""
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(base_source, destination)
    applied = []
    roots = [overrides] + list(extra_overrides or [])
    for root in roots:
        if not root.is_dir():
            raise SystemExit(f'missing override root: {root}')
        for source in sorted(root.rglob('*')):
            if not source.is_file():
                continue
            relative = source.relative_to(root)
            if any(part == '__pycache__' for part in relative.parts):
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            applied.append(str(relative))
    return {'overrides_applied': sorted(set(applied)), 'destination': str(destination)}


def verify_required(tree: Path) -> list[str]:
    """The fix must be present in the tree that is about to be compiled."""
    checks = {
        'neutral-on-latch': ('User/app_motor.c', 'MOTOR_SetNeutral();'),
        'pid-reset-on-latch': ('User/app_motor.c', 'motor_pid_reset();'),
        'stop-latched-in-isr': ('User/Components/y_usart/y_usart.c',
                                'uart_handle_stop_frame'),
        'neutral-branch-in-driver': ('User/Components/y_motor/y_motor.c',
                                     'set_compare(0);'),
        'diag-readonly': ('User/app_motor.c', 'c26_diag_snapshot'),
    }
    return [name for name, (rel, needle) in checks.items()
            if not (tree / rel).is_file()
            or needle not in (tree / rel).read_text(encoding='utf-8', errors='replace')]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, help='archived R2 source tree')
    parser.add_argument('--overrides', required=True)
    parser.add_argument('--extra-overrides', action='append', default=[])
    parser.add_argument('--tree', required=True, help='assembled source tree')
    parser.add_argument('--output', required=True)
    parser.add_argument('--toolchain', default='/usr')
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--fixed-artifact', action='store_true',
                        help='also emit firmware-fixed.* and SHA256 manifests')
    args = parser.parse_args(argv)

    base = Path(args.base).resolve()
    tree = Path(args.tree).resolve()
    output = Path(args.output).resolve()
    info = assemble(base_source=base, overrides=Path(args.overrides).resolve(),
                    destination=tree,
                    extra_overrides=[Path(p).resolve() for p in args.extra_overrides])
    missing = verify_required(tree)
    if missing:
        print('refusing to build: required fixes absent from the tree: ' + ', '.join(missing),
              file=sys.stderr)
        return 2
    print(json.dumps({'assembled': info['destination'],
                      'overrides': len(info['overrides_applied'])}, indent=2))
    if args.skip_build:
        return 0

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gcc_target  # noqa: E402

    if output.exists():
        shutil.rmtree(output)
    rc = gcc_target.build(str(tree), args.toolchain, str(output))
    report_path = output / 'build-report.json'
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        report['overrides_applied'] = info['overrides_applied']
        report['required_fix_checks'] = list_checks(tree)
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    if rc == 0:
        for name in ('firmware.hex', 'firmware.bin', 'firmware.elf'):
            path = output / name
            print(f'{name}: {path.stat().st_size} bytes sha256={sha256(path)}')
        if args.fixed_artifact:
            build_id = read_build_id(tree)
            manifest = write_fixed_artifacts(
                output, base=base, tree=tree, build_id=build_id,
                overrides=info['overrides_applied'])
            fixed = manifest['artifacts'][0]
            print(f"{fixed['file']}: {fixed['bytes']} bytes sha256={fixed['sha256']}")
            print(f"manifest: {output / 'manifest.json'} sha256={sha256(output / 'manifest.json')}")
    return rc


def list_checks(tree: Path) -> dict:
    checks = {
        'neutral-on-latch': 'MOTOR_SetNeutral();',
        'pid-reset-on-latch': 'motor_pid_reset();',
        'stop-latched-in-isr': 'uart_handle_stop_frame',
        'neutral-branch-in-driver': 'set_compare(0);',
        'diag-readonly': 'c26_diag_snapshot',
    }
    return {name: needle in (tree / rel).read_text(encoding='utf-8', errors='replace')
            for name, (rel, needle) in {
                'neutral-on-latch': ('User/app_motor.c', checks['neutral-on-latch']),
                'pid-reset-on-latch': ('User/app_motor.c', checks['pid-reset-on-latch']),
                'stop-latched-in-isr': ('User/Components/y_usart/y_usart.c',
                                        checks['stop-latched-in-isr']),
                'neutral-branch-in-driver': ('User/Components/y_motor/y_motor.c',
                                             checks['neutral-branch-in-driver']),
                'diag-readonly': ('User/app_motor.c', checks['diag-readonly']),
            }.items()}


if __name__ == '__main__':
    raise SystemExit(main())
