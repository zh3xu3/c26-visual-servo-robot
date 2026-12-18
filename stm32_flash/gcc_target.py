"""GNU Arm target generation for the validated STM32F103RC Keil project."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


RC = ("STM32F103RC", 0x08000000, 0x40000, 0x20000000, 0xC000)
_SYMBOL = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def startup_source(vectors):
    """Create Cortex-M3 startup assembly using only validated vendor vector names."""
    vectors = list(vectors)
    if len(vectors) != 76 or vectors[0] != "__initial_sp" or vectors[1] != "Reset_Handler":
        raise ValueError("expected exactly 76 STM32F10x-HD vectors beginning with SP and Reset_Handler")
    if any(not isinstance(v, str) or (v != "0" and not _SYMBOL.fullmatch(v)) for v in vectors):
        raise ValueError("invalid interrupt vector symbol")
    lines = [
        '.syntax unified', '.cpu cortex-m3', '.thumb', '.section .isr_vector,"a",%progbits',
        '.align 2', '.global g_pfnVectors', 'g_pfnVectors:', '.word _estack',
    ]
    lines.extend(f".word {v}" for v in vectors[1:])
    lines += [
        '.section .text.Reset_Handler,"ax",%progbits', '.align 2', '.global Reset_Handler',
        '.type Reset_Handler,%function', '.thumb_func', 'Reset_Handler:',
        'bl SystemInit', 'ldr r0, =_sidata', 'ldr r1, =_sdata', 'ldr r2, =_edata',
        '1:', 'cmp r1, r2', 'bcs 2f', 'ldr r3, [r0], #4', 'str r3, [r1], #4', 'b 1b',
        '2:', 'ldr r1, =_sbss', 'ldr r2, =_ebss', 'movs r3, #0',
        '3:', 'cmp r1, r2', 'bcs 4f', 'str r3, [r1], #4', 'b 3b',
        '4:', 'bl __libc_init_array', 'bl main', '5:', 'b 5b', '.size Reset_Handler, .-Reset_Handler',
        '.section .text.Default_Handler,"ax",%progbits', '.align 2', '.thumb_func',
        '.type Default_Handler,%function', 'Default_Handler:', 'b Default_Handler',
        '.section .text._init,"ax",%progbits', '.align 2', '.global _init', '.thumb_func',
        '.type _init,%function', '_init:', 'bx lr',
        '.section .text._fini,"ax",%progbits', '.align 2', '.global _fini', '.thumb_func',
        '.type _fini,%function', '_fini:', 'bx lr',
    ]
    for name in dict.fromkeys(v for v in vectors[2:] if v != "0"):
        lines += [f'.weak {name}', f'.thumb_set {name},Default_Handler']
    lines.append('')
    return '\n'.join(lines)


def linker_source(device, flash_origin, flash_size, ram_origin, ram_size):
    if (device, flash_origin, flash_size, ram_origin, ram_size) != RC:
        raise ValueError("only the validated STM32F103RC memory layout is supported")
    return '''ENTRY(Reset_Handler)
MEMORY
{
  FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 0x40000
  RAM (rwx)  : ORIGIN = 0x20000000, LENGTH = 0xC000
}
_estack = ORIGIN(RAM) + LENGTH(RAM);
_Min_Stack_Size = 0x400;
_Min_Heap_Size = 0x200;
SECTIONS
{
  .isr_vector : { . = ALIGN(4); KEEP(*(.isr_vector)) . = ALIGN(4); } > FLASH
  .text : { . = ALIGN(4); *(.text*) *(.rodata*) KEEP(*(.init)) KEEP(*(.fini))
    *(.ARM.extab*) *(.ARM.exidx*) . = ALIGN(4); } > FLASH
  .preinit_array : { . = ALIGN(4); PROVIDE_HIDDEN(__preinit_array_start = .);
    KEEP(*(.preinit_array*)) PROVIDE_HIDDEN(__preinit_array_end = .); } > FLASH
  .init_array : { . = ALIGN(4); PROVIDE_HIDDEN(__init_array_start = .);
    KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array*)) PROVIDE_HIDDEN(__init_array_end = .); } > FLASH
  .fini_array : { . = ALIGN(4); PROVIDE_HIDDEN(__fini_array_start = .);
    KEEP(*(SORT(.fini_array.*))) KEEP(*(.fini_array*)) PROVIDE_HIDDEN(__fini_array_end = .); } > FLASH
  . = ALIGN(4);
  _sidata = LOADADDR(.data);
  .data : { . = ALIGN(4); _sdata = .; *(.data*) . = ALIGN(4); _edata = .; } > RAM AT > FLASH
  .bss (NOLOAD) : { . = ALIGN(4); _sbss = .; *(.bss*) *(COMMON) . = ALIGN(4); _ebss = .; } > RAM
  .heap_stack (NOLOAD) : { . = ALIGN(8); PROVIDE(end = .); . += _Min_Heap_Size;
    . += _Min_Stack_Size; . = ALIGN(8); } > RAM
  /DISCARD/ : { *(.note*) }
}
ASSERT(_estack <= ORIGIN(RAM) + LENGTH(RAM), "RAM/stack overflow")
ASSERT(ADDR(.heap_stack) + SIZEOF(.heap_stack) <= _estack, "RAM/heap/stack overflow")
ASSERT(LOADADDR(.data) + SIZEOF(.data) <= ORIGIN(FLASH) + LENGTH(FLASH), "FLASH overflow")
'''


def _hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _inside(root, candidate):
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"project path escapes source tree: {candidate}")
    return resolved


def build(source, toolchain, output):
    source, toolchain, output = Path(source).resolve(strict=True), Path(toolchain).resolve(strict=True), Path(output).resolve()
    if output.exists() or output == source or source in output.parents:
        raise ValueError("output must be a new directory outside the source tree")
    projects = list(source.rglob('*.uvprojx'))
    if len(projects) != 1:
        raise ValueError("source must contain exactly one .uvprojx project")
    root = ET.parse(projects[0]).getroot()
    device = (root.findtext('.//Device') or '').strip()
    cpu = root.findtext('.//Cpu') or ''
    memory = re.search(r'IROM\((0x[0-9A-Fa-f]+),(0x[0-9A-Fa-f]+)\).*?IRAM\((0x[0-9A-Fa-f]+),(0x[0-9A-Fa-f]+)\)', cpu)
    if not memory:
        raise ValueError("unsupported Keil memory declaration")
    layout = (device, *(int(x, 16) for x in memory.groups()))
    if layout != RC:
        raise ValueError("project target does not match validated STM32F103RC memory")
    files = [n.text for n in root.findall('.//FilePath') if n.text and n.text.lower().endswith('.c')]
    if len(files) != 46:
        raise ValueError(f"expected 46 project C files, found {len(files)}")
    c_files = [_inside(source, projects[0].parent / x.replace('\\', '/')) for x in files]
    startup_vendor = _inside(source, source / 'Libraries/CMSIS/startup/startup_stm32f10x_hd.s')
    text = startup_vendor.read_text(encoding='latin-1')
    vectors = re.findall(r'\bDCD\s+(\w+)', text)
    asm = startup_source(vectors)
    ld = linker_source(*layout)
    include_nodes = root.findall('.//IncludePath')
    include_paths = []
    for node in include_nodes:
        if node.text:
            for value in node.text.split(';'):
                if value.strip():
                    include_paths.append(_inside(source, projects[0].parent / value.strip().replace('\\', '/')))
    output.mkdir(parents=True)
    (output / 'startup.S').write_text(asm, encoding='ascii')
    (output / 'linker.ld').write_text(ld, encoding='ascii')
    gcc = toolchain / 'bin/arm-none-eabi-gcc'
    tools = {name: toolchain / f'bin/arm-none-eabi-{name}' for name in ('objcopy', 'size', 'nm', 'objdump')}
    if not gcc.is_file() or any(not p.is_file() for p in tools.values()):
        raise ValueError("toolchain is missing required arm-none-eabi tools")
    build_dir = output / 'build'
    build_dir.mkdir()
    # Debian/Ubuntu keep newlib in a target-specific directory rather than
    # <prefix>/include; probe both layouts so the same script works with an
    # extracted tarball and with a distro package. The probe must use a
    # *newlib* header: /usr/include/stdint.h is host glibc and would otherwise
    # be picked up and fail on an ARM build.
    c_include = toolchain / 'include'
    if not (c_include / '_newlib_version.h').is_file():
        c_include = toolchain / 'lib/arm-none-eabi/include'
    if not (c_include / '_newlib_version.h').is_file():
        raise ValueError(f'toolchain has no newlib headers under {toolchain}')
    common = [str(gcc), '-mcpu=cortex-m3', '-mthumb', '-Os', '-ffunction-sections', '-fdata-sections',
              '-DSTM32F10X_HD', '-DUSE_STDPERIPH_DRIVER', '-I' + str(c_include),
              '-I' + str(c_include / 'newlib')]
    common += ['-I' + str(p) for p in include_paths]
    user_dir = projects[0].parent / 'User'
    components_dir = user_dir / 'Components'
    if user_dir.is_dir(): common.append('-I' + str(_inside(source, user_dir)))
    if components_dir.is_dir(): common.append('-I' + str(_inside(source, components_dir)))
    obj = []
    commands, results = [], []
    report_path = output / 'build-report.json'
    def run(argv, label):
        entry = {'label': label, 'argv': argv, 'exit_code': None}
        commands.append(entry)
        try:
            result = subprocess.run(argv, cwd=output, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, check=False)
            entry['exit_code'] = result.returncode
            (output / (label.replace('/', '_') + '.log')).write_text(result.stdout, encoding='utf-8')
            results.append(entry)
            _write_report()
            if result.returncode:
                raise RuntimeError(f"{label} failed with exit code {result.returncode}")
            return result.stdout
        except OSError as exc:
            entry['error'] = str(exc)
            results.append(entry)
            _write_report()
            raise
    source_hashes = {str(p.relative_to(source)): _hash(p) for p in c_files}
    source_hashes[str(startup_vendor.relative_to(source))] = _hash(startup_vendor)
    artifacts = {}
    def _write_report():
        report = {'device': device, 'source_hashes': source_hashes, 'commands': commands,
                  'results': results, 'artifacts': artifacts, 'hardware_verified': False,
                  'flashed': False, 'installed_board_unknown': True,
                  'deployable': False, 'runtime_hooks': ['libnosys (non-hardware stubs)']}
        report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    _write_report()
    for index, path in enumerate(c_files):
        target = build_dir / f'unit-{index:02d}.o'
        run(common + ['-c', str(path), '-o', str(target)], f'compile-{index:02d}')
        obj.append(str(target))
    start_obj = build_dir / 'startup.o'
    run([str(gcc), '-mcpu=cortex-m3', '-mthumb', '-c', str(output / 'startup.S'), '-o', str(start_obj)], 'compile-startup')
    elf, map_file = output / 'firmware.elf', output / 'firmware.map'
    libdir = toolchain / 'lib/arm-none-eabi/newlib/thumb/v7-m/nofp'
    gcclib = toolchain / 'lib/gcc/arm-none-eabi'
    versions = sorted(gcclib.iterdir(), reverse=True) if gcclib.exists() else []
    link = [str(gcc), '-mcpu=cortex-m3', '-mthumb', '-nostartfiles', '-T', str(output / 'linker.ld'),
            '-Wl,--gc-sections', '-Wl,-Map,' + str(map_file), '-Wl,--start-group'] + obj + [str(start_obj)]
    if libdir.is_dir(): link += ['-L' + str(libdir)]
    for version in versions:
        candidate = version / 'thumb/v7-m/nofp'
        if candidate.is_dir(): link += ['-L' + str(candidate)]
    link += ['-lc_nano', '-lm', '-lnosys', '-lgcc', '-Wl,--end-group', '-o', str(elf)]
    run(link, 'link')
    for name, args in [('bin', ['-O', 'binary', str(elf), str(output / 'firmware.bin')]),
                       ('hex', ['-O', ' ihex'.strip(), str(elf), str(output / 'firmware.hex')])]:
        run([str(tools['objcopy'])] + args, 'objcopy-' + name)
    for key, args in [('size', [str(elf)]), ('nm', ['-n', str(elf)]), ('objdump', ['-h', '-d', str(elf)])]:
        (output / (key + '-summary.txt')).write_text(run([str(tools[key])] + args, key), encoding='utf-8')
    for p in output.rglob('*'):
        if p.is_file() and p != report_path:
            artifacts[str(p.relative_to(output))] = _hash(p)
    _write_report()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--toolchain', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        return build(args.source, args.toolchain, args.output)
    except (OSError, ValueError, RuntimeError, ET.ParseError) as exc:
        print(f"gcc_target: {exc}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
