"""Regression: the diagnostic string must never contain empty numeric fields.

The first flashed build printed ``tg=,,, rt=,,,`` because newlib-nano's printf
has no float formatter unless ``-u _printf_float`` is linked (~7 KB). A silently
empty field is worse than no field: it looks like a successful read.
"""
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CC = os.environ.get('CC', r'C:/msys64/mingw64/bin/gcc.exe')

HARNESS = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>
typedef uint8_t u8; typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
#define MOTOR_NEUTRAL_PWM 0
#define C26_FIRMWARE_BUILD_ID "t"
#define MEC_WHEEL_SCALE 1
typedef enum { MOTOR_REJECT_NONE=0, MOTOR_REJECT_PARSE=1,
               MOTOR_REJECT_RANGE=2, MOTOR_REJECT_LOCKED=3 } motor_reject_t;
static u32 now_ms, irq;
u32 millis(void){return now_ms;}
u32 __get_PRIMASK(void){return irq;}
void __disable_irq(void){irq=1;}
void __set_PRIMASK(u32 v){irq=v;}
typedef struct { short CNT_RT; double RT; float TG; short PWM; } ROBOT_Wheel;
ROBOT_Wheel Wheel_A,Wheel_B,Wheel_C,Wheel_D;
void MOTOR_SetNeutral(void){}
void motor_pid_reset(void){}
void motor_init(void){} void Encoder_Init(void){}
int16_t SPEED_PidCtlA(float t,float c){return 0;}
int16_t SPEED_PidCtlB(float t,float c){return 0;}
int16_t SPEED_PidCtlC(float t,float c){return 0;}
int16_t SPEED_PidCtlD(float t,float c){return 0;}
void MOTOR_A_SetSpeed(int16_t s){} void MOTOR_B_SetSpeed(int16_t s){}
void MOTOR_C_SetSpeed(int16_t s){} void MOTOR_D_SetSpeed(int16_t s){}
int16_t ENCODER_A_GetCounter(void){return 0;}
int16_t ENCODER_B_GetCounter(void){return 0;}
int16_t ENCODER_C_GetCounter(void){return 0;}
int16_t ENCODER_D_GetCounter(void){return 0;}
'''

MAIN = r'''
int main(void)
{
    char out[512];
    Wheel_A.TG = 0.05f; Wheel_B.TG = -0.1f; Wheel_C.TG = 0.0f; Wheel_D.TG = 0.3f;
    Wheel_A.RT = 0.025f; Wheel_B.RT = 0.0f; Wheel_C.RT = -0.5f; Wheel_D.RT = 1.0f;
    Wheel_A.PWM = 123; Wheel_B.PWM = -456; Wheel_C.PWM = 0; Wheel_D.PWM = 2000;
    c26_diag_snapshot(out, sizeof(out));
    printf("%s\n", out);
    return 0;
}
'''


def build_and_run(source, extra_flags=()):
    env = dict(os.environ)
    env['PATH'] = str(Path(CC).parent) + os.pathsep + env.get('PATH', '')
    with tempfile.TemporaryDirectory(prefix='c26-diag-') as tmp:
        binary = Path(tmp) / 'probe.exe'
        built = subprocess.run([CC, '-x', 'c', '-', '-std=c11', *extra_flags,
                                '-o', str(binary)],
                               input=source, text=True, capture_output=True,
                               timeout=40, env=env)
        if built.returncode != 0:
            raise AssertionError('harness did not build:\n' + built.stderr[:800])
        ran = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=15, env=env)
        return ran.stdout.strip()


def production_source():
    text = (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8')
    text = re.sub(r'^#include[^\n]*', '', text, flags=re.M)
    return HARNESS + text + MAIN


def test_diagnostic_fields_are_all_populated():
    line = build_and_run(production_source())
    assert line.startswith('C26DIAG'), line
    for field in ('armed=', 'locked=', 'timeout=', 'last=', 'reason=',
                  'age_ms=', 'commits=', 'tg_mmps=', 'rt_mmps=', 'pwm='):
        assert field in line, f'missing field {field} in {line}'
    # No empty list element may survive: "a=,,," or "a=1,,2".
    for match in re.finditer(r'(\w+)=([-\d,]+)', line):
        values = match.group(2).split(',')
        assert all(v != '' for v in values), \
            f'empty value in {match.group(0)!r} of {line}'


def test_diagnostic_reports_documented_units():
    line = build_and_run(production_source())
    values = dict(re.findall(r'(\w+)=([-\d,]+)', line))
    assert values['tg_mmps'] == '50,-100,0,300', values['tg_mmps']
    assert values['rt_mmps'] == '0,0,0,0', values['rt_mmps']
    assert values['pwm'] == '123,-456,0,2000', values['pwm']


def test_no_float_conversion_survives_in_the_diagnostic():
    """A %f here would silently print nothing under newlib-nano."""
    source = (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8')
    snapshot = source[source.index('void c26_diag_snapshot'):
                      source.index('char *c26_diag_reply')]
    # Strip comments first: the explanation itself mentions "%f".
    code = re.sub(r'/\*.*?\*/|//[^\n]*', ' ', snapshot, flags=re.S)
    assert '%f' not in code and '%.3f' not in code, \
        'use integer mm/s units: newlib-nano printf has no float formatter'
    assert 'tg_mmps' in code and 'rt_mmps' in code, \
        'the diagnostic must declare its integer units in the field names'


def test_reply_is_a_stable_buffer_owned_by_the_module():
    source = (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8')
    assert 'static char diag[512]' in source

