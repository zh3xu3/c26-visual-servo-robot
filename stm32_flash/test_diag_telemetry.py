"""Two defects found by trying to feed the new telemetry to the web page.

D-04  The `$C26DIAG` reply did not end with `!`. MotionLink frames the serial
      stream by splitting on `!`, so an unterminated reply merges into the next
      frame and desynchronises every subsequent exchange.

D-05  `rt_mmps` was frozen while locked. The archived loop only sampled the
      encoders inside the armed branch, so a stopped controller reported a stale
      speed 鈥?and measured speed is exactly the signal needed to notice that a
      locked chassis is still rolling.
"""
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CC = os.environ.get('CC', r'C:/msys64/mingw64/bin/gcc.exe')

PRELUDE = r'''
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
/* Encoder counters a test can drive: this is the measured-speed input. */
static int16_t enc_a, enc_b, enc_c, enc_d;
int16_t ENCODER_A_GetCounter(void){int16_t v=enc_a;enc_a=0;return v;}
int16_t ENCODER_B_GetCounter(void){int16_t v=enc_b;enc_b=0;return v;}
int16_t ENCODER_C_GetCounter(void){int16_t v=enc_c;enc_c=0;return v;}
int16_t ENCODER_D_GetCounter(void){int16_t v=enc_d;enc_d=0;return v;}
'''


def production():
    text = (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8')
    return PRELUDE + re.sub(r'^#include[^\n]*', '', text, flags=re.M)


def run(body, label):
    env = dict(os.environ)
    env['PATH'] = str(Path(CC).parent) + os.pathsep + env.get('PATH', '')
    with tempfile.TemporaryDirectory(prefix='c26-diag2-') as tmp:
        binary = Path(tmp) / 'probe.exe'
        built = subprocess.run([CC, '-x', 'c', '-', '-std=c11', '-o', str(binary)],
                               input=production() + body, text=True,
                               capture_output=True, timeout=40, env=env)
        if built.returncode != 0:
            raise AssertionError(f'{label}: did not build\n{built.stderr[:900]}')
        ran = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=20, env=env)
        if ran.returncode != 0:
            raise AssertionError(f'{label}: {ran.stdout}{ran.stderr}')
        return ran.stdout.strip()


def test_diag_reply_is_terminated_like_every_other_frame():
    """D-04: the host framer splits on '!', so the reply must end with one."""
    out = run(r'''
int main(void){
    char buf[512];
    c26_diag_snapshot(buf, sizeof buf);
    printf("%s\n", buf);
    assert(buf[strlen(buf) - 1] == '!');
    /* Exactly one terminator: an interior '!' would split the frame early. */
    int bangs = 0;
    for (const char *p = buf; *p; p++) if (*p == '!') bangs++;
    assert(bangs == 1);
    return 0;
}
''', 'terminator')
    assert out.endswith('!')


def test_measured_speed_refreshes_while_locked():
    """D-05: a locked controller must still sample the encoders."""
    run(r'''
int main(void){
    char buf[512];
    motor_command_watchdog_init();
    c26_latch_stop();
    assert(!c26_motion_allowed());
    /* Simulate the chassis rolling while locked: 5 counts this period. */
    enc_a = 5; enc_b = 0; enc_c = 0; enc_d = 0;
    app_motor_run();
    c26_diag_snapshot(buf, sizeof buf);
    printf("%s\n", buf);
    assert(strstr(buf, "locked=1") != NULL);
    assert(strstr(buf, "rt_mmps=5000,0,0,0") != NULL);
    return 0;
}
''', 'locked sampling')


def test_measured_speed_tracks_a_second_locked_sample():
    """A stale value would repeat the first reading; a live one updates."""
    out = run(r'''
int main(void){
    char buf[512];
    motor_command_watchdog_init();
    c26_latch_stop();
    enc_a = 3; app_motor_run();
    c26_diag_snapshot(buf, sizeof buf);
    printf("first  %s\n", buf);
    assert(strstr(buf, "rt_mmps=3000,0,0,0") != NULL);

    enc_a = 9; app_motor_run();
    c26_diag_snapshot(buf, sizeof buf);
    printf("second %s\n", buf);
    assert(strstr(buf, "rt_mmps=9000,0,0,0") != NULL);
    return 0;
}
''', 'live sampling')
    assert 'rt_mmps=3000,0,0,0' in out and 'rt_mmps=9000,0,0,0' in out


def test_locked_still_writes_neutral_despite_live_feedback():
    """Sampling must not turn into driving."""
    run(r'''
int main(void){
    char buf[512];
    motor_command_watchdog_init();
    c26_latch_stop();
    enc_a = 40; enc_b = 40; enc_c = 40; enc_d = 40;   /* rolling fast */
    app_motor_run();
    c26_diag_snapshot(buf, sizeof buf);
    printf("%s\n", buf);
    assert(strstr(buf, "pwm=0,0,0,0") != NULL);
    assert(strstr(buf, "tg_mmps=0,0,0,0") != NULL);
    return 0;
}
''', 'neutral despite feedback')


def test_armed_sampling_still_drives_the_pid():
    run(r'''
int main(void){
    char buf[512];
    motor_command_watchdog_init();
    c26_arm_motion();
    motor_speed_set(.05f,.05f,.05f,.05f);
    enc_a = 0;
    app_motor_run();
    c26_diag_snapshot(buf, sizeof buf);
    printf("%s\n", buf);
    assert(strstr(buf, "tg_mmps=50,50,50,50") != NULL);
    return 0;
}
''', 'armed path')


if __name__ == '__main__':
    for fn in (test_diag_reply_is_terminated_like_every_other_frame,
               test_measured_speed_refreshes_while_locked,
               test_measured_speed_tracks_a_second_locked_sample,
               test_locked_still_writes_neutral_despite_live_feedback,
               test_armed_sampling_still_drives_the_pid):
        fn()
        print('PASS', fn.__name__)

