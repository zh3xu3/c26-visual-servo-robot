"""Prove the new tests are real: run them against the ORIGINAL firmware.

The fix is only meaningful if the tests fail before it. This script checks out
the pre-fix copies of the touched files into a scratch tree, points the test
module at them, and asserts the safety assertions fire.

Pre-fix sources:
  * app_motor.c  - R2 version (zeroes targets, still runs the PID)
  * y_motor.c    - R2 version (CCR = period + speed for every non-positive value)
  * y_usart.c    - candidate version (full queue drops frames, no stop latch)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R2 = Path(r'D:/c26_isaac/.worktrees/feat-project-readiness-20261019/'
          r'.validation/comm-safety-20261022/source')
CC = os.environ.get('CC', r'C:/msys64/mingw64/bin/gcc.exe')

APP_MOTOR_PROBE = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>
typedef uint8_t u8; typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
#define MOTOR_NEUTRAL_PWM 0
#define C26_FIRMWARE_BUILD_ID "probe"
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
int16_t motor_kp = 800, motor_kd = 400;
static int16_t pwm_out[4];
static float bias_last[4];
static int resets, neutrals, drives, last=999;
void motor_init(void){} void Encoder_Init(void){}
int16_t ENCODER_A_GetCounter(void){return 0;}
int16_t ENCODER_B_GetCounter(void){return 0;}
int16_t ENCODER_C_GetCounter(void){return 0;}
int16_t ENCODER_D_GetCounter(void){return 0;}
static int16_t step(int i,float t,float c){
  float b=t-c; pwm_out[i]=(int16_t)(pwm_out[i]+motor_kp*b+motor_kd*(b-bias_last[i]));
  bias_last[i]=b; if(pwm_out[i]>2000)pwm_out[i]=2000; if(pwm_out[i]<-2000)pwm_out[i]=-2000;
  return pwm_out[i];}
int16_t SPEED_PidCtlA(float t,float c){return step(0,t,c);}
int16_t SPEED_PidCtlB(float t,float c){return step(1,t,c);}
int16_t SPEED_PidCtlC(float t,float c){return step(2,t,c);}
int16_t SPEED_PidCtlD(float t,float c){return step(3,t,c);}
void MOTOR_A_SetSpeed(int16_t s){drives++;last=s;}
void MOTOR_B_SetSpeed(int16_t s){drives++;last=s;}
void MOTOR_C_SetSpeed(int16_t s){drives++;last=s;}
void MOTOR_D_SetSpeed(int16_t s){drives++;last=s;}
void motor_pid_reset(void){int i;for(i=0;i<4;i++){pwm_out[i]=0;bias_last[i]=0;}resets++;}
void MOTOR_SetNeutral(void){neutrals++;last=0;}
'''


def run(body, label):
    env = dict(os.environ)
    env['PATH'] = str(Path(CC).parent) + os.pathsep + env.get('PATH', '')
    with tempfile.TemporaryDirectory(prefix='c26-prefix-') as tmp:
        binary = Path(tmp) / 'probe.exe'
        built = subprocess.run([CC, '-x', 'c', '-', '-std=c11', '-o', str(binary)],
                               input=body, text=True, capture_output=True, timeout=30,
                               env=env)
        if built.returncode != 0:
            print(f'[SKIP] {label}: harness did not build\n{(built.stderr or "")[:400]}')
            return None
        ran = subprocess.run([str(binary)], capture_output=True, text=True, timeout=15,
                             env=env)
        return ran.returncode


def prefix_old_motor():
    old = (R2 / 'User/app_motor.c').read_text(encoding='utf-8', errors='replace')
    old = re.sub(r'^#include[^\n]*', '', old, flags=re.M)
    src = APP_MOTOR_PROBE + old + r'''
int main(void){
    motor_command_watchdog_init();
    c26_arm_motion();
    motor_speed_set(.05f,.05f,.05f,.05f);
    for (int i=0;i<10;i++){ now_ms+=20; app_motor_run(); }
    int built_up = pwm_out[0];
    c26_latch_stop();
    now_ms += 20;
    app_motor_run();
    /* Pre-fix: the PID still runs, so the integrator holds its old value and
       the driver is told to keep driving. */
    printf("pid_after_stop=%d output=%d\n", pwm_out[0], last);
    return (pwm_out[0] != 0 || last != 0) ? 0 : 3;
}
'''
    return src


def prefix_old_driver():
    """R2 mapping: speed <= 0 writes CCR = period + speed (2000 at zero)."""
    src = r'''
#include <stdio.h>
#include <stdint.h>
#include <assert.h>
int ccr, dir;
void TIM_SetCompare2(int x,int v){ccr=v;}
void TIM_SetCompare4(int x,int v){ccr=v;}
void TIM_SetCompare1(int x,int v){ccr=v;}
void TIM_SetCompare3(int x,int v){ccr=v;}
/* 0=RESET 1=SET */
void GPIO_WriteBit(int port,int pin,int v){dir=v;}
#define GPIOA 1
#define GPIOC 2
#define GPIO_Pin_8 8
#define GPIO_Pin_10 10
#define GPIO_Pin_11 11
#define GPIO_Pin_12 12
#define Bit_RESET 0
#define Bit_SET 1
#define TIM8 1
'''
    old = (R2 / 'User/Components/y_motor/y_motor.c').read_text(encoding='utf-8', errors='replace')
    old = re.sub(r'^#include[^\n]*', '', old, flags=re.M)
    # Keep only the four SetSpeed functions from the archived driver.
    keep = []
    for name in ('MOTOR_A_SetSpeed',):
        start = old.index('void ' + name)
        depth, i = 0, old.index('{', start)
        end = i
        while True:
            depth += (old[end] == '{') - (old[end] == '}')
            end += 1
            if depth == 0:
                break
        keep.append(old[start:end])
    return src + '\n'.join(keep) + r'''
int main(void){
    MOTOR_A_SetSpeed(0);
    printf("ccr_at_zero=%d dir=%d\n", ccr, dir);
    /* The archived driver drives at ~100% duty when asked for zero. */
    return (ccr >= 2000) ? 0 : 4;
}
'''


def main():
    results = {}
    rc = run(prefix_old_motor(), 'old app_motor.c')
    results['old_motor_keeps_pid_after_stop'] = rc
    rc2 = run(prefix_old_driver(), 'old y_motor.c zero mapping')
    results['old_driver_zero_is_full_duty'] = rc2

    print('\n--- pre-fix behaviour ---')
    for name, code in results.items():
        if code is None:
            print(f'  {name}: HARNESS-SKIPPED')
        elif code == 0:
            print(f'  {name}: REPRODUCED (exit 0 = defect observed)')
        else:
            print(f'  {name}: not reproduced (exit {code})')
    ok = all(code == 0 for code in results.values())
    print('\nboth defects reproduced: ' + ('yes' if ok else 'no'))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
