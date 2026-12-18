"""Regression for two defects found on the real board after the first flash.

Both were invisible offline because the old harness stubs discarded the reply
channel and the locked-command path, respectively.

D-02  `$DST!` stopped producing ``@C26:LOCKED:1!``. The ISR consumed the stop
      frame (correct, so a full queue cannot drop it), but the foreground then
      had nothing to dispatch, so the acknowledgement was never sent.

D-03  A ``$Car:`` frame arriving while locked left ``last=0`` in ``$C26DIAG``,
      which reads as "no frame ever arrived" — the exact ambiguity the
      diagnostic exists to remove.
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
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
typedef uint8_t u8; typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
#define MOTOR_NEUTRAL_PWM 0
#define C26_FIRMWARE_BUILD_ID "t"
#define MEC_WHEEL_SCALE 1
#define UART_BUF_SIZE 1024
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
/* Reply capture: the whole point is that the host must hear the stop. */
static char last_reply[256];
static int reply_count;
void uart1_send_str(char *s){strncpy(last_reply,s,sizeof(last_reply)-1);reply_count++;}
void uart2_send_str(char *s){strncpy(last_reply,s,sizeof(last_reply)-1);reply_count++;}
void uart3_send_str(char *s){strncpy(last_reply,s,sizeof(last_reply)-1);reply_count++;}
void uart5_send_str(char *s){strncpy(last_reply,s,sizeof(last_reply)-1);reply_count++;}
static int queue_clears, servo_stops, group_do_ok = 1, AI_mode, mv_mode;
static int do_group_cnt, group_num_cnt, do_start_index, group_num_start, group_num_end;
static u32 action_time;
uint8_t uart_receive_num;
void pwmServo_stop_motion(uint8_t n){(void)n;servo_stops++;}
'''


def read(path):
    return Path(path).read_text(encoding='utf-8', errors='replace')


def extract(text, name):
    masked = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                    lambda m: ' ' * len(m.group()), text, flags=re.S)
    match = re.search(r'^\w[\w\s*]*\b' + name + r'\([^;]*?\)\s*\{', masked, re.M)
    if not match:
        raise AssertionError('missing ' + name)
    i = masked.index('{', match.start()) + 1
    depth = 1
    while depth:
        depth += (masked[i] == '{') - (masked[i] == '}')
        i += 1
    return text[match.start():i]


def build_source():
    usart = read(ROOT / 'overrides/User/Components/y_usart/y_usart.c')
    global_c = read(ROOT / 'overrides/User/Components/y_global/y_global.c')
    motor = re.sub(r'^#include[^\n]*', '', read(ROOT / 'overrides/User/app_motor.c'),
                   flags=re.M)
    usart_prefix = re.sub(r'^#include[^\n]*', '',
                          usart[:usart.index('void uart1_init')], flags=re.M)
    usart_funcs = '\n'.join(extract(usart, n) for n in (
        'uart_rx_clear', 'uart_clear_all_partial_frames', 'uart_handle_stop_frame',
        'uart_queue_reset', 'uart_queue_pop', 'uart_data_parse'))
    global_funcs = '\n'.join(extract(global_c, n) for n in (
        'c26_reply', 'c26_cancel_actions', 'c26_safety_poll',
        'c26_parse_wheels', 'c26_control_command'))
    return PRELUDE + usart_prefix + usart_funcs + motor + global_funcs


FEED = r'''
static void feed(const char *s, uint8_t port)
{
    int i;
    for (i = 0; s[i]; i++) uart_data_parse(s[i], port);
}
/* Mirror app_uart_run: poll, then drain the queue and dispatch by mode. */
static void feed_and_poll(const char *s, uint8_t port)
{
    char frame[UART_BUF_SIZE];
    uint8_t mode, uart_num;
    feed(s, port);
    c26_safety_poll();
    while (uart_queue_pop(frame, &mode, &uart_num))
    {
        if (c26_safety_poll()) continue;
        if (mode == 1) c26_control_command(frame);
    }
}
'''


def run(body, label):
    env = dict(os.environ)
    env['PATH'] = str(Path(CC).parent) + os.pathsep + env.get('PATH', '')
    source = build_source() + FEED + body
    with tempfile.TemporaryDirectory(prefix='c26-regress-') as tmp:
        binary = Path(tmp) / 'probe.exe'
        built = subprocess.run([CC, '-x', 'c', '-', '-std=c11', '-o', str(binary)],
                               input=source, text=True, capture_output=True,
                               timeout=40, env=env)
        if built.returncode != 0:
            raise AssertionError(f'{label}: harness did not build\n{built.stderr[:900]}')
        ran = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=20, env=env)
        if ran.returncode != 0:
            raise AssertionError(f'{label}: {ran.stdout}{ran.stderr}')


def test_stop_frame_still_produces_the_locked_acknowledgement():
    """D-02: consuming the stop in the ISR must not swallow the reply."""
    run(r'''
int main(void){
    motor_command_watchdog_init();
    uart_queue_reset();
    reply_count = 0; last_reply[0] = 0;
    feed_and_poll("$DST!", 1);
    printf("reply=[%s]\n", last_reply);
    assert(reply_count >= 1);
    assert(strcmp(last_reply, "@C26:LOCKED:1!") == 0);
    assert(!c26_motion_allowed());
    return 0;
}
''', 'stop ack')


def test_every_stop_alias_acknowledges():
    run(r'''
int main(void){
    const char *aliases[] = {"$DST!","$SMART_STOP!","$TZ!"};
    for (int i=0;i<3;i++){
        motor_command_watchdog_init();
        uart_queue_reset();
        c26_arm_motion();
        last_reply[0] = 0; reply_count = 0;
        feed_and_poll(aliases[i], 1);
        printf("alias %s -> [%s]\n", aliases[i], last_reply);
        assert(strcmp(last_reply, "@C26:LOCKED:1!") == 0);
        assert(!c26_motion_allowed());
    }
    return 0;
}
''', 'alias ack')


def test_armed_wheel_frame_is_committed_and_visible_in_diag():
    run(r'''
int main(void){
    char diag[512];
    motor_command_watchdog_init();
    uart_queue_reset();
    c26_arm_motion();
    feed_and_poll("$Car:0.05,0.05,0.05,0.05!", 1);
    c26_diag_snapshot(diag, sizeof diag);
    printf("%s\n", diag);
    assert(strstr(diag, "last=1") != NULL);      /* committed */
    assert(strstr(diag, "tg_mmps=50,50,50,50") != NULL);
    assert(strstr(diag, "commits=1") != NULL);
    return 0;
}
''', 'armed commit')


def test_locked_wheel_frame_is_reported_as_rejected_not_absent():
    """D-03: 'locked' must be distinguishable from 'never received'."""
    run(r'''
int main(void){
    char diag[512];
    motor_command_watchdog_init();
    uart_queue_reset();
    c26_latch_stop();
    feed_and_poll("$Car:0.05,0.05,0.05,0.05!", 1);
    c26_diag_snapshot(diag, sizeof diag);
    printf("%s\n", diag);
    assert(strstr(diag, "last=2") != NULL);      /* rejected, not 0 */
    assert(strstr(diag, "reason=3") != NULL);    /* because locked */
    assert(strstr(diag, "tg_mmps=0,0,0,0") != NULL);  /* no target written */
    assert(strstr(diag, "commits=0") != NULL);
    return 0;
}
''', 'locked reject')


def test_malformed_wheel_frame_is_rejected_with_parse_reason():
    run(r'''
int main(void){
    char diag[512];
    motor_command_watchdog_init();
    uart_queue_reset();
    c26_arm_motion();
    feed_and_poll("$Car:0.2!", 1);
    c26_diag_snapshot(diag, sizeof diag);
    printf("%s\n", diag);
    assert(strstr(diag, "last=2") != NULL);
    assert(strstr(diag, "reason=1") != NULL);
    assert(strstr(diag, "tg_mmps=0,0,0,0") != NULL);
    return 0;
}
''', 'parse reject')


def test_overrange_wheel_frame_is_rejected_with_range_reason():
    """Out-of-range $Car: must report reason=2 (range), not reason=1 (parse)."""
    run(r'''
int main(void){
    char diag[512];
    motor_command_watchdog_init();
    uart_queue_reset();
    c26_arm_motion();
    feed_and_poll("$Car:9.9,0,0,0!", 1);
    c26_diag_snapshot(diag, sizeof diag);
    printf("%s\n", diag);
    assert(strstr(diag, "last=2") != NULL);
    assert(strstr(diag, "reason=2") != NULL);
    assert(strstr(diag, "tg_mmps=0,0,0,0") != NULL);
    assert(strstr(diag, "commits=0") != NULL);
    return 0;
}
''', 'range reject')


def test_isr_stop_latches_motors_before_foreground_poll():
    """$DST! must latch motors neutral in ISR even if foreground is blocked."""
    run(r'''
int main(void){
    motor_command_watchdog_init();
    uart_queue_reset();
    c26_arm_motion();
    feed_and_poll("$Car:0.05,0.05,0.05,0.05!", 1);
    assert(c26_motion_allowed());
    assert(Wheel_A.TG > 0.04f);

    /* Simulate $DST! arriving in UART ISR while foreground is busy (e.g. OLED I2C). */
    feed("$DST!", 1);
    assert(!c26_motion_allowed());
    assert(Wheel_A.TG == 0.0f && Wheel_A.PWM == 0);

    /* A 20 ms SysTick motor cycle occurring before c26_safety_poll() stays neutral. */
    app_motor_run();
    assert(!c26_motion_allowed());
    assert(Wheel_A.PWM == 0);

    /* Once foreground resumes, c26_safety_poll() still sends the @C26:LOCKED:1! ack. */
    last_reply[0] = 0; reply_count = 0;
    assert(c26_safety_poll() == 1);
    assert(reply_count >= 1);
    assert(strcmp(last_reply, "@C26:LOCKED:1!") == 0);
    return 0;
}
''', 'isr immediate latch')


def test_storage_mode_frame_never_calls_save_action():
    """mode==4 (<...>) must be discarded in controlled app_uart_run."""
    app_uart = read(ROOT / 'overrides/User/app_uart.c')
    app_fn = extract(app_uart, 'app_uart_run')
    body = r'''
static int save_calls;
void parse_cmd(char *s){ c26_control_command(s); }
void parse_action(char *s){ (void)s; }
void save_action(char *s){ (void)s; save_calls++; }
''' + app_fn + r'''
int main(void){
    motor_command_watchdog_init();
    uart_queue_reset();
    feed("<$!>", 1);
    feed("<G0000#000P1500T1000!>", 1);
    app_uart_run();
    assert(save_calls == 0);
    return 0;
}
'''
    run(body, 'storage blocked')


if __name__ == '__main__':
    for fn in (test_stop_frame_still_produces_the_locked_acknowledgement,
               test_every_stop_alias_acknowledges,
               test_armed_wheel_frame_is_committed_and_visible_in_diag,
               test_locked_wheel_frame_is_reported_as_rejected_not_absent,
               test_malformed_wheel_frame_is_rejected_with_parse_reason,
               test_overrange_wheel_frame_is_rejected_with_range_reason,
               test_isr_stop_latches_motors_before_foreground_poll,
               test_storage_mode_frame_never_calls_save_action):
        fn()
        print('PASS', fn.__name__)
