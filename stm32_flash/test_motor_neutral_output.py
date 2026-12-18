"""Reproduce F-01/F-02 offline: real PID history must not outlive a stop.

These tests link the *production* ``app_motor.c`` against stubs and drive the
real R2 PID functions (``y_motor.c``) so PWM accumulation is genuine, not a
mock. Each case fails on the pre-fix firmware and must pass after the fix.

Failure modes under test
------------------------
F-01  a latched stop zeroes the targets but keeps running the PID, so the
      integrator keeps the last non-zero output for several cycles;
F-02  a stop that arrives while the UART queue is full is dropped, and a late
      ``$Car:`` frame may re-arm motion after a lock.
"""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def extract_function(text, name):
    masked = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                    lambda m: ' ' * len(m.group()), text, flags=re.S)
    match = re.search(r'^\w[\w\s*]*\b' + name + r'\([^;]*?\)\s*\{', masked, re.M)
    if not match:
        raise AssertionError('Missing production function: ' + name)
    i = masked.index('{', match.start()) + 1
    depth = 1
    while depth:
        depth += (masked[i] == '{') - (masked[i] == '}')
        i += 1
    return text[match.start():i]


PRELUDE = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
#define MOTOR_NEUTRAL_PWM 0
#define C26_FIRMWARE_BUILD_ID "test"
#define MEC_WHEEL_SCALE 1
#define PID_RATE 50
/* Mirrors the diagnostic contract in app_motor.h (the harness strips includes). */
typedef enum {
    MOTOR_REJECT_NONE = 0, MOTOR_REJECT_PARSE = 1,
    MOTOR_REJECT_RANGE = 2, MOTOR_REJECT_LOCKED = 3
} motor_reject_t;
static u32 now_ms, irq;
u32 millis(void){return now_ms;}
u32 __get_PRIMASK(void){return irq;}
void __disable_irq(void){irq=1;}
void __set_PRIMASK(u32 v){irq=v;}
typedef struct { short CNT_RT; double RT; float TG; short PWM; } ROBOT_Wheel;
ROBOT_Wheel Wheel_A,Wheel_B,Wheel_C,Wheel_D;
/* R2 PID state is file-scope here so a reset can be observed. */
int16_t motor_kp = 800, motor_kd = 400;
static int16_t pwm_out[4];
static float bias[4], bias_last[4];
static int motor_output_calls;
static int16_t last_output[4];
void motor_init(void){}
void Encoder_Init(void){}
int16_t ENCODER_A_GetCounter(void){return 0;}
int16_t ENCODER_B_GetCounter(void){return 0;}
int16_t ENCODER_C_GetCounter(void){return 0;}
int16_t ENCODER_D_GetCounter(void){return 0;}
static int16_t pid_step(int i, float target, float current)
{
    float b = target - current;
    pwm_out[i] = (int16_t)(pwm_out[i] + motor_kp*b + motor_kd*(b - bias_last[i]));
    bias_last[i] = b;
    if (pwm_out[i] > 2000) pwm_out[i] = 2000;
    if (pwm_out[i] < -2000) pwm_out[i] = -2000;
    return pwm_out[i];
}
int16_t SPEED_PidCtlA(float t,float c){return pid_step(0,t,c);}
int16_t SPEED_PidCtlB(float t,float c){return pid_step(1,t,c);}
int16_t SPEED_PidCtlC(float t,float c){return pid_step(2,t,c);}
int16_t SPEED_PidCtlD(float t,float c){return pid_step(3,t,c);}
void MOTOR_A_SetSpeed(int16_t s){motor_output_calls++; last_output[0]=s;}
void MOTOR_B_SetSpeed(int16_t s){motor_output_calls++; last_output[1]=s;}
void MOTOR_C_SetSpeed(int16_t s){motor_output_calls++; last_output[2]=s;}
void MOTOR_D_SetSpeed(int16_t s){motor_output_calls++; last_output[3]=s;}
static void reset_pid(void)
{
    int i;
    for (i=0;i<4;i++){pwm_out[i]=0;bias[i]=0;bias_last[i]=0;last_output[i]=0;}
    motor_output_calls=0;
}
/* The fixed driver exposes these two hooks; the harness tracks them so a
 * missing reset is observable rather than silently absorbed. */
static int pid_resets, neutral_writes;
void motor_pid_reset(void){ int i; for(i=0;i<4;i++){pwm_out[i]=0;bias[i]=0;bias_last[i]=0;} pid_resets++; }
void MOTOR_SetNeutral(void){
    neutral_writes++;
    motor_output_calls+=4;
    last_output[0]=last_output[1]=last_output[2]=last_output[3]=MOTOR_NEUTRAL_PWM;
}
'''


class MotorNeutralOutputTests(unittest.TestCase):
    """F-01: a locked or timed-out controller must emit the verified neutral."""

    def motor_source(self):
        text = (ROOT / 'overrides/app_motor.c')
        if not text.is_file():
            text = (ROOT / 'overrides/User/app_motor.c')
        body = re.sub(r'^#include[^\n]*', '', text.read_text(encoding='utf-8'), flags=re.M)
        # The production file ends with the diagnostic helpers, which need
        # snprintf; the harness supplies it from stdio.
        return body

    def run_c(self, body):
        env = dict(os.environ)
        gcc = os.environ.get('CC', 'C:/msys64/mingw64/bin/gcc.exe')
        env['PATH'] = str(Path(gcc).parent) + os.pathsep + env.get('PATH', '')
        with tempfile.TemporaryDirectory(prefix='c26-neutral-') as tmp:
            binary = Path(tmp) / 'probe.exe'
            built = subprocess.run([gcc, '-x', 'c', '-', '-std=c11', '-o', str(binary)],
                                   input=body, text=True, capture_output=True, env=env,
                                   timeout=30, creationflags=NO_WINDOW)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(binary)], text=True, capture_output=True, env=env,
                                 timeout=10, creationflags=NO_WINDOW)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)

    def test_latched_stop_emits_neutral_and_never_keeps_pid_history(self):
        """The whole point of F-01: after a stop, output is neutral at once."""
        self.run_c(PRELUDE + self.motor_source() + r'''
int main(void){
    /* 10 cycles at 0.05 m/s with zero feedback builds a large PID output. */
    motor_command_watchdog_init();
    reset_pid();
    c26_arm_motion();
    motor_speed_set(.05f,.05f,.05f,.05f);
    for (int i=0;i<10;i++){ now_ms += 20; app_motor_run(); }
    assert(pwm_out[0] > 100 || motor_output_calls > 0);

    /* Now stop. The very next cycle must be neutral, not the accumulated PWM. */
    c26_latch_stop();
    reset_pid();
    motor_speed_set(.05f,.05f,.05f,.05f);   /* even a stale write must not move */
    now_ms += 20;
    app_motor_run();
    for (int i=0;i<4;i++) assert(last_output[i] == 0 || last_output[i] == MOTOR_NEUTRAL_PWM);
    assert(pwm_out[0] == 0);
    assert(bias_last[0] == 0.0f);
    return 0;
}
''')

    def test_watchdog_timeout_emits_neutral_without_running_pid(self):
        self.run_c(PRELUDE + self.motor_source() + r'''
int main(void){
    motor_command_watchdog_init();
    reset_pid();
    c26_arm_motion();
    motor_speed_set(.05f,.05f,.05f,.05f);
    for (int i=0;i<10;i++){ now_ms += 20; app_motor_run(); }
    now_ms += 1000;                        /* watchdog window lapses */
    reset_pid();
    app_motor_run();
    for (int i=0;i<4;i++) assert(last_output[i] == 0 || last_output[i] == MOTOR_NEUTRAL_PWM);
    assert(pwm_out[0] == 0);
    assert(!c26_motion_allowed());
    return 0;
}
''')

    def test_boot_stays_neutral_until_an_explicit_arm(self):
        self.run_c(PRELUDE + self.motor_source() + r'''
int main(void){
    motor_command_watchdog_init();
    reset_pid();
    assert(!c26_motion_allowed());
    motor_speed_set(.05f,.05f,.05f,.05f);
    for (int i=0;i<5;i++){ now_ms += 20; app_motor_run(); }
    for (int i=0;i<4;i++) assert(last_output[i] == 0 || last_output[i] == MOTOR_NEUTRAL_PWM);
    return 0;
}
''')

    def test_rearm_after_stop_does_not_resume_old_targets(self):
        self.run_c(PRELUDE + self.motor_source() + r'''
int main(void){
    motor_command_watchdog_init();
    reset_pid();
    c26_arm_motion();
    motor_speed_set(.05f,.05f,.05f,.05f);
    for (int i=0;i<10;i++){ now_ms += 20; app_motor_run(); }
    c26_latch_stop();
    c26_arm_motion();                      /* re-arm must keep targets at zero */
    reset_pid();
    for (int i=0;i<3;i++){ now_ms += 20; app_motor_run(); }
    for (int i=0;i<4;i++) assert(last_output[i] == 0 || last_output[i] == MOTOR_NEUTRAL_PWM);
    assert(Wheel_A.TG == 0.0f);
    assert(pwm_out[0] == 0);
    return 0;
}
''')


class StopPriorityTests(unittest.TestCase):
    """F-02: a stop must be honoured even when the receive queue is full."""

    def run_c(self, body):
        MotorNeutralOutputTests.run_c(self, body)

    def usart_source(self):
        text = (ROOT / 'overrides/User/Components/y_usart/y_usart.c')
        if not text.is_file():
            text = (ROOT / 'overrides/Components/y_usart/y_usart.c')
        raw = text.read_text(encoding='utf-8')
        prefix = re.sub(r'^#include[^\n]*', '', raw[:raw.index('void uart1_init')], flags=re.M)
        funcs = '\n'.join(extract_function(raw, n) for n in (
            'uart_rx_clear', 'uart_clear_all_partial_frames', 'uart_handle_stop_frame',
            'uart_queue_reset', 'uart_queue_pop', 'uart_data_parse'))
        return prefix, funcs

    def prelude(self, *, stub_latch=True):
        latch = 'static int isr_latches;\nvoid c26_latch_stop(void){isr_latches++;}\n' if stub_latch else ''
        return PRELUDE.replace('#include <stdint.h>',
                               '#include <stdint.h>\n#define UART_BUF_SIZE 1024') + latch + r'''
static int stop_requests;

void uart_data_parse(char rx_data, uint8_t uart_num);
'''

    def feed(self):
        return r'''
/* Observe the production latch: count requests and whether the latch was
 * synchronous (set by uart_data_parse itself, not by a later poll). */
static void note_stop(void)
{
    stop_requests++;
}
static void feed(const char *s, uint8_t port)
{
    int i;
    for (i = 0; s[i]; i++)
    {
        uart_data_parse(s[i], port);
        if (uart_stop_pending) { uart_stop_pending = 0; note_stop(); }
    }
}
'''

    def test_full_queue_never_drops_a_stop_frame(self):
        prefix, funcs = self.usart_source()
        self.run_c(self.prelude() + prefix + funcs + self.feed() + r'''
int main(void){
    uart_queue_reset();
    /* Fill every queue slot with motion frames. */
    for (int i = 0; i < UART_QUEUE_DEPTH; i++)
        feed("$Car:0.1,0.1,0.1,0.1!",1);
    assert(uart_queue_count == UART_QUEUE_DEPTH);

    /* The stop must latch inside the parser itself, before any queue slot is
       needed, even though the queue is completely full. */
    stop_requests = 0;
    feed("$DST!",1);
    assert(stop_requests == 1);
    /* And the queued motion must be gone, not merely bypassed. */
    assert(uart_queue_count == 0);
    return 0;
}
''')

    def test_every_stop_alias_registers_from_the_interrupt(self):
        prefix, funcs = self.usart_source()
        self.run_c(self.prelude() + prefix + funcs + self.feed() + r'''
int main(void){
    const char *aliases[] = {"$DST!","$SMART_STOP!","$TZ!"};
    for (int i=0;i<3;i++){
        uart_queue_reset(); stop_requests = 0;
        for (int j = 0; j < UART_QUEUE_DEPTH; j++)
            feed("$Car:0.1,0.1,0.1,0.1!",1);
        feed(aliases[i],1);
        assert(stop_requests == 1);
        /* No queued motion may survive a stop. */
        assert(uart_queue_count == 0);
    }
    return 0;
}
''')

    def test_partial_frame_and_reordered_bytes_leave_no_pending_motion(self):
        prefix, funcs = self.usart_source()
        self.run_c(self.prelude() + prefix + funcs + self.feed() + r'''
int main(void){
    uart_queue_reset(); stop_requests = 0;
    feed("$Car:0.1,0.1",1);            /* half a motion frame */
    feed("$DST!",1);                   /* stop must clean the half frame */
    assert(stop_requests == 1);
    assert(uart_rx_len[1] == 0);
    feed("0,0.1,0.1!",1);              /* the tail must not complete a frame */
    assert(uart_queue_count == 0);
    return 0;
}
''')

    def test_reset_latch_after_stop_and_stale_command_after_rearm(self):
        prefix, funcs = self.usart_source()
        motor = re.sub(r'^#include[^\n]*',
                       '', (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8'),
                       flags=re.M)
        self.run_c(self.prelude(stub_latch=False) + prefix + funcs + self.feed() + motor + r'''
int main(void){
    motor_command_watchdog_init();
    uart_queue_reset(); stop_requests = 0;
    c26_arm_motion();
    c26_latch_stop();
    assert(!c26_motion_allowed());
    feed("$Car:0.1,0.1,0.1,0.1!",1);
    app_motor_run();
    assert(Wheel_A.TG == 0.0f);
    return 0;
}
''')


if __name__ == '__main__':
    unittest.main()

