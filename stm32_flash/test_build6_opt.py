"""Build6 host-side regression tests.

Cover the three build6 optimisations without touching hardware:
  * OLED speed refresh is skipped while armed and never clears the whole screen;
  * the UART receive queue holds 16 frames and still latches $DST! in the ISR;
  * low-speed deadzone feedforward drives non-zero commands only, while zero
    keeps CCR=0 and a stop latch clears both PID state and compare registers;
  * the diagnostic build id is build6 and still parses with control_link.
"""
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
CC = os.environ.get('CC', 'C:/msys64/mingw64/bin/gcc.exe')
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


def run_c(body):
    env = dict(os.environ)
    env['PATH'] = str(Path(CC).parent) + os.pathsep + env.get('PATH', '')
    with tempfile.TemporaryDirectory(prefix='c26-build6-') as tmp:
        binary = Path(tmp) / 'probe.exe'
        built = subprocess.run([CC, '-x', 'c', '-', '-std=c11', '-o', str(binary)],
                               input=body, text=True, capture_output=True, env=env,
                               timeout=40, creationflags=NO_WINDOW)
        if built.returncode != 0:
            raise AssertionError('harness did not build:\n' + built.stderr[:1200])
        ran = subprocess.run([str(binary)], text=True, capture_output=True, env=env,
                             timeout=15, creationflags=NO_WINDOW)
        if ran.returncode != 0:
            raise AssertionError('harness failed:\n' + ran.stdout + ran.stderr)
        return ran.stdout


OLED_PRELUDE = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#define OLED_SPEED_LINE_CHARS @CHARS@
#define OLED_SPEED_LINE_BUF @BUF@
typedef uint8_t u8;
typedef uint32_t u32;
typedef struct { short CNT_RT; double RT; float TG; short PWM; } ROBOT_Wheel;
ROBOT_Wheel Wheel_A, Wheel_B, Wheel_C, Wheel_D;
static u32 now_ms;
static int armed;
static int cls_calls, write_calls;
static char rows[4][64];
u32 millis(void){return now_ms;}
int c26_motion_allowed(void){return armed;}
void OLED_CLS(void){cls_calls++;}
void OLED_P6x8Str(unsigned char x, unsigned char y, unsigned char ch[])
{
    assert(x == 0);
    assert(y < 4);
    write_calls++;
    strncpy(rows[y], (const char *)ch, sizeof(rows[y]) - 1);
    rows[y][sizeof(rows[y]) - 1] = '\0';
}
'''


def test_build6_oled_guard_skips_armed_and_avoids_full_screen_clear():
    text = (ROOT / 'overrides/User/main.c').read_bytes().decode('latin1')
    assert 'OLED_CLS' not in text, 'full-screen clear must be removed from main.c'
    chars = re.search(r'^#define\s+OLED_SPEED_LINE_CHARS\s+(\d+)\b', text, re.M)
    buf = re.search(r'^#define\s+OLED_SPEED_LINE_BUF\s+(\d+)\b', text, re.M)
    assert chars and int(chars.group(1)) == 20, 'speed line must be 20 columns'
    assert buf and int(buf.group(1)) >= 21, 'speed line buffer must hold 20 chars + NUL'
    main_body = extract_function(text, 'main')
    assert re.search(r'oled_mode\s*==\s*0\s*&&\s*!c26_motion_allowed\(\)', main_body), \
        'main loop must skip OLED_Show_Motor_Speed() while armed'
    speed_body = extract_function(text, 'OLED_Show_Motor_Speed')
    assert 'c26_motion_allowed()' in speed_body, \
        'OLED_Show_Motor_Speed must self-guard while motion is allowed'
    helper = extract_function(text, 'OLED_Show_Speed_Line')
    prelude = OLED_PRELUDE.replace('@CHARS@', chars.group(1)).replace('@BUF@', buf.group(1))
    run_c(prelude + helper + '\n' + speed_body + r'''
int main(void){
    Wheel_A.RT=0.5; Wheel_B.RT=-0.25; Wheel_C.RT=0.0; Wheel_D.RT=0.125;
    armed=1; now_ms=2000;
    OLED_Show_Motor_Speed();
    assert(write_calls==0);
    assert(cls_calls==0);

    armed=0; now_ms=2000;
    OLED_Show_Motor_Speed();
    assert(write_calls==2);
    assert(cls_calls==0);
    assert(strlen(rows[0])==20);
    assert(strlen(rows[1])==20);
    assert(strncmp(rows[0], "A:500, B:-250 mm/s", 18)==0);
    assert(strncmp(rows[1], "C:0, D:125 mm/s", 15)==0);

    Wheel_A.RT=0.6; Wheel_B.RT=0.0; Wheel_C.RT=-0.2; Wheel_D.RT=0.3;
    now_ms += 1500;
    OLED_Show_Motor_Speed();
    assert(write_calls==4);
    assert(cls_calls==0);
    assert(strlen(rows[0])==20);
    assert(strlen(rows[1])==20);
    assert(strncmp(rows[0], "A:600, B:0 mm/s", 15)==0);
    return 0;
}
''')


UART_PRELUDE = r'''
#include <stdint.h>
#include <string.h>
#include <assert.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
#define UART_BUF_SIZE 1024
static u32 now_ms;
static uint32_t primask;
static int latch_calls;
u32 millis(void){return now_ms;}
uint32_t __get_PRIMASK(void){return primask;}
void __disable_irq(void){primask=1;}
void __set_PRIMASK(uint32_t p){primask=p;}
void c26_latch_stop(void){latch_calls++;}
'''


def test_build6_uart_queue_depth_16_and_isr_stop_latch_preserved():
    raw = (ROOT / 'overrides/User/Components/y_usart/y_usart.c').read_text(encoding='utf-8')
    assert re.search(r'#define\s+UART_QUEUE_DEPTH\s+16\b', raw), 'queue depth must be 16'
    prefix = re.sub(r'^#include[^\n]*', '',
                    raw[:raw.index('void uart1_init')], flags=re.M)
    funcs = '\n'.join(extract_function(raw, name) for name in (
        'uart_rx_clear', 'uart_clear_all_partial_frames', 'uart_handle_stop_frame',
        'uart_queue_reset', 'uart_queue_pop', 'uart_data_parse'))
    run_c(UART_PRELUDE + prefix + funcs + r'''
static void feed(const char *s, uint8_t port)
{
    int i;
    for (i = 0; s[i]; i++) uart_data_parse(s[i], port);
}
int main(void){
    char out[512];
    uint8_t mode, port;
    int i;
    assert(UART_QUEUE_DEPTH == 16);
    uart_queue_reset();
    latch_calls = 0;

    /* Mix wheel, diagnostic and multi-servo frames in one burst. */
    for (i = 0; i < 16; i++) {
        if (i % 3 == 0) feed("$Car:0.05,0.05,0.05,0.05!", 1);
        else if (i % 3 == 1) feed("$C26DIAG!", 1);
        else feed("{#000P1500T0100!#001P1600T0100!}", 1);
    }
    assert(uart_queue_count == 16);
    /* A 17th frame is refused without corrupting the queued entries. */
    feed("$C26ARM!", 1);
    assert(uart_queue_count == 16);
    for (i = 0; i < 16; i++) {
        assert(uart_queue_pop(out, &mode, &port));
        assert(port == 1);
        if (i % 3 == 0) {
            assert(strcmp(out, "$Car:0.05,0.05,0.05,0.05!") == 0);
            assert(mode == 1);
        } else if (i % 3 == 1) {
            assert(strcmp(out, "$C26DIAG!") == 0);
            assert(mode == 1);
        } else {
            assert(strcmp(out, "{#000P1500T0100!#001P1600T0100!}") == 0);
            assert(mode == 3);
        }
    }
    assert(!uart_queue_pop(out, &mode, &port));

    /* F-02: a stop arriving while the 16-slot queue is full still latches in
       the receive ISR path and drops every queued motion frame. */
    for (i = 0; i < 16; i++) feed("$Car:0.05,0.05,0.05,0.05!", 1);
    assert(uart_queue_count == 16);
    feed("$DST!", 1);
    assert(latch_calls == 1);
    assert(uart_stop_pending == 1);
    assert(uart_queue_count == 0);
    assert(!uart_queue_pop(out, &mode, &port));
    return 0;
}
''')


MOTOR_PRELUDE = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
#define MOTOR_NEUTRAL_PWM 0
#define C26_FIRMWARE_BUILD_ID "c26-20261217-build6"
#define MEC_WHEEL_SCALE 1
#define MOTOR_PWM_PERIOD 2000
#define MOTOR_DEADZONE_PWM @DEADZONE@
#define MOTOR_DEADZONE_MIN_CMD @DEADZONE_MIN@
typedef enum { MOTOR_REJECT_NONE=0, MOTOR_REJECT_PARSE=1,
               MOTOR_REJECT_RANGE=2, MOTOR_REJECT_LOCKED=3 } motor_reject_t;
static u32 now_ms, irq_mask;
u32 millis(void){return now_ms;}
u32 __get_PRIMASK(void){return irq_mask;}
void __disable_irq(void){irq_mask=1;}
void __set_PRIMASK(u32 v){irq_mask=v;}
typedef struct { short CNT_RT; double RT; float TG; short PWM; } ROBOT_Wheel;
ROBOT_Wheel Wheel_A, Wheel_B, Wheel_C, Wheel_D;
int16_t motor_kp = 800;
int16_t motor_kd = 400;
static int16_t motor_pwm_out[4];
static float motor_bias_last[4];
typedef struct { int dummy; } GPIO_TypeDef;
#define GPIOA ((GPIO_TypeDef *)1)
#define GPIOC ((GPIO_TypeDef *)2)
#define TIM8 1
#define GPIO_Pin_8 8
#define GPIO_Pin_10 10
#define GPIO_Pin_11 11
#define GPIO_Pin_12 12
#define Bit_RESET 0
#define Bit_SET 1
static int ccr[4];
static int dir_by_pin[16];
void TIM_SetCompare2(int t, int v){(void)t; ccr[0]=v;}
void TIM_SetCompare4(int t, int v){(void)t; ccr[1]=v;}
void TIM_SetCompare1(int t, int v){(void)t; ccr[2]=v;}
void TIM_SetCompare3(int t, int v){(void)t; ccr[3]=v;}
void GPIO_WriteBit(GPIO_TypeDef *port, uint16_t pin, int v)
{
    (void)port;
    if (pin < 16) dir_by_pin[pin]=v;
}
void motor_init(void){}
void Encoder_Init(void){}
int16_t ENCODER_A_GetCounter(void){return 0;}
int16_t ENCODER_B_GetCounter(void){return 0;}
int16_t ENCODER_C_GetCounter(void){return 0;}
int16_t ENCODER_D_GetCounter(void){return 0;}
'''


def test_build6_deadzone_feedforward_and_neutral_latch_invariants():
    header = (ROOT / 'overrides/User/Components/y_motor/y_motor.h').read_text(encoding='utf-8')
    deadzone_match = re.search(r'#define\s+MOTOR_DEADZONE_PWM\s+(\d+)', header)
    assert deadzone_match, 'MOTOR_DEADZONE_PWM must be defined in y_motor.h'
    deadzone = int(deadzone_match.group(1))
    assert 180 <= deadzone <= 250, f'deadzone {deadzone} outside conservative range'
    period_match = re.search(r'#define\s+MOTOR_PWM_PERIOD\s+(\d+)', header)
    assert period_match and int(period_match.group(1)) == 2000
    min_cmd_match = re.search(r'#define\s+MOTOR_DEADZONE_MIN_CMD\s+(\d+)', header)
    assert min_cmd_match, 'MOTOR_DEADZONE_MIN_CMD must be defined in y_motor.h'
    min_cmd = int(min_cmd_match.group(1))
    assert 5 <= min_cmd <= 50

    driver = (ROOT / 'overrides/User/Components/y_motor/y_motor.c').read_text(encoding='utf-8')
    names = ('motor_pid_reset', 'pid_step', 'SPEED_PidCtlA', 'SPEED_PidCtlB',
             'SPEED_PidCtlC', 'SPEED_PidCtlD', 'apply_deadzone_feedforward',
             'apply_channel', 'compare_a', 'compare_b', 'compare_c', 'compare_d',
             'MOTOR_A_SetSpeed', 'MOTOR_B_SetSpeed', 'MOTOR_C_SetSpeed',
             'MOTOR_D_SetSpeed', 'MOTOR_SetNeutral')
    driver_funcs = '\n'.join(extract_function(driver, name) for name in names)
    motor_app = re.sub(r'^#include[^\n]*', '',
                       (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8'),
                       flags=re.M)
    prelude = (MOTOR_PRELUDE
               .replace('@DEADZONE@', str(deadzone))
               .replace('@DEADZONE_MIN@', str(min_cmd)))
    run_c(prelude + driver_funcs + '\n' + motor_app + r'''
int main(void){
    int i, driven;
    motor_command_watchdog_init();
    c26_latch_stop();
    assert(!c26_motion_allowed());
    for (i = 0; i < 4; i++) assert(ccr[i] == 0);
    for (i = 0; i < 16; i++) assert(dir_by_pin[i] == 0);

    /* Neutral path never receives deadzone feedforward. */
    MOTOR_SetNeutral();
    for (i = 0; i < 4; i++) assert(ccr[i] == 0);
    for (i = 0; i < 16; i++) assert(dir_by_pin[i] == 0);

    /* Non-zero commands get directional feedforward, clamped to the period. */
    MOTOR_A_SetSpeed(100);
    assert(ccr[0] == 100 + MOTOR_DEADZONE_PWM);
    assert(dir_by_pin[11] == Bit_RESET);
    MOTOR_A_SetSpeed(-100);
    assert(ccr[0] == MOTOR_PWM_PERIOD - (100 + MOTOR_DEADZONE_PWM));
    assert(dir_by_pin[11] == Bit_SET);
    MOTOR_A_SetSpeed(1900);
    assert(ccr[0] == MOTOR_PWM_PERIOD);
    assert(dir_by_pin[11] == Bit_RESET);
    MOTOR_A_SetSpeed(-1900);
    assert(ccr[0] == 0);
    assert(dir_by_pin[11] == Bit_SET);
    /* Tiny sub-threshold noise does not trigger a +-DEADZONE jump. */
    MOTOR_A_SetSpeed(5);
    assert(ccr[0] == 5);
    MOTOR_A_SetSpeed(-5);
    assert(ccr[0] == MOTOR_PWM_PERIOD - 5);
    MOTOR_A_SetSpeed(0);
    assert(ccr[0] == 0);
    assert(dir_by_pin[11] == Bit_RESET);

    /* Armed PID drives all four channels; armed zero-speed hold at rest zeroes PID+CCR (no chatter). */
    c26_arm_motion();
    motor_speed_set(0.05f, 0.05f, 0.05f, 0.05f);
    now_ms += 20;
    app_motor_run();
    assert(Wheel_A.PWM != 0);
    driven = 0;
    for (i = 0; i < 4; i++) if (ccr[i] != 0) driven++;
    assert(driven == 4);
    motor_speed_set(0.0f, 0.0f, 0.0f, 0.0f);
    now_ms += 20;
    app_motor_run();
    for (i = 0; i < 4; i++) {
        assert(motor_pwm_out[i] == 0);
        assert(ccr[i] == 0);
    }
    motor_speed_set(0.05f, 0.05f, 0.05f, 0.05f);
    now_ms += 20;
    app_motor_run();
    assert(Wheel_A.PWM != 0);
    c26_latch_stop();
    assert(!c26_motion_allowed());
    assert(Wheel_A.PWM == 0 && Wheel_B.PWM == 0 &&
           Wheel_C.PWM == 0 && Wheel_D.PWM == 0);
    for (i = 0; i < 4; i++) {
        assert(motor_pwm_out[i] == 0);
        assert(motor_bias_last[i] == 0.0f);
        assert(ccr[i] == 0);
    }
    for (i = 0; i < 16; i++) assert(dir_by_pin[i] == 0);
    now_ms += 20;
    app_motor_run();
    for (i = 0; i < 4; i++) assert(ccr[i] == 0);
    return 0;
}
''')


DIAG_HARNESS = r'''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>
typedef uint8_t u8;
typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
#define MOTOR_NEUTRAL_PWM 0
#define C26_FIRMWARE_BUILD_ID "@BUILD@"
#define MEC_WHEEL_SCALE 1
typedef enum { MOTOR_REJECT_NONE=0, MOTOR_REJECT_PARSE=1,
               MOTOR_REJECT_RANGE=2, MOTOR_REJECT_LOCKED=3 } motor_reject_t;
static u32 now_ms, irq_mask;
u32 millis(void){return now_ms;}
u32 __get_PRIMASK(void){return irq_mask;}
void __disable_irq(void){irq_mask=1;}
void __set_PRIMASK(u32 v){irq_mask=v;}
typedef struct { short CNT_RT; double RT; float TG; short PWM; } ROBOT_Wheel;
ROBOT_Wheel Wheel_A, Wheel_B, Wheel_C, Wheel_D;
void MOTOR_SetNeutral(void){}
void motor_pid_reset(void){}
void motor_init(void){}
void Encoder_Init(void){}
int16_t SPEED_PidCtlA(float t, float c){(void)t;(void)c;return 0;}
int16_t SPEED_PidCtlB(float t, float c){(void)t;(void)c;return 0;}
int16_t SPEED_PidCtlC(float t, float c){(void)t;(void)c;return 0;}
int16_t SPEED_PidCtlD(float t, float c){(void)t;(void)c;return 0;}
void MOTOR_A_SetSpeed(int16_t s){(void)s;}
void MOTOR_B_SetSpeed(int16_t s){(void)s;}
void MOTOR_C_SetSpeed(int16_t s){(void)s;}
void MOTOR_D_SetSpeed(int16_t s){(void)s;}
int16_t ENCODER_A_GetCounter(void){return 0;}
int16_t ENCODER_B_GetCounter(void){return 0;}
int16_t ENCODER_C_GetCounter(void){return 0;}
int16_t ENCODER_D_GetCounter(void){return 0;}
'''


def test_build6_id_and_c26diag_wire_format_parse():
    header = (ROOT / 'overrides/User/app_motor.h').read_text(encoding='utf-8')
    match = re.search(r'#define\s+C26_FIRMWARE_BUILD_ID\s+"([^"]+)"', header)
    assert match, 'C26_FIRMWARE_BUILD_ID must be defined in app_motor.h'
    build_id = match.group(1)
    assert build_id == 'c26-20261217-build6'

    from c26_isaac.control_link import parse_c26_diag

    motor_app = re.sub(r'^#include[^\n]*', '',
                       (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8'),
                       flags=re.M)
    source = DIAG_HARNESS.replace('@BUILD@', build_id) + motor_app + r'''
int main(void){
    char out[512];
    motor_command_watchdog_init();
    c26_arm_motion();
    motor_speed_set(0.05f, 0.05f, 0.05f, 0.05f);
    c26_diag_snapshot(out, sizeof out);
    printf("%s\n", out);
    return 0;
}
'''
    out = run_c(source).strip()
    assert out.startswith('C26DIAG ') and out.endswith('!'), out
    parsed = parse_c26_diag(out)
    assert parsed is not None, out
    assert parsed['build'] == build_id
    assert parsed['armed'] is True and parsed['locked'] is False
    assert parsed['tg_mmps'] == [50, 50, 50, 50]
