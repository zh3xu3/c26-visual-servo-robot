"""Execute production firmware functions with non-hardware C stubs."""
from pathlib import Path
import re

from stm32_flash import test_firmware_safety as support

extract_function = support.extract_function

ROOT=Path(__file__).parent


def source():
    motor=(ROOT/'overrides/User/app_motor.c').read_text(encoding='utf-8')
    glob=(ROOT/'overrides/User/Components/y_global/y_global.c').read_text(encoding='utf-8')
    assert 'c26_control_command' in glob, 'missing strict command and stop gate'
    motor=re.sub(r'^#include[^\n]*','',motor,flags=re.M)
    prefix=r'''
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
typedef uint8_t u8; typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
#define MOTOR_NEUTRAL_PWM 0
#define C26_FIRMWARE_BUILD_ID "test"
#define MEC_WHEEL_SCALE 1
typedef enum {
    MOTOR_REJECT_NONE = 0, MOTOR_REJECT_PARSE = 1,
    MOTOR_REJECT_RANGE = 2, MOTOR_REJECT_LOCKED = 3
} motor_reject_t;
static u32 now_ms, irq;
u32 millis(void){return now_ms;}
u32 __get_PRIMASK(void){return irq;} void __disable_irq(void){irq=1;}
void __set_PRIMASK(u32 value){irq=value;}
struct { float TG,RT,PWM; } Wheel_A,Wheel_B,Wheel_C,Wheel_D;
void motor_init(void){} void Encoder_Init(void){}
/* Output is recorded, never discarded: a test must be able to see non-neutral
   drive escaping a locked controller. */
static int neutral_writes, pid_resets, drive_calls;
static int16_t drive_last;
void MOTOR_SetNeutral(void){neutral_writes++;drive_last=0;}
void motor_pid_reset(void){pid_resets++;}
#define ENCODER_A_GetCounter() 0
#define ENCODER_B_GetCounter() 0
#define ENCODER_C_GetCounter() 0
#define ENCODER_D_GetCounter() 0
#define SPEED_PidCtlA(a,b) 0
#define SPEED_PidCtlB(a,b) 0
#define SPEED_PidCtlC(a,b) 0
#define SPEED_PidCtlD(a,b) 0
#define MOTOR_A_SetSpeed(a) do{drive_calls++;drive_last=(int16_t)(a);}while(0)
#define MOTOR_B_SetSpeed(a) do{drive_calls++;drive_last=(int16_t)(a);}while(0)
#define MOTOR_C_SetSpeed(a) do{drive_calls++;drive_last=(int16_t)(a);}while(0)
#define MOTOR_D_SetSpeed(a) do{drive_calls++;drive_last=(int16_t)(a);}while(0)
static int stop_requests_from_isr;
static uint8_t stop_request_port;
uint8_t uart_take_stop_request_with_port(uint8_t *port_out){uint8_t p=stop_requests_from_isr;if(p&&port_out)*port_out=stop_request_port;stop_requests_from_isr=0;return p;}
uint8_t uart_take_stop_request(void){return uart_take_stop_request_with_port(NULL);}
uint8_t uart_stop_request_port(void){return stop_request_port;}
static int group_do_ok,AI_mode,do_group_cnt,group_num_cnt,do_start_index;
static int group_num_start,group_num_end,mv_mode,queue_clears,servo_stops;
static u32 action_time; static uint8_t uart_receive_num;
static char reply[128];
void uart_queue_reset(void){queue_clears++;}
void pwmServo_stop_motion(uint8_t n){assert(n==255);servo_stops++;}
void uart1_send_str(char *s){strcpy(reply,s);}
void uart2_send_str(char *s){strcpy(reply,s);}
void uart3_send_str(char *s){strcpy(reply,s);}
void uart5_send_str(char *s){strcpy(reply,s);}
'''
    return prefix+motor+'\n'+'\n'.join(extract_function(glob,n) for n in (
        'c26_reply','c26_cancel_actions','c26_safety_poll','c26_parse_wheels','c26_control_command'))


def run(body):
    support.FirmwareSafetyTests('test_invalid_duration_rejected').run_c(source()+body)


def test_metric_parser_rejects_partial_nonfinite_extra_and_overlimit_without_kick():
    run(r'''
int main(void){
 motor_command_watchdog_init(); c26_control_command("$C26ARM!");
 assert(c26_motion_allowed());assert(strcmp(reply,"@C26:ARMED:1!")==0);
 assert(c26_control_command("$Car:0.1,-0.1,0,0.1!"));
 assert(fabsf(Wheel_A.TG-.1f)<.00001f && Wheel_B.TG<0);
 u32 before=motor_command_last_ms;
 const char *bad[]={"$Car:0.2!","$Car:0.2,0,0!","$Car:0,0,0,0,1!",
 "$Car:nan,0,0,0!","$Car:inf,0,0,0!","$Car:1.6,0,0,0!",
 "$Car:0,0,0,0!junk","$Car:0,0,0,0junk!"};
 for(int i=0;i<8;i++){now_ms++;c26_control_command((char*)bad[i]);
 assert(motor_command_last_ms==before);assert(fabsf(Wheel_A.TG-.1f)<.00001f);}
 return 0;}
''')


def test_boot_stop_watchdog_and_explicit_rearm_cancel_old_actions():
    run(r'''
int main(void){
 motor_command_watchdog_init();assert(!c26_motion_allowed());
 motor_speed_set(.1,.1,.1,.1);assert(Wheel_A.TG==0);
 assert(c26_control_command("$DJR!"));assert(!c26_motion_allowed());
 c26_control_command("$C26ARM!");motor_speed_set(.1,.1,.1,.1);
 now_ms=501;app_motor_run();assert(!c26_motion_allowed());assert(Wheel_A.TG==0);
 group_do_ok=0;AI_mode=2;do_group_cnt=99;mv_mode=4;
 c26_safety_poll();assert(group_do_ok==1 && AI_mode==255 && do_group_cnt==0 && mv_mode==0);
 assert(servo_stops==1 && queue_clears>0);
 c26_control_command("$Car:0.1,0.1,0.1,0.1!");assert(Wheel_A.TG==0);
 const char *stops[]={"$DST!","$SMART_STOP!","$TZ!"};
 for(int i=0;i<3;i++){c26_control_command("$C26ARM!");
 motor_speed_set(.1,.1,.1,.1);c26_control_command((char*)stops[i]);
 assert(!c26_motion_allowed() && Wheel_A.TG==0);}
 c26_control_command("$C26ARM!");assert(c26_motion_allowed() && Wheel_A.TG==0);
 return 0;}
''')


def test_unknown_and_embedded_legacy_commands_cannot_bypass_exact_dispatch():
    run(r'''
int main(void){motor_command_watchdog_init();c26_control_command("$C26ARM!");
 const char *bad[]={"$junk$DST!","$C26ARM!junk","$DJR!","$DGT:0-5,99!","$ZYBZ!"};
 for(int i=0;i<5;i++){assert(c26_control_command((char*)bad[i]));
 assert(c26_motion_allowed());assert(Wheel_A.TG==0);}
 return 0;}
''')


def test_eeprom_precommand_never_runs_on_startup():
    from stm32_flash.test_parameter_init import run_c
    run_c(r'''
int main(void){eeprom_info.version=VERSION;
 eeprom_info.pre_cmd[0]='$';eeprom_info.pre_cmd[128]=FLAG_VERIFY;
 parameter_init();return 0;}
''')


def test_stop_discards_real_uart_queue_and_partial_frame_before_rearm():
    text=(ROOT/'overrides/User/Components/y_usart/y_usart.c').read_text(encoding='utf-8')
    prefix=re.sub(r'^#include[^\n]*','',text[:text.index('void uart1_init')],flags=re.M)
    funcs='\n'.join(extract_function(text,n) for n in
                    ('uart_rx_clear','uart_clear_all_partial_frames',
                     'uart_handle_stop_frame','uart_queue_reset','uart_queue_pop',
                     'uart_data_parse'))
    base=source().replace('void uart_queue_reset(void){queue_clears++;}',
        '#define UART_BUF_SIZE 1024\n'+prefix+funcs)
    # The real UART code now owns the stop latch; drop the stubs from the prelude.
    base=base.replace('uint8_t uart_take_stop_request_with_port(uint8_t *port_out){'
                      'uint8_t p=stop_requests_from_isr;if(p&&port_out)*port_out=stop_request_port;'
                      'stop_requests_from_isr=0;return p;}','')
    base=base.replace('uint8_t uart_take_stop_request(void){return uart_take_stop_request_with_port(NULL);}','')
    base=base.replace('uint8_t uart_stop_request_port(void){return stop_request_port;}','')
    app=(ROOT/'overrides/User/app_uart.c').read_text(encoding='utf-8')
    base+='''
void parse_cmd(char *s){c26_control_command(s);}
static int unexpected_actions;
void parse_action(char *s){unexpected_actions++;}
void save_action(char *s){unexpected_actions++;}
'''+extract_function(app,'app_uart_run')
    support.FirmwareSafetyTests('test_invalid_duration_rejected').run_c(base+r'''
void feed(char *s){for(int i=0;s[i];i++)uart_data_parse(s[i],1);}
int main(void){
 motor_command_watchdog_init();uart_queue_reset();
 feed("$C26ARM!");app_uart_run();assert(c26_motion_allowed());
 feed("$DST!$C26ARM!$Car:0.1,0.1,0.1,0.1!{#000P1600T0100!");
 app_uart_run();assert(!c26_motion_allowed() && Wheel_A.TG==0);
 assert(unexpected_actions==0 && uart_queue_count==0);
 feed("}");app_uart_run();assert(unexpected_actions==0);
 feed("$C26ARM!");app_uart_run();assert(c26_motion_allowed() && Wheel_A.TG==0);
 feed("$Car:0.1,0.1,0.1,0.1!");app_uart_run();assert(Wheel_A.TG>.09f);
 now_ms=501;app_motor_run();feed("$C26ARM!");app_uart_run();
 assert(!c26_motion_allowed() && Wheel_A.TG==0);
 return 0;}
''')


def test_controlled_main_has_no_local_scheduler_that_can_refresh_host_watchdog():
    main=(ROOT/'overrides/User/main.c').read_bytes().decode('latin1')
    body=extract_function(main,'main')
    for scheduler in ('app_ps2_run();','app_sensor_run();','app_action_run();'):
        assert scheduler not in body, 'legacy scheduler bypasses exclusive host ownership: '+scheduler
