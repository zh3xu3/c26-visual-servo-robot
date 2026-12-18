"""Compile unchanged production function bodies against in-memory hardware stubs."""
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
#define SERVO_NUM 6
#define UART_BUF_SIZE 1024
#define BUS_SERVO_UART 5
#define USART_IT_RXNE 1
#define USART_FLAG_TXE 2
#define USART_FLAG_TC 3
#define DISABLE 0
#define ENABLE 1
#define RESET 0
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 0.3f
typedef struct { uint16_t aim,time,current; float increment; int bias; } pwmServo_t;
static char wire[8192];
static int wire_n;
static u32 now_ms;
static uint32_t primask;
uint32_t __get_PRIMASK(void) { return primask; }
void __disable_irq(void) { primask=1; }
void __set_PRIMASK(uint32_t p) { primask=p; }
u32 millis(void) { return now_ms; }
void USART_ITConfig(int u,int f,int e) {}
void USART_SendData(int u,char c) { assert(wire_n<8190); wire[wire_n++]=c; wire[wire_n]=0; }
int USART_GetFlagStatus(int u,int f) { return 1; }
void uart1_send_str(char *s) {}
void uart2_send_str(char *s) {}
void uart3_send_str(char *s) {}
void uart5_send_str(char *s) { while(*s) USART_SendData(5,*s++); }
void rewrite_eeprom(void) {}
void clear_wire(void) { wire_n=0; wire[0]=0; }
struct { int dj_bias_pwm[9]; } eeprom_info;
uint8_t uart_receive_num;
static int motor_stops;
void motor_emergency_stop(void) { motor_stops++; }
void c26_latch_stop(void) { motor_stops++; }
static int motion_allowed = 1; /* These legacy parser tests exercise an explicitly armed session. */
int c26_motion_allowed(void) { return motion_allowed; }
'''


class FirmwareSafetyTests(unittest.TestCase):
    def run_c(self, body):
        env = dict(os.environ)
        gcc = os.environ.get('CC', 'C:/msys64/mingw64/bin/gcc.exe')
        env['PATH'] = str(Path(gcc).parent) + os.pathsep + env.get('PATH', '')
        with tempfile.TemporaryDirectory(prefix='c26-firmware-tests-') as tmp:
            binary = Path(tmp) / 'probe.exe'
            built = subprocess.run([gcc, '-x', 'c', '-', '-std=c11', '-o', str(binary)],
                                   input=body, text=True, capture_output=True, env=env, timeout=30,
                                   creationflags=NO_WINDOW)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(binary)], text=True, capture_output=True, env=env, timeout=10,
                                 creationflags=NO_WINDOW)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)

    def servo_source(self):
        return PRELUDE + re.sub(r'^#include[^\n]*', '', (ROOT / 'y_servo.c').read_text(encoding='utf-8'), flags=re.M)

    def test_stop_emits_stop_not_zero_time_motion(self):
        self.run_c(self.servo_source() + r'''
int main(void) { pwmServo_init(); pwmServo_angle_set(0,2000,2000); clear_wire();
 pwmServo_stop_motion(0); assert(strcmp(wire,"#000PDST!")==0); return 0; }
''')

    def test_invalid_duration_rejected(self):
        self.run_c(self.servo_source() + r'''
int main(void) { pwmServo_init(); pwmServo_angle_set(0,1500,10000);
 assert(wire_n==0); pwmServo_angle_set(0,1500,-1); assert(wire_n==0); return 0; }
''')

    def test_locked_servo_rejects_position_but_accepts_stop(self):
        self.run_c(self.servo_source() + r'''
int main(void) { pwmServo_init(); motion_allowed=0;
 pwmServo_angle_set(0,1600,100); assert(wire_n==0);
 pwmServo_stop_motion(0); assert(strcmp(wire,"#000PDST!")==0); return 0; }
''')

    def test_bias_not_programmed_twice(self):
        self.run_c(self.servo_source() + r'''
int main(void) { pwmServo_init(); pwmServo_bias_set(0,50); assert(wire_n==0);
 pwmServo_angle_set(0,1500,1000); assert(strcmp(wire,"#000P1550T1000!")==0); return 0; }
''')

    def test_strict_action_parser_no_raw_forward_or_partial_execution(self):
        global_c = (ROOT / 'overrides/User/Components/y_global/y_global.c').read_text(encoding='utf-8')
        src = self.servo_source() + '\nvolatile uint16_t uart_get_ok;\n'
        src += extract_function(global_c, 'zx_uart_send_str') + '\n'
        src += extract_function(global_c, 'parse_action')
        self.run_c(src + r'''
int main(void) { pwmServo_init(); uart_receive_num=1;
 parse_action("#000P1600T1000!"); assert(strcmp(wire,"#000P1600T1000!")==0);
 clear_wire(); parse_action("#000P9999T1000!"); assert(wire_n==0);
 parse_action("#256P1500T1000!"); assert(wire_n==0);
 parse_action("#006PDST!"); assert(wire_n==0);
 parse_action("#000PSCK+050!"); assert(wire_n==0);
 assert(eeprom_info.dj_bias_pwm[0]==50);
 motion_allowed=0;
 parse_action("#000PSCK-020!"); assert(wire_n==0);
 assert(eeprom_info.dj_bias_pwm[0]==50);
 motion_allowed=1;
 clear_wire(); parse_action("#000P1500T1000!"); assert(strcmp(wire,"#000P1550T1000!")==0);
 clear_wire();
 parse_action("{#000P1600T1000!#001P9999T1000!}"); assert(wire_n==0);
 parse_action("#000P1500T0000!"); assert(wire_n==0);
 parse_action("#000P1500T1000!junk"); assert(wire_n==0);
 parse_action("#255PDST!"); assert(strcmp(wire,"#255PDST!")==0);
 return 0; }
''')

    def test_uart_queue_preserves_back_to_back_frames(self):
        text = (ROOT / 'overrides/User/Components/y_usart/y_usart.c').read_text(encoding='utf-8')
        self.assertIn('uart_queue_pop', text, 'No receive queue in firmware')
        prefix = text[:text.index('void uart1_init')]
        prefix = re.sub(r'^#include[^\n]*', '', prefix, flags=re.M)
        funcs = '\n'.join(extract_function(text, name) for name in
                          ('uart_rx_clear', 'uart_clear_all_partial_frames',
                           'uart_handle_stop_frame', 'uart_queue_reset',
                           'uart_queue_pop', 'uart_data_parse'))
        self.run_c(self.servo_source() + prefix + funcs + r'''
int main(void) { char out[1024]; unsigned char mode,port;
 uart_queue_reset(); const char *s="{#000P1500T0100!}#005P1000T0200!";
 for(int i=0;s[i];i++) uart_data_parse(s[i],1);
 assert(uart_queue_pop(out,&mode,&port)); assert(strcmp(out,"{#000P1500T0100!}")==0);
 assert(uart_queue_pop(out,&mode,&port)); assert(strcmp(out,"#005P1000T0200!")==0);
 assert(!uart_queue_pop(out,&mode,&port));
 uart_data_parse('{',1); uart_data_parse('#',2); uart_data_parse('0',2);
 now_ms=1000; uart_data_parse('$',1); uart_data_parse('D',1); uart_data_parse('S',1);
 uart_data_parse('T',1); uart_data_parse('!',1);
 /* A stop is latched in the parser (never queued), so it must NOT appear here. */
 assert(!uart_queue_pop(out,&mode,&port));
 assert(uart_stop_pending == 1);
 return 0; }
''')

    def test_uart_pop_excludes_receive_interrupt_during_copy(self):
        text = (ROOT / 'overrides/User/Components/y_usart/y_usart.c').read_text(encoding='utf-8')
        prefix = re.sub(r'^#include[^\n]*', '', text[:text.index('void uart1_init')], flags=re.M)
        funcs = '\n'.join(extract_function(text, name) for name in
                          ('uart_rx_clear', 'uart_clear_all_partial_frames',
                           'uart_handle_stop_frame', 'uart_queue_reset',
                           'uart_queue_pop', 'uart_data_parse'))
        self.run_c(self.servo_source()+prefix+r'''
void *checked_copy(void *to,const void *from,size_t n){assert(primask==1);return memcpy(to,from,n);}
#define memcpy checked_copy
'''+funcs+r'''
int main(void){char out[1024];unsigned char mode,port;uart_queue_reset();
 const char *s="$C26ARM!";for(int i=0;s[i];i++)uart_data_parse(s[i],1);
 primask=0;assert(uart_queue_pop(out,&mode,&port));assert(primask==0);
 primask=1;assert(!uart_queue_pop(out,&mode,&port));assert(primask==1);
 return 0;}
''')


if __name__ == '__main__':
    unittest.main()
