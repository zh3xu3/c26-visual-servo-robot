"""Legacy EEPROM marker slot must stay independent from command channels."""
from pathlib import Path
import re

import stm32_flash.test_firmware_safety as support


def startup_source():
    source = (Path(__file__).parent / 'overrides/User/main.c').read_bytes().decode('latin1')
    function = support.extract_function(source, 'parameter_init')
    function = re.sub(r'/\*.*?\*/|//[^\n]*', '', function, flags=re.S)
    return r'''
#include <stdint.h>
#include <assert.h>
typedef uint8_t u8;
#define SERVO_NUM 6
#define EEPROM_SERVO_SLOTS 8
#define PRE_CMD_SIZE 128
#define FLAG_VERIFY 0x25
#define VERSION 20230629
#define W25Q64_INFO_ADDR_SAVE_STR 0
struct { uint32_t version, dj_record_num; char pre_cmd[129]; int dj_bias_pwm[9]; } eeprom_info;
static int applied[6], calls;
void delay_ms(int n) {}
void w25x_read(u8 *p, unsigned int addr, unsigned int size) {}
void pwmServo_bias_set(uint8_t index, int value) { assert(index < 6); applied[index]=value; calls++; }
void parse_cmd(char *s) { assert(0); }
''' + function


def run_c(main):
    case = support.FirmwareSafetyTests('test_invalid_duration_rejected')
    case.run_c(startup_source() + main)


def test_valid_legacy_calibration_is_not_cleared_when_reserved_slot_six_differs():
    run_c(r'''
int main(void) {
    eeprom_info.version=VERSION;
    for (int i=0;i<6;i++) eeprom_info.dj_bias_pwm[i]=10*(i+1);
    eeprom_info.dj_bias_pwm[6]=123; eeprom_info.dj_bias_pwm[7]=456;
    eeprom_info.dj_bias_pwm[8]=FLAG_VERIFY;
    parameter_init();
    assert(calls==6);
    for (int i=0;i<6;i++) { assert(eeprom_info.dj_bias_pwm[i]==10*(i+1)); assert(applied[i]==10*(i+1)); }
    assert(eeprom_info.dj_bias_pwm[6]==123 && eeprom_info.dj_bias_pwm[7]==456);
    assert(eeprom_info.dj_bias_pwm[8]==FLAG_VERIFY);
    return 0;
}
''')


def test_invalid_legacy_marker_is_not_accepted_from_reserved_slot_six():
    run_c(r'''
int main(void) {
    eeprom_info.version=VERSION;
    for (int i=0;i<6;i++) eeprom_info.dj_bias_pwm[i]=10*(i+1);
    eeprom_info.dj_bias_pwm[6]=FLAG_VERIFY; eeprom_info.dj_bias_pwm[8]=0;
    parameter_init();
    assert(calls==6);
    for (int i=0;i<6;i++) { assert(eeprom_info.dj_bias_pwm[i]==0); assert(applied[i]==0); }
    assert(eeprom_info.dj_bias_pwm[6]==FLAG_VERIFY);
    assert(eeprom_info.dj_bias_pwm[8]==FLAG_VERIFY);
    return 0;
}
''')
