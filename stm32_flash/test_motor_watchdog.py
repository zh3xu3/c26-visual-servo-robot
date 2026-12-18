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
    start = masked.index('{', match.start()) + 1
    depth = 1
    while depth:
        depth += (masked[start] == '{') - (masked[start] == '}')
        start += 1
    return text[match.start():start]


PRELUDE = r'''
#include <stdint.h>
#include <assert.h>
#include <math.h>
typedef uint32_t u32;
#define MOTOR_COMMAND_TIMEOUT_MS 500U
#define MOTOR_MAX_SPEED_MPS 1.5f
static u32 now_ms;
u32 millis(void) { return now_ms; }
'''


class MotorWatchdogTests(unittest.TestCase):
    def test_requires_fresh_command_and_kick(self):
        text = (ROOT / 'overrides/User/app_motor.c').read_text(encoding='utf-8')
        src = PRELUDE + r'''
typedef uint8_t u8;
static volatile u32 motor_command_last_ms;
static volatile u8 motor_command_seen;
static volatile u8 c26_armed;
static volatile u8 c26_stop_pending;
/* The watchdog functions now also clear state; the stubs record that. */
static int pid_resets;
void motor_pid_reset(void) { pid_resets++; }
''' + '\n'.join(extract_function(text, name) for name in (
            'motor_command_watchdog_init', 'motor_command_watchdog_kick',
            'motor_command_watchdog_expired', 'motor_speed_command_valid'))
        src += r'''
int main(void) {
    motor_command_watchdog_init();
    assert(motor_command_watchdog_expired());
    now_ms = 499; assert(motor_command_watchdog_expired());
    motor_command_watchdog_kick();
    assert(!motor_command_watchdog_expired());
    now_ms = 1000; assert(motor_command_watchdog_expired());
    assert(motor_speed_command_valid(0.3f, -0.3f, 0.0f, 0.3f));
    assert(!motor_speed_command_valid(NAN, 0.0f, 0.0f, 0.0f));
    assert(!motor_speed_command_valid(1.6f, 0.0f, 0.0f, 0.0f));
    return 0;
}
'''
        with tempfile.TemporaryDirectory(prefix='c26-watchdog-') as tmp:
            cc = os.environ.get('CC', 'C:/msys64/mingw64/bin/gcc.exe')
            env = dict(os.environ)
            env['PATH'] = str(Path(cc).parent) + os.pathsep + env.get('PATH', '')
            binary = Path(tmp) / 'watchdog.exe'
            built = subprocess.run([cc, '-x', 'c', '-', '-std=c11', '-o', str(binary)],
                                   input=src, text=True, capture_output=True, timeout=30,
                                   creationflags=NO_WINDOW, env=env)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            ran = subprocess.run([str(binary)], capture_output=True, timeout=10,
                                 creationflags=NO_WINDOW, env=env)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)


if __name__ == '__main__':
    unittest.main()
