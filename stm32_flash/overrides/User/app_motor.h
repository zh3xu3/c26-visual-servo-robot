/*
 * @鏂囦欢鎻忚堪: 
 * @浣滆€? Q
 * @Date: 2023-02-13 16:09:51
 * @LastEditTime: 2023-02-15 15:02:45
 */
#ifndef _APP_MOTOR_H_
#define _APP_MOTOR_H_
#include "main.h"

#define PI					3.14159265358979f

#define PID_RATE 50 // PID棰戠巼锛?杩涘叆PID鍑芥暟鐨勯鐜?

// 鐢垫満缂栫爜鍣ㄥ垎杈ㄧ巼
#define WHEEL_RESOLUTION 1560.0f // 26鏋佺缂栫爜鍣ㄥ垎杈ㄧ巼,寮€鍏抽湇灏旓細13*4*30锛堝噺閫熸瘮锛? 1560

// 灏忚溅鍙傛暟
#define MEC_WHEEL_BASE 0.205f													// 杞窛锛屽乏鍙宠疆鐨勮窛绂?
#define MEC_ACLE_BASE 0.225f													// 杞磋窛锛屽墠鍚庤疆鐨勮窛绂?
#define MEC_WHEEL_DIAMETER 0.08f												// 杞瓙鐩村緞
#define MEC_WHEEL_SCALE (PI * MEC_WHEEL_DIAMETER * PID_RATE / WHEEL_RESOLUTION) // 杞瓙閫熷害m/s涓庣紪鐮佸櫒杞崲绯绘暟

// 鏈哄櫒浜洪€熷害闄愬埗
#define R_VX_LIMIT 1500 // X杞撮€熷害闄愬€?m/s*1000
#define R_VY_LIMIT 1200 // Y杞撮€熷害闄愬€?m/s*1000
#define R_VW_LIMIT 6280 // W鏃嬭浆瑙掗€熷害闄愬€?rad/s*1000
#define MOTOR_COMMAND_TIMEOUT_MS 500U
/* 鍗忚宸ョ▼涓婇檺锛涢潪宸插畨瑁呯‖浠跺畨鍏ㄩ€熷害 */
#define MOTOR_MAX_SPEED_MPS (R_VX_LIMIT / 1000.0f)
/*
 * Verified neutral output. The R2 driver mapped logic zero to CCR = period
 * (~100% duty); the fixed driver writes CCR = 0 for neutral. The firmware loop
 * therefore applies MOTOR_SetNeutral() rather than a magic number.
 */
#define MOTOR_NEUTRAL_PWM 0
/* Reported by $C26DIAG so an image can be traced to its sources. */
#ifndef C26_FIRMWARE_BUILD_ID
#define C26_FIRMWARE_BUILD_ID "c26-20261217-build6"
#endif

void app_motor_init(void);
void app_motor_run(void);

/* D-01 read-only diagnostics: why the last `$Car:` frame did or did not land. */
typedef enum
{
    MOTOR_REJECT_NONE = 0,
    MOTOR_REJECT_PARSE = 1,
    MOTOR_REJECT_RANGE = 2,
    MOTOR_REJECT_LOCKED = 3
} motor_reject_t;

void c26_diag_frame_result(u8 state, u8 reason);
char *c26_diag_reply(const char *cmd);
void c26_diag_snapshot(char *out, unsigned int size);
/* Sample the encoders in every control period, armed or not. */
void c26_sample_encoders(void);

void motor_speed_set(float A,float B,float C,float D);
void motor_command_watchdog_init(void);
void motor_command_watchdog_kick(void);
int motor_command_watchdog_expired(void);
int motor_speed_command_valid(float A, float B, float C, float D);
int c26_motion_allowed(void);
void c26_latch_stop(void);
void c26_request_stop(void);
int c26_take_stop_pending(void);
void c26_arm_motion(void);
int c26_safety_poll(void);
#endif
