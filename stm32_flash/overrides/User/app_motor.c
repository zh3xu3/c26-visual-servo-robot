#include "app_motor.h"

/*
 * Safety model (F-01 / F-02 of STM32_MOTOR_FIRMWARE_REVIEW_20261123):
 *
 *   locked / not yet armed  -> motor loop applies the verified neutral output
 *                              and never runs the PID;
 *   a latch clears all four PID integrators;
 *   a stop request is registered from the receive interrupt (see y_usart.c)
 *   so a full queue cannot swallow it;
 *   a re-arm keeps every target at zero until a new `$Car:` frame arrives.
 */
static volatile u32 motor_command_last_ms;
static volatile u8 motor_command_seen;
static volatile u8 c26_armed;
static volatile u8 c26_stop_pending;

/* D-01 diagnostics: last wheel frame outcome, readable but never writable. */
static volatile u8 diag_last_frame_state;     /* 0 none, 1 committed, 2 rejected */
static volatile u8 diag_last_reject_reason;   /* motor_reject_t */
static volatile u32 diag_last_frame_ms;
static volatile u32 diag_committed_frames;

#define DIAG_FRAME_NONE 0
#define DIAG_FRAME_COMMITTED 1
#define DIAG_FRAME_REJECTED 2

void c26_diag_frame_result(u8 state, u8 reason)
{
    diag_last_frame_state = state;
    diag_last_reject_reason = reason;
    diag_last_frame_ms = millis();
    if (state == DIAG_FRAME_COMMITTED)
        diag_committed_frames++;
}

/* Keep an invalid frame from being counted as "nothing ever arrived". */
void c26_diag_frame_invalid(u8 reason)
{
    c26_diag_frame_result(DIAG_FRAME_REJECTED, reason);
}

/*
 * Measured wheel speed in mm/s, refreshed by the control loop in EVERY state.
 *
 * The archived loop only read the encoders inside the armed branch, so a locked
 * controller reported whatever it last saw — stale, not live. Wheel speed is the
 * one signal that can show a locked chassis is still rolling, so it must keep
 * updating while locked.
 *
 * The encoders are read exactly ONCE per control period, here, and the result
 * is published for both the diagnostic snapshot and the PID. Each
 * ENCODER_x_GetCounter() clears its timer, so a second read in the same period
 * would see zero and lose the counts the PID needs.
 */
static volatile short diag_rt_mmps[4];

void c26_sample_encoders(void)
{
    Wheel_A.RT = (float)(ENCODER_A_GetCounter() * MEC_WHEEL_SCALE);
    Wheel_B.RT = (float)(ENCODER_B_GetCounter() * MEC_WHEEL_SCALE);
    Wheel_C.RT = (float)(ENCODER_C_GetCounter() * MEC_WHEEL_SCALE);
    Wheel_D.RT = (float)(ENCODER_D_GetCounter() * MEC_WHEEL_SCALE);

    diag_rt_mmps[0] = (short)(Wheel_A.RT * 1000.0f);
    diag_rt_mmps[1] = (short)(Wheel_B.RT * 1000.0f);
    diag_rt_mmps[2] = (short)(Wheel_C.RT * 1000.0f);
    diag_rt_mmps[3] = (short)(Wheel_D.RT * 1000.0f);
}

int c26_motion_allowed(void)
{
    return c26_armed != 0;
}

/*
 * Latch the controller into the safe state. This must NOT set the pending
 * flag: `c26_safety_poll()` calls it *after* consuming a request, and a latch
 * that re-requests itself would swallow the next arm frame forever.
 */
void c26_latch_stop(void)
{
    u32 saved = __get_PRIMASK();
    __disable_irq();
    c26_armed = 0;
    Wheel_A.TG = Wheel_B.TG = Wheel_C.TG = Wheel_D.TG = 0;
    Wheel_A.PWM = Wheel_B.PWM = Wheel_C.PWM = Wheel_D.PWM = 0;
    motor_pid_reset();
    MOTOR_SetNeutral();
    __set_PRIMASK(saved);
}

/* Ask the foreground poll to run the one-shot heavy stop path. */
void c26_request_stop(void)
{
    c26_stop_pending = 1;
}

int c26_take_stop_pending(void)
{
    u32 saved = __get_PRIMASK();
    int pending;
    __disable_irq();
    pending = c26_stop_pending;
    c26_stop_pending = 0;
    __set_PRIMASK(saved);
    return pending;
}

void c26_arm_motion(void)
{
    u32 saved = __get_PRIMASK();
    __disable_irq();
    Wheel_A.TG = Wheel_B.TG = Wheel_C.TG = Wheel_D.TG = 0;
    Wheel_A.PWM = Wheel_B.PWM = Wheel_C.PWM = Wheel_D.PWM = 0;
    motor_pid_reset();
    motor_command_last_ms = millis();
    motor_command_seen = 1;
    c26_armed = 1;
    __set_PRIMASK(saved);
}

void motor_command_watchdog_init(void)
{
    motor_command_last_ms = millis();
    motor_command_seen = 0;
    c26_armed = 0;
    c26_stop_pending = 0;
    motor_pid_reset();
}

void motor_command_watchdog_kick(void)
{
    motor_command_last_ms = millis();
    motor_command_seen = 1;
}

int motor_command_watchdog_expired(void)
{
    return (motor_command_seen == 0) ||
           ((u32)(millis() - motor_command_last_ms) > MOTOR_COMMAND_TIMEOUT_MS);
}

int motor_speed_command_valid(float A, float B, float C, float D)
{
    return isfinite(A) && isfinite(B) && isfinite(C) && isfinite(D) &&
           fabsf(A) <= MOTOR_MAX_SPEED_MPS && fabsf(B) <= MOTOR_MAX_SPEED_MPS &&
           fabsf(C) <= MOTOR_MAX_SPEED_MPS && fabsf(D) <= MOTOR_MAX_SPEED_MPS;
}

/**
 * @简  述  设置 A B C D轮子的速度，单位m/s
 * @参  数  A B C D轮子的速度
 * @返回值  无
 */
void motor_speed_set(float A,float B,float C,float D)
{
    u32 saved;
	if (!motor_speed_command_valid(A, B, C, D))
	{
		c26_diag_frame_result(DIAG_FRAME_REJECTED, MOTOR_REJECT_RANGE);
		return;
	}
    saved = __get_PRIMASK();
    __disable_irq();
    if (!c26_motion_allowed())
    {
        __set_PRIMASK(saved);
        c26_diag_frame_result(DIAG_FRAME_REJECTED, MOTOR_REJECT_LOCKED);
        return;
    }
	motor_command_watchdog_kick();
	// 由机器人目标速度计算电机轮子速度（m/s）
	Wheel_A.TG = A;
	Wheel_C.TG = C;
	Wheel_B.TG = B;
	Wheel_D.TG = D;
    __set_PRIMASK(saved);
    c26_diag_frame_result(DIAG_FRAME_COMMITTED, MOTOR_REJECT_NONE);
}


/* 初始化电机相关 */
void app_motor_init(void)
{
    motor_init();
    motor_command_watchdog_init();
    MOTOR_SetNeutral();
	Encoder_Init();
}

/* 电机运行函数 */
void app_motor_run(void)
{
	/*
	 * Sample the encoders first, unconditionally: measured speed must keep
	 * updating while locked so a rolling chassis is visible. Exactly one read
	 * per period — see c26_sample_encoders().
	 */
	c26_sample_encoders();

	/*
	 * Any state other than an explicitly armed session applies the neutral
	 * output directly. Running the PID here is what let a stopped controller
	 * keep emitting the last non-zero command for several control periods.
	 */
	if (!c26_motion_allowed() || motor_command_watchdog_expired())
	{
		/* Timeout is a one-shot latch: it also asks the poll to run the
		   heavy stop path (servo stop + cancel actions). */
		if (c26_motion_allowed())
		{
			c26_latch_stop();
			c26_request_stop();
		}
		Wheel_A.PWM = Wheel_B.PWM = Wheel_C.PWM = Wheel_D.PWM = 0;
		MOTOR_SetNeutral();
		return;
	}

    // 利用PID算法计算电机PWM值
    Wheel_A.PWM = SPEED_PidCtlA(-Wheel_A.TG, Wheel_A.RT); // L1
    Wheel_B.PWM = SPEED_PidCtlB(Wheel_B.TG, Wheel_B.RT); // R1
    Wheel_C.PWM = SPEED_PidCtlC(-Wheel_C.TG, Wheel_C.RT); // L2
    Wheel_D.PWM = SPEED_PidCtlD(Wheel_D.TG, Wheel_D.RT); // R2

    // 设置电机PWM值
    MOTOR_A_SetSpeed(-Wheel_A.PWM);
    MOTOR_B_SetSpeed(-Wheel_B.PWM);
    MOTOR_C_SetSpeed(-Wheel_C.PWM);
    MOTOR_D_SetSpeed(-Wheel_D.PWM);
}

/*
 * D-01: read-only status. Every field is copied under the interrupt mask so the
 * snapshot is self-consistent, and nothing here writes a target, arms motion or
 * kicks the watchdog — a query must not extend a stopped controller's life.
 *
 * The reply MUST end with '!' like every other frame in this protocol: the host
 * framer (MotionLink) splits the stream on '!', so an unterminated reply would
 * merge into the next frame and desynchronise the link.
 */
void c26_diag_snapshot(char *out, unsigned int size)
{
    u32 saved = __get_PRIMASK();
    float ta, tb, tc, td;
    short pa, pb, pc, pd;
    short ra, rb, rc, rd;
    u8 armed, state, reason;
    int expired;
    u32 age_ms, committed;
    __disable_irq();
    ta = Wheel_A.TG; tb = Wheel_B.TG; tc = Wheel_C.TG; td = Wheel_D.TG;
    pa = Wheel_A.PWM; pb = Wheel_B.PWM; pc = Wheel_C.PWM; pd = Wheel_D.PWM;
    ra = diag_rt_mmps[0]; rb = diag_rt_mmps[1];
    rc = diag_rt_mmps[2]; rd = diag_rt_mmps[3];
    armed = c26_armed;
    expired = motor_command_watchdog_expired();
    state = diag_last_frame_state;
    reason = diag_last_reject_reason;
    age_ms = (u32)(millis() - diag_last_frame_ms);
    committed = diag_committed_frames;
    __set_PRIMASK(saved);

    (void)snprintf(out, size,
                   "C26DIAG build=%s armed=%d locked=%d timeout=%d "
                   "last=%d reason=%d age_ms=%lu commits=%lu "
                   "tg_mmps=%d,%d,%d,%d rt_mmps=%d,%d,%d,%d "
                   "pwm=%d,%d,%d,%d!",
                   C26_FIRMWARE_BUILD_ID,
                   (int)armed, (int)(armed == 0),
                   expired,
                   (int)state, (int)reason,
                   (unsigned long)age_ms,
                   (unsigned long)committed,
                   /* Integer units: newlib-nano printf has no %f unless the
                      float formatter is linked in, which is ~7 KB. Reporting
                      mm/s is exact enough and cannot silently print empty. */
                   (int)(ta * 1000.0f), (int)(tb * 1000.0f),
                   (int)(tc * 1000.0f), (int)(td * 1000.0f),
                   /* Measured speed comes from diag_rt_mmps, refreshed by the
                      control loop in every state (see above). */
                   (int)ra, (int)rb, (int)rc, (int)rd,
                   (int)pa, (int)pb, (int)pc, (int)pd);
}

char *c26_diag_reply(const char *cmd)
{
    static char diag[512];
    if (cmd != NULL && strncmp(cmd, "$C26DIAG", 8) != 0)
    {
        strncpy(diag, "@C26:DIAG-REJECT!", sizeof(diag) - 1);
        diag[sizeof(diag) - 1] = '\0';
        return diag;
    }
    c26_diag_snapshot(diag, sizeof(diag));
    return diag;
}
