#include "y_motor/y_motor.h"

/* 电机PID控制参数 */
int16_t motor_kp = 800;
int16_t motor_kd = 400;

/* 机器人轮子数据 */
ROBOT_Wheel Wheel_A, Wheel_B, Wheel_C, Wheel_D;

/*
 * PID state is file scope (not function-static) so it can be cleared in one
 * place. The archived driver kept four separate `static` integrators, which is
 * exactly why a latched stop could keep emitting the last non-zero PWM: nothing
 * outside those functions could reset them.
 */
static int16_t motor_pwm_out[4];
static float motor_bias_last[4];

/*
 * Driver timing: TIM8 counts 0..MOTOR_PWM_PERIOD, CCR is the duty compare.
 * Duty 0 means "no drive" regardless of the direction pin.
 * MOTOR_PWM_PERIOD and MOTOR_DEADZONE_PWM live in y_motor.h so host tests see
 * the same constants the firmware compiles with.
 */

/**
 * @简  述  清除四路 PID 累计值与历史误差
 * @参  数  无
 * @返回值  无
 *
 * Must be called whenever motion is latched off, so a later re-arm starts from
 * a neutral integrator instead of resuming the previous run's output.
 */
void motor_pid_reset(void)
{
	int i;
	for (i = 0; i < 4; i++)
	{
		motor_pwm_out[i] = 0;
		motor_bias_last[i] = 0.0f;
	}
}

/**
 * @简  述  电机引脚配置函数
 */
void motor_init(void)
{
	GPIO_InitTypeDef GPIO_InitStructure;
	TIM_TimeBaseInitTypeDef TIM_Initstructure; // 定义TIM结构体
	TIM_OCInitTypeDef TIM_OCInitStructure;	   // 定义输出比较结构体

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_TIM8, ENABLE); // 打开定时器的时钟
	RCC_APB2PeriphClockCmd(RCC_APB2Periph_AFIO, ENABLE);

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA, ENABLE);
	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC, ENABLE);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_6 | GPIO_Pin_7 | GPIO_Pin_8 | GPIO_Pin_9; /* 配置 pin */
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_AF_PP;									 /* 复用输出 */
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;								 /* IO 翻转 50MHz */
	GPIO_Init(GPIOC, &GPIO_InitStructure);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_8 | GPIO_Pin_11 | GPIO_Pin_12;	  /* 配置 pin */
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_Out_PP;						  /* 推挽输出 */
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;						  /* IO 翻转 50MHz */
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_10; /* 配置 pin */
	GPIO_Init(GPIOC, &GPIO_InitStructure);

	// 设置缺省值
	TIM_OCStructInit(&TIM_OCInitStructure);

	TIM_OCInitStructure.TIM_OCMode = TIM_OCMode_PWM1;			   // 采用PWM1模式
	TIM_OCInitStructure.TIM_OutputState = TIM_OutputState_Enable;  // 配置输出使能
	TIM_OCInitStructure.TIM_OCPolarity = TIM_OCPolarity_High;	   // 比较输出极性
	TIM_OCInitStructure.TIM_Pulse = 0;

	TIM_OC1Init(TIM8, &TIM_OCInitStructure); // 输出比较初始化
	TIM_OC2Init(TIM8, &TIM_OCInitStructure); // 输出比较初始化
	TIM_OC3Init(TIM8, &TIM_OCInitStructure); // 输出比较初始化
	TIM_OC4Init(TIM8, &TIM_OCInitStructure); // 输出比较初始化

	TIM_Initstructure.TIM_ClockDivision = TIM_CKD_DIV1;		// 不分频
	TIM_Initstructure.TIM_CounterMode = TIM_CounterMode_Up; // 向上计数
	TIM_Initstructure.TIM_Period = MOTOR_PWM_PERIOD;
	TIM_Initstructure.TIM_Prescaler = 1;
	TIM_TimeBaseInit(TIM8, &TIM_Initstructure);
	TIM_Cmd(TIM8, ENABLE); // 使能时钟

	// 设置PWM输出为使能
	TIM_CtrlPWMOutputs(TIM8, ENABLE);

	/* Power-on state is neutral, never a floating compare value. */
	motor_pid_reset();
	MOTOR_SetNeutral();
}

/**
 * @简  述  电机PID控制函数（A/B/C/D 共用一个实现，槽位区分状态）
 * @参  数  slot: 0..3，spd_target/spd_current: 编码器速度
 * @返回值  电机PWM输出
 */
static int16_t pid_step(int slot, float spd_target, float spd_current)
{
	float bias;

	/* Armed zero-speed hold: once the wheel is at rest, clear residual
	   incremental PID state so deadzone feedforward never chatters or creeps. */
	if (spd_target > -1e-4f && spd_target < 1e-4f &&
		spd_current > -0.005f && spd_current < 0.005f)
	{
		motor_pwm_out[slot] = 0;
		motor_bias_last[slot] = 0.0f;
		return 0;
	}

	bias = spd_target - spd_current;

	motor_pwm_out[slot] = (int16_t)(motor_pwm_out[slot] +
									motor_kp * bias +
									motor_kd * (bias - motor_bias_last[slot]));
	motor_bias_last[slot] = bias;

	if (motor_pwm_out[slot] > MOTOR_PWM_PERIOD)
		motor_pwm_out[slot] = MOTOR_PWM_PERIOD;
	if (motor_pwm_out[slot] < -MOTOR_PWM_PERIOD)
		motor_pwm_out[slot] = -MOTOR_PWM_PERIOD;

	return motor_pwm_out[slot];
}

int16_t SPEED_PidCtlA(float spd_target, float spd_current) { return pid_step(0, spd_target, spd_current); }
int16_t SPEED_PidCtlB(float spd_target, float spd_current) { return pid_step(1, spd_target, spd_current); }
int16_t SPEED_PidCtlC(float spd_target, float spd_current) { return pid_step(2, spd_target, spd_current); }
int16_t SPEED_PidCtlD(float spd_target, float spd_current) { return pid_step(3, spd_target, spd_current); }

/*
 * Low-speed static-friction feedforward. A non-zero PID demand receives a
 * small extra duty in the commanded direction so a slow wheel breaks stiction
 * instead of stalling. Zero stays exactly zero: neutral must never be driven.
 * The compensated value is clamped to the timer period.
 */
static int16_t apply_deadzone_feedforward(int16_t speed, int16_t period)
{
	int32_t compensated = (int32_t)speed;

	if (compensated >= MOTOR_DEADZONE_MIN_CMD)
		compensated += MOTOR_DEADZONE_PWM;
	else if (compensated <= -MOTOR_DEADZONE_MIN_CMD)
		compensated -= MOTOR_DEADZONE_PWM;

	if (compensated > period)
		compensated = period;
	if (compensated < -period)
		compensated = -period;

	return (int16_t)compensated;
}

/*
 * The archived mapping was:
 *     speed >  0 : CCR = speed,        DIR = RESET
 *     speed <= 0 : CCR = PERIOD+speed, DIR = SET
 * At speed == 0 that wrote CCR = 2000, i.e. ~100% duty in the reverse
 * direction: "zero" was full power. Neutral must be an explicit branch, and it
 * is CCR = 0 so the duty is truly off whatever the direction pin holds.
 */
static void apply_channel(int16_t speed, int16_t period,
						  void (*set_compare)(int16_t), GPIO_TypeDef *port,
						  uint16_t pin)
{
	int16_t temp = apply_deadzone_feedforward(speed, period);

	if (temp > period)
		temp = period;
	if (temp < -period)
		temp = -period;

	if (temp > 0)
	{
		set_compare(temp);
		GPIO_WriteBit(port, pin, Bit_RESET);
	}
	else if (temp < 0)
	{
		set_compare((int16_t)(period + temp));
		GPIO_WriteBit(port, pin, Bit_SET);
	}
	else
	{
		/* Neutral: no drive. Direction is parked in a defined state. */
		set_compare(0);
		GPIO_WriteBit(port, pin, Bit_RESET);
	}
}

static void compare_a(int16_t v) { TIM_SetCompare2(TIM8, v); }
static void compare_b(int16_t v) { TIM_SetCompare4(TIM8, v); }
static void compare_c(int16_t v) { TIM_SetCompare1(TIM8, v); }
static void compare_d(int16_t v) { TIM_SetCompare3(TIM8, v); }

void MOTOR_A_SetSpeed(int16_t speed)
{
	apply_channel(speed, MOTOR_PWM_PERIOD, compare_a, GPIOA, GPIO_Pin_11);
}

void MOTOR_B_SetSpeed(int16_t speed)
{
	apply_channel(speed, MOTOR_PWM_PERIOD, compare_b, GPIOC, GPIO_Pin_10);
}

void MOTOR_C_SetSpeed(int16_t speed)
{
	apply_channel(speed, MOTOR_PWM_PERIOD, compare_c, GPIOA, GPIO_Pin_8);
}

void MOTOR_D_SetSpeed(int16_t speed)
{
	apply_channel(speed, MOTOR_PWM_PERIOD, compare_d, GPIOA, GPIO_Pin_12);
}

/**
 * @简  述  四路电机同时输出中性（不驱动）
 * @参  数  无
 * @返回值  无
 *
 * This is the only output path used while locked, before the first arm, and
 * after a watchdog timeout, so the PID is never consulted in those states.
 */
void MOTOR_SetNeutral(void)
{
	MOTOR_A_SetSpeed(0);
	MOTOR_B_SetSpeed(0);
	MOTOR_C_SetSpeed(0);
	MOTOR_D_SetSpeed(0);
}
