/* Define to prevent recursive inclusion -------------------------------------*/
#ifndef __Y_MOTOR_H
#define __Y_MOTOR_H

/* Includes ------------------------------------------------------------------*/
#include "main.h"

// 机器人轮子速度数据结构体
typedef struct
{
	short CNT_RT;
	double RT; // 车轮实时速度，单位m/s
	float TG;  // 车轮目标速度，单位m/s
	short PWM; // 车轮PWM控制速度
} ROBOT_Wheel;

extern ROBOT_Wheel Wheel_A, Wheel_B, Wheel_C, Wheel_D;

/*
 * TIM8 counts 0..MOTOR_PWM_PERIOD and the compare register is the duty.
 * MOTOR_DEADZONE_PWM is a conservative low-speed static-friction feedforward
 * added only to non-zero commands (see apply_channel); zero stays neutral.
 */
#define MOTOR_PWM_PERIOD 2000
#ifndef MOTOR_DEADZONE_PWM
#define MOTOR_DEADZONE_PWM 200
#endif
#ifndef MOTOR_DEADZONE_MIN_CMD
#define MOTOR_DEADZONE_MIN_CMD 15
#endif

void motor_init(void); /* 电机控制引脚配置 */

/* Clear all four PID integrators and their history (used on every latch). */
void motor_pid_reset(void);

/* Drive all four channels to the verified neutral (no duty). */
void MOTOR_SetNeutral(void);

// 电机PID闭环速度控制函数
int16_t SPEED_PidCtlA(float spd_target, float spd_current); // PID控制函数，电机A
int16_t SPEED_PidCtlB(float spd_target, float spd_current); // PID控制函数，电机B
int16_t SPEED_PidCtlC(float spd_target, float spd_current); // PID控制函数，电机C
int16_t SPEED_PidCtlD(float spd_target, float spd_current); // PID控制函数，电机D

void MOTOR_A_SetSpeed(int16_t speed); // 电机A控制
void MOTOR_B_SetSpeed(int16_t speed); // 电机B控制
void MOTOR_C_SetSpeed(int16_t speed); // 电机C控制
void MOTOR_D_SetSpeed(int16_t speed); // 电机D控制

#endif
