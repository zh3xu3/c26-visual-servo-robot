#ifndef _Y_SERVO_H_
#define _Y_SERVO_H_
#include "main.h"

/* 总线舵机使用的串口，UART5 (PC12=TX, PD2=RX) */
#define BUS_SERVO_UART  UART5

#define SERVO_NUM 6 /* 舵机数量 */

typedef struct
{
    uint16_t aim;      // 目标 PWM
    uint16_t time;     // 执行时间 ms
    uint16_t current;  // Last commanded PWM including bias; NOT measured position
    float increment;   // 增量
    int bias;          // 偏差
} pwmServo_t;

extern pwmServo_t pwmServo_angle[SERVO_NUM];

/******* 相关函数声明 *******/
void pwmServo_init(void);                            /* 舵机初始化 */
void pwmServo_angle_set(uint8_t index, int aim, int time); /* 设置舵机参数 */
void pwmServo_stop_motion(uint8_t index);             /* 舵机运动停止 */
void pwmServo_bias_set(uint8_t index, int bias);      /* 设置舵机偏差 */
void pwmServo_record_target(uint8_t index, int aim, int time);
void pwmServo_record_stop(uint8_t index);

/* 总线舵机串口发送 */
void uart_bus_servo_send_byte(char dat);
void uart_bus_servo_send_str(char *s);

#endif
