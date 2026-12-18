/****************************************************************************
 *	@功能	：	总线舵机控制 — 通过 UART5 发送 #IndexPpwmTtime! 协议
 *	@说明	：	替代原 GPIO PWM 方式，适配 C26 ZX 系列串行总线舵机
 ****************************************************************************/
#include "y_servo/y_servo.h"
#include <stdio.h>
#include <string.h>

pwmServo_t pwmServo_angle[SERVO_NUM];

/**************************************************************************
 * 总线舵机串口发送
 * 直接操作 UART5，复用 uart5_init(115200) 的配置
 **************************************************************************/
void uart_bus_servo_send_byte(char dat)
{
    USART_ITConfig(BUS_SERVO_UART, USART_IT_RXNE, DISABLE);
    USART_SendData(BUS_SERVO_UART, dat);
    while (USART_GetFlagStatus(BUS_SERVO_UART, USART_FLAG_TXE) == RESET)
        ;
    USART_ITConfig(BUS_SERVO_UART, USART_IT_RXNE, ENABLE);
}

void uart_bus_servo_send_str(char *s)
{
    USART_ITConfig(BUS_SERVO_UART, USART_IT_RXNE, DISABLE);
    while (*s)
    {
        USART_SendData(BUS_SERVO_UART, *s++);
        while (USART_GetFlagStatus(BUS_SERVO_UART, USART_FLAG_TXE) == RESET)
            ;
    }
    USART_ITConfig(BUS_SERVO_UART, USART_IT_RXNE, ENABLE);
}

/**************************************************************************
 * 舵机初始化 — 只初始化状态数组，无需 GPIO/TIM
 **************************************************************************/
void pwmServo_init(void)
{
    uint8_t i;
    for (i = 0; i < SERVO_NUM; i++)
    {
        pwmServo_angle[i].aim = 1500;
        pwmServo_angle[i].current = 1500;
        pwmServo_angle[i].increment = 0;
        pwmServo_angle[i].time = 5000;
        pwmServo_angle[i].bias = 0;
    }
}

static int clamp_pwm(int pwm)
{
    if (pwm > 2500) return 2500;
    if (pwm < 500) return 500;
    return pwm;
}

void pwmServo_record_target(uint8_t index, int aim, int time)
{
    uint8_t i;
    int pwm_with_bias;
    if (index == 255)
    {
        for (i = 0; i < SERVO_NUM; i++)
            pwmServo_record_target(i, aim, time);
        return;
    }
    if (index >= SERVO_NUM || aim < 500 || aim > 2500 || time <= 0 || time >= 10000)
        return;
    pwm_with_bias = clamp_pwm(aim + pwmServo_angle[index].bias);
    pwmServo_angle[index].aim = (uint16_t)aim;
    pwmServo_angle[index].time = (uint16_t)time;
    pwmServo_angle[index].current = (uint16_t)pwm_with_bias;
}

void pwmServo_record_stop(uint8_t index)
{
    uint8_t i;
    if (index == 255)
    {
        for (i = 0; i < SERVO_NUM; i++)
            pwmServo_record_stop(i);
        return;
    }
    if (index >= SERVO_NUM)
        return;
    pwmServo_angle[index].aim = pwmServo_angle[index].current;
    pwmServo_angle[index].time = 0;
}

/**************************************************************************
 * 设置舵机控制参数
 * 通过 UART 发送 #IndexPpwmTtime! 到总线舵机
 * index: 舵机编号 0~254 (255=广播)
 * aim:   PWM 值 500~2500
 * time:  执行时间 ms
 **************************************************************************/
void pwmServo_angle_set(uint8_t index, int aim, int time)
{
    char buf[20];
    int pwm_with_bias;

    if (!c26_motion_allowed()) return;

    if (aim > 2500 || aim < 500 || time <= 0 || time >= 10000)
        return;

    if (index == 255)
    {
        /* 广播：逐个发送 */
        uint8_t i;
        for (i = 0; i < SERVO_NUM; i++)
        {
            pwmServo_record_target(i, aim, time);
            pwm_with_bias = pwmServo_angle[i].current;

            sprintf(buf, "#%03dP%04dT%04d!", i, pwm_with_bias, time);
            uart_bus_servo_send_str(buf);
        }
        return;
    }

    if (index >= SERVO_NUM)
        return;

    pwmServo_record_target(index, aim, time);
    pwm_with_bias = pwmServo_angle[index].current;

    /* 发送命令 */
    sprintf(buf, "#%03dP%04dT%04d!", index, pwm_with_bias, time);
    uart_bus_servo_send_str(buf);
}

/**************************************************************************
 * 舵机停止 — 将目标设为当前位置
 **************************************************************************/
void pwmServo_stop_motion(uint8_t index)
{
    char buf[20];

    if (index == 255)
    {
        pwmServo_record_stop(255);
        sprintf(buf, "#255PDST!");
        uart_bus_servo_send_str(buf);
        return;
    }

    if (index >= SERVO_NUM)
        return;

    pwmServo_record_stop(index);
    sprintf(buf, "#%03dPDST!", index);
    uart_bus_servo_send_str(buf);
}

/**************************************************************************
 * 设置舵机偏差 — 发送 #IndexPSCK+bias! 到总线舵机
 **************************************************************************/
void pwmServo_bias_set(uint8_t index, int bias)
{
    if (index >= SERVO_NUM)
        return;
    if (bias > 200) bias = 200;
    if (bias < -200) bias = -200;
    pwmServo_angle[index].bias = bias;
}
