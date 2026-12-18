#include "app_uart.h"

/**
 * @函数描述: uart串口相关设备控制初始化
 * @return {*}
 */
void app_uart_init(void)
{
	uart1_init(115200); /* 连接总线设备串口 */
	uart2_init(115200); /* 连接总线设备串口 */
	uart3_init(115200); /* 连接总线设备串口 */
    uart5_init(115200); /* 连接总线设备串口 */
	uart_queue_reset();
}

/**
 * @函数描述: 循环检测串口接收到的指令
 * @return {*}
 */
void app_uart_run(void)
{
    char frame[UART_FRAME_SIZE];
    uint8_t mode;
    uint8_t uart_num;

    c26_safety_poll();

    while (uart_queue_pop(frame, &mode, &uart_num))
    {
        if (c26_safety_poll()) continue; /* Discard a frame popped before an interrupt stop. */
		memcpy(uart_receive_buf, frame, strlen(frame) + 1);
		uart_receive_num = uart_num;
		if (mode == 1)
        {
            // 命令模式
			parse_cmd(frame);
        }
		else if (mode == 2)
        {
            // 单个舵机调试
			parse_action(frame);
        }
		else if (mode == 3)
        {
            // 多路舵机调试
			parse_action(frame);
        }
		else if (mode == 4)
        {
            /* Controlled candidate firmware never accepts UART Flash/EEPROM
               action-group or boot-command writes (<...>). Discard silently. */
        }
		uart_receive_num = 0;
		uart_mode = 0;
    }	
}
