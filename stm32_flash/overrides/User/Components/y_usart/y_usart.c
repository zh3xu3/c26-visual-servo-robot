/****************************************************************************
 *	@笔者	：	Q
 *	@日期	：	2023年2月8日
 *	@所属	：	杭州友辉科技
 *	@功能	：	存放usart串口相关的函数
 *	@函数列表:
 *	1.	uart1_init(u32 baud) -- 初始化串口1
 *	2.	uart3_init(u32 baud) -- 初始化串口3
 *	3.	uart1_send_byte(char dat) -- 串口1发送字节
 *	4.	uart3_send_byte(char dat) -- 串口3发送字节
 *	5.	uart1_send_str(char *s) -- 串口1发送字符串
 *	6.	uart3_send_str(char *s) -- 串口3发送字符串
 ****************************************************************************/

#include "y_usart/y_usart.h"

char uart_receive_buf[UART_BUF_SIZE];
volatile uint16_t uart_get_ok;
volatile char uart_mode;

#define UART_PORT_SLOTS 6
#define UART_QUEUE_DEPTH 16
#define UART_FRAME_TIMEOUT_MS 500U
#ifndef UART_FRAME_SIZE
#define UART_FRAME_SIZE 256
#endif

typedef struct
{
    char data[UART_FRAME_SIZE];
    uint16_t len;
    uint8_t mode;
    uint8_t uart_num;
} uart_frame_t;

static uart_frame_t uart_queue[UART_QUEUE_DEPTH];
static volatile uint8_t uart_queue_head;
static volatile uint8_t uart_queue_tail;
static volatile uint8_t uart_queue_count;
static char uart_rx_buf[UART_PORT_SLOTS][UART_FRAME_SIZE];
static uint16_t uart_rx_len[UART_PORT_SLOTS];
static uint8_t uart_rx_mode[UART_PORT_SLOTS];
static u32 uart_rx_started[UART_PORT_SLOTS];

static int uart_port_valid(uint8_t uart_num)
{
    return uart_num < UART_PORT_SLOTS;
}

/*
 * F-02: a stop must never be lost to a full receive queue.
 *
 * The receive interrupt recognises a complete stop frame and latches the
 * request here, in interrupt context, before the frame would need a queue slot.
 * It then discards every queued motion frame and any partial frame so a later
 * control period cannot replay motion that was cancelled by that stop. The
 * heavy work (servo stop, EEPROM, replies) still happens in the foreground
 * `c26_safety_poll`, which is the existing scheduling boundary.
 */
static volatile uint8_t uart_stop_pending;
/* Which port asked for the stop, so the foreground can still reply there. */
static volatile uint8_t uart_stop_port;

static int uart_frame_is_stop(const char *frame, uint16_t len)
{
    static const char *const aliases[] = {"$DST!", "$SMART_STOP!", "$TZ!"};
    uint8_t i;
    if (frame == NULL || len == 0)
        return 0;
    for (i = 0; i < sizeof(aliases) / sizeof(aliases[0]); i++)
    {
        uint16_t n = (uint16_t)strlen(aliases[i]);
        if (len == n && memcmp(frame, aliases[i], n) == 0)
            return 1;
    }
    return 0;
}

void c26_request_stop_from_isr(void)
{
    uart_stop_pending = 1;
}

uint8_t uart_take_stop_request_with_port(uint8_t *port_out)
{
    uint8_t pending;
    u32 saved = __get_PRIMASK();
    __disable_irq();
    pending = uart_stop_pending;
    if (pending && port_out != NULL)
        *port_out = uart_stop_port;
    uart_stop_pending = 0;
    __set_PRIMASK(saved);
    return pending;
}

uint8_t uart_take_stop_request(void)
{
    return uart_take_stop_request_with_port(NULL);
}

uint8_t uart_stop_request_port(void)
{
    return uart_stop_port;
}

void uart_rx_clear(uint8_t uart_num);
void c26_latch_stop(void);

static void uart_discard_all_frames(void)
{
    /* Caller holds the receive interrupt mask, or runs inside the ISR. */
    uart_queue_head = 0;
    uart_queue_tail = 0;
    uart_queue_count = 0;
    uart_get_ok = 0;
}

static void uart_queue_push(uint8_t uart_num)
{
    uint16_t len = uart_rx_len[uart_num];
    uart_frame_t *frame;
    if (len == 0 || len >= UART_FRAME_SIZE || uart_queue_count >= UART_QUEUE_DEPTH)
    {
        uart_rx_clear(uart_num);
        return;
    }
    frame = &uart_queue[uart_queue_tail];
    memcpy(frame->data, uart_rx_buf[uart_num], len + 1);
    frame->len = len;
    frame->mode = uart_rx_mode[uart_num];
    frame->uart_num = uart_num;
    uart_queue_tail = (uint8_t)((uart_queue_tail + 1) % UART_QUEUE_DEPTH);
    uart_queue_count++;
    uart_get_ok = 1;
    uart_rx_clear(uart_num);
}

/* 初始化串口1 */
void uart1_init(uint32_t BaudRate)
{
	USART_InitTypeDef USART_InitStructure;
	GPIO_InitTypeDef GPIO_InitStructure;
	NVIC_InitTypeDef NVIC_InitStructure;

	/* 使能端口时钟 */
	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_USART1, ENABLE);

	USART_DeInit(USART1);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_9;		/* PA.9 */
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_AF_PP; /* 复用推挽输出 */
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_10;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_IN_FLOATING; /* 浮空输入 */
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	USART_InitStructure.USART_BaudRate = BaudRate;									/* 串口波特率 */
	USART_InitStructure.USART_WordLength = USART_WordLength_8b;						/* 字长为8位数据格式 */
	USART_InitStructure.USART_StopBits = USART_StopBits_1;							/* 字长为8位数据格式 */
	USART_InitStructure.USART_Parity = USART_Parity_No;								/* 无奇偶校验位 */
	USART_InitStructure.USART_Mode = USART_Mode_Rx | USART_Mode_Tx;					/* 收发模式 */
	USART_InitStructure.USART_HardwareFlowControl = USART_HardwareFlowControl_None; /* 无硬件数据流控制 */
	USART_Init(USART1, &USART_InitStructure);

	NVIC_InitStructure.NVIC_IRQChannel = USART1_IRQn;
	NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1; /* 抢占优先级 */
	NVIC_InitStructure.NVIC_IRQChannelSubPriority = 0;		  /* 子优先级 */
	NVIC_InitStructure.NVIC_IRQChannelCmd = ENABLE;			  /* IRQ通道使能 */
	NVIC_Init(&NVIC_InitStructure);

	USART_ITConfig(USART1, USART_IT_RXNE, ENABLE); /* 开启串口接受中断 */
	USART_ITConfig(USART1, USART_IT_TXE, DISABLE); /* 禁止串口发送中断 */

	USART_Cmd(USART1, ENABLE); /* 使能串口1  */
}

/***********************************************
	函数名称:	uart2_init()
	功能介绍:	初始化串口2
	函数参数:	baud 波特率
	返回值:		无
 ***********************************************/
void uart2_init(u32 baud)
{
	GPIO_InitTypeDef GPIO_InitStructure;
	USART_InitTypeDef USART_InitStructure;
	NVIC_InitTypeDef NVIC_InitStructure;

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA, ENABLE);
	RCC_APB1PeriphClockCmd(RCC_APB1Periph_USART2, ENABLE);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_2;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_AF_PP;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_3;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_IN_FLOATING;
	GPIO_Init(GPIOA, &GPIO_InitStructure);

	USART_InitStructure.USART_BaudRate = baud;
	USART_InitStructure.USART_WordLength = USART_WordLength_8b;
	USART_InitStructure.USART_StopBits = USART_StopBits_1;
	USART_InitStructure.USART_Parity = USART_Parity_No;
	USART_InitStructure.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
	USART_InitStructure.USART_Mode = USART_Mode_Rx | USART_Mode_Tx;
	USART_Init(USART2, &USART_InitStructure);

	NVIC_InitStructure.NVIC_IRQChannel = USART2_IRQn;
	NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1;
	NVIC_InitStructure.NVIC_IRQChannelSubPriority = 0;
	NVIC_InitStructure.NVIC_IRQChannelCmd = ENABLE;
	NVIC_Init(&NVIC_InitStructure);

	USART_ITConfig(USART2, USART_IT_RXNE, ENABLE);
	USART_ITConfig(USART2, USART_IT_TXE, DISABLE); /* 禁止串口发送中断 */

	USART_Cmd(USART2, ENABLE);
}

/***********************************************
	函数名称:	uart3_init()
	功能介绍:	初始化串口3
	函数参数:	baud 波特率
	返回值:		无
 ***********************************************/
void uart3_init(u32 baud)
{
	GPIO_InitTypeDef GPIO_InitStructure;
	USART_InitTypeDef USART_InitStructure;
	NVIC_InitTypeDef NVIC_InitStructure;

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOB, ENABLE);
	RCC_APB1PeriphClockCmd(RCC_APB1Periph_USART3, ENABLE);

	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_10;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_AF_PP;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOB, &GPIO_InitStructure);
	
	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_11;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_IN_FLOATING;
	GPIO_Init(GPIOB, &GPIO_InitStructure);

	USART_InitStructure.USART_BaudRate = baud;
	USART_InitStructure.USART_WordLength = USART_WordLength_8b;
	USART_InitStructure.USART_StopBits = USART_StopBits_1;
	USART_InitStructure.USART_Parity = USART_Parity_No;
	USART_InitStructure.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
	USART_InitStructure.USART_Mode = USART_Mode_Rx | USART_Mode_Tx;
	USART_Init(USART3, &USART_InitStructure);

	NVIC_InitStructure.NVIC_IRQChannel = USART3_IRQn;
	NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1;
	NVIC_InitStructure.NVIC_IRQChannelSubPriority = 0;
	NVIC_InitStructure.NVIC_IRQChannelCmd = ENABLE;
	NVIC_Init(&NVIC_InitStructure);

	USART_ITConfig(USART3, USART_IT_RXNE, ENABLE);
	USART_ITConfig(USART3, USART_IT_TXE, DISABLE); /* 禁止串口发送中断 */

	USART_Cmd(USART3, ENABLE);
}

/***********************************************
	函数名称:	uart5_init()
	功能介绍:	初始化串口5
	函数参数:	baud 波特率
	返回值:		无
 ***********************************************/
void uart5_init(u32 baud)
{
	GPIO_InitTypeDef GPIO_InitStructure;
	USART_InitTypeDef USART_InitStructure;
	NVIC_InitTypeDef NVIC_InitStructure;

	RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOC | RCC_APB2Periph_GPIOD, ENABLE);
	RCC_APB1PeriphClockCmd(RCC_APB1Periph_UART5, ENABLE);

	/* UART5_TX: PC12 - 复用推挽输出 */
	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_12;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_AF_PP;
	GPIO_InitStructure.GPIO_Speed = GPIO_Speed_50MHz;
	GPIO_Init(GPIOC, &GPIO_InitStructure);

	/* UART5_RX: PD2 - 浮空输入 (半双工模式下备用) */
	GPIO_InitStructure.GPIO_Pin = GPIO_Pin_2;
	GPIO_InitStructure.GPIO_Mode = GPIO_Mode_IN_FLOATING;
	GPIO_Init(GPIOD, &GPIO_InitStructure);

	USART_InitStructure.USART_BaudRate = baud;
	USART_InitStructure.USART_WordLength = USART_WordLength_8b;
	USART_InitStructure.USART_StopBits = USART_StopBits_1;
	USART_InitStructure.USART_Parity = USART_Parity_No;
	USART_InitStructure.USART_HardwareFlowControl = USART_HardwareFlowControl_None;
	USART_InitStructure.USART_Mode = USART_Mode_Rx | USART_Mode_Tx;
	USART_Init(UART5, &USART_InitStructure);
	USART_HalfDuplexCmd(UART5, ENABLE); // 注意这个，启动半双工模式

	NVIC_InitStructure.NVIC_IRQChannel = UART5_IRQn;
	NVIC_InitStructure.NVIC_IRQChannelPreemptionPriority = 1;
	NVIC_InitStructure.NVIC_IRQChannelSubPriority = 0;
	NVIC_InitStructure.NVIC_IRQChannelCmd = ENABLE;
	NVIC_Init(&NVIC_InitStructure);

	USART_ITConfig(UART5, USART_IT_RXNE, ENABLE);
	USART_ITConfig(UART5, USART_IT_TXE, DISABLE); /* 禁止串口发送中断 */

	USART_Cmd(UART5, ENABLE);
}

/***********************************************
	功能介绍：	串口1发送字节
	函数参数：	dat 发送的字节
	返回值：		无
 ***********************************************/
void uart1_send_byte(char dat)
{
	USART_SendData(USART1, dat);
	while (USART_GetFlagStatus(USART1, USART_FLAG_TXE) == RESET)
		;
}

/***********************************************
	功能介绍：	串口1发送字符串
	函数参数：	*s 发送的字符串
	返回值：		无
 ***********************************************/
void uart1_send_str(char *s)
{
	while (*s)
	{
		uart1_send_byte(*s++);
	}
}

/***********************************************
	功能介绍：	串口1发送数字
	函数参数：	tmp 发送的数字
	返回值：		无
 ***********************************************/
void uart1_send_int(int tmp)
{
	static char str[20];
	sprintf((char *)str, "%d", tmp);
	uart1_send_str(str);
}

/* 重定义fputc函数,写这个函数可以使用printf,记得开启Use MicroLIB */
int fputc(int ch, FILE *f)
{
	(void)f;
	while ((USART1->SR & 0X40) == 0)
		; // 循环发送,直到发送完毕
	USART1->DR = (u8)ch;
	return ch;
}

/***********************************************
	函数名称:	uart3_send_str()
	功能介绍:	串口3发送字符串
	函数参数:	*s 发送的字符串
	返回值:		无
 ***********************************************/
void uart2_send_str(char *s)
{
	while (*s)
	{
		USART_SendData(USART2, *s++);
		while (USART_GetFlagStatus(USART2, USART_FLAG_TXE) == RESET)
			;
	}
}

/***********************************************
	函数名称:	uart3_send_str()
	功能介绍:	串口3发送字符串
	函数参数:	*s 发送的字符串
	返回值:		无
 ***********************************************/
void uart3_send_str(char *s)
{
	USART_ITConfig(USART3, USART_IT_RXNE, DISABLE);
	while (*s)
	{
		USART_SendData(USART3, *s++);
		while (USART_GetFlagStatus(USART3, USART_FLAG_TXE) == RESET)
			;
	}
	USART_ITConfig(USART3, USART_IT_RXNE, ENABLE);
}

/***********************************************
	函数名称:	uart5_send_str()
	功能介绍:	串口5发送字符串
	函数参数:	*s 发送的字符串
	返回值:		无
 ***********************************************/
void uart5_send_str(char *s)
{
	USART_ITConfig(UART5, USART_IT_RXNE, DISABLE);
	while (*s)
	{
		USART_SendData(UART5, *s++);
		while (USART_GetFlagStatus(UART5, USART_FLAG_TXE) == RESET)
			;
	}
	USART_ITConfig(UART5, USART_IT_RXNE, ENABLE);
}


void uart_rx_clear(uint8_t uart_num)
{
    if (!uart_port_valid(uart_num))
        return;
    uart_rx_len[uart_num] = 0;
    uart_rx_mode[uart_num] = 0;
    uart_rx_started[uart_num] = millis();
}

static void uart_clear_all_partial_frames(void)
{
    uint8_t i;
    for (i = 0; i < UART_PORT_SLOTS; i++)
        uart_rx_clear(i);
}

/**
 * Consume one complete stop frame in interrupt context.
 *
 * Returns 1 when the frame was a stop; the caller must not enqueue it. Every
 * queued motion frame and every partial frame is dropped, so the very next
 * control period observes a clean, locked state.
 */
static int uart_handle_stop_frame(uint8_t uart_num)
{
    if (!uart_frame_is_stop(uart_rx_buf[uart_num], uart_rx_len[uart_num]))
        return 0;
    /* Latch motors to neutral immediately in ISR so foreground OLED I2C work
       cannot delay stop by another 20 ms SysTick period. Heavy stop work
       (servo stop, queue/action cancel, @C26:LOCKED:1! reply) runs in
       c26_safety_poll() using the recorded requester port. */
    uart_stop_port = uart_num;
    c26_latch_stop();
    c26_request_stop_from_isr();
    uart_discard_all_frames();
    uart_clear_all_partial_frames();
    return 1;
}

void uart_queue_reset(void)
{
    uint8_t i;
    u32 saved = __get_PRIMASK();
    __disable_irq();
    uart_queue_head = 0;
    uart_queue_tail = 0;
    uart_queue_count = 0;
    uart_get_ok = 0;
    uart_mode = 0;
    for (i = 0; i < UART_PORT_SLOTS; i++)
        uart_rx_clear(i);
    __set_PRIMASK(saved);
}

int uart_queue_pop(char *out, uint8_t *mode, uint8_t *uart_num)
{
    uart_frame_t *frame;
    uint16_t len;
    u32 saved = __get_PRIMASK();
    __disable_irq();
    if (uart_queue_count == 0 || out == NULL)
    {
        __set_PRIMASK(saved);
        return 0;
    }
    frame = &uart_queue[uart_queue_head];
    len = frame->len;
    memcpy(out, frame->data, len + 1);
    if (mode != NULL) *mode = frame->mode;
    if (uart_num != NULL) *uart_num = frame->uart_num;
    uart_queue_head = (uint8_t)((uart_queue_head + 1) % UART_QUEUE_DEPTH);
    uart_queue_count--;
    uart_get_ok = (uart_queue_count != 0);
    __set_PRIMASK(saved);
    return 1;
}

/***********************************************
	函数名称:	uart_data_parse()
	功能介绍:	解析串口接收的数据
	函数参数:	uart_data 串口接收的数据
				uart_num 串口号
	返回值:		无
 ***********************************************/
void uart_data_parse(char rx_data,uint8_t uart_num)
{
    uint8_t mode;
    uint16_t len;
    if (!uart_port_valid(uart_num))
        return;
    mode = uart_rx_mode[uart_num];
    if (mode != 0 && (u32)(millis() - uart_rx_started[uart_num]) > UART_FRAME_TIMEOUT_MS)
        uart_rx_clear(uart_num);
    mode = uart_rx_mode[uart_num];

    if (mode == 0)
    {
        if (rx_data == '$')
            mode = 1;
        else if (rx_data == '#')
            mode = 2;
        else if (rx_data == '{')
            mode = 3;
        else if (rx_data == '<')
            mode = 4;
        if (mode != 0)
        {
            uart_rx_clear(uart_num);
            uart_rx_mode[uart_num] = mode;
            uart_rx_started[uart_num] = millis();
        }
        else
            return;
    }
    else if ((rx_data == '$' || rx_data == '{' || rx_data == '<') ||
             (rx_data == '#' && mode != 3))
    {
        uart_rx_clear(uart_num);
        if (rx_data == '$') mode = 1;
        else if (rx_data == '#') mode = 2;
        else if (rx_data == '{') mode = 3;
        else mode = 4;
        uart_rx_mode[uart_num] = mode;
        uart_rx_started[uart_num] = millis();
    }
    len = uart_rx_len[uart_num];
    if (len >= UART_FRAME_SIZE - 1)
    {
        uart_rx_clear(uart_num);
        return;
    }
    uart_rx_buf[uart_num][len++] = rx_data;
    uart_rx_buf[uart_num][len] = '\0';
    uart_rx_len[uart_num] = len;
    if ((mode == 1 || mode == 2) && rx_data == '!')
    {
        /* A stop is consumed here so a full queue can never swallow it. */
        if (uart_handle_stop_frame(uart_num))
            return;
        uart_queue_push(uart_num);
    }
    else if (mode == 3 && rx_data == '}')
        uart_queue_push(uart_num);
    else if (mode == 4 && rx_data == '>')
        uart_queue_push(uart_num);
}

/* 串口1中断服务程序 */
void USART1_IRQHandler(void)
{
	//先判断标志位
	if (USART_GetITStatus(USART1, USART_IT_RXNE) == SET)
	{
		//接收数据
		uint8_t sbuf_bak = USART_ReceiveData(USART1);
		
		uart_data_parse(sbuf_bak,1);//数据解析
		//手动清除标志位
		USART_ClearITPendingBit(USART1, USART_IT_RXNE);  
	}
}

/***********************************************
	函数名称:	void USART2_IRQHandler(void)
	功能介绍:	串口2中断函数
	函数参数:	无
	返回值:		无
 ***********************************************/
void USART2_IRQHandler(void)
{
	//先判断标志位
	if (USART_GetITStatus(USART2, USART_IT_RXNE) == SET)
	{
		//接收数据
		uint8_t sbuf_bak = USART_ReceiveData(USART2);
		
		uart_data_parse(sbuf_bak,2);//数据解析
		//手动清除标志位
		USART_ClearITPendingBit(USART2, USART_IT_RXNE);  
	}
}

/***********************************************
	函数名称:	void USART3_IRQHandler(void)
	功能介绍:	串口3中断函数
	函数参数:	无
	返回值:		无
 ***********************************************/
void USART3_IRQHandler(void)
{
	//先判断标志位
	if (USART_GetITStatus(USART3, USART_IT_RXNE) == SET)
	{
		//接收数据
		uint8_t sbuf_bak = USART_ReceiveData(USART3);
		
		uart_data_parse(sbuf_bak,3);//数据解析
		//手动清除标志位
		USART_ClearITPendingBit(USART3, USART_IT_RXNE);  
	}

}

/***********************************************
	函数名称:	void UART5_IRQHandler(void)
	功能介绍:	串口5中断函数
	函数参数:	无
	返回值:		无
 ***********************************************/
void UART5_IRQHandler(void)
{
	//先判断标志位
	if (USART_GetITStatus(UART5, USART_IT_RXNE) == SET)
	{
		//接收数据
		uint8_t sbuf_bak = USART_ReceiveData(UART5);
		
		uart_data_parse(sbuf_bak,5);//数据解析
		//手动清除标志位
		USART_ClearITPendingBit(UART5, USART_IT_RXNE);  
	}
}
