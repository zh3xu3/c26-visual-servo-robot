#include "stm32f10x.h"
#include "main.h"

/* SWJ pin configuration (keeps SW-DP enabled, releases JTAG pins). */
void SWJ_gpio_init(void)
{
    RCC_APB2PeriphClockCmd(RCC_APB2Periph_GPIOA | RCC_APB2Periph_GPIOB | RCC_APB2Periph_AFIO, ENABLE);
    GPIO_PinRemapConfig(GPIO_Remap_SWJ_JTAGDisable, ENABLE);
}

/**
 * @brief Toggle the status LED once per second.
 */
void app_led_run(void)
{
    static u32 time_count = 0;
    if (millis() - time_count < 1000)
        return;
    time_count = millis();
    LED_TOGGLE();
}

/* Initialize stored parameters. */
void parameter_init(void)
{
    uint8_t i = 0;

    delay_ms(10);
    w25x_read((u8 *)(&eeprom_info), W25Q64_INFO_ADDR_SAVE_STR, sizeof(eeprom_info)); /* read global params */

    if (eeprom_info.version != VERSION) /* check stored version against firmware */
    {
        eeprom_info.version = VERSION;
        eeprom_info.dj_record_num = 0;
    }

    if (eeprom_info.dj_bias_pwm[EEPROM_SERVO_SLOTS] != FLAG_VERIFY)
    {
        for (i = 0; i < SERVO_NUM; i++)
        {
            eeprom_info.dj_bias_pwm[i] = 0;
        }
        eeprom_info.dj_bias_pwm[EEPROM_SERVO_SLOTS] = FLAG_VERIFY;
    }

    for (i = 0; i < SERVO_NUM; i++)
    {
		pwmServo_bias_set(i, eeprom_info.dj_bias_pwm[i]);
    }
	
    // Saved boot actions are never executed by the controlled firmware.
}

/*
 * Speed line geometry: 128 px wide panel, 6 px per glyph -> 21 columns.
 * A fixed 20-column field (right-padded) overwrites the previous line without
 * clearing the whole screen.
 */
#define OLED_SPEED_LINE_CHARS 20
#define OLED_SPEED_LINE_BUF 48

static void OLED_Show_Speed_Line(unsigned char row, const char *raw)
{
    char padded[OLED_SPEED_LINE_BUF];
    snprintf(padded, sizeof(padded), "%-*.*s",
             OLED_SPEED_LINE_CHARS, OLED_SPEED_LINE_CHARS, raw);
    OLED_P6x8Str(0, row, (uint8_t *)padded);
}

/* Show measured wheel speed on the OLED. */
void OLED_Show_Motor_Speed(void)
{
    char text[OLED_SPEED_LINE_BUF];

	static u32 time_count = 0;

    /* Soft-I2C OLED transfers block the foreground; while armed they starve
       app_uart_run() and drop host frames, so never refresh during motion. */
    if (c26_motion_allowed())
        return;

    if (millis() - time_count < 1500)
        return;
    time_count = millis();

    snprintf(text, sizeof(text), "A:%d, B:%d mm/s",
             (int)(Wheel_A.RT * 1000), (int)(Wheel_B.RT * 1000));
	OLED_Show_Speed_Line(0, text);

    snprintf(text, sizeof(text), "C:%d, D:%d mm/s",
             (int)(Wheel_C.RT * 1000), (int)(Wheel_D.RT * 1000));
	OLED_Show_Speed_Line(1, text);
	
	//sprintf(text, "ultrasonic:%.2f cm", ultrasonic_distance_read());
	//OLED_P6x8Str(0, 2, (uint8_t*)text);
}


/**
  * @brief  Main entry point.
  */
int main(void)
{
	
	SysTick_Init();  /* initialize 1 ms system tick timer */
	led_init();
	SWJ_gpio_init();
	app_motor_init();
	app_uart_init();
	app_ps2_init();
	pwmServo_init();
	w25x_init();
	app_sensor_init();
	
	parameter_init();
	setup_kinematics(100, 105, 88, 155, &kinematics);
	soft_i2c_gpio_init();//iic
	OLED_Init();
	OLED_TEST();
	//motor_speed_set(0.100,0.100,0.100,0.100);
	printf("w25q64 id=%x\n",w25x_readId());
	while(1)
	{
		/* Exclusive host control: legacy PS2/autonomous/action schedulers stay off. */
		c26_safety_poll();

		app_uart_run();
		app_led_run();

		if(oled_mode == 0 && !c26_motion_allowed())
		{
			OLED_Show_Motor_Speed();
		}

	}
}
