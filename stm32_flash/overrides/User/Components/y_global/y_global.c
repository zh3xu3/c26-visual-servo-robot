#include "./y_global/y_global.h"
#include "stm32f10x_conf.h"

char cmd_return[CMD_RETURN_SIZE]; // 用来处理临时的字符串指令
u8 group_do_ok = 1;               // 完成动作组标记1

u8 AI_mode = 255;   // 运行的传感器的模式
u8 forbid_turn = 0; // 循迹模式适配地图

eeprom_info_t eeprom_info;    // 控制板存储的信息
uint8_t uart_receive_num = 0; /* 记录是哪个接口接收到的数据,解析指令的时候不会在发送 */

u32 action_time = 0; // 计算动作执行时间
int do_start_index;  // 动作组执行 起始序号
int do_group_cnt;    // 动作组执行 执行次数
int group_num_start; // 动作组执行 起始序号
int group_num_end;   // 动作组执行 终止序号
int group_num_cnt;   // 动作组执行 起始变量
int oled_mode = 0;   // oled显示速度时为0，显示功能为1
int mv_mode = 0;     // oled显示速度时为0，显示功能为1

/* Protocol v1 replies go to the requesting host, never to the servo bus by default. */
void c26_reply(char *reply)
{
    if (uart_receive_num == 2) uart2_send_str(reply);
    else if (uart_receive_num == 3) uart3_send_str(reply);
    else if (uart_receive_num == 5) uart5_send_str(reply);
    else uart1_send_str(reply);
}

void c26_cancel_actions(void)
{
    u32 saved = __get_PRIMASK();
    __disable_irq();
    uart_queue_reset();
    group_do_ok = 1;
    AI_mode = 255;
    mv_mode = 0;
    do_group_cnt = group_num_cnt = do_start_index = 0;
    group_num_start = group_num_end = 0;
    action_time = 0;
    __set_PRIMASK(saved);
}

/* UART work stays in foreground, never in the motor interrupt. */
int c26_safety_poll(void)
{
    /*
     * Two sources can ask for a stop: the foreground command path
     * (c26_take_stop_pending) and the receive interrupt (uart_take_stop_request,
     * which cannot be lost to a full queue — F-02). Either one latches here.
     *
     * The ISR path consumes the frame, so the acknowledgement is sent from
     * here, addressed to the port that asked. A host that sends $DST! must
     * always receive @C26:LOCKED:1!, locked or not.
     */
    uint8_t stop_port = 0;
    uint8_t isr_stop = uart_take_stop_request_with_port(&stop_port);
    int foreground_stop = c26_take_stop_pending();
    if (isr_stop || foreground_stop)
    {
        c26_latch_stop();
        c26_cancel_actions();
        pwmServo_stop_motion(255);
        if (isr_stop)
        {
            uint8_t saved_port = uart_receive_num;
            uart_receive_num = stop_port;
            c26_reply("@C26:LOCKED:1!");
            uart_receive_num = saved_port;
        }
        return 1;
    }
    return 0;
}

int c26_parse_wheels(char *cmd, float *values)
{
    char *p, *end;
    int i;
    if (cmd == NULL || strncmp(cmd, "$Car:", 5) != 0) return 0;
    p = cmd + 5;
    for (i = 0; i < 4; i++)
    {
        if (!((*p >= '0' && *p <= '9') || *p == '-' || *p == '+' || *p == '.')) return 0;
        values[i] = strtof(p, &end);
        if (end == p || !isfinite(values[i])) return 0;
        if (i < 3) { if (*end != ',') return 0; p = end + 1; }
        else if (*end != '!' || end[1] != '\0') return 0;
    }
    /* Syntax & finiteness only; range validation lives in motor_speed_set() so
       out-of-range frames report MOTOR_REJECT_RANGE (reason=2) cleanly. */
    return 1;
}

int c26_control_command(char *cmd)
{
    float values[4];
    if (cmd == NULL) return 1;
    if (strcmp(cmd, "$DST!") == 0 || strcmp(cmd, "$SMART_STOP!") == 0 || strcmp(cmd, "$TZ!") == 0)
    {
        c26_request_stop();
        c26_safety_poll();
        c26_reply("@C26:LOCKED:1!");
        return 1;
    }
    if (strcmp(cmd, "$C26ARM!") == 0)
    {
        /* Re-arming cancels queued/partial commands, never replays a task. */
        c26_safety_poll();
        c26_cancel_actions();
        c26_arm_motion();
        c26_reply("@C26:ARMED:1!");
        return 1;
    }
    if (strcmp(cmd, "$C26STATUS!") == 0)
    {
        c26_reply(c26_motion_allowed() ? "@C26:ARMED:1!" : "@C26:LOCKED:1!");
        return 1;
    }
    /*
     * D-01: read-only diagnostics. Parsing must not arm, must not change any
     * target and must not kick the watchdog, so a query can never keep a
     * stopped controller alive.
     */
    if (strncmp(cmd, "$C26DIAG", 8) == 0)
    {
        c26_reply(c26_diag_reply(cmd));
        return 1;
    }
    /*
     * A wheel frame that arrives while locked is still *diagnosable*: record it
     * as rejected/locked so $C26DIAG can distinguish "never received" from
     * "received but refused". This writes no target and does not arm.
     */
    if (strncmp(cmd, "$Car:", 5) == 0)
    {
        if (!c26_motion_allowed())
        {
            c26_diag_frame_result(2 /* rejected */, 3 /* locked */);
            return 1;
        }
        if (c26_parse_wheels(cmd, values))
            motor_speed_set(values[0],values[1],values[2],values[3]);
        else
            c26_diag_frame_result(2 /* rejected */, 1 /* parse */);
        return 1;
    }
    if (!c26_motion_allowed()) return 1;
    /* Controlled candidate: no fallback to legacy autonomous/reset commands. */
    return 1;
}

/* 解析字符串 */
void parse_string(char *str)
{
    if (str_contain_str(str, "$"))
    {
        // 命令模式
        parse_cmd(str);
    }
    else if (str_contain_str(str, "#"))
    {
        // 舵机调试
        parse_action(str);
    }
}

/* 单片机软件复位 */
void soft_reset(void)
{
    printf("stm32 reset\r\n");
    // 关闭所有中断
    __set_FAULTMASK(1);
    // 复位
    NVIC_SystemReset();
}

void zx_uart_send_str(char *str)
{
    uart_get_ok = 1;
    if (uart_receive_num != 1)
        uart1_send_str(str);
    else
        uart_receive_num = 0;

    if (uart_receive_num != 2)
        uart2_send_str(str);
    else
        uart_receive_num = 0;

    if (uart_receive_num != 3)
        uart3_send_str(str);
    else
        uart_receive_num = 0;

    if (uart_receive_num != 5)
        uart5_send_str(str);
    else
        uart_receive_num = 0;

    uart_get_ok = 0;
}

/**
 * @函数描述: 检测字符串str是否包含str2
 * @返回 {*}
 */
uint16_t str_contain_str(char *str, char *str2)
{
    char *str_temp, *str_temp2;
    str_temp = str;
    str_temp2 = str2;
    while (*str_temp) // 循环遍历直到字符串的结束
    {
        if (*str_temp == *str_temp2)
        {
            while (*str_temp2)
            {
                if (*str_temp++ != *str_temp2++)
                {
                    str_temp = str_temp - (str_temp2 - str2) + 1;
                    str_temp2 = str2;
                    break;
                }
            }
            if (!*str_temp2)
            {
                return (str_temp - str);
            }
        }
        else
        {
            str_temp++;
        }
    }
    return 0;
}

void selection_sort(int *a, int len)
{
    int i, j, mi, t;
    for (i = 0; i < len - 1; i++)
    {
        mi = i;
        for (j = i + 1; j < len; j++)
        {
            if (a[mi] > a[j])
            {
                mi = j;
            }
        }

        if (mi != i)
        {
            t = a[mi];
            a[mi] = a[i];
            a[i] = t;
        }
    }
}

// int型 取绝对值函数
int abs_int(int int1)
{
    if (int1 > 0)
        return int1;
    return (-int1);
}

float abs_float(float value)
{
    if (value > 0)
    {
        return value;
    }
    return (-value);
}

// 字符串中的字符替代函数 把str字符串中所有的ch1换成ch2
void replace_char(char *str, char ch1, char ch2)
{
    while (*str)
    {
        if (*str == ch1)
        {
            *str = ch2;
        }
        str++;
    }
    return;
}

// 两个int变量交换
void int_exchange(int *int1, int *int2)
{
    int int_temp;
    int_temp = *int1;
    *int1 = *int2;
    *int2 = int_temp;
}

// 处理 #000P1500T1000! 类似的字符串
void parse_action(char *str)
{
    int len, end, pos, count = 0, j, value, out = 0;
    uint8_t indices[64], stop_kind[64];
    int pwms[64], times[64];
    char multi, forward[UART_BUF_SIZE];

    if (str == NULL)
        return;
    len = (int)strlen(str);
    if (len <= 0 || len >= UART_BUF_SIZE)
        return;

    /* Calibration bias is stored locally; it is never sent as a second bus
       command. Keep the legacy PSCK frame as a strict local-only command. */
    if (len == 13 && str[0] == '#' && str[4] == 'P' && str[5] == 'S' &&
        str[6] == 'C' && str[7] == 'K' && (str[8] == '+' || str[8] == '-') &&
        str[12] == '!')
    {
        if (!c26_motion_allowed())
            return;
        value = (str[1] - '0') * 100 + (str[2] - '0') * 10 + (str[3] - '0');
        if (value >= SERVO_NUM || str[9] < '0' || str[9] > '9' ||
            str[10] < '0' || str[10] > '9' || str[11] < '0' || str[11] > '9')
            return;
        j = (str[9] - '0') * 100 + (str[10] - '0') * 10 + (str[11] - '0');
        if (j > 200)
            return;
        if (str[8] == '-') j = -j;
        pwmServo_bias_set((uint8_t)value, j);
        eeprom_info.dj_bias_pwm[value] = j;
        rewrite_eeprom();
        return;
    }
    multi = (str[0] == '{');
    if (multi)
    {
        if (len < 3 || str[len - 1] != '}')
            return;
        pos = 1;
        end = len - 1;
    }
    else
    {
        pos = 0;
        end = len;
    }

    /* First pass: validate the entire frame without forwarding or changing state. */
    while (pos < end)
    {
        if (count >= 64 || str[pos++] != '#')
            return;
        value = 0;
        for (j = 0; j < 3; j++)
        {
            if (pos >= end || str[pos] < '0' || str[pos] > '9')
                return;
            value = value * 10 + str[pos++] - '0';
        }
        if (value > 255 || (value != 255 && value >= SERVO_NUM))
            return;
        indices[count] = (uint8_t)value;
        stop_kind[count] = 0;
        if (pos + 5 <= end && str[pos] == 'P' && str[pos + 1] == 'D' &&
            str[pos + 2] == 'S' && str[pos + 3] == 'T' && str[pos + 4] == '!')
        {
            stop_kind[count] = 1;
            pos += 5;
        }
        else
        {
            if (pos >= end || str[pos++] != 'P')
                return;
            value = 0;
            for (j = 0; j < 4; j++)
            {
                if (pos >= end || str[pos] < '0' || str[pos] > '9')
                    return;
                value = value * 10 + str[pos++] - '0';
            }
            if (value < 500 || value > 2500)
                return;
            pwms[count] = value;
            if (pos >= end || str[pos++] != 'T')
                return;
            value = 0;
            for (j = 0; j < 4; j++)
            {
                if (pos >= end || str[pos] < '0' || str[pos] > '9')
                    return;
                value = value * 10 + str[pos++] - '0';
            }
            if (value <= 0 || value >= 10000 || pos >= end || str[pos++] != '!')
                return;
            times[count] = value;
        }
        count++;
    }
    if (count == 0 || pos != end || (multi && str[0] != '{'))
        return;
    if (!c26_motion_allowed())
    {
        for (j = 0; j < count; j++) if (!stop_kind[j]) return;
    }

    /* Record state and build the only frame that may leave this controller.
       This applies a controller-side bias exactly once. */
    if (multi) forward[out++] = '{';
    for (j = 0; j < count; j++)
    {
        if (stop_kind[j])
        {
            pwmServo_record_stop(indices[j]);
            out += sprintf(&forward[out], "#%03dPDST!", indices[j]);
        }
        else
        {
            pwmServo_record_target(indices[j], pwms[j], times[j]);
            if (indices[j] == 255)
                value = pwms[j];
            else
                value = pwmServo_angle[indices[j]].current;
            out += sprintf(&forward[out], "#%03dP%04dT%04d!", indices[j], value, times[j]);
        }
    }
    if (multi) forward[out++] = '}';
    forward[out] = '\0';
    zx_uart_send_str(forward);
}

// 动作组保存函数
// 只有用<>包含的字符串才能在此函数中进行解析
void save_action(char *str)
{
    int32_t action_index = -1;

    if (str[1] == '$' && str[2] == '!') // 删除开机动作
    {
        eeprom_info.pre_cmd[PRE_CMD_SIZE] = 0;
        rewrite_eeprom();
        uart1_send_str("@CLEAR PRE_CMD OK!");
        return;
    }
    else if (str[1] == '$') // 设置开机动作
    {
        size_t slen = strlen(str);
        if (slen < 3 || slen - 2 >= PRE_CMD_SIZE)
            return;
        memset(eeprom_info.pre_cmd, 0, sizeof(eeprom_info.pre_cmd));
        memcpy(eeprom_info.pre_cmd, str + 1, slen - 2);
        eeprom_info.pre_cmd[slen - 2] = '\0';
        eeprom_info.pre_cmd[PRE_CMD_SIZE] = FLAG_VERIFY;
        rewrite_eeprom();
        zx_uart_send_str("@SET PRE_CMD OK!");
        zx_uart_send_str(eeprom_info.pre_cmd); // 打印存储进去的指令
        return;
    }

    // 获取动作的组号如果不正确，或是第6个字符不是#则认为字符串错误
    action_index = (str[2] - '0') * 1000 + (str[3] - '0') * 100 + (str[4] - '0') * 10 + (str[5] - '0');

    //<G0000#000P1500T1000!>
    if ((action_index < 0) || str[6] != '#')
    {
        zx_uart_send_str("E");
        return;
    }

    if ((action_index * ACTION_SIZE % 4096) == 0)
    {
        w25x_erase_sector(action_index * ACTION_SIZE / 4096);
    }
    // 把尖括号替换成大括号直接存储到存储芯片里面去，则在执行动作组的时候直接拿出来解析就可以了
    replace_char(str, '<', '{');
    replace_char(str, '>', '}');

    w25x_write((u8 *)str, action_index * ACTION_SIZE, strlen(str) + 1);

    // memset(str, 0, sizeof((char *)str));
    // w25x_read(str, action_index * ACTION_SIZE, ACTION_SIZE);
    // uart1_send_str(str);

    // 反馈一个A告诉上位机我已经接收到了
    uart_receive_num = 0;
    zx_uart_send_str("A");

    return;
}

/*
    所有舵机停止命令：    $DST!
    第x个舵机停止命令：   $DST:x!
    单片机重启命令：$RST!
    检查动作组x到y组命令：$CGP:x-y!
    执行第x个动作：       $DGS:x!
    执行第x到y组动作z次： $DGT:x-y,z!
    小车左x、右轮y速度:   $DCR:x,y!
    所有舵机复位命令：    $DJR!
    获取应答信号：        $GETA!
    获取智能信号：        $SMODE1!
    $KINEMATICS:x,y,z,time! //坐标单位mm，时间单位ms

*/
// 命令解析函数
void parse_cmd(char *cmd)
{
    c26_control_command(cmd);
}

    // 获取最大时间
    int getMaxTime(char *str)
    {
        int i = 0, max_time = 0, tmp_time = 0;
        while (str[i])
        {
            if (str[i] == 'T')
            {
                tmp_time = (str[i + 1] - '0') * 1000 + (str[i + 2] - '0') * 100 + (str[i + 3] - '0') * 10 + (str[i + 4] - '0');
                if (tmp_time > max_time)
                    max_time = tmp_time;
                i = i + 4;
                continue;
            }
            i++;
        }
        return max_time;
    }

    // 执行动作组1次
    // 参数是动作组序号
    void do_group_once(int group_num)
    {
        delay_ms(10);
        // 将uart_receive_buf清零
        memset(uart_receive_buf, 0, sizeof(uart_receive_buf));
        // 从存储芯片中读取第group_num个动作组
        w25x_read((u8 *)uart_receive_buf, group_num * ACTION_SIZE, ACTION_SIZE);
        // 获取最大的组时间
        action_time = getMaxTime(uart_receive_buf);

        // 把读取出来的动作组传递到parse_action执行
        parse_action(uart_receive_buf);
    }

    // 动作组批量执行
    void app_action_run(void)
    {
        // 通过判断舵机是否全部执行完毕 并且是执行动作组group_do_ok尚未结束的情况下进入处理
        static long long systick_ms_bak = 0;
        if (group_do_ok == 0)
        {
            if (millis() - systick_ms_bak > action_time)
            {
                systick_ms_bak = millis();
                if (group_num_cnt != 0 && do_group_cnt == 0)
                {
                    group_do_ok = 1;
                    uart1_send_str("@GroupDone!");
                    return;
                }
                // 调用do_start_index个动作
                do_group_once(do_start_index);

                if (group_num_start < group_num_end)
                {
                    if (do_start_index == group_num_end)
                    {
                        do_start_index = group_num_start;
                        if (group_num_cnt != 0)
                        {
                            do_group_cnt--;
                        }
                        return;
                    }
                    do_start_index++;
                }
                else
                {
                    if (do_start_index == group_num_end)
                    {
                        do_start_index = group_num_start;
                        if (group_num_cnt != 0)
                        {
                            do_group_cnt--;
                        }
                        return;
                    }
                    do_start_index--;
                }
            }
        }
    }

    int kinematics_move(float x, float y, float z, int time)
    {
        int i, min = 0, flag = 0;

        if (y < 0)
            return 0;

        // 寻找最佳角度
        flag = 0;
        for (i = 0; i >= -135; i--)
        {
            if (0 == kinematics_analysis(x, y, z, i, &kinematics))
            {

                if (i < min)
                    min = i;
                flag = 1;
            }
        }

        // 用3号舵机与水平最大的夹角作为最佳值
        if (flag)
        {
            kinematics_analysis(x, y, z, min, &kinematics);
            kinematics.servo_pwm[3] = 3000 - kinematics.servo_pwm[3];
            sprintf((char *)cmd_return, "{#000P%04dT%04d!#001P%04dT%04d!#002P%04dT%04d!#003P%04dT%04d!}", kinematics.servo_pwm[0], time,
                    kinematics.servo_pwm[1], time,
                    kinematics.servo_pwm[2], time,
                    kinematics.servo_pwm[3], time);
            parse_action(cmd_return);
            return 1;
        }

        return 0;
    }

    void set_servo(int index, int pwm, int time)
    {
        if (index == 3)
        {
            pwm = 3000 - pwm;
        }
        sprintf((char *)cmd_return, "#%03dP%04dT%04d!", index, pwm, time);
        parse_action(cmd_return);
    }

    // 把eeprom_info写入到W25Q64_INFO_ADDR_SAVE_STR位置
    void rewrite_eeprom(void)
    {
        w25x_erase_sector(W25Q64_INFO_ADDR_SAVE_STR / 4096);
        w25x_writeS((u8 *)(&eeprom_info), W25Q64_INFO_ADDR_SAVE_STR, sizeof(eeprom_info_t));
    }
