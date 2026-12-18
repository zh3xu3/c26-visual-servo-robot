<#
.SYNOPSIS
    C26 树莓派统一测试台 —— Windows 一键启动入口。

.DESCRIPTION
    1. 用固定 known_hosts 校验树莓派主机身份（StrictHostKeyChecking=yes）。
    2. 建立**一条** SSH 连接，在远端启动 c26-test-hub.service，
       同时只转发 8100：-L 8100:127.0.0.1:8100 ，随后远端保持连接。
    3. 轮询 /healthz，健康检查通过后才打开网页。

    认证完全复用本机现有 SSH 机制：已配置的密钥 / ssh-agent 会直接生效；
    没有密钥时，OpenSSH 会在本窗口自行提示输入密码（不会回显、不落盘）。
    本脚本不保存、不读取也不传递任何密码。

.EXAMPLE
    .\Start-C26-TestHub.ps1
    .\Start-C26-TestHub.ps1 -PiHost 100.97.4.90 -NoBrowser
    .\Start-C26-TestHub.ps1 -KeepTunnel
#>
[CmdletBinding()]
param(
    [string] $PiUser = 'zh3',
    [string] $PiHost = '100.97.4.90',
    [int] $SshPort = 22,
    [int] $HubPort = 8100,
    [string] $KnownHosts = (Join-Path $env:USERPROFILE '.ssh\known_hosts'),
    [int] $HealthTimeoutSeconds = 60,
    [switch] $NoBrowser,
    [switch] $KeepTunnel = $true
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ($HubPort -ne 8100) {
    throw "Only the hub port 8100 may be forwarded; got $HubPort."
}
if ($SshPort -lt 1 -or $SshPort -gt 65535) {
    throw "Invalid -SshPort $SshPort."
}
if ($PiUser -notmatch '^[a-z_][a-z0-9_-]{0,31}$') {
    throw "Invalid -PiUser '$PiUser'."
}
if ($PiHost -notmatch '^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$') {
    throw "Invalid -PiHost '$PiHost'."
}

$Target = "$PiUser@$PiHost"
# The only allowed entry point. $HubPort is validated to be 8100 above, so the
# literal stays honest and greppable.
$HomeUrl = 'http://127.0.0.1:8100/'
$HealthUrl = "${HomeUrl}healthz"
$script:Tunnel = $null

function Write-Step([string] $Text) {
    Write-Host "==> $Text" -ForegroundColor Cyan
}

function Test-HubHealth {
    $response = $null
    try {
        # Bypass any Windows system proxy (e.g. Clash/VPN on 127.0.0.1:7890)
        # when probing loopback so the local health check never hits a proxy.
        $request = [System.Net.HttpWebRequest]::Create($HealthUrl)
        $request.Method = 'GET'
        $request.Timeout = 3000
        $request.ReadWriteTimeout = 3000
        $request.Proxy = $null
        $response = [System.Net.HttpWebResponse] $request.GetResponse()
        if ([int] $response.StatusCode -ne 200) { return $false }
        $reader = [System.IO.StreamReader]::new($response.GetResponseStream())
        try {
            $content = $reader.ReadToEnd()
        } finally {
            $reader.Dispose()
        }
        $payload = $content | ConvertFrom-Json
        return ($payload.ok -eq $true -and $payload.service -eq 'c26-test-hub')
    } catch {
        return $false
    } finally {
        if ($response) { $response.Dispose() }
    }
}

function Test-LocalPortFree([int] $Port) {
    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        if ($listener) { $listener.Stop() }
    }
}

$KnownHostOption = "UserKnownHostsFile=$KnownHosts"
$RemoteCommand = 'systemctl --user start c26-test-hub.service && echo C26-HUB-STARTED && exec tail -f /dev/null'

try {
    if (-not (Test-LocalPortFree -Port $HubPort)) {
        if (Test-HubHealth) {
            Write-Step "本机 $HubPort 已有健康的总控，直接打开网页"
            if (-not $NoBrowser) { Start-Process $HomeUrl } else { Write-Host $HomeUrl }
            exit 0
        }
        throw ("本机 127.0.0.1:$HubPort 已被其它进程占用且不是 C26 总控。" +
               "请先关闭该进程；脚本不会结束或接管既有进程。")
    }

    Write-Step "校验 $Target 的主机身份（known_hosts：$KnownHosts）"
    $probe = $null
    $previous = $ErrorActionPreference
    try {
        # A failed probe is expected when only a password is available, so the
        # native stderr must not become a terminating error.
        $ErrorActionPreference = 'Continue'
        $probe = & ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 `
            -o $KnownHostOption -p $SshPort $Target 'echo C26-SSH-OK' 2>&1
    } catch {
        $probe = $null
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($probe -and ("$probe" -match 'C26-SSH-OK')) {
        Write-Step '复用现有 SSH 密钥 / ssh-agent 认证'
        $UseExistingKey = $true
    } else {
        Write-Step '未找到可用密钥：由 OpenSSH 在本窗口提示输入密码（不落盘，脚本不读取）'
        $UseExistingKey = $false
    }

    Write-Step "启动 c26-test-hub.service 并建立单端口转发 -L ${HubPort}:127.0.0.1:${HubPort}"
    $arguments = @(
        '-o', $(if ($UseExistingKey) { 'BatchMode=yes' } else { 'BatchMode=no' }),
        '-o', 'StrictHostKeyChecking=yes',
        '-o', $KnownHostOption,
        '-o', 'ExitOnForwardFailure=yes',
        '-o', 'ServerAliveInterval=15',
        '-o', 'ServerAliveCountMax=3',
        '-L', '8100:127.0.0.1:8100',
        '-p', "$SshPort",
        $Target,
        $RemoteCommand
    )
    # -NoNewWindow keeps the console so OpenSSH can prompt in place; the process
    # returns immediately and keeps the forwarded port alive.
    $script:Tunnel = Start-Process -FilePath 'ssh' -ArgumentList $arguments `
        -PassThru -NoNewWindow

    Write-Step "等待健康检查 $HealthUrl"
    $deadline = (Get-Date).AddSeconds($HealthTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-HubHealth) { break }
        if ($script:Tunnel.HasExited) {
            throw ("SSH 连接已退出（exit $($script:Tunnel.ExitCode)）。" +
                   "请确认密码/密钥正确、且树莓派已安装 c26-test-hub.service。")
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not (Test-HubHealth)) {
        throw "健康检查 $HealthUrl 在 $HealthTimeoutSeconds 秒内未通过；未打开网页。"
    }

    Write-Step '健康检查通过，打开网页'
    if (-not $NoBrowser) {
        Start-Process $HomeUrl
    } else {
        Write-Host $HomeUrl
    }
    Write-Host "总控入口: $HomeUrl" -ForegroundColor Green
    Write-Host '已保持 8100 转发运行；请保持本窗口开启（按 Ctrl+C 或关闭本窗口会同时结束本地转发）。' -ForegroundColor DarkGray

    if ($KeepTunnel) {
        while (-not $script:Tunnel.HasExited) {
            Start-Sleep -Seconds 2
        }
        Write-Host 'SSH 转发已结束。' -ForegroundColor Yellow
    }
} catch {
    Write-Host "启动失败: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if ($script:Tunnel -and -not $script:Tunnel.HasExited) {
        Write-Step '关闭本地转发'
        $script:Tunnel.Kill()
    }
}
