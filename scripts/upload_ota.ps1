[CmdletBinding()]
param(
    [string]$FirmwarePath = (Join-Path $PSScriptRoot "..\build\s3_nextgen_jpeg.bin"),
    [ValidateRange(1, 300)]
    [int]$DiscoveryTimeoutSeconds = 30
)

$ErrorActionPreference = "Stop"
$discoveryPort = 3233
$otaPort = 3232

try {
    if (-not (Test-Path -LiteralPath $FirmwarePath -PathType Leaf)) {
        throw "Firmware image not found: $FirmwarePath. Build the ESP-IDF project first."
    }

    $firmwarePathResolved = (Resolve-Path -LiteralPath $FirmwarePath).Path
    $firmwareLength = (Get-Item -LiteralPath $firmwarePathResolved).Length
    if ($firmwareLength -le 0) {
        throw "Firmware image is empty: $firmwarePathResolved"
    }

    Write-Host "Listening for the project device on UDP port $discoveryPort..."
    $udp = New-Object System.Net.Sockets.UdpClient($discoveryPort)
    $udp.Client.ReceiveTimeout = 1000
    $foundDevices = @{}
    $deadline = (Get-Date).AddSeconds($DiscoveryTimeoutSeconds)
    $collectUntil = $null
    try {
        while ((Get-Date) -lt $deadline -and
               ($null -eq $collectUntil -or (Get-Date) -lt $collectUntil)) {
            $remote = New-Object System.Net.IPEndPoint([System.Net.IPAddress]::Any, 0)
            try {
                $payload = $udp.Receive([ref]$remote)
            }
            catch [System.Net.Sockets.SocketException] {
                if ($_.Exception.SocketErrorCode -eq [System.Net.Sockets.SocketError]::TimedOut) {
                    continue
                }
                throw
            }

            if ([System.Text.Encoding]::ASCII.GetString($payload).Trim() -eq "S3OTA") {
                $foundDevices[$remote.Address.IPAddressToString] = $true
                if ($null -eq $collectUntil) {
                    $collectUntil = (Get-Date).AddSeconds(2)
                }
            }
        }
    }
    finally {
        $udp.Close()
    }

    $devices = @($foundDevices.Keys | Sort-Object)
    if ($devices.Count -eq 0) {
        throw "No device found. Confirm the ESP is powered on and connected to the same LAN; allow UDP port $discoveryPort through the PC firewall if prompted."
    }

    if ($devices.Count -eq 1) {
        $targetIp = $devices[0]
    }
    else {
        Write-Host "Found multiple project devices:"
        for ($i = 0; $i -lt $devices.Count; $i++) {
            Write-Host ("  {0}. {1}" -f ($i + 1), $devices[$i])
        }

        $selection = 0
        while ($selection -lt 1 -or $selection -gt $devices.Count) {
            $answer = Read-Host "Select device number"
            if (-not [int]::TryParse($answer, [ref]$selection)) {
                $selection = 0
            }
        }
        $targetIp = $devices[$selection - 1]
    }

    $uri = "http://${targetIp}:$otaPort/update"
    Write-Host ("Uploading {0:N0} bytes to discovered device {1}..." -f $firmwareLength, $targetIp)
    $request = [System.Net.HttpWebRequest]::Create($uri)
    $request.Method = "POST"
    $request.ContentType = "application/octet-stream"
    $request.ContentLength = $firmwareLength
    $request.AllowWriteStreamBuffering = $false
    $request.Timeout = 120000
    $request.ReadWriteTimeout = 120000

    $firmware = [System.IO.File]::OpenRead($firmwarePathResolved)
    try {
        $requestStream = $request.GetRequestStream()
        try {
            $firmware.CopyTo($requestStream)
        }
        finally {
            $requestStream.Dispose()
        }
    }
    finally {
        $firmware.Dispose()
    }

    try {
        $response = $request.GetResponse()
    }
    catch [System.Net.WebException] {
        $failure = $_.Exception
        if ($failure.Response -ne $null) {
            $errorResponse = $failure.Response
            $reader = New-Object System.IO.StreamReader($errorResponse.GetResponseStream())
            try {
                $responseText = $reader.ReadToEnd().Trim()
            }
            finally {
                $reader.Dispose()
                $errorResponse.Close()
            }
            throw "OTA server rejected the upload ($($errorResponse.StatusCode)): $responseText"
        }
        throw
    }

    try {
        $reader = New-Object System.IO.StreamReader($response.GetResponseStream())
        try {
            $responseText = $reader.ReadToEnd().Trim()
        }
        finally {
            $reader.Dispose()
        }
    }
    finally {
        $response.Close()
    }

    Write-Host "OTA upload succeeded: $responseText"
    Write-Host "The device is rebooting into the new firmware."
}
catch {
    Write-Error $_
    exit 1
}