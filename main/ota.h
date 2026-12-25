#pragma once
/*
 * ota.h — wireless firmware update, pure ESP-IDF style.
 * ────────────────────────────────────────────────────────
 * New module, replacing ArduinoOTA (which came bundled with the Arduino
 * framework and is not available here). This is a small esp_http_server
 * endpoint that streams a raw .bin straight into esp_ota_ops — the same
 * app0/app1 OTA partition pair in partitions_16MB_ota.csv is reused
 * untouched, only the transport changed.
 *
 * The device announces itself on OTA_DISCOVERY_PORT and accepts a raw
 * firmware image at POST /update on OTA_HTTP_PORT. The project upload script
 * discovers the device automatically, so users do not need its IP address.
 *
 * This intentionally uses HTTP rather than PlatformIO's `espota` protocol,
 * which is part of arduino-esp32 and is not used by this project.
 */

void otaStart();
