#ifndef IRON_ESP32_CONFIG_H
#define IRON_ESP32_CONFIG_H

#ifndef DEVICE_ID
#define DEVICE_ID "esp32_01"
#endif

#ifndef FIRMWARE_VERSION
#define FIRMWARE_VERSION "1.0.0"
#endif

// Communication settings (USB Serial primary transport)
#define SERIAL_BAUD_RATE 115200UL
#define WDT_TIMEOUT_SECONDS 8

// Non-blocking sampling intervals (low-rate telemetry matching Pi gateway)
#define ELECTRICAL_POLL_INTERVAL_MS 1000UL
#define THERMAL_POLL_INTERVAL_MS 2000UL
#define HEARTBEAT_INTERVAL_MS 5000UL

// Hardware pin placeholders (verify against actual isolated sensor wiring before enabling)
#define PIN_VOLTAGE_ADC 34
#define PIN_CURRENT_ADC 35
#define PIN_ONEWIRE_BUS 4

// Plausibility bounds for isolated low-voltage bench demonstration
#define VOLTAGE_MIN_V 0.0f
#define VOLTAGE_MAX_V 30.0f
#define CURRENT_MIN_A 0.0f
#define CURRENT_MAX_A 10.0f
#define TEMP_MIN_C -10.0f
#define TEMP_MAX_C 120.0f

// Safety default: 0 = require real attached sensors; never fake physical data in production
#define ENABLE_OFFLINE_BENCH_TEST_PATTERN 0

#endif  // IRON_ESP32_CONFIG_H
