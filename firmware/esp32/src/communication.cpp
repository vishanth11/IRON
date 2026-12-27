#include "communication.h"
#include "../include/config.h"
#include <Arduino.h>
#include <ArduinoJson.h>
#include <math.h>
#include <string.h>

uint16_t compute_crc16_ccitt(const char* data, unsigned int len) {
    uint16_t crc = 0xFFFF;
    for (unsigned int i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(static_cast<uint8_t>(data[i])) << 8;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) : (crc << 1);
        }
    }
    return crc;
}

static void add_reading(JsonObject parent, const SensorReading& r) {
    JsonObject obj = parent[r.channel].to<JsonObject>();
    if (isfinite(r.value)) {
        obj["value"] = r.value;
    } else {
        obj["value"] = nullptr;
    }
    obj["unit"] = r.unit;
    obj["quality"] = r.quality;
    obj["calibrated"] = r.calibrated;
}

void SerialCommunicator::begin(unsigned long baud) {
    Serial.begin(baud);
}

bool SerialCommunicator::send_measurement_packet(
    const AcquisitionFrame& frame,
    TimestampManager& ts_mgr,
    const HealthMonitor& health) {
    JsonDocument doc;
    char src_ts[32];
    char tx_ts[32];
    ts_mgr.format_monotonic_iso(frame.source_monotonic_ms, src_ts, sizeof(src_ts));
    ts_mgr.format_monotonic_iso(ts_mgr.monotonic_ms(), tx_ts, sizeof(tx_ts));

    doc["device_id"] = DEVICE_ID;
    doc["firmware_version"] = FIRMWARE_VERSION;
    doc["sequence_number"] = frame.sequence_number;
    doc["source_timestamp"] = src_ts;
    doc["transmission_timestamp"] = tx_ts;
    doc["data_source"] = ENABLE_OFFLINE_BENCH_TEST_PATTERN ? "synthetic_test" : "real_hardware";

    JsonObject meas = doc["measurements"].to<JsonObject>();
    add_reading(meas, frame.voltage);
    add_reading(meas, frame.current);
    add_reading(meas, frame.surface_temp);
    add_reading(meas, frame.ambient_temp);

    JsonObject h = doc["health"].to<JsonObject>();
    h["uptime_ms"] = frame.source_monotonic_ms;
    h["free_heap_bytes"] = health.free_heap_bytes();
    h["sensor_errors"] = health.sensor_errors();
    h["tx_errors"] = health.tx_errors();

    String payload;
    serializeJson(doc, payload);
    uint16_t crc = compute_crc16_ccitt(payload.c_str(), payload.length());
    char crc_hex[8];
    snprintf(crc_hex, sizeof(crc_hex), "%04X", crc);

    // Frame format: <json>|CRC:<hex>\n
    size_t written = Serial.print(payload);
    written += Serial.print("|CRC:");
    written += Serial.println(crc_hex);
    return written > 0;
}
