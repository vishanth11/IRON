#include "../include/config.h"
#include "communication.h"
#include "data_acquisition.h"
#include "health_monitor.h"
#include "sensor_manager.h"
#include "timestamp_manager.h"
#include <Arduino.h>
#include <esp_task_wdt.h>
#include <string.h>

static SensorManager g_sensors;
static TimestampManager g_timestamps;
static HealthMonitor g_health;
static DataAcquisition g_acq(g_sensors);
static SerialCommunicator g_comm;

void setup() {
    g_comm.begin(SERIAL_BAUD_RATE);
    g_sensors.begin();
    esp_task_wdt_init(WDT_TIMEOUT_SECONDS, true);
    esp_task_wdt_add(nullptr);
}

void loop() {
    esp_task_wdt_reset();
    uint64_t now_ms = g_timestamps.monotonic_ms();
    AcquisitionFrame frame;
    if (g_acq.poll_nonblocking(now_ms, frame, g_timestamps.next_sequence())) {
        if (strcmp(frame.voltage.quality, "valid") != 0 ||
            strcmp(frame.current.quality, "valid") != 0) {
            g_health.record_sensor_error();
        }
        if (!g_comm.send_measurement_packet(frame, g_timestamps, g_health)) {
            g_health.record_tx_error();
        }
    }
}
