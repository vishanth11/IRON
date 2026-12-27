#include "health_monitor.h"
#include <Arduino.h>

HealthMonitor::HealthMonitor() : sensor_errors_(0), tx_errors_(0) {}

void HealthMonitor::record_sensor_error() {
    sensor_errors_ += 1;
}

void HealthMonitor::record_tx_error() {
    tx_errors_ += 1;
}

uint32_t HealthMonitor::free_heap_bytes() const {
    return ESP.getFreeHeap();
}
