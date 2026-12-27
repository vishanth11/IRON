#ifndef IRON_HEALTH_MONITOR_H
#define IRON_HEALTH_MONITOR_H

#include <stdint.h>

class HealthMonitor {
public:
    HealthMonitor();
    void record_sensor_error();
    void record_tx_error();
    uint32_t sensor_errors() const { return sensor_errors_; }
    uint32_t tx_errors() const { return tx_errors_; }
    uint32_t free_heap_bytes() const;

private:
    uint32_t sensor_errors_;
    uint32_t tx_errors_;
};

#endif
