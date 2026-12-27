#ifndef IRON_COMMUNICATION_H
#define IRON_COMMUNICATION_H

#include "data_acquisition.h"
#include "health_monitor.h"
#include "timestamp_manager.h"
#include <stdint.h>

uint16_t compute_crc16_ccitt(const char* data, unsigned int len);

class SerialCommunicator {
public:
    void begin(unsigned long baud);
    bool send_measurement_packet(
        const AcquisitionFrame& frame,
        TimestampManager& ts_mgr,
        const HealthMonitor& health);
};

#endif
