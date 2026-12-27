#ifndef IRON_DATA_ACQUISITION_H
#define IRON_DATA_ACQUISITION_H

#include "sensor_manager.h"
#include <stdint.h>

struct AcquisitionFrame {
    uint32_t sequence_number;
    uint64_t source_monotonic_ms;
    SensorReading voltage;
    SensorReading current;
    SensorReading surface_temp;
    SensorReading ambient_temp;
    bool has_thermal_update;
};

class DataAcquisition {
public:
    explicit DataAcquisition(SensorManager& sensors);
    bool poll_nonblocking(uint64_t now_ms, AcquisitionFrame& out_frame, uint32_t seq);

private:
    SensorManager& sensors_;
    uint64_t last_electrical_ms_;
    uint64_t last_thermal_ms_;
    SensorReading cached_surface_temp_;
    SensorReading cached_ambient_temp_;
};

#endif
