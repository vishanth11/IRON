#include "data_acquisition.h"
#include "../include/config.h"
#include <math.h>

DataAcquisition::DataAcquisition(SensorManager& sensors)
    : sensors_(sensors),
      last_electrical_ms_(0),
      last_thermal_ms_(0),
      cached_surface_temp_{"surface_temp_c", NAN, "degC", "uninitialized", false},
      cached_ambient_temp_{"ambient_temp_c", NAN, "degC", "uninitialized", false} {}

bool DataAcquisition::poll_nonblocking(uint64_t now_ms, AcquisitionFrame& out_frame, uint32_t seq) {
    bool thermal_due = (now_ms - last_thermal_ms_) >= THERMAL_POLL_INTERVAL_MS;
    if (thermal_due) {
        last_thermal_ms_ = now_ms;
        cached_surface_temp_ = sensors_.read_surface_temperature();
        cached_ambient_temp_ = sensors_.read_ambient_temperature();
    }

    bool electrical_due = (now_ms - last_electrical_ms_) >= ELECTRICAL_POLL_INTERVAL_MS;
    if (!electrical_due && !thermal_due) {
        return false;
    }
    if (electrical_due) {
        last_electrical_ms_ = now_ms;
    }

    out_frame.sequence_number = seq;
    out_frame.source_monotonic_ms = now_ms;
    out_frame.voltage = sensors_.read_voltage();
    out_frame.current = sensors_.read_current();
    out_frame.surface_temp = cached_surface_temp_;
    out_frame.ambient_temp = cached_ambient_temp_;
    out_frame.has_thermal_update = thermal_due;
    return true;
}
