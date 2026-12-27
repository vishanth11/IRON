#include "calibration.h"
#include <string.h>

// Default uncalibrated placeholders (offset=0, gain=1, calibrated=false).
// Replace ONLY after verified reference-instrument calibration on the bench.
static const ChannelCalibration CAL_TABLE[] = {
    {"voltage_v", 0.0f, 1.0f, false},
    {"current_a", 0.0f, 1.0f, false},
    {"surface_temp_c", 0.0f, 1.0f, false},
    {"ambient_temp_c", 0.0f, 1.0f, false},
};

float apply_calibration(float raw_value, const ChannelCalibration& cal) {
    return (raw_value * cal.gain) + cal.offset;
}

const ChannelCalibration& get_channel_calibration(const char* channel_name) {
    for (size_t i = 0; i < sizeof(CAL_TABLE) / sizeof(CAL_TABLE[0]); ++i) {
        if (strcmp(CAL_TABLE[i].sensor_id, channel_name) == 0) {
            return CAL_TABLE[i];
        }
    }
    return CAL_TABLE[0];
}
