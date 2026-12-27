#ifndef IRON_CALIBRATION_H
#define IRON_CALIBRATION_H

struct ChannelCalibration {
    const char* sensor_id;
    float offset;
    float gain;
    bool calibrated;
};

float apply_calibration(float raw_value, const ChannelCalibration& cal);
const ChannelCalibration& get_channel_calibration(const char* channel_name);

#endif
