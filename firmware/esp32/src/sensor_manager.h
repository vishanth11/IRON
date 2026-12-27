#ifndef IRON_SENSOR_MANAGER_H
#define IRON_SENSOR_MANAGER_H

struct SensorReading {
    const char* channel;
    float value;
    const char* unit;
    const char* quality;  // "valid", "disconnected", "out_of_range", "uninitialized"
    bool calibrated;
};

class SensorManager {
public:
    void begin();
    SensorReading read_voltage();
    SensorReading read_current();
    SensorReading read_surface_temperature();
    SensorReading read_ambient_temperature();
    bool is_range_valid(float value, float min_v, float max_v) const;
};

#endif
