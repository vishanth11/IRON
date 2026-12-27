#include "sensor_manager.h"
#include "calibration.h"
#include "../include/config.h"
#include <Arduino.h>
#include <math.h>

void SensorManager::begin() {
    analogReadResolution(12);
    pinMode(PIN_VOLTAGE_ADC, INPUT);
    pinMode(PIN_CURRENT_ADC, INPUT);
}

bool SensorManager::is_range_valid(float value, float min_v, float max_v) const {
    return isfinite(value) && value >= min_v && value <= max_v;
}

SensorReading SensorManager::read_voltage() {
    const ChannelCalibration& cal = get_channel_calibration("voltage_v");
#if ENABLE_OFFLINE_BENCH_TEST_PATTERN
    float raw = 12.0f;
    float val = apply_calibration(raw, cal);
    return {"voltage_v", val, "V", is_range_valid(val, VOLTAGE_MIN_V, VOLTAGE_MAX_V) ? "valid" : "out_of_range", cal.calibrated};
#else
    int adc = analogRead(PIN_VOLTAGE_ADC);
    if (adc <= 0 || adc >= 4095) {
        return {"voltage_v", NAN, "V", "disconnected", cal.calibrated};
    }
    float volts_pin = (static_cast<float>(adc) / 4095.0f) * 3.3f;
    float val = apply_calibration(volts_pin, cal);
    return {"voltage_v", val, "V", is_range_valid(val, VOLTAGE_MIN_V, VOLTAGE_MAX_V) ? "valid" : "out_of_range", cal.calibrated};
#endif
}

SensorReading SensorManager::read_current() {
    const ChannelCalibration& cal = get_channel_calibration("current_a");
#if ENABLE_OFFLINE_BENCH_TEST_PATTERN
    float raw = 0.5f;
    float val = apply_calibration(raw, cal);
    return {"current_a", val, "A", is_range_valid(val, CURRENT_MIN_A, CURRENT_MAX_A) ? "valid" : "out_of_range", cal.calibrated};
#else
    int adc = analogRead(PIN_CURRENT_ADC);
    if (adc <= 0 || adc >= 4095) {
        return {"current_a", NAN, "A", "disconnected", cal.calibrated};
    }
    float volts_pin = (static_cast<float>(adc) / 4095.0f) * 3.3f;
    float val = apply_calibration(volts_pin, cal);
    return {"current_a", val, "A", is_range_valid(val, CURRENT_MIN_A, CURRENT_MAX_A) ? "valid" : "out_of_range", cal.calibrated};
#endif
}

SensorReading SensorManager::read_surface_temperature() {
    const ChannelCalibration& cal = get_channel_calibration("surface_temp_c");
    // Digital 1-Wire probe hook: returns disconnected until OneWire/DallasTemperature bus detects ROM address
    return {"surface_temp_c", NAN, "degC", "disconnected", cal.calibrated};
}

SensorReading SensorManager::read_ambient_temperature() {
    const ChannelCalibration& cal = get_channel_calibration("ambient_temp_c");
    return {"ambient_temp_c", NAN, "degC", "disconnected", cal.calibrated};
}
