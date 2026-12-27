#include "timestamp_manager.h"
#include <Arduino.h>
#include <stdio.h>

TimestampManager::TimestampManager() : sequence_(0), last_millis_(0), overflow_offset_ms_(0) {}

uint32_t TimestampManager::next_sequence() {
    sequence_ += 1;
    return sequence_;
}

uint64_t TimestampManager::monotonic_ms() {
    uint32_t now = millis();
    if (now < last_millis_) {
        overflow_offset_ms_ += (1ULL << 32);
    }
    last_millis_ = now;
    return overflow_offset_ms_ + static_cast<uint64_t>(now);
}

void TimestampManager::format_monotonic_iso(uint64_t ms, char* out_buf, unsigned int buf_len) {
    // Without RTC/NTP, emit explicit monotonic uptime timestamp ("mono_ms:<val>")
    // so the Raspberry Pi gateway never mistakes relative clock ticks for UTC wall time.
    snprintf(out_buf, buf_len, "mono_ms:%llu", static_cast<unsigned long long>(ms));
}
