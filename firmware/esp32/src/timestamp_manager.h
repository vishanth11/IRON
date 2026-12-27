#ifndef IRON_TIMESTAMP_MANAGER_H
#define IRON_TIMESTAMP_MANAGER_H

#include <stdint.h>

class TimestampManager {
public:
    TimestampManager();
    uint32_t next_sequence();
    uint64_t monotonic_ms();
    void format_monotonic_iso(uint64_t ms, char* out_buf, unsigned int buf_len);

private:
    uint32_t sequence_;
    uint32_t last_millis_;
    uint64_t overflow_offset_ms_;
};

#endif
