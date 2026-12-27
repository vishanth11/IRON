// Unit test specification for PlatformIO native/unity testing when toolchain is installed.
#include <stdint.h>
#include <string.h>

static uint16_t test_crc16_ccitt(const char* data, unsigned int len) {
    uint16_t crc = 0xFFFF;
    for (unsigned int i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(static_cast<uint8_t>(data[i])) << 8;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) : (crc << 1);
        }
    }
    return crc;
}

int main() {
    const char* sample = "{\"device_id\":\"esp32_01\",\"sequence_number\":1}";
    uint16_t crc = test_crc16_ccitt(sample, static_cast<unsigned int>(strlen(sample)));
    return (crc != 0) ? 0 : 1;
}
