"""Print host platform, CPU architecture, memory, and Python runtime details."""
from __future__ import annotations

import json
import os
import platform


def collect_system_info() -> dict:
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "is_arm_architecture": "arm" in platform.machine().lower() or "aarch64" in platform.machine().lower(),
    }


if __name__ == "__main__":
    print(json.dumps(collect_system_info(), indent=2))
