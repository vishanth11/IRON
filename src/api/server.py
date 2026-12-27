"""Standalone local HTTP API entrypoint for the React frontend & Streamlit parity."""
from __future__ import annotations

import argparse
import signal
import sys
import time

from src.api.monitoring_api import MonitoringAPI, start_http_server
from src.runtime.replay_controller import get_shared_controller


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IRON Transformer Edge AI Monitoring HTTP Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default="data/monitoring.db")
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)

    controller = get_shared_controller(db_path=args.db_path, root=args.root)
    api = MonitoringAPI(controller)
    server, _ = start_http_server(api, host=args.host, port=args.port)
    print(f"IRON Monitoring API listening on http://{args.host}:{server.server_address[1]}", flush=True)

    stopping = False

    def _handle_signal(_sig: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        while not stopping:
            time.sleep(0.5)
    finally:
        server.shutdown()
        server.server_close()
        controller.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
