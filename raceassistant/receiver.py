"""UDP packet diagnostics for the receiver."""

from __future__ import annotations

import socket
from datetime import datetime

from .config import MAX_DATAGRAM_SIZE
from .telemetry import format_packet


def receive(host: str, port: int) -> None:
    """Listen for datagrams and print them for diagnostics."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        print(f"Listening for UDP telemetry on {host}:{port} (Ctrl+C to stop)")
        try:
            while True:
                packet, sender = sock.recvfrom(MAX_DATAGRAM_SIZE)
                timestamp = datetime.now().astimezone().isoformat(
                    timespec="milliseconds"
                )
                print(
                    f"{timestamp}  {sender[0]}:{sender[1]}  {format_packet(packet)}",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("\nStopped listening.")
