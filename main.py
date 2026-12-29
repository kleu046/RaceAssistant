"""Receive UDP telemetry forwarded by SimHub."""

from __future__ import annotations

import argparse
import json
import socket
from datetime import datetime
from typing import Any


DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 20777
MAX_DATAGRAM_SIZE = 65_535
PREVIEW_BYTES = 48


def format_packet(packet: bytes) -> str:
    """Show JSON/text packets as text and binary packets as a short hex preview."""
    try:
        text = packet.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        text = ""

    if text:
        try:
            value: Any = json.loads(text)
        except json.JSONDecodeError:
            # Keep readable non-JSON packets useful for custom SimHub outputs.
            if text.isprintable():
                return text[:1000] + ("…" if len(text) > 1000 else "")
        else:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    preview = packet[:PREVIEW_BYTES].hex(" ")
    if len(packet) > PREVIEW_BYTES:
        preview += " …"
    return f"<binary packet: {len(packet)} bytes; hex: {preview}>"


def receive(host: str, port: int) -> None:
    """Listen for datagrams and print each packet with its sender address."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((host, port))
        print(f"Listening for UDP telemetry on {host}:{port} (Ctrl+C to stop)")

        try:
            while True:
                packet, sender = sock.recvfrom(MAX_DATAGRAM_SIZE)
                timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                print(f"{timestamp}  {sender[0]}:{sender[1]}  {format_packet(packet)}", flush=True)
        except KeyboardInterrupt:
            print("\nStopped listening.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Receive UDP telemetry forwarded by SimHub.")
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"local interface to listen on (default: {DEFAULT_HOST}, all IPv4 interfaces)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"UDP port to listen on (default: {DEFAULT_PORT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    receive(args.host, args.port)


if __name__ == "__main__":
    main()
