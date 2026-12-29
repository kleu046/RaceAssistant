# RaceAssistant Assetto Corsa telemetry

Original Assetto Corsa exposes telemetry through shared memory on the Windows
game PC. `sender.py` reads that memory and sends selected fields as JSON over
UDP. `main.py` receives those packets on the other computer. SimHub can keep
running; its UDP Relay plugin is not needed for this path.

## 1. Start the receiver

On the receiving computer, run:

```sh
python main.py --host 0.0.0.0 --port 20777
```

`0.0.0.0` listens on all local IPv4 interfaces. Allow inbound UDP port `20777`
in the receiver computer's firewall.

## 2. Start the sender on the Assetto Corsa PC

Copy this project to the Windows PC that runs Assetto Corsa, then install the
shared-memory reader:

```powershell
py -m pip install py-assettocorsa
```

While AC is in an active driving session, run `sender.py`, replacing the
address with the receiver computer's LAN IP:

```powershell
py sender.py --target-ip 192.168.4.40 --port 20777
```

The sender transmits at 20 packets per second by default. Change the rate with
`--rate`, for example `--rate 30`. The sender terminal reports when it can read
AC shared memory and periodically prints the current speed, RPM, and gear.

## Packet format

The sender emits one UTF-8 JSON object per UDP datagram with `car`, `track`,
`car_position`, `current_lap_time`, `last_lap_time`, `speed_kmh`, `gear`,
`throttle`, and `brake`. The lap times are the integer millisecond values from
Assetto Corsa shared memory. The receiver prints each object. For another
simulator or a different set of fields, update the sender's `make_payload`
function.
