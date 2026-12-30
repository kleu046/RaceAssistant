# RaceAssistant Assetto Corsa telemetry

Original Assetto Corsa exposes telemetry through shared memory on the Windows
game PC. `sender.py` reads that memory and sends selected fields as JSON over
UDP. `main.py` receives those packets on the other computer. SimHub can keep
running; its UDP Relay plugin is not needed for this path.

## 1. Start the receiver

On the receiving computer, install the project dependencies and run the live
plot:

```sh
uv sync
ollama pull qwen3.5:4b
ollama pull phonon
uv run python main.py --host 0.0.0.0 --port 20777
```

Keep Ollama running on the receiving computer. After each valid lap, the race
engineer's advice is printed in the terminal and spoken through the computer's
audio output using Ollama's `phonon` speech model. Speech playback requires an
Ollama version with speech-model support and the Ollama CLI available on `PATH`.

Use `--diagnostic` instead of the default graph to print received packets.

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
`--rate`, for example `--rate 30`. The sender terminal reports when it connects
to AC shared memory.

## Packet format

The sender emits one UTF-8 JSON object per UDP datagram with `car`, `track`,
`car_position` (normalized 0–1), world coordinates `x`, `y`, and `z`,
`completed_laps`, `current_lap_time` (integer
milliseconds), `current_lap_time_text`, `last_lap_time` (integer milliseconds),
`last_lap_time_text`, `speed_kmh`, `rpm`, `gear`, `throttle`, `brake`, `clutch`,
`steer`, and `fuel`. The receiver shows separate charts for speed, throttle and
brake, and gear. Each chart overlays current, last completed, and best laps
against normalized lap position; the best lap is loaded from disk and current
and last laps are kept in memory. Lap time readouts show current, last, and
best. When a completed lap beats the stored best, its telemetry is written to
`record/<car>__<track>_best.csv`, replacing the previous best for that
combination. Best-lap CSV files include the coordinate samples when the sender
provides them. The live graph shows a 3D track map only when the saved best lap
has usable `x`, `y`, and `z` samples. The map panel is larger, with a thicker
base trace and throttle/brake overlays. It uses a 45-degree view with the
track map's coordinate axes, grid, and labels hidden, on a dark background.
Throttle and brake overlays use brighter blue and red for stronger inputs.
Isolated throttle spikes are smoothed for plotting; brief neutral gear blips
above 8 km/h are suppressed, while sustained neutral and stopped neutral remain.
For another simulator or different fields, update the sender's `make_payload`
function.
