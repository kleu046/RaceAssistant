# RaceAssistant Assetto Corsa telemetry

Original Assetto Corsa exposes telemetry through shared memory on the Windows
game PC. `sender.py` reads that memory and sends selected fields as JSON over
UDP. `main.py` receives those packets on the other computer. SimHub can keep
running; its UDP Relay plugin is not needed for this path.

Using [uv](https://docs.astral.sh/uv/) is the suggested way to install the
Python dependencies and run the scripts. Run `uv sync` in the project folder
on each computer, then use `uv run python ...` to launch the script there.

## 1. Start the receiver

Ollama is required on the receiving computer, which runs `main.py`. The race
assistant uses an AI model that runs locally on that computer. The configured
race engineer model is `qwen3.5:4b`; change `RACE_ENGINEER_MODEL` in
`raceassistant/config.py` if you want to use a different Ollama model. The
`phonon` model is used for spoken advice.

Install the project dependencies and download the configured models:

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

On Windows, you can also start the receiver with `receive ac telemetry.bat`.
Before running it, replace the placeholder in its `cd /d` line with the full
path to this project folder on the receiving computer.

Use `--diagnostic` instead of the default graph to print received packets.

`0.0.0.0` listens on all local IPv4 interfaces. Allow inbound UDP port `20777`
in the receiver computer's firewall.

## 2. Start the sender on the Assetto Corsa PC

Copy this project to the Windows PC that runs Assetto Corsa. From the project
folder, sync its dependencies, including the shared-memory reader:

```powershell
uv sync
```

While AC is in an active driving session, run `sender.py`, replacing the
address with the receiver computer's LAN IP:

```powershell
uv run python sender.py --target-ip 192.168.4.40 --port 20777
```

If you prefer not to use `uv`, install the shared-memory reader with
`py -m pip install py-assettocorsa`, then run the sender command above with
`py sender.py` instead of `uv run python sender.py`.

If you use `send ac telemetry.bat` to start the sender, edit its `cd /d` line
and replace `C:\REPLACE\WITH\PROJECT\PATH` with the full path to this project
folder on the Assetto Corsa PC. Also set `--target-ip` in the batch file to the
receiving computer's LAN IP address.

The sender transmits at 20 packets per second by default. Change the rate with
`--rate`, for example `--rate 30`. The sender terminal reports when it connects
to AC shared memory.

## Packet format

The sender emits one UTF-8 JSON object per UDP datagram with car and track IDs,
`tyre_compound`, normalized `car_position`, world coordinates `x`, `y`, and `z`,
lap timing, speed, gear, throttle, brake, steering angle, the three-component
`acc_g` vector, and `lateral_g`. On receipt, text metadata is cleaned of
nonprinting characters and numeric signals are converted to finite values;
invalid required position or speed drops the packet, while invalid optional
signals are left unavailable to downstream analysis. After a valid lap
completes, the receiver uses steering and horizontal X/Z path curvature to
detect sustained turns. Lateral G supports strong-curvature detections but
cannot create a corner on its own, reducing false turns from steering
corrections. Turns are numbered by apex `car_position`. The turn numbers are
added to the last lap
and saved best-lap telemetry. Each telemetry chart overlays current, last
completed, and best laps against normalized lap position; the best lap is loaded
from disk and current and last laps are kept in memory. The plot overlays
current telemetry with last and best laps only when their tyre compound matches
the current compound. The plot title shows the received compound beside the car model, and
last and best lap times are shown only when their recorded compound matches.
The race engineer compares a lap against the stored best only when both tyre
compounds are known and match. It ranks short zones where elapsed time falls
further behind, then uses detected-corner entry, apex, exit, braking, and
throttle data to support one testable focus. Corner numbers are inferred from
telemetry and are only used as turn labels when the last and best lap agree.
The most recent valid lap is written to
`record/<car>__<track>_last.csv`, overwriting that file on the next completed
lap. A new best is saved separately for each tyre compound as
`record/<car>__<track>__tyre_<compound>_best.csv`; an unavailable compound uses
`tyre_unknown`. Existing legacy best files are imported when their recorded
compound matches the live compound. If there is no matching best yet, a matching
saved latest lap seeds that compound's first best.
The live track map uses a flat X/Z view, with turns
numbered by apex position from normalized position 0; each offset map badge
shows the turn number and normalized position. The gear plot shows the
normalized-position x ticks. The best lap has blue/red throttle/brake gradients that fade
with input strength. The last lap uses a thinner throttle line that darkens to
black with a pale outline, plus a brighter yellow brake gradient. Both last-lap
lines fade with input and reach opacity 1.0 at full input. The map hides
coordinate axes and grid on a dark background. A moving 10-second current-lap
trail shows throttle in green and brake in magenta, with a white marker at the
car's current position. Isolated throttle spikes are
smoothed for plotting; brief neutral gear blips above
8 km/h are suppressed, while sustained neutral and stopped neutral remain.
For another simulator or different fields, update the sender's `make_payload`
function.

## Lap record storage

Lap records are saved locally in this project's `record/` folder as CSV files,
including the tyre compound associated with each completed lap time.
The receiver keeps the latest valid lap per car and track, plus a separate best
lap per car, track, and tyre compound;
the latest file is overwritten when another valid lap completes, and the best
file is updated only when a faster lap is recorded. These records are stored on
the receiving computer that runs `main.py`.

## Python code layout

`main.py` is the receiver entry point and `sender.py` reads Assetto Corsa shared
memory. Receiver logic lives in `raceassistant/`: `telemetry.py` parses and
analyzes samples, `laps.py` tracks laps and writes CSV records, `engineer.py`
builds race-engineer advice, `plotting.py` draws the live display, and
`receiver.py` handles diagnostic packet output. Shared data types and settings
are in `models.py` and `config.py`.

## License

RaceAssistant is licensed under the MIT License. See [LICENSE](LICENSE) for the
full license text.
