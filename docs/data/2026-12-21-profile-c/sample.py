"""Read numeric storage counters and GPU telemetry during a private window."""
import json
import pathlib
import subprocess
import sys
import threading
import time

base = pathlib.Path(sys.argv[1])
origin = int(sys.argv[2])
devices = sys.argv[3:]
stop = threading.Event()


def now():
    return round(time.monotonic() * 1000 - origin, 2)


def monitor_gpu():
    fields = 'index,utilization.gpu,utilization.memory,memory.used,memory.free,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory'
    with (base / 'gpu.jsonl').open('x') as out:
        while not stop.is_set():
            t = now()
            try:
                lines = subprocess.check_output(['nvidia-smi', '--query-gpu=' + fields,
                                                 '--format=csv,noheader,nounits'], timeout=4)
                rows = [[float(v) for v in row.split(b',')] for row in lines.splitlines()]
                if len(rows) == 2 and all(len(r) == 9 for r in rows):
                    print(json.dumps([t, now(), *rows], separators=(',', ':')), file=out, flush=True)
            except (subprocess.SubprocessError, ValueError):
                pass
            stop.wait(1)


def sample(device):
    data = pathlib.Path('/sys/class/block', device, 'stat').read_text().split()
    return [int(data[i]) for i in (0, 2, 3, 4, 6, 7, 8, 9, 10)]


def pressure():
    return int(pathlib.Path('/proc/pressure/io').read_text().splitlines()[0].split('total=')[1])


thread = threading.Thread(target=monitor_gpu, daemon=True)
thread.start()
with (base / 'io.jsonl').open('x') as out:
    previous = [sample(d) for d in devices]
    psi = pressure()
    start = now()
    limit = start + 1800000
    while not (base / 'end-metrics').exists() and now() < limit:
        time.sleep(0.25)
        current = [sample(d) for d in devices]
        p = pressure()
        diff = [[v - before[i] if i != 6 else v for i, v in enumerate(after)]
                for before, after in zip(previous, current)]
        end = now()
        print(json.dumps([start, end, p - psi, *diff], separators=(',', ':')), file=out, flush=True)
        previous, psi, start = current, p, end
stop.set()
thread.join(timeout=5)
