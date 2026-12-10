#!/usr/bin/env python3
"""Board suite: build, flash and read each env on a Teensy 4.1, then print the paper's table rows.

    python3 run_suite.py                       # the paper envs (PAPER_ENVS below)
    python3 run_suite.py --envs ours_energy    # some envs
    python3 run_suite.py --summary logs        # re-print the table from saved logs, no board

Needs PlatformIO (`pio` on PATH or --pio) and pyserial (PlatformIO's own Python has it). Logs: logs/<env>.txt (serial)
and logs/<env>.build.txt (build output with the memory usage)."""
import argparse
import os
import re
import subprocess
import sys
import time

PAPER_ENVS = ["ours_energy", "ours_energy_float", "ours_tier2", "ours_tiny_double", "ours_tiny_float", "ours_tiny_speed",
              "ours_tiny_fast", "ours_tiny_lowram", "tinympc_double_q0_nox", "tinympc_float_q0_nox", "tinympc_double_nox",
              "tinympc_float_nox", "mpc_both"]
END = ("mem ", "=== done ===")       # last line of every bench


def run_env(env, pio, port, timeout):
    for attempt in range(3):         # a Teensy upload can fail transiently ("error writing to Teensy"): retry
        b = subprocess.run([pio, "run", "-e", env, "-t", "upload"], capture_output=True, text=True)
        if b.returncode == 0:
            break
        time.sleep(2)
    open(os.path.join("logs", env + ".build.txt"), "w").write(b.stdout + b.stderr)
    if b.returncode != 0:
        print("%s: build/upload failed (logs/%s.build.txt)" % (env, env))
        return False
    import serial                    # pyserial (ships with PlatformIO)
    t0 = time.time()
    while time.time() - t0 < 10:     # the board re-enumerates after the upload
        try:
            s = serial.Serial(port, 115200, timeout=1)
            break
        except serial.SerialException:
            time.sleep(0.5)
    else:
        print("%s: no serial port %s" % (env, port))
        return False
    lines, t0 = [], time.time()
    with s:
        while time.time() - t0 < timeout:
            ln = s.readline().decode(errors="replace").rstrip("\r\n")
            if ln:
                lines.append(ln)
                if ln.startswith(END):
                    break
    open(os.path.join("logs", env + ".txt"), "w").write("\n".join(lines) + "\n")
    return bool(lines) and lines[-1].startswith(END)


def dur(us):
    us = float(us)
    return "%.3g s" % (us / 1e6) if us >= 1e6 else "%.3g ms" % (us / 1e3)


def kv(line):
    return dict(re.findall(r"([A-Za-z_|]+[A-Za-z_0-9|()]*)=([^ ]+)", line))


def summary(logdir, envs):
    print("| env | cold | warm median | converged | J_cl | stack peak | flash code | RAM1 variables |")
    print("|---|---|---|---|---|---|---|---|")
    for env in envs:
        p = os.path.join(logdir, env + ".txt")
        if not os.path.exists(p):
            continue
        txt = open(p).read()
        row = {"cold": "", "med": "", "conv": "", "J": "", "stack": ""}
        loop = next((l for l in txt.splitlines() if l.startswith("loop cap=100") or l.startswith("loop maxit")), None)
        if loop:
            d = kv(loop)
            cold = d.get("cold_us")
            if cold:
                row["cold"] = dur(cold)
            if "median" in d:
                row["med"] = "%s µs" % d["median"]
            row["conv"] = d.get("converged", "")
            row["J"] = d.get("J_cl", "")
        cold = next((l for l in txt.splitlines() if l.startswith("cold maxit")), None)
        if cold and not row["cold"]:
            row["cold"] = dur(kv(cold)["t_us"])
        mem = next((l for l in txt.splitlines() if l.startswith("mem ")), None)
        if mem:
            row["stack"] = kv(mem).get("stack_peak", "") + " B"
        b = os.path.join(logdir, env + ".build.txt")
        code = ram = ""
        if os.path.exists(b):
            bt = open(b).read()
            m = re.search(r"FLASH: code:(\d+)", bt)
            code = m.group(1) + " B" if m else ""
            m = re.search(r"RAM1: variables:(\d+)", bt)
            ram = m.group(1) + " B" if m else ""
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (env, row["cold"], row["med"], row["conv"], row["J"],
                                                          row["stack"], code, ram))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--envs", nargs="+", default=PAPER_ENVS)
    ap.add_argument("--pio", default="pio")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--timeout", type=float, default=900, help="seconds to wait for one bench's last line")
    ap.add_argument("--summary", metavar="LOGDIR", help="only print the table from saved logs")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if a.summary:
        summary(a.summary, a.envs)
        return 0
    os.makedirs("logs", exist_ok=True)
    bad = [e for e in a.envs if not run_env(e, a.pio, a.port, a.timeout)]
    summary("logs", a.envs)
    if bad:
        print("incomplete:", " ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
