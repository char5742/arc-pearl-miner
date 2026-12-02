#!/usr/bin/env python3
"""
Benchmark Intel Arc (XeHPG / Xe2) software tuning knobs for arc-pearl-miner:
  - --ocl-throttle (off vs low): measures CPU core usage vs TMAC/s and GPU power
  - CASE5_BSLICE_SCALE / CASE5_XOR_ACC_SLM / panel batching under power limit

Usage:
  python tools/bench_b570.py --dur 22 --device 0
"""
import argparse
import json
import os
import pathlib
import re
import socket
import statistics
import subprocess
import threading
import time


HEADER_HEX = (
    "0000002015f2df1efed4d9bac26dcf7a0a98cec052505cb9e7cf5da123d4e3931"
    "ad6550a0b03c9b3f015c2d70acd28431a51a532a3045eb5d8ceb65f6c51694b4"
    "c3cc6332cde0f6b7ffa3e17"
)
# Very hard target so benchmark measures uninterrupted full 4-panel scans
HARD_TARGET = "0000000000000000010000000000000000000000000000000000000000000000"


class BenchStratum:
    def __init__(self):
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.srv.listen(4)
        self.srv.settimeout(0.5)
        self.stop_evt = threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while not self.stop_evt.is_set():
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        conn.settimeout(0.5)
        buf = b""
        try:
            while not self.stop_evt.is_set():
                try:
                    data = conn.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line.decode("utf-8", errors="ignore"))
                    except Exception:
                        continue
                    m = msg.get("method", "")
                    rid = msg.get("id", 1)
                    if m == "mining.authorize":
                        resp = json.dumps({"id": rid, "error": None, "result": True, "type": "v2"}) + "\n"
                        notify = json.dumps({
                            "id": None,
                            "method": "mining.notify",
                            "params": {
                                "job_id": "00000000_bench",
                                "header": HEADER_HEX,
                                "target": HARD_TARGET,
                                "height": 152000,
                                "cert_version": 3,
                            },
                        }) + "\n"
                        conn.sendall((resp + notify).encode())
                    elif m == "mining.submit":
                        conn.sendall((json.dumps({"id": rid, "error": None, "result": True}) + "\n").encode())
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def close(self):
        self.stop_evt.set()
        try:
            self.srv.close()
        except Exception:
            pass


def read_gpu_status(arc_tune: pathlib.Path, ms: int = 1500):
    if not arc_tune.exists():
        return {}
    p = subprocess.run([str(arc_tune), "status", str(ms)], capture_output=True, text=True)
    if p.returncode != 0:
        return {}
    try:
        return json.loads(p.stdout)
    except Exception:
        return {}


def get_proc_cpu_sec(pid: int) -> float:
    p = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid} -ErrorAction SilentlyContinue).CPU"],
        capture_output=True,
        text=True,
    )
    try:
        return float(p.stdout.strip())
    except Exception:
        return -1.0


def run_case(root: pathlib.Path, label: str, extra_args, extra_env, device: int, dur_s: int):
    miner = root / "arc-pearl-miner.exe"
    arc_tune = root / "arc-tune.exe"
    srv = BenchStratum()
    env = os.environ.copy()
    env.update(extra_env)
    cmd = [
        str(miner),
        "--devices", str(device),
        "--pool", f"stratum+tcp://127.0.0.1:{srv.port}",
        "--wallet", "prl1benchwallet",
        "--worker", "bench",
    ] + list(extra_args)

    out_lines = []
    p = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rt = threading.Thread(target=lambda: out_lines.extend(p.stdout), daemon=True)
    rt.start()

    # Wait for warmup, sample IGCL telemetry mid-run, and read process CPU time right before termination
    time.sleep(max(4.0, dur_s * 0.45))
    gpu = read_gpu_status(arc_tune, 2000)
    remain = max(1.0, dur_s - (max(4.0, dur_s * 0.45) + 2.0))
    time.sleep(remain)
    cpu_sec = get_proc_cpu_sec(p.pid)
    p.terminate()
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
    rt.join(timeout=3)
    srv.close()

    # Parse steady-state attempts (skip first 3 warmup attempts)
    rates = []
    preps = []
    scans = []
    selftest_ok = 0
    for l in out_lines:
        if "self-test" in l and "identical" in l:
            selftest_ok += 1
        m = re.search(r"attempt timing: prep=([\d.]+)s scan=([\d.]+)s ([\d.]+) TMAC/s", l)
        if m:
            preps.append(float(m.group(1)))
            scans.append(float(m.group(2)))
            rates.append(float(m.group(3)))

    steady_rates = rates[3:] if len(rates) > 4 else rates
    steady_preps = preps[3:] if len(preps) > 4 else preps
    steady_scans = scans[3:] if len(scans) > 4 else scans
    tmac = statistics.mean(steady_rates) if steady_rates else 0.0
    eff_tmac = (70.368744 / (statistics.mean(steady_preps) + statistics.mean(steady_scans))) if steady_scans else 0.0
    watts = float(gpu.get("gpu_power_w", 0.0) or 0.0)
    mhz = float(gpu.get("gpu_clock_mhz", 0.0) or 0.0)
    temp = float(gpu.get("gpu_temp_c", 0.0) or 0.0)
    volt = float(gpu.get("gpu_voltage_v", 0.0) or 0.0)
    tmac_w = (eff_tmac / watts) if watts > 0 else 0.0
    cpu_pct = (cpu_sec / dur_s * 100.0) if cpu_sec >= 0 else -1.0

    rec = {
        "label": label,
        "attempts": len(rates),
        "selftest_pass": selftest_ok,
        "scan_tmac": round(tmac, 3),
        "eff_tmac": round(eff_tmac, 3),
        "prep_ms": round(statistics.mean(steady_preps) * 1000, 2) if steady_preps else 0.0,
        "gpu_w": round(watts, 2),
        "eff_tmac_per_w": round(tmac_w, 4),
        "clock_mhz": round(mhz, 1),
        "volt_v": round(volt, 4),
        "temp_c": round(temp, 1),
        "cpu_core_pct": round(cpu_pct, 1),
    }
    print(
        f"{label:28s} | n={rec['attempts']:2d} | scan={rec['scan_tmac']:6.2f} eff={rec['eff_tmac']:6.2f} TMAC/s "
        f"| {rec['gpu_w']:6.2f}W ({rec['eff_tmac_per_w']:.4f} TH/W) | {rec['clock_mhz']:6.1f}MHz {rec['volt_v']:.3f}V "
        f"{rec['temp_c']:4.1f}C | CPU={rec['cpu_core_pct']:5.1f}% | st={selftest_ok}",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=int, default=22, help="Seconds per config")
    ap.add_argument("--device", type=int, default=0, help="Intel GPU device index")
    ap.add_argument("--json-out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    cases = [
        ("busy-wait (ARC_BUSY_WAIT=1)", [], {"ARC_BUSY_WAIT": "1"}),
        ("low-cpu wait (default)", [], {}),
        ("low-cpu + bslice=1.5", [], {"CASE5_BSLICE_SCALE": "1.5"}),
        ("low-cpu + bslice=2.0", [], {"CASE5_BSLICE_SCALE": "2.0"}),
        ("low-cpu + panel=2048", ["--batch-size", "2048", "--row-period-batch", "2048"], {}),
    ]

    results = []
    for label, extra_args, extra_env in cases:
        results.append(run_case(root, label, extra_args, extra_env, args.device, args.dur))
        time.sleep(1.0)

    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
