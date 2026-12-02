#!/usr/bin/env python3
"""
Local multi-job Stratum v2 stress test verifying that arc-pearl-miner produces
0 'A: rebuilt Merkle root does not match device commitment' proof build failures
across rapid job switches and full 4-panel scans.
"""
import argparse
import json
import pathlib
import socket
import subprocess
import threading
import time

BASE_HEADER = (
    "0000002015f2df1efed4d9bac26dcf7a0a98cec052505cb9e7cf5da123d4e3931"
    "ad6550a0b03c9b3f015c2d70acd28431a51a532a3045eb5d8ceb65f6c51694b4"
    "c3cc6332cde0f6b7ffa3e17"
)
TEST_TARGET = "0000000000018000000000000000000000000000000000000000000000000000"


class MultiJobStratum:
    def __init__(self, job_interval_s: float = 8.0):
        self.headers = [BASE_HEADER[:-4] + f"{i:04x}" for i in range(16)]
        self.job_interval_s = job_interval_s
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.srv.listen(4)
        self.srv.settimeout(0.5)
        self.stop_evt = threading.Event()
        self.submits = 0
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
        authed = False
        idx = 0
        next_t = 0.0

        def send_job(k):
            msg = json.dumps({
                "id": None,
                "method": "mining.notify",
                "params": {
                    "job_id": f"{k:08x}_test",
                    "header": self.headers[k % len(self.headers)],
                    "target": TEST_TARGET,
                    "height": 152000 + k,
                    "cert_version": 3,
                },
            }) + "\n"
            conn.sendall(msg.encode())

        try:
            while not self.stop_evt.is_set():
                if authed and time.perf_counter() >= next_t:
                    idx += 1
                    send_job(idx)
                    next_t = time.perf_counter() + self.job_interval_s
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
                        req = json.loads(line.decode("utf-8", errors="ignore"))
                    except Exception:
                        continue
                    m = req.get("method", "")
                    rid = req.get("id", 1)
                    if m == "mining.authorize":
                        conn.sendall((json.dumps({"id": rid, "error": None, "result": True, "type": "v2"}) + "\n").encode())
                        send_job(0)
                        authed = True
                        next_t = time.perf_counter() + self.job_interval_s
                    elif m == "mining.submit":
                        self.submits += 1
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=int, default=40)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--throttle", type=str, default="low")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    exe = root / "arc-pearl-miner.exe"
    srv = MultiJobStratum(job_interval_s=8.0)
    cmd = [
        str(exe),
        "--devices", str(args.device),
        "--ocl-throttle", args.throttle,
        "--pool", f"stratum+tcp://127.0.0.1:{srv.port}",
        "--wallet", "prl1merklecheck",
        "--worker", "selftest",
    ]
    out = []
    p = subprocess.Popen(cmd, cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    rt = threading.Thread(target=lambda: out.extend(p.stdout), daemon=True)
    rt.start()
    time.sleep(args.dur)
    p.terminate()
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
    rt.join(timeout=3)
    srv.close()

    selftest_1b = any("4 sub-roots, 1 block): identical" in l for l in out)
    selftest_2b = any("257 sub-roots, 2 blocks): identical" in l for l in out)
    hits = sum(1 for l in out if "plain_proof SHARE" in l)
    fails = sum(1 for l in out if "rebuilt Merkle root" in l or "proof build failed" in l)
    print(f"selftest_1block={selftest_1b} selftest_2block={selftest_2b} hits={hits} submits={srv.submits} fails={fails}")
    if not (selftest_1b and selftest_2b) or fails > 0 or srv.submits == 0:
        for l in out:
            if any(k in l for k in ["MISMATCH", "failed", "error", "Error"]):
                print("  LOG:", l.strip()[:160])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
