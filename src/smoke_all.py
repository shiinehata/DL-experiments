"""Smoke test toàn bộ 30 thí nghiệm: mỗi thí nghiệm chạy tối đa N giây
(mặc định 300s = 5 phút). Ghi nhận trạng thái OK / TIMEOUT_OK / FAIL vào CSV.

Chiến lược:
    - Spawn `python src/run_experiment.py --run-id EXX --force` (kèm
      `--base-run-id` cho các run inference-only).
    - Đọc stdout/stderr realtime, ghi vào logs/smoke_<run>.log.
    - Sau N giây nếu vẫn còn chạy mà chưa lỗi -> kill, đánh dấu TIMEOUT_OK.
    - Nếu process kết thúc với mã != 0 trong N giây -> FAIL, kèm traceback.
    - Nếu kết thúc mã 0 (chạy hết) -> OK.

Idempotent: ghi đè CSV mỗi lần chạy.
"""

from __future__ import annotations

import argparse
import csv
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

# Bỏ qua Ctrl-Break ma (ghost CTRL_BREAK_EVENT từ process group cũ) ở tiến trình
# cha trên Windows. Vẫn cho phép Ctrl-C bình thường (sẽ raise KeyboardInterrupt).
if os.name == "nt":
    try:
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

# (run_id, base_run_id)
PLAN: list[tuple[str, str | None]] = [
    ("E00", None),
    ("E01", None),
    ("E02", None),
    ("E03", None),
    ("E04", None),
    ("E05", None),
    ("E06", None),
    ("E07", None),
    ("E08", None),
    ("E09", None),
    ("E10", None),
    ("E11", None),
    ("E12", None),
    ("E13", None),
    ("E14", None),
    ("E15", None),
    ("E16", None),
    ("E17", None),
    ("E18", None),
    ("E19", None),
    ("E20", None),
    ("E21", None),
    ("E22", None),
    ("E23", None),
    ("E24", None),
    ("E25", None),
    ("E26", "E03"),
    ("E27", "E03"),
    ("E29", "E03"),
    ("E30", "E03"),
]


def _read_tail(p: Path, n: int = 60) -> str:
    if not p.exists():
        return ""
    try:
        data = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as exc:  # noqa: BLE001
        return f"<read err: {exc}>"
    return "\n".join(data[-n:])


def _classify_tail(tail: str) -> tuple[str, str]:
    """Trả về (status_hint, summary)."""
    low = tail.lower()
    if "traceback" in low or "error" in low and "exit code" in low:
        return "FAIL", tail.splitlines()[-1] if tail else ""
    # Tiến trình chạy lành mạnh có log dạng "Đã sinh N/M" hoặc "X/N [..]" hoặc "loss"
    healthy_markers = ("đã sinh", "ã sinh", "it/s]", "loss", "train_runtime", "avg ", "s/mẫu", "s/m")
    if any(m in tail.lower() for m in healthy_markers):
        return "HEALTHY", "có tiến trình"
    return "UNKNOWN", "không có marker rõ ràng"


def run_one(
    run_id: str,
    base_run_id: str | None,
    timeout_sec: int,
    log_dir: Path,
    python_exe: str,
) -> dict:
    log_path = log_dir / f"smoke_{run_id}.log"
    cmd = [
        python_exe,
        "-u",
        "src/run_experiment.py",
        "--run-id",
        run_id,
        "--force",
    ]
    if base_run_id is not None:
        cmd += ["--base-run-id", base_run_id]

    print(f"\n=== [{run_id}] START (timeout={timeout_sec}s) ===", flush=True)
    print("    cmd:", " ".join(cmd), flush=True)
    t0 = time.time()
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    interrupted = False
    with log_path.open("w", encoding="utf-8") as fout:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
            env=env,
            bufsize=1,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        prefix = f"[{run_id}] "

        def _pump() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                fout.write(line)
                fout.flush()
                try:
                    sys.stdout.write(prefix + line)
                    sys.stdout.flush()
                except Exception:  # noqa: BLE001
                    pass

        pump_t = threading.Thread(target=_pump, daemon=True)
        pump_t.start()

        deadline = t0 + timeout_sec
        exited_naturally = False
        try:
            while time.time() < deadline:
                rc = proc.poll()
                if rc is not None:
                    exited_naturally = True
                    break
                time.sleep(2.0)
        except KeyboardInterrupt:
            interrupted = True
            print(f"    [{run_id}] KeyboardInterrupt -> kill", flush=True)

        if not exited_naturally:
            try:
                if os.name == "nt":
                    proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
                    time.sleep(1.0)
                    if proc.poll() is None:
                        proc.terminate()
                else:
                    proc.terminate()
                time.sleep(1.0)
                if proc.poll() is None:
                    proc.kill()
            except Exception as exc:  # noqa: BLE001
                print(f"    kill err: {exc}", flush=True)
            try:
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass
        pump_t.join(timeout=5)
        elapsed = time.time() - t0
        rc = proc.returncode

    tail = _read_tail(log_path, 80)
    hint, summary = _classify_tail(tail)

    if interrupted:
        status = "INTERRUPTED_OK" if hint == "HEALTHY" else "INTERRUPTED"
    elif exited_naturally and rc == 0:
        status = "OK"
    elif exited_naturally and rc != 0:
        status = "FAIL"
    else:
        status = "TIMEOUT_OK" if hint == "HEALTHY" else f"TIMEOUT_{hint}"

    print(
        f"=== [{run_id}] DONE status={status} rc={rc} elapsed={elapsed:.1f}s ===",
        flush=True,
    )
    print(f"    tail summary: {summary}", flush=True)

    return {
        "run_id": run_id,
        "base_run_id": base_run_id or "",
        "status": status,
        "returncode": rc,
        "elapsed_sec": round(elapsed, 1),
        "log_path": str(log_path.relative_to(Path.cwd()))
        if log_path.is_relative_to(Path.cwd())
        else str(log_path),
        "tail_hint": hint,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout-sec", type=int, default=300)
    ap.add_argument(
        "--only",
        type=str,
        default=None,
        help="Lọc run_id theo prefix (vd: E0 chỉ chạy E00..E09).",
    )
    ap.add_argument(
        "--start-from",
        type=str,
        default=None,
        help="Bắt đầu từ run_id này (vd: E15).",
    )
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    log_dir = root / "logs" / "smoke"
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = root / "reports" / "smoke_results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    plan = list(PLAN)
    if args.start_from:
        ids = [r for r, _ in plan]
        if args.start_from in ids:
            i = ids.index(args.start_from)
            plan = plan[i:]
    if args.only:
        plan = [(r, b) for r, b in plan if r.startswith(args.only)]

    rows: list[dict] = []
    # Ghi header trước, append theo từng run để không mất kết quả nếu crash giữa chừng.
    fields = [
        "run_id",
        "base_run_id",
        "status",
        "returncode",
        "elapsed_sec",
        "log_path",
        "tail_hint",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()

    for run_id, base_id in plan:
        row = run_one(run_id, base_id, args.timeout_sec, log_dir, sys.executable)
        rows.append(row)
        with csv_path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writerow(row)

    print("\n=== TỔNG KẾT SMOKE TEST ===", flush=True)
    n_ok = sum(1 for r in rows if r["status"] in ("OK", "TIMEOUT_OK"))
    n_fail = sum(1 for r in rows if r["status"].startswith(("FAIL", "TIMEOUT_UNKNOWN", "TIMEOUT_FAIL")))
    print(f"PASS (OK/TIMEOUT_OK): {n_ok}/{len(rows)}", flush=True)
    print(f"FAIL: {n_fail}/{len(rows)}", flush=True)
    print(f"CSV: {csv_path}", flush=True)
    for r in rows:
        print(f"  {r['run_id']}: {r['status']} (rc={r['returncode']}, {r['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
