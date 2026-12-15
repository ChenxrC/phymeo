"""Benchmark real pickup PPO batch sizes one at a time on an exclusively held S4000."""
import argparse
import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time


WORLD_COUNTS = (32, 128, 512, 1024, 2048, 4096)
WORKER = Path(__file__).with_name("panda_pickup_scale_probe.py")


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def board_sample_from_text(raw):
    line = re.search(r"(?m)^\s*0\s+MTT S4000\s+\|[^\n]*?\|\s*(\d+)%\s+(\d+)MiB\((\d+)MiB\)", raw)
    if line is None or "Processes:" not in raw:
        raise RuntimeError("Cannot identify GPU 0 and its memory/process table in mthreads-gmi: " + raw)
    occupants = []
    for row in raw.split("Processes:", 1)[1].splitlines():
        if re.match(r"^\s*0\s", row):
            item = re.fullmatch(r"\s*0\s+(\d+)\s+(.+?)\s+(?:\d+\s*MiB|N/A)\s*", row)
            if item is None:
                raise RuntimeError("Unrecognized GPU process row: " + row)
            occupants.append(item.groups())
    utilization, used, total = map(int, line.groups())
    return dict(at=stamp(), used_mib=used, total_mib=total, utilization_pct=utilization,
                processes=[dict(pid=int(pid), executable=name) for pid, name in occupants])


def sample_board():
    return board_sample_from_text(subprocess.check_output(["mthreads-gmi"], text=True, timeout=15))


def run_case(worlds, args, state):
    dest = args.out / f"worlds-{worlds}"
    log = args.out / f"worlds-{worlds}.log"
    telemetry = args.out / f"worlds-{worlds}-memory.jsonl"
    args_worker = [sys.executable, "-B", str(WORKER), "--worlds", str(worlds),
                   "--out", str(dest), "--decisions", str(args.decisions), "--repeat", str(args.repeat)]
    if args.cache is not None:
        args_worker.extend(["--cache", str(args.cache / f"worlds-{worlds}")])
    board = sample_board()
    while board["processes"]:
        state.update(status="waiting_for_gpu", next_worlds=worlds, observed=board)
        publish(args.out / "summary.json", state)
        time.sleep(15)
        board = sample_board()
    state.update(status="running", next_worlds=worlds, observed=board)
    publish(args.out / "summary.json", state)
    peak, samples, sample_errors = board["used_mib"], 0, 0
    with log.open("x") as stdout, telemetry.open("x") as memory:
        with subprocess.Popen(args_worker, stdout=stdout, stderr=subprocess.STDOUT) as worker:
            while worker.poll() is None:
                try:
                    board = sample_board()
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    sample_errors += 1
                    memory.write(json.dumps(dict(at=stamp(), error=str(error))) + "\n")
                else:
                    samples += 1
                    peak = max(peak, board["used_mib"])
                    memory.write(json.dumps(board) + "\n")
                memory.flush()
                try:
                    worker.wait(timeout=1.)
                except subprocess.TimeoutExpired:
                    pass
        code = worker.returncode
    if code:
        raise RuntimeError(f"{worlds} worlds exited {code}; see {log.name}")
    if not samples:
        raise RuntimeError(f"{worlds} worlds completed without any valid device telemetry")
    report = json.loads((dest / "result.json").read_text())
    if report["status"] != "passed" or report["worlds"] != worlds:
        raise RuntimeError(f"Missing accepted worker result for {worlds} worlds")
    baseline = state["cases"][:1]
    identity = {key: report[key] for key in ("actor_initial_sha256", "model_sha256", "source_handoff_sha256")}
    for prior in state["cases"]:
        if (prior["identity"] != identity
                or report["ordered_reset_prefix_sha256"][str(prior["worlds"])] != prior["resets_sha256"]):
            raise RuntimeError(f"{worlds} worlds did not reproduce inputs of {prior['worlds']} worlds")
    steady = report["timing"]["steady_physics_world_steps_per_s"]
    rate = report["timing"]["end_to_end_policy_transitions_per_s"]
    return dict(worlds=worlds, identity=identity, resets_sha256=report["resets_sha256"],
                steady_physics_world_steps_per_s=steady, rollout_update_transitions_per_s=rate,
                steady_speedup_vs_32=steady/baseline[0]["steady_physics_world_steps_per_s"] if baseline else 1.,
                rollout_update_speedup_vs_32=rate/baseline[0]["rollout_update_transitions_per_s"] if baseline else 1.,
                sampled_peak_mib=peak, valid_board_samples=samples, missing_board_samples=sample_errors,
                physical_steps=report["ledger"]["physics_world_steps"], optimizer_steps=report["optimization"]["optimizer_steps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh sweep output directory")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--decisions", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=8)
    args = parser.parse_args()
    if args.decisions < 2 or args.repeat < 1:
        parser.error("Steady timing requires at least two decisions and positive repeat")
    args.out.mkdir(parents=True, exist_ok=False)
    state = dict(start=stamp(), status="starting", sizes=WORLD_COUNTS, decisions=args.decisions,
                 repeat=args.repeat, cases=[], memory_scope="Board-wide samples roughly every second")
    try:
        for worlds in WORLD_COUNTS:
            state["cases"].append(run_case(worlds, args, state))
            publish(args.out / "summary.json", state)
    except Exception as error:
        state.update(end=stamp(), status="failed", error=str(error))
        raise
    else:
        state.update(end=stamp(), status="passed", next_worlds=None)
    finally:
        publish(args.out / "summary.json", state)


if __name__ == "__main__":
    main()
