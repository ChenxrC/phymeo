"""Record full-suite progress and inspect a log even if pytest never finished."""

import argparse
import faulthandler
import json
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


class Progress:
    """One writer per local shard. Flush before starting any fixture or native call."""

    def __init__(self, stream, timeout, stacks):
        self.stream = stream
        self.timeout = timeout
        self.stacks = stacks
        self.next_node = None

    def record(self, event, **data):
        print(json.dumps(dict(event=event, **data)), file=self.stream, flush=True)

    def pytest_collectreport(self, report):
        if report.failed or report.skipped:
            self.record("collection", node=report.nodeid, outcome=report.outcome)

    def pytest_collection_finish(self, session):
        self.nodes = iter(item.nodeid for item in session.items)
        self.next_node = next(self.nodes, None)
        self.record("selected", count=len(session.items))

    def pytest_runtest_logstart(self, nodeid):
        self.outcome = "passed"
        self.start = time.monotonic()
        self.record("start", node=nodeid)
        if self.timeout:
            faulthandler.dump_traceback_later(self.timeout, file=self.stacks, exit=True)

    def pytest_runtest_logreport(self, report):
        if report.failed or (report.skipped and self.outcome != "failed"):
            self.outcome = report.outcome

    def pytest_runtest_logfinish(self, nodeid):
        if self.timeout:
            faulthandler.cancel_dump_traceback_later()
        self.record("result", node=nodeid, outcome=self.outcome, seconds=time.monotonic() - self.start)
        self.next_node = next(self.nodes, None)


def run_logged(path, timeout, run):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stacks = None
        stream = stack.enter_context(path.open("x", encoding="utf-8"))
        print(f"Progress: {path}", file=sys.stderr, flush=True)
        if timeout:
            # pytest's fault handler can cancel a process-wide timer on exceptions.
            # In this mode we own it until teardown has finished, even on a failed call.
            stacks = stack.enter_context(Path(str(path) + ".stack").open("xb"))
            if not faulthandler.is_enabled():
                faulthandler.enable(file=stacks)
                stack.callback(faulthandler.disable)
            stack.callback(faulthandler.cancel_dump_traceback_later)
            print(f"Per-test limit: {timeout:g}s. Thread stacks: {stacks.name}", file=sys.stderr, flush=True)
        progress = Progress(stream, timeout, stacks)
        progress.record("run", args=sys.argv[1:], python=sys.version.split()[0], timeout=timeout)
        status = run(progress)
        progress.record("end", status=int(status), resume=progress.next_node)
        return status


def summarize(path):
    results = []
    collection = Counter()
    selected = status = active = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break  # Concurrent writer or a partial last write.
            row = json.loads(line)
            event = row["event"]
            if event == "run":
                print("Python", row["python"], "arguments", row["args"])
            elif event == "collection":
                collection[row["outcome"]] += 1
            elif event == "selected":
                selected = row["count"]
            elif event == "start":
                active = row["node"]
            elif event == "result":
                results.append(row)
                active = None
            elif event == "end":
                status = row["status"]
                active = active or row["resume"]
    outcomes = Counter(r["outcome"] for r in results)
    print(f"Completed {len(results)}/{selected if selected is not None else '?'}, outcomes {dict(outcomes)}")
    if collection:
        print("Collection gaps:", dict(collection))
    for row in results:
        if row["outcome"] == "failed":
            print("FAILED", row["node"])
    for row in sorted(results, key=lambda r: -r["seconds"])[:10]:
        print(f'{row["seconds"]:.3f}s {row["node"]}')
    if active:
        print(f'Retry with the same selection and a fresh log: --resume-from "{active}"')
    if status is None or active or selected is None or len(results) != selected:
        print("Incomplete or still running. Check the log and any .stack file.")
        return status or 2
    print("pytest exit code:", status)
    return status or int(bool(outcomes["failed"] or collection["failed"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    raise SystemExit(summarize(parser.parse_args().log))
