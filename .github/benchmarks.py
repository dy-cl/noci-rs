# benchmarks.py

"""Run the short H6 benchmarks and publish a table of their times per runner CPU to GitHub Pages."""

import argparse
import datetime as dt
import html
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import nullcontext
from pathlib import Path

BENCHMARKS = {
    "sapply": (
        "H6 cc-pVDZ · NOCISDT(3) · 40 cycles from reference · SApply",
        "inputs/benchmarks/H6_cc-pVDZ_NOCISDT3_1_5_SApply.lua",
    ),
    "bapply": (
        "H6 cc-pVDZ · NOCISDT(3) · 40 cycles from reference · BApply",
        "inputs/benchmarks/H6_cc-pVDZ_NOCISDT3_1_5_BApply.lua",
    ),
    "pt2": (
        "H6 cc-pVDZ · NOCISD(3) · PT2",
        "inputs/benchmarks/H6_cc-pVDZ_NOCISD3_1_5_PT2.lua",
    ),
}

YELLOW = "#f2cc60"


def git(args, cwd, check=True):
    """Run Git in the requested directory and capture its output."""
    return subprocess.run(
        ["git", *args], cwd=cwd, text=True, capture_output=True, check=check
    )


def memoryGiB():
    """Read the runner's effective memory limit in GiB."""
    total = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
                break
    except OSError:
        pass

    # A hosted runner may expose the host's MemTotal through /proc.
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            limit = int(Path(path).read_text().strip())
            if limit < 1 << 60:
                total = min(total, limit) if total else limit
        except (OSError, ValueError):
            pass

    return round(total / (1024**3), 1) if total else None


def systemSpecs():
    """Collect the runner OS, CPU model, available CPUs, and memory."""
    cpu = platform.processor() or "Unknown CPU"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    osName = platform.system()
    try:
        fields = {}
        for line in Path("/etc/os-release").read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                fields[key] = value.strip('"')
        osName = fields.get("PRETTY_NAME", osName)
    except OSError:
        pass

    cores = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )

    return {"os": osName, "cpu": cpu, "vcpus": cores, "memory_gib": memoryGiB()}


def runBenchmarks(binary, resultPath, logDir, timeout):
    """Measure each H6 input and save results and separate output logs."""
    logDir.mkdir(parents=True, exist_ok=True)
    result = {
        "commit": os.environ.get("GITHUB_SHA"),
        "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "system": systemSpecs(),
        "settings": {
            "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "automatic"),
            "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "benchmarks": {},
    }

    for key, (label, inputPath) in BENCHMARKS.items():
        status = "ok"
        message = None
        logPath = logDir / f"{key}.log"

        # PT2's disk-backed matrix is several GiB; remove it after measuring.
        scratchDir = (
            tempfile.TemporaryDirectory(prefix="noci-pt2-")
            if key == "pt2"
            else nullcontext(None)
        )
        with scratchDir as scratch:
            start = time.perf_counter()
            try:
                with logPath.open("w") as log:
                    completed = subprocess.run(
                        [str(binary), str(Path(inputPath).resolve())],
                        cwd=scratch,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                        check=False,
                    )
                if completed.returncode != 0:
                    status = "failed"
                    message = f"Exit status {completed.returncode}"
            except (OSError, subprocess.TimeoutExpired) as error:
                status = "unavailable"
                message = str(error)
                with logPath.open("a") as log:
                    log.write(f"\n{message}\n")
            elapsed = time.perf_counter() - start

        result["benchmarks"][key] = {
            "label": label,
            "input": inputPath,
            "status": status,
            "time_seconds": round(elapsed, 3) if status == "ok" else None,
            "error": message,
        }

        print(f"{label}: {elapsed:.2f} s ({status})", flush=True)

    resultPath.parent.mkdir(parents=True, exist_ok=True)
    resultPath.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


def readPrevious(path):
    """Read an earlier run, or return an empty result when unavailable."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def machine(run):
    """Identify the machine type of a run by its CPU model and available CPUs."""
    system = run.get("system", {})
    return (system.get("cpu") or "Unknown CPU", system.get("vcpus"))


def readHistory():
    """Read the runs published on GitHub Pages, or none before the first deployment."""
    owner, name = os.environ["GITHUB_REPOSITORY"].split("/")
    url = f"https://{owner}.github.io/{name}/runs.json"

    # A custom domain behind Cloudflare refuses Python's default user agent.
    request = urllib.request.Request(url, headers={"User-Agent": "noci-rs-benchmarks"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
    return []


def compareTimes(current, previous):
    """Compare matching workloads on the same CPU, showing changes within 10% in yellow."""
    currentTime = current.get("time_seconds") if current.get("status") == "ok" else None
    previousTime = (
        previous.get("time_seconds") if previous.get("status") == "ok" else None
    )

    if currentTime is None:
        return "unavailable", None, "#6e7781"
    if previousTime is None or current.get("label") != previous.get("label"):
        return f"{currentTime:.2f} s", None, "#6e7781"

    # Use the recorded millisecond precision so both 10% boundaries are inclusive.
    currentMs = round(currentTime * 1000)
    previousMs = round(previousTime * 1000)
    if 10 * currentMs < 9 * previousMs:
        return f"↑ {currentTime:.2f} s", f"{previousTime:.2f} s", "#1a7f37"
    if 10 * currentMs > 11 * previousMs:
        return f"↓ {currentTime:.2f} s", f"{previousTime:.2f} s", "#cf222e"
    return f"→ {currentTime:.2f} s", f"{previousTime:.2f} s", YELLOW


def renderMachineTable(runs):
    """Compare the last two successful measurements of each workload on each CPU."""
    names = [label.split(" · ")[-1] for label, _ in BENCHMARKS.values()]

    # Newest first, so a changed QMC input only resets its own comparisons.
    machines = {}
    for run in reversed(runs):
        results = run.get("benchmarks", {})
        for key, (label, _) in BENCHMARKS.items():
            result = results.get(key, {})
            if result.get("label") != label:
                continue

            samples = machines.setdefault(machine(run), {}).setdefault(key, [])
            if (
                len(samples) < 2
                and result.get("status") == "ok"
                and result.get("time_seconds") is not None
            ):
                samples.append(result)
    if not machines:
        raise ValueError("No results for the current benchmark inputs")

    rows = []
    for (cpu, vcpus), results in machines.items():
        cells = []
        for key in BENCHMARKS:
            # Distinguish an input never run on this CPU from one that only failed.
            if key not in results:
                cells.append(("—", "#6e7781"))
                continue
            samples = results[key]
            time, previousTime, color = compareTimes(
                samples[0] if samples else {},
                samples[1] if len(samples) == 2 else {},
            )
            cells.append((f"{time} ({previousTime})" if previousTime else time, color))
        rows.append((f"{cpu} · {vcpus} vCPU" if vcpus else cpu, cells))

    # Column widths from an average glyph width of the 12 px font.
    glyph = 7
    labelWidth = glyph * max(len("runner CPU"), *(len(label) for label, _ in rows)) + 24
    widths = [
        glyph * max(len(name), *(len(cells[k][0]) for _, cells in rows)) + 24
        for k, name in enumerate(names)
    ]
    width = labelWidth + sum(widths)
    height = 28 * len(rows) + 24

    def row(y, label, cells):
        """Render one row as a pill with a label and one coloured cell per benchmark."""
        parts = [
            f'  <rect y="{y}" width="{width}" height="24" rx="4" fill="#555"/>',
            f'  <text x="12" y="{y + 16}" fill="#fff" font-family="DejaVu Sans, Arial, sans-serif" font-size="12">{html.escape(label)}</text>',
        ]
        x = labelWidth
        for k, (message, color) in enumerate(cells):
            # The last cell rounds the row's right end.
            last = k == len(cells) - 1
            corner = ' rx="4"' if last else ""
            parts.append(
                f'  <rect x="{x + 1}" y="{y}" width="{widths[k] - 1}" height="24"{corner} fill="{color}"/>'
            )
            if last:
                parts.append(
                    f'  <rect x="{x + 1}" y="{y}" width="4" height="24" fill="{color}"/>'
                )
            textColor = "#24292f" if color == YELLOW else "#fff"
            parts.append(
                f'  <text x="{x + 12}" y="{y + 16}" fill="{textColor}" font-family="DejaVu Sans, Arial, sans-serif" font-size="12">{html.escape(message)}</text>'
            )
            x += widths[k]
        return parts

    details = (
        "Latest successful benchmark times by runner CPU. A dash means this input "
        "has not run on that CPU. Yellow indicates a change of at most 10%."
    )
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{details}">',
        f"  <title>{details}</title>",
        *row(0, "runner CPU", [(name, "#57606a") for name in names]),
    ]
    for r, (label, cells) in enumerate(rows):
        lines.extend(row(28 * (r + 1), label, cells))
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def publish(resultPath, repo, siteDir):
    """Add this commit's run to the history and build the Pages site when it is the main tip."""
    sha = os.environ["GITHUB_SHA"]
    current = readPrevious(resultPath)
    if not current:
        current = {"commit": sha, "system": systemSpecs(), "benchmarks": {}}
    current["commit"] = sha

    # A rerun can land on a different CPU. Only replace the same commit on the same machine.
    runs = [
        run
        for run in readHistory()
        if run.get("commit") != sha or machine(run) != machine(current)
    ]
    runs.append(current)
    runs.sort(key=lambda run: run.get("recorded_at") or "")

    # A superseded workflow must not replace a newer table.
    mainTip = git(["ls-remote", "origin", "refs/heads/main"], repo).stdout.split()[0]
    deploy = sha == mainTip
    if deploy:
        badgeDir = siteDir / "badges"
        badgeDir.mkdir(parents=True, exist_ok=True)
        (badgeDir / "machines.svg").write_text(renderMachineTable(runs))
        serialized = json.dumps(current, indent=2, ensure_ascii=False) + "\n"
        (siteDir / "latest.json").write_text(serialized)
        history = json.dumps(runs, indent=2, ensure_ascii=False) + "\n"
        (siteDir / "runs.json").write_text(history)

    # Tell the workflow whether to deploy the site.
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"deploy={str(deploy).lower()}\n")


def main():
    """Parse the run or publish command and perform the requested action."""
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run")
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--result", type=Path, required=True)
    run.add_argument("--logs", type=Path, required=True)
    run.add_argument("--timeout", type=int, default=120)
    post = subcommands.add_parser("publish")
    post.add_argument("--result", type=Path, required=True)
    post.add_argument("--repo", type=Path, default=Path.cwd())
    post.add_argument("--site", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "run":
        runBenchmarks(args.binary.resolve(), args.result, args.logs, args.timeout)
    else:
        publish(args.result, args.repo.resolve(), args.site.resolve())


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Benchmark report failed: {error}", file=sys.stderr)
        sys.exit(1)
