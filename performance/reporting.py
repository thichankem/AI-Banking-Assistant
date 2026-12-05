"""Write sample files and summarize each measured concurrency level."""

from collections import Counter
import csv
from datetime import UTC, datetime
import json
from pathlib import Path
from uuid import uuid4

from performance.sampling import RESOURCE_FIELDS
from performance.workload import ERROR_OUTCOMES

_MIB = 1024**2
_RESOURCE_METRICS = (
    "server_cpu_pct", "server_cpu_cores", "server_rss_bytes", "server_threads", "process_count",
    "server_read_bytes_s", "server_write_bytes_s", "host_cpu_pct", "host_memory_used_bytes",
    "host_memory_available_bytes", "host_swap_used_bytes", "host_disk_read_bytes_s", "host_disk_write_bytes_s",
    "host_network_recv_bytes_s", "host_network_sent_bytes_s",
)


def utc_now():
    return datetime.now(UTC).isoformat()


def output_directory(explicit, command):
    if explicit is not None:
        return explicit
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("agent_banking/outputs/performance") / f"{command}-{stamp}-{uuid4().hex[:8]}"


class Artifacts:
    def __init__(self, folder, *, record_requests=False):
        self.folder = folder
        self.record_requests = record_requests
        self.resources_file = None
        self.requests_file = None

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        self.resources_file = (self.folder / "resources.csv").open("x", encoding="utf-8", newline="")
        try:
            self.resources = csv.DictWriter(self.resources_file, RESOURCE_FIELDS)
            self.resources.writeheader()
            if self.record_requests:
                self.requests_file = (self.folder / "requests.jsonl").open("x", encoding="utf-8")
        except BaseException:
            self.resources_file.close()
            raise
        return self

    def __exit__(self, *_):
        self.resources_file.close()
        if self.requests_file is not None:
            self.requests_file.close()

    def sample(self, row):
        self.resources.writerow(row)
        self.resources_file.flush()

    def request(self, row):
        self.requests_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.requests_file.flush()

    def summary(self, data):
        pending = self.folder / "summary.tmp"
        pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
        pending.replace(self.folder / "summary.json")


class ResourceStats:
    def __init__(self, expected_roots):
        self.samples = 0
        self.expected_roots = expected_roots
        self.missing_root_samples = 0
        self.unreadable_samples = 0
        self.metrics = {}

    def add(self, row):
        self.samples += 1
        if row["root_processes"] < self.expected_roots:
            self.missing_root_samples += 1
        if row["processes_unreadable"]:
            self.unreadable_samples += 1
        for name in _RESOURCE_METRICS:
            value = row[name]
            if value is None:
                continue
            weight = 1.0
            if name.endswith(("_cpu_pct", "_cpu_cores", "_bytes_s")):
                weight = row["interval_s"] or 1.0
            total, weights, lowest, highest = self.metrics.get(name, (0.0, 0.0, value, value))
            self.metrics[name] = (total + value * weight, weights + weight, min(lowest, value), max(highest, value))

    def summary(self):
        return {
            "samples": self.samples, "missing_root_samples": self.missing_root_samples,
            "unreadable_process_samples": self.unreadable_samples,
            "metrics": {name: {"mean": round(total / weights, 3), "min": round(lowest, 3), "max": round(highest, 3)}
                        for name, (total, weights, lowest, highest) in self.metrics.items()},
        }


def distribution(values):
    if not values:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    ordered = sorted(values)

    def percentile(p):
        pos = (len(ordered) - 1) * p
        lower = int(pos)
        upper = min(lower + 1, len(ordered) - 1)
        return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (pos - lower), 3)

    return {
        "count": len(ordered), "min": round(ordered[0], 3), "mean": round(sum(ordered) / len(ordered), 3),
        "p50": percentile(0.50), "p95": percentile(0.95), "p99": percentile(0.99), "max": round(ordered[-1], 3),
    }


class RequestStats:
    def __init__(self, started):
        self.started = started
        self.last_change = started
        self.active = self.peak = 0
        self.area = 0.0
        self.outcomes = Counter()
        self.http_statuses = Counter()
        self.application_statuses = Counter()
        self.latency = []
        self.headers = []
        self.first_token = []
        self.server = []

    def transition(self, now, delta):
        self.area += self.active * (now - self.last_change)
        self.last_change = now
        self.active += delta
        self.peak = max(self.peak, self.active)

    def record(self, attempt):
        self.outcomes[attempt.outcome] += 1
        if attempt.http_status is not None:
            self.http_statuses[str(attempt.http_status)] += 1
        if attempt.application_status is not None:
            self.application_statuses[str(attempt.application_status)] += 1
        if attempt.outcome != "completed":
            return
        self.latency.append(attempt.elapsed_ms)
        for value, bucket in ((attempt.headers_ms, self.headers), (attempt.first_token_ms, self.first_token),
                              (attempt.server_ms, self.server)):
            if value is not None:
                bucket.append(value)

    def summary(self, ended):
        elapsed = max(0.0, ended - self.started)
        attempts = self.outcomes.total()
        completed = self.outcomes["completed"]
        errors = sum(self.outcomes[outcome] for outcome in ERROR_OUTCOMES)
        result = {
            "elapsed_s": round(elapsed, 6), "attempts": attempts, "completed": completed, "technical_errors": errors,
            "error_rate_pct": None, "completion_rate_pct": None, "attempts_per_s": None, "completed_per_s": None,
            "mean_in_flight": None, "peak_in_flight": self.peak,
            "outcomes": dict(self.outcomes), "http_statuses": dict(self.http_statuses),
            "application_statuses": dict(self.application_statuses),
            "latency_ms": distribution(self.latency), "headers_ms": distribution(self.headers),
            "first_token_ms": distribution(self.first_token), "server_ms": distribution(self.server),
        }
        if attempts:
            result["error_rate_pct"] = round(100 * errors / attempts, 6)
            result["completion_rate_pct"] = round(100 * completed / attempts, 6)
        if elapsed:
            result["attempts_per_s"] = round(attempts / elapsed, 6)
            result["completed_per_s"] = round(completed / elapsed, 6)
            result["mean_in_flight"] = round(self.area / elapsed, 3)
        return result


def resource_value(phase, name, statistic):
    return phase["resources"]["metrics"].get(name, {}).get(statistic)


def check_limits(phase, limits):
    traffic = phase["traffic"]
    rss = resource_value(phase, "server_rss_bytes", "max")
    checks = (
        ("p95_ms", traffic["latency_ms"]["p95"], limits["max_p95_ms"], "max"),
        ("ttft_p95_ms", traffic["first_token_ms"]["p95"], limits["max_ttft_ms"], "max"),
        ("error_pct", traffic["error_rate_pct"], limits["max_error_pct"], "max"),
        ("completion_pct", traffic["completion_rate_pct"], limits["min_completion_pct"], "min"),
        ("completed", traffic["completed"], limits["min_completions"], "min"),
        ("completed_per_s", traffic["completed_per_s"], limits["min_rps"], "min"),
        ("rss_mib", mib(rss), limits["max_rss_mib"], "max"),
        ("cpu_pct", resource_value(phase, "server_cpu_pct", "max"), limits["max_cpu_pct"], "max"),
    )
    failures = []
    for name, actual, limit, direction in checks:
        if limit is None:
            continue
        if actual is None or (direction == "max" and actual > limit) or (direction == "min" and actual < limit):
            failures.append({"metric": name, "value": actual, "limit": limit})
    if (limits["max_rss_mib"] is not None or limits["max_cpu_pct"] is not None) and (
        phase["resources"]["missing_root_samples"] or phase["resources"]["unreadable_process_samples"]
    ):
        failures.append({"metric": "server_resource_coverage", "value": "partial", "limit": "complete"})
    return failures


def mib(value):
    if value is not None:
        return round(value / _MIB, 3)
    return None


def fmt(value, decimals=2):
    if value is None:
        return "-"
    return f"{value:.{decimals}f}"


def print_load(report):
    print(
        f"{'Users':>6} {'Requests':>9} {'OK':>6} {'OK/s':>8} {'Lỗi %':>8} {'p95 ms':>9} "
        f"{'TTFT p95':>9} {'CPU TB %':>9} {'RAM MiB':>9}  Kết quả"
    )
    for stage in report["stages"]:
        traffic = stage["traffic"]
        status = "Đã đo"
        if stage["gate"] == "passed":
            status = "Đạt"
        elif stage["gate"] == "failed":
            status = "Chưa đạt"
        print(
            f"{stage['users']:>6} {traffic['attempts']:>9} {traffic['completed']:>6} "
            f"{fmt(traffic['completed_per_s']):>8} {fmt(traffic['error_rate_pct']):>8} "
            f"{fmt(traffic['latency_ms']['p95']):>9} {fmt(traffic['first_token_ms']['p95']):>9} "
            f"{fmt(resource_value(stage, 'server_cpu_pct', 'mean')):>9} "
            f"{fmt(mib(resource_value(stage, 'server_rss_bytes', 'max'))):>9}  {status}"
        )
    if report["highest_passing_users"] is not None:
        print(f"Mức người dùng đồng thời cao nhất đạt ngưỡng trong các mức đã đo: {report['highest_passing_users']}")
    if report["unmeasured_users"]:
        print("Mức chưa đo: " + ", ".join(str(users) for users in report["unmeasured_users"]))
