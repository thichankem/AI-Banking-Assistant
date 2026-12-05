"""Sample the host and a backend process tree without importing the app."""

from datetime import UTC, datetime
import time

import psutil

RESOURCE_FIELDS = (
    "at_utc", "elapsed_s", "phase", "users", "interval_s", "root_processes", "process_count",
    "processes_unreadable", "server_cpu_pct", "server_cpu_cores", "server_rss_bytes", "server_threads",
    "server_read_bytes_s", "server_write_bytes_s", "host_cpu_pct", "host_memory_total_bytes",
    "host_memory_used_bytes", "host_memory_available_bytes", "host_swap_used_bytes",
    "host_disk_read_bytes_s", "host_disk_write_bytes_s", "host_network_recv_bytes_s", "host_network_sent_bytes_s",
)


def _rate(value, previous, elapsed):
    if value is None or previous is None or elapsed <= 0 or value < previous:
        return None
    return (value - previous) / elapsed


def _host_cpu_times():
    times = psutil.cpu_times()._asdict()
    total = sum(times.values()) - times.get("guest", 0) - times.get("guest_nice", 0)
    busy = total - times.get("idle", 0) - times.get("iowait", 0)
    return total, busy


class ResourceSampler:
    def __init__(self, pids=()):
        self.roots = {}
        for pid in dict.fromkeys(pids):
            if pid <= 0:
                raise ValueError("PID phải là số dương")
            try:
                process = psutil.Process(pid)
                self.roots[pid] = process.create_time()
            except psutil.Error as error:
                raise ValueError(f"Không đọc được tiến trình PID {pid}") from error
        self.logical_cpus = psutil.cpu_count()
        self.reset_interval()

    def reset_interval(self):
        self._previous_time = None
        self._previous_system = {}
        self._previous_processes = {}

    def _process_tree(self):
        found = {}
        roots = 0
        unreadable = 0
        for pid, created in self.roots.items():
            try:
                process = psutil.Process(pid)
                if process.create_time() != created or process.status() == psutil.STATUS_ZOMBIE:
                    continue
                roots += 1
                found[pid] = process
                for child in process.children(recursive=True):
                    found.setdefault(child.pid, child)
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
            except psutil.AccessDenied:
                unreadable += 1
        records = {}
        for process in found.values():
            try:
                with process.oneshot():
                    if process.status() == psutil.STATUS_ZOMBIE:
                        continue
                    key = (process.pid, process.create_time())
                    cpu = process.cpu_times()
                    rss = process.memory_info().rss
                    threads = process.num_threads()
                    read = write = None
                    try:
                        io = process.io_counters()
                        read, write = io.read_bytes, io.write_bytes
                    except (AttributeError, psutil.AccessDenied, NotImplementedError):
                        pass
                    records[key] = {"cpu": cpu.user + cpu.system, "rss": rss, "threads": threads,
                                    "read": read, "write": write}
            except (psutil.NoSuchProcess, psutil.ZombieProcess):
                continue
            except psutil.AccessDenied:
                unreadable += 1
        return roots, unreadable, records

    def sample(self, origin, phase, users=0):
        now = time.perf_counter()
        elapsed = 0.0
        if self._previous_time is not None:
            elapsed = now - self._previous_time
        roots, unreadable, processes = self._process_tree()
        memory = psutil.virtual_memory()
        disk = psutil.disk_io_counters()
        network = psutil.net_io_counters()
        cpu_total, cpu_busy = _host_cpu_times()
        system = {
            "cpu_total": cpu_total, "cpu_busy": cpu_busy,
            "host_disk_read_bytes_s": getattr(disk, "read_bytes", None),
            "host_disk_write_bytes_s": getattr(disk, "write_bytes", None),
            "host_network_recv_bytes_s": getattr(network, "bytes_recv", None),
            "host_network_sent_bytes_s": getattr(network, "bytes_sent", None),
        }
        row = dict.fromkeys(RESOURCE_FIELDS)
        row.update(
            at_utc=datetime.now(UTC).isoformat(), elapsed_s=now - origin, phase=phase, users=users,
            root_processes=roots, process_count=len(processes), processes_unreadable=unreadable,
            host_memory_total_bytes=memory.total, host_memory_used_bytes=memory.total - memory.available,
            host_memory_available_bytes=memory.available, host_swap_used_bytes=psutil.swap_memory().used,
        )
        if elapsed:
            row["interval_s"] = elapsed
        if processes:
            row["server_rss_bytes"] = sum(record["rss"] for record in processes.values())
            row["server_threads"] = sum(record["threads"] for record in processes.values())
        total_delta = _rate(cpu_total, self._previous_system.get("cpu_total"), elapsed)
        busy_delta = _rate(cpu_busy, self._previous_system.get("cpu_busy"), elapsed)
        if total_delta and busy_delta is not None:
            row["host_cpu_pct"] = min(100.0, 100 * busy_delta / total_delta)
        for field, value in system.items():
            if field.startswith("host_"):
                row[field] = _rate(value, self._previous_system.get(field), elapsed)
        common = processes.keys() & self._previous_processes.keys()
        for measure, field in (("cpu", "server_cpu_cores"), ("read", "server_read_bytes_s"),
                               ("write", "server_write_bytes_s")):
            rates = [_rate(processes[key][measure], self._previous_processes[key][measure], elapsed)
                     for key in common]
            available = [value for value in rates if value is not None]
            if available:
                row[field] = sum(available)
        if row["server_cpu_cores"] is not None:
            row["server_cpu_pct"] = 100 * row["server_cpu_cores"]
        self._previous_time = now
        self._previous_system = system
        self._previous_processes = processes
        return row
