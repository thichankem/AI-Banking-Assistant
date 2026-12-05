"""Coordinate sampling and the staged closed-loop virtual users."""

import asyncio
from dataclasses import asdict
import platform
import time
from uuid import uuid4

import httpx

from performance.reporting import (
    Artifacts, RequestStats, ResourceStats, check_limits, fmt, mib, output_directory, print_load, utc_now,
)
from performance.sampling import ResourceSampler
from performance.workload import Attempt, load_credentials, load_scenarios, request


class RequestBudget:
    def __init__(self, limit):
        self.remaining = limit
        self.exhausted_at = None

    def reserve(self, now):
        if self.remaining == 0:
            return False
        if self.remaining is not None:
            self.remaining -= 1
            if self.remaining == 0:
                self.exhausted_at = now
        return True


class ResourceRun:
    def __init__(self, sampler, artifacts, origin, interval, phase, users=0):
        self.sampler = sampler
        self.artifacts = artifacts
        self.origin = origin
        self.interval = interval
        self.phase = phase
        self.users = users
        self.stats = ResourceStats(len(sampler.roots))

    async def capture(self):
        row = await asyncio.to_thread(self.sampler.sample, self.origin, self.phase, self.users)
        self.stats.add(row)
        self.artifacts.sample(row)
        return row

    async def during(self, action):
        self.sampler.reset_interval()
        await self.capture()
        stop = asyncio.Event()

        async def watch():
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), timeout=self.interval)
                except TimeoutError:
                    await self.capture()

        watcher = asyncio.create_task(watch())
        try:
            return await action()
        finally:
            stop.set()
            await watcher
            await self.capture()


def _report_header(sampler, command, interval):
    scope = "host"
    if sampler.roots:
        scope = "host_and_process_tree"
    return {
        "schema": 1, "command": command, "started_at_utc": utc_now(),
        "machine": {"os": platform.system(), "architecture": platform.machine(), "logical_cpus": sampler.logical_cpus},
        "resource_sampling": {"interval_s": interval, "root_pids": list(sampler.roots), "scope": scope},
    }


async def monitor(options):
    sampler = ResourceSampler(options.pid)
    folder = output_directory(options.output, "monitor")
    report = _report_header(sampler, "monitor", options.interval)
    origin = time.perf_counter()
    deadline = None
    if options.duration is not None:
        deadline = origin + options.duration
    reason = "duration"
    with Artifacts(folder) as artifacts:
        resources = ResourceRun(sampler, artifacts, origin, options.interval, "monitor")
        print(f"{'Giây':>8} {'CPU host %':>12} {'CPU backend %':>14} {'RSS MiB':>10} {'RAM trống MiB':>15} {'Tiến trình':>11}")
        try:
            while True:
                row = await resources.capture()
                print(
                    f"{fmt(row['elapsed_s']):>8} {fmt(row['host_cpu_pct']):>12} {fmt(row['server_cpu_pct']):>14} "
                    f"{fmt(mib(row['server_rss_bytes'])):>10} "
                    f"{fmt(mib(row['host_memory_available_bytes'])):>15} {row['process_count']:>11}",
                    flush=True,
                )
                if sampler.roots and row["root_processes"] == 0 and not row["processes_unreadable"]:
                    reason = "processes_exited"
                    break
                delay = options.interval
                if deadline is not None:
                    delay = min(delay, deadline - time.perf_counter())
                    if delay <= 0:
                        break
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            reason = "interrupted"
        report.update(
            ended_at_utc=utc_now(), stop_reason=reason,
            elapsed_s=round(time.perf_counter() - origin, 6), resources=resources.stats.summary(),
        )
        artifacts.summary(report)
    print(f"Báo cáo: {folder.resolve()}")
    if reason == "interrupted":
        return 130
    return 0


async def _traffic(client, options, scenarios, credentials, budget, resources, seconds, users):
    stats = None
    deadline = resources.origin
    interrupted = False

    async def exercise():
        nonlocal stats, deadline
        stats = RequestStats(time.perf_counter())
        deadline = stats.started + seconds

        async def user(worker):
            auth = credentials[worker % len(credentials)]
            scenario_index = worker % len(scenarios)
            while time.perf_counter() < deadline and budget.remaining != 0:
                scenario = scenarios[scenario_index]
                scenario_index = (scenario_index + 1) % len(scenarios)
                session_id = uuid4().hex
                for turn, message in enumerate(scenario.messages, 1):
                    started = time.perf_counter()
                    if started >= deadline or not budget.reserve(started):
                        return
                    attempt = Attempt()
                    stats.transition(started, 1)
                    try:
                        await request(client, options.mode, {"message": message, "session_id": session_id},
                                      auth, options.timeout, attempt)
                    finally:
                        ended = time.perf_counter()
                        stats.transition(ended, -1)
                        stats.record(attempt)
                        resources.artifacts.request({
                            "at_utc": utc_now(), "start_s": round(started - resources.origin, 6),
                            "phase": resources.phase, "users": users, "virtual_user": worker + 1,
                            "scenario": scenario.name, "turn": turn, **asdict(attempt),
                        })
                    delay = min(options.think_time, deadline - time.perf_counter())
                    if delay > 0 and budget.remaining != 0:
                        await asyncio.sleep(delay)
                    if attempt.outcome != "completed":
                        break

        await asyncio.gather(*(user(worker) for worker in range(users)))
        return time.perf_counter()

    try:
        ended = await resources.during(exercise)
    except asyncio.CancelledError:
        interrupted = True
        ended = time.perf_counter()
    if stats is None:
        stats = RequestStats(ended)
    load_until = min(ended, deadline)
    if budget.exhausted_at is not None:
        load_until = min(load_until, budget.exhausted_at)
    return {
        "users": users, "phase": resources.phase, "planned_seconds": seconds,
        "request_start_window_s": round(max(0, load_until - stats.started), 6),
        "drain_after_window_s": round(max(0, ended - max(load_until, stats.started)), 6),
        "interrupted": interrupted, "traffic": stats.summary(ended), "resources": resources.stats.summary(),
    }


async def _readiness(client, credentials, timeout):
    try:
        async with asyncio.timeout(timeout):
            for auth in credentials:
                response = await client.get("/api/ready", auth=auth)
                if not response.is_success:
                    raise ValueError(f"/api/ready trả HTTP {response.status_code}. Kiểm tra chỉ mục và quyền truy cập.")
                try:
                    result = response.json()
                except ValueError:
                    result = None
                if not isinstance(result, dict) or result.get("status") != "ready":
                    raise ValueError("/api/ready không trả về trạng thái ready của A-Bank")
    except (TimeoutError, httpx.HTTPError) as error:
        raise ValueError(f"Kiểm tra /api/ready thất bại ({type(error).__name__})") from None


async def load(options):
    scenarios, scenario_hash = load_scenarios(options.scenario)
    headers, credentials, auth_mode = load_credentials(options.accounts)
    sampler = ResourceSampler(options.pid)
    folder = output_directory(options.output, "load")
    report = _report_header(sampler, "load", options.interval)
    limits = {name: getattr(options, name) for name in (
        "max_p95_ms", "max_ttft_ms", "max_error_pct", "min_completion_pct", "min_completions",
        "min_rps", "max_rss_mib", "max_cpu_pct",
    )}
    credential_count = 0
    if auth_mode != "none":
        credential_count = len(credentials)
    report.update(
        target=options.base_url, mode=options.mode, scenario_sha256=scenario_hash,
        scenarios=[{"name": scenario.name, "turns": len(scenario.messages)} for scenario in scenarios],
        auth_mode=auth_mode, credential_count=credential_count,
        requested_users=options.users, duration_s=options.duration, warmup_s=options.warmup,
        think_time_s=options.think_time, timeout_s=options.timeout, max_requests=options.max_requests,
        limits=limits, baseline=None, warmups=[], stages=[], highest_passing_users=None,
    )
    has_limit = any(value is not None for value in limits.values())
    budget = RequestBudget(options.max_requests)
    reason = "finished"
    client_limits = httpx.Limits(max_connections=max(options.users), max_keepalive_connections=max(options.users))
    async with httpx.AsyncClient(
        base_url=options.base_url, headers=headers, limits=client_limits,
        timeout=options.timeout, follow_redirects=False, trust_env=False,
    ) as client:
        if not options.skip_readiness:
            await _readiness(client, credentials, options.timeout)
        origin = time.perf_counter()
        with Artifacts(folder, record_requests=True) as artifacts:
            try:
                if options.baseline:
                    resources = ResourceRun(sampler, artifacts, origin, options.interval, "baseline")
                    await resources.during(lambda: asyncio.sleep(options.baseline))
                    report["baseline"] = resources.stats.summary()
                for users in options.users:
                    if budget.remaining == 0:
                        break
                    print(f"Đang đo {users} người dùng đồng thời", flush=True)
                    if options.warmup:
                        resources = ResourceRun(sampler, artifacts, origin, options.interval, "warmup", users)
                        phase = await _traffic(client, options, scenarios, credentials, budget,
                                               resources, options.warmup, users)
                        report["warmups"].append(phase)
                        if phase["interrupted"]:
                            reason = "interrupted"
                            break
                        if budget.remaining == 0:
                            break
                    resources = ResourceRun(sampler, artifacts, origin, options.interval, "load", users)
                    phase = await _traffic(client, options, scenarios, credentials, budget,
                                           resources, options.duration, users)
                    phase["limit_failures"] = check_limits(phase, limits)
                    phase["gate"] = "not_configured"
                    if has_limit:
                        phase["gate"] = "passed"
                        if phase["limit_failures"] or phase["interrupted"]:
                            phase["gate"] = "failed"
                    report["stages"].append(phase)
                    if phase["interrupted"]:
                        reason = "interrupted"
                        break
            except asyncio.CancelledError:
                reason = "interrupted"
            if reason == "finished" and budget.remaining == 0:
                reason = "request_budget"
            measured = {stage["users"] for stage in report["stages"] if stage["traffic"]["attempts"]}
            report.update(ended_at_utc=utc_now(), stop_reason=reason,
                          unmeasured_users=[users for users in options.users if users not in measured])
            passing = [stage["users"] for stage in report["stages"]
                       if stage["gate"] == "passed" and stage["traffic"]["completed"]]
            if passing:
                report["highest_passing_users"] = max(passing)
            artifacts.summary(report)
    print_load(report)
    print(f"Báo cáo: {folder.resolve()}")
    if reason == "interrupted":
        return 130
    if report["unmeasured_users"] or any(
        stage["gate"] == "failed" or not stage["traffic"]["completed"] for stage in report["stages"]
    ):
        return 1
    return 0
