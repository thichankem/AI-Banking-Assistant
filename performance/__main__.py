"""Standalone CLI for host monitoring and A-Bank capacity measurements."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import sys

from performance.reporting import fmt, mib, resource_value
from performance.run import load, monitor
from performance.workload import target


def _number(value):
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Cần một số hữu hạn") from error
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Cần một số hữu hạn không âm")
    return number


def _positive_seconds(value):
    number = _number(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Cần một số lớn hơn 0")
    return number


def _positive_integer(value):
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Cần số nguyên dương") from error
    if number <= 0:
        raise argparse.ArgumentTypeError("Cần số nguyên dương")
    return number


def _percentage(value):
    number = _number(value)
    if number > 100:
        raise argparse.ArgumentTypeError("Phần trăm phải nằm trong khoảng 0–100")
    return number


def _user_levels(value):
    levels = [_positive_integer(part) for part in value.split(",")]
    if len(levels) != len(set(levels)):
        raise argparse.ArgumentTypeError("Mỗi mức người dùng chỉ nên xuất hiện một lần")
    return levels


def _base_url(value):
    try:
        return target(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Base URL HTTP(S) không hợp lệ hoặc chứa thông tin xác thực") from error


def _summary(path):
    if path.is_dir():
        path = path / "summary.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(report, dict) or report.get("schema") != 1 or report.get("command") != "load"
            or not isinstance(report.get("stages"), list)):
        raise ValueError("compare cần báo cáo summary.json do lệnh load tạo")
    return report


def _comparison_metrics(stage):
    if stage is None:
        return None
    traffic = stage["traffic"]
    return {
        "completed": traffic["completed"],
        "p95_ms": traffic["latency_ms"]["p95"],
        "ttft_p95_ms": traffic["first_token_ms"]["p95"],
        "completed_per_s": traffic["completed_per_s"],
        "error_rate_pct": traffic["error_rate_pct"],
        "completion_rate_pct": traffic["completion_rate_pct"],
        "peak_rss_mib": mib(resource_value(stage, "server_rss_bytes", "max")),
        "mean_cpu_pct": resource_value(stage, "server_cpu_pct", "mean"),
    }


def compare(options):
    baseline = _summary(options.baseline)
    candidate = _summary(options.candidate)
    indexed_base = {item["users"]: item for item in baseline["stages"]}
    indexed_candidate = {item["users"]: item for item in candidate["stages"]}
    differences = [key for key in ("mode", "scenario_sha256", "auth_mode", "credential_count", "duration_s",
                                   "warmup_s", "think_time_s", "timeout_s", "max_requests", "machine")
                   if baseline.get(key) != candidate.get(key)]
    levels = []
    for users in sorted(indexed_base.keys() | indexed_candidate.keys()):
        previous = _comparison_metrics(indexed_base.get(users))
        current = _comparison_metrics(indexed_candidate.get(users))
        deltas = {}
        if previous is not None and current is not None:
            for key, value in current.items():
                if value is not None and previous[key] is not None:
                    deltas[key] = round(value - previous[key], 6)
        levels.append({"users": users, "baseline": previous, "candidate": current, "delta": deltas})
    comparison = {"schema": 1, "command": "compare", "different_settings": differences, "stages": levels}
    if options.output is not None:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x", encoding="utf-8") as stream:
            json.dump(comparison, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    if differences:
        print("Khác thiết lập hoặc máy đo: " + ", ".join(differences))
    print(f"{'Users':>6} {'p95 cũ ms':>12} {'p95 mới ms':>12} {'Δ p95 ms':>10} {'Δ OK/s':>10} {'Δ Lỗi (đpt)':>12} {'Δ RAM MiB':>11}")
    for level in levels:
        delta = level["delta"]
        print(
            f"{level['users']:>6} {fmt((level['baseline'] or {}).get('p95_ms')):>12} "
            f"{fmt((level['candidate'] or {}).get('p95_ms')):>12} {fmt(delta.get('p95_ms')):>10} "
            f"{fmt(delta.get('completed_per_s')):>10} {fmt(delta.get('error_rate_pct')):>12} "
            f"{fmt(delta.get('peak_rss_mib')):>11}"
        )
    if options.output:
        print(f"Báo cáo: {options.output.resolve()}")
    return 0


def _sampling_arguments(command):
    command.add_argument("--pid", action="append", default=[], type=_positive_integer,
                         help="PID gốc trên máy đo, lặp lại cho nhiều tiến trình")
    command.add_argument("--interval", type=_positive_seconds, default=1.0, help="Chu kỳ lấy mẫu, giây")
    command.add_argument("--output", type=Path, help="Thư mục kết quả mới")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Theo dõi CPU/RAM và đo tải của trợ lý A-Bank từ CLI.")
    commands = parser.add_subparsers(dest="command", required=True)
    observe = commands.add_parser("monitor", help="Theo dõi máy và cây tiến trình")
    _sampling_arguments(observe)
    observe.add_argument("--duration", type=_positive_seconds, help="Số giây theo dõi, hoặc chạy tới Ctrl+C")
    measure = commands.add_parser("load", help="Đo API theo từng mức người dùng đồng thời")
    _sampling_arguments(measure)
    measure.add_argument("--base-url", type=_base_url, default="http://127.0.0.1:8000")
    measure.add_argument("--mode", choices=("stream", "chat"), default="stream")
    measure.add_argument("--users", type=_user_levels, default=[1], help="Các mức, ví dụ 1,5,10")
    measure.add_argument("--duration", type=_positive_seconds, default=20.0, help="Số giây bắt đầu gửi ở từng mức")
    measure.add_argument("--baseline", type=_number, default=0.0, help="Thời gian đo máy trước khi phát tải, giây")
    measure.add_argument("--warmup", type=_number, default=0.0, help="Số giây làm nóng cho từng mức, giây")
    measure.add_argument("--think-time", type=_number, default=1.0, help="Thời gian mỗi người dùng nghỉ sau một lượt, giây")
    measure.add_argument("--timeout", type=_positive_seconds, default=90.0, help="Giới hạn thời gian toàn bộ một request, giây")
    measure.add_argument("--max-requests", type=_positive_integer, help="Ngân sách request cho cả lượt, gồm warmup")
    measure.add_argument("--scenario", type=Path, help="Tệp JSON chứa các hội thoại mẫu")
    measure.add_argument("--accounts", type=Path, help="Tệp JSON tên tài khoản và tên biến mật khẩu")
    measure.add_argument("--skip-readiness", action="store_true", help="Chạy khi đích không có /api/ready")
    limits = measure.add_argument_group("Ngưỡng đạt ở từng mức")
    limits.add_argument("--max-p95-ms", type=_positive_seconds)
    limits.add_argument("--max-ttft-ms", type=_positive_seconds)
    limits.add_argument("--max-error-pct", type=_percentage)
    limits.add_argument("--min-completion-pct", type=_percentage)
    limits.add_argument("--min-completions", type=_positive_integer)
    limits.add_argument("--min-rps", type=_positive_seconds)
    limits.add_argument("--max-rss-mib", type=_positive_seconds)
    limits.add_argument("--max-cpu-pct", type=_positive_seconds, help="Đỉnh CPU cây tiến trình, 100%% tương ứng một core")
    diff = commands.add_parser("compare", help="So hai báo cáo theo cùng mức người dùng")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--output", type=Path, help="Tệp JSON mới để lưu chênh lệch")
    options = parser.parse_args(argv)

    if options.command == "load":
        if (options.max_rss_mib is not None or options.max_cpu_pct is not None) and not options.pid:
            parser.error("Ngưỡng RAM hoặc CPU backend cần --pid")
        if options.max_ttft_ms is not None and options.mode != "stream":
            parser.error("--max-ttft-ms cần --mode stream")
    try:
        if options.command == "compare":
            return compare(options)
        if options.command == "monitor":
            return asyncio.run(monitor(options))
        return asyncio.run(load(options))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Lỗi đo hiệu suất: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
